"""feax as a Tesseract: linear elasticity on a hexahedral mesh given as data.

Template for wrapping a feax solve behind the Tesseract interface
(https://github.com/pasteurlabs/tesseract-core): the mesh, the boundary
conditions and the material arrive as arrays, ``apply`` returns the
displacement and the compliance, ``vector_jacobian_product`` their
gradients w.r.t. the Young's modulus of every cell and the tractions, and
``jacobian_vector_product`` the directional derivatives. With
``abstract_eval`` these are the endpoints Tesseract-JAX needs, so the
Tesseract is a JAX primitive to its callers: ``apply_tesseract`` composes with
``jax.jit``, ``jax.grad`` / ``jax.vjp``, ``jax.jvp`` and ``jax.vmap``
(``vmap_method="sequential"``). Serve it in its own process
(``Tesseract.from_source``, ``from_image`` or ``from_url``): the endpoints run
JAX, which must not happen inside the caller's JAX program
(``Tesseract.from_tesseract_api`` runs them in the caller's FFI callbacks and
can deadlock).

One compiled solve serves every mesh of the same size
-----------------------------------------------------
Nothing mesh-sized is baked into the compiled program. The structural arrays
of the mesh (connectivity, quadrature geometry, sparsity pattern) enter as a
``fe.TracedStructure`` and the constrained dofs as a ``fe.DirichletBC``, both
arguments of the jitted functions. A call therefore costs

    same mesh as the previous call        nothing but the solve
    other mesh, same array sizes          host-side setup (``fe.Problem``); no compilation
    other array sizes                     host-side setup and one compilation

"Same array sizes" means the same number of nodes, cells, constrained nodes
and loaded faces per group. The node coordinates and which nodes are
constrained or loaded may differ freely. To keep one compiled program across
meshes of different sizes, pad them to a common size.

The connectivity is the exception on a GPU: the cuDSS direct solver analyses
the sparsity pattern when the solver is created, and a mesh with another
pattern (other connectivity or node numbering) then returns NaN without an
error. With cuDSS the pattern is therefore part of the key, and such a mesh
gets its own compiled program; on the CPU one program serves it as well.

Adapting the template: change ``InputSchema`` / ``OutputSchema``, the
``Problem`` subclass and ``_outputs``; the caching in ``_solver_for`` is
independent of the physics.
"""
import hashlib
from collections import OrderedDict
from typing import Any

import feax as fe
import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, Field
from feax.solvers.options import MatrixProperty, resolve_direct_solver
from tesseract_core.runtime import Array, Differentiable, Float64, Int32, ShapeDType

MAX_COMPILED = 4   # compiled programs kept, one per set of array sizes
# cuDSS binds a solver to the sparsity pattern it was created with (see above).
PATTERN_BOUND = jax.default_backend() != "cpu" and fe.solvers.options.has_cudss()


class InputSchema(BaseModel):
    points: Array[(None, 3), Float64] = Field(description="Node coordinates, shape (n_nodes, 3).")
    cells: Array[(None, 8), Int32] = Field(
        description="HEX8 connectivity, shape (n_cells, 8), in feax / VTK node order.")
    youngs_modulus: Differentiable[Array[(None,), Float64]] = Field(
        description="Young's modulus of every cell, shape (n_cells,).")
    poisson_ratio: float = Field(default=0.3, description="Poisson's ratio (uniform).")
    fixed_nodes: Array[(None,), Int32] = Field(
        description="Per-node Dirichlet group, shape (n_nodes,): 0 = free, k >= 1 = "
                    "all three displacement components set to fixed_values[k-1].")
    fixed_values: Array[(None, 3), Float64] | None = Field(
        default=None, description="Prescribed displacement of every Dirichlet group, "
                                  "shape (n_groups, 3). None: zero.")
    loaded_nodes: Array[(None,), Int32] = Field(
        description="Per-node traction group, shape (n_nodes,): 0 = none, k >= 1 = group k. "
                    "A boundary face is loaded when all of its nodes are in the group.")
    tractions: Differentiable[Array[(None, 3), Float64]] = Field(
        description="Traction vector (force per area) of every group, shape (n_groups, 3).")


class OutputSchema(BaseModel):
    displacement: Differentiable[Array[(None, 3), Float64]] = Field(
        description="Nodal displacement, shape (n_nodes, 3).")
    compliance: Differentiable[Array[(), Float64]] = Field(
        description="Work of the tractions, sum over the groups of the integral of t . u.")


# ── Physics ──────────────────────────────────────────────────────────────────

class Elasticity(fe.Problem):
    """Isotropic linear elasticity; volume vars (E, nu) per cell, one traction per group."""

    def get_tensor_map(self):
        def stress(u_grad, E, nu):
            mu = E / (2.0 * (1.0 + nu))
            lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * jnp.trace(eps) * jnp.eye(self.dim) + 2.0 * mu * eps
        return stress

    def get_surface_maps(self):
        # feax adds the surface map to the residual: a physical traction t enters as -t.
        def surface_map(u, x, traction):
            return -traction
        return [surface_map] * len(self.location_fns or [])


def _compliance(u, ts, tractions):
    """Sum over the traction groups of the surface integral of t . u, from the
    surface arrays of the TracedStructure."""
    cells = ts.cells_list[0]
    total = 0.0
    for inds, shape_vals, scale, t in zip(ts.boundary_inds_list, ts.selected_face_shape_vals,
                                          ts.nanson_scale, tractions):
        u_face = jnp.einsum("fqn,fnc->fqc", shape_vals, u[cells[inds[:, 0]]])
        total = total + jnp.sum(u_face @ t * scale)
    return total


# ── Host-side setup (per mesh) and compiled programs (per set of array sizes) ─

def _in_group(mask, group):
    flags = jnp.asarray(mask == group)
    return lambda point, index: flags[index]


def _build(points, cells, fixed_nodes, fixed_values, loaded_nodes, n_load_groups):
    """Problem, Dirichlet BC and TracedStructure of one mesh (NumPy work, no compilation)."""
    mesh = fe.Mesh(points, cells, ele_type="HEX8")
    problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8",
                         location_fns=[_in_group(loaded_nodes, g + 1) for g in range(n_load_groups)])
    # One spec per component over all constrained nodes, so the size of the BC
    # arrays depends only on how many nodes are constrained.
    fixed = jnp.asarray(fixed_nodes > 0)
    bc = fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=lambda point, index: fixed[index], component=c, value=0.0)
        for c in range(3)
    ]).create_bc(problem)
    if fixed_values is not None:
        # dof = 3 * node + component: prescribe fixed_values[group - 1, component]
        rows = np.asarray(bc.bc_rows)
        bc = bc.replace_vals(jnp.asarray(fixed_values[fixed_nodes[rows // 3] - 1, rows % 3]))
    ts = fe.TracedStructure.from_problem(problem)
    return problem, bc, ts


def _signature(tree):
    """Shapes and dtypes of every array of a pytree: what a compiled program depends on."""
    return tuple((tuple(np.shape(leaf)), str(jnp.asarray(leaf).dtype))
                 for leaf in jax.tree_util.tree_leaves(tree))


_mesh_cache: dict = {}                    # the mesh of the previous call
_compiled: "OrderedDict[Any, tuple]" = OrderedDict()   # array sizes -> (forward, pullback, pushforward)
stats = {"host_setups": 0, "traces": 0}   # read by the tests


def _compile(problem, bc, ts, n_load_groups):
    """Jitted forward and pullback for every mesh with the array sizes of ``ts`` / ``bc``."""
    sample = fe.TracedParams(
        volume_vars=(jnp.ones(problem.num_cells), jnp.full(problem.num_cells, 0.3)),
        surface_vars=[(jnp.zeros(q.shape[:2] + (3,)),) for q in ts.physical_surface_quad_points])
    solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(), linear=True,
                              traced_params=sample, traced_structure=ts)
    n_nodes = problem.fes[0].num_total_nodes

    def params_of(E, nu, tractions, ts):
        surface_vars = [(jnp.broadcast_to(tractions[g], q.shape[:2] + (3,)),)
                        for g, q in enumerate(ts.physical_surface_quad_points)]
        return fe.TracedParams(volume_vars=(E, jnp.full_like(E, nu)), surface_vars=surface_vars)

    def forward(E, nu, tractions, bc, ts):
        stats["traces"] += 1            # runs only while JAX traces
        sol = solver(params_of(E, nu, tractions, ts), None, bc=bc, traced_structure=ts)
        u = jnp.reshape(getattr(sol, "dofs", sol)[:3 * n_nodes], (n_nodes, 3))
        return u, _compliance(u, ts, tractions)

    def pullback(E, nu, tractions, bc, ts, cotangents):
        _, vjp = jax.vjp(lambda E_, t_: forward(E_, nu, t_, bc, ts), E, tractions)
        return vjp(cotangents)

    # Forward mode. feax solvers carry a custom VJP (the adjoint), which JAX
    # cannot push tangents through, so the directional derivative is taken
    # from the linearization of the BC-applied residual r(u; p) = 0 at the
    # solution: du = -K⁻¹ (∂r/∂p) v, one extra solve with the same direct solver.
    direct = fe.create_linear_solve_fn(resolve_direct_solver(
        fe.DirectSolverOptions(), MatrixProperty.SYMMETRIC, problem.matrix_view))

    def pushforward(E, nu, tractions, bc, ts, tangents):
        dE, dt = tangents
        u, _ = forward(E, nu, tractions, bc, ts)
        u_flat = u.reshape(-1)
        residual = lambda E_, t_: solver.residual(u_flat, params_of(E_, nu, t_, ts), bc, ts)
        _, dr = jax.jvp(residual, (E, tractions), (dE, dt))
        K = solver.assemble(u_flat, params_of(E, nu, tractions, ts), bc, ts)
        du = jnp.reshape(direct(K, -dr, None), (n_nodes, 3))
        _, dc = jax.jvp(lambda u_, t_: _compliance(u_, ts, t_), (u, tractions), (du, dt))
        return du, dc

    return jax.jit(forward), jax.jit(pullback), jax.jit(pushforward)


def _solver_for(inputs: dict):
    """Compiled functions and mesh arguments for these inputs, reusing what can be reused."""
    points = np.asarray(inputs["points"], dtype=np.float64)
    cells = np.asarray(inputs["cells"])
    fixed_nodes = np.asarray(inputs["fixed_nodes"])
    loaded_nodes = np.asarray(inputs["loaded_nodes"])
    fixed_values = None if inputs["fixed_values"] is None else np.asarray(inputs["fixed_values"], dtype=np.float64)
    n_load_groups = int(np.shape(inputs["tractions"])[0])

    h = hashlib.sha256()
    for arr in (points, cells, fixed_nodes, loaded_nodes, fixed_values, np.int64(n_load_groups)):
        arr = np.ascontiguousarray(np.zeros(0) if arr is None else arr)
        h.update(f"{arr.dtype}{arr.shape}".encode()); h.update(arr.tobytes())
    key = h.hexdigest()

    if _mesh_cache.get("key") != key:
        stats["host_setups"] += 1
        problem, bc, ts = _build(points, cells, fixed_nodes, fixed_values, loaded_nodes, n_load_groups)
        sizes = _signature((bc, ts))
        if PATTERN_BOUND:
            pattern = hashlib.sha256(np.asarray(ts.csr_indptr).tobytes()
                                     + np.asarray(ts.csr_indices).tobytes()).hexdigest()
            sizes = sizes + (pattern,)
        if sizes not in _compiled:
            _compiled[sizes] = _compile(problem, bc, ts, n_load_groups)
            while len(_compiled) > MAX_COMPILED:
                _compiled.popitem(last=False)
        _compiled.move_to_end(sizes)
        _mesh_cache.clear()
        _mesh_cache.update(key=key, bc=bc, ts=ts, fns=_compiled[sizes])
    return _mesh_cache["fns"], _mesh_cache["bc"], _mesh_cache["ts"]


def _arguments(inputs: dict):
    fns, bc, ts = _solver_for(inputs)
    E = jnp.asarray(inputs["youngs_modulus"], dtype=jnp.float64)
    tractions = jnp.asarray(inputs["tractions"], dtype=jnp.float64)
    return fns, (E, float(inputs["poisson_ratio"]), tractions, bc, ts)


# ── Tesseract endpoints ──────────────────────────────────────────────────────

def apply(inputs: InputSchema) -> OutputSchema:
    (forward, _, _), args = _arguments(inputs.model_dump())
    displacement, compliance = forward(*args)
    return {"displacement": np.asarray(displacement), "compliance": np.asarray(compliance)}


def vector_jacobian_product(inputs: InputSchema, vjp_inputs: set[str], vjp_outputs: set[str],
                            cotangent_vector: dict[str, Any]) -> dict[str, Any]:
    assert vjp_inputs <= {"youngs_modulus", "tractions"}
    assert vjp_outputs <= {"displacement", "compliance"}
    (_, pullback, _), args = _arguments(inputs.model_dump())
    n_nodes = np.shape(inputs.points)[0]
    cotangents = (
        jnp.asarray(cotangent_vector["displacement"], dtype=jnp.float64)
        if "displacement" in vjp_outputs else jnp.zeros((n_nodes, 3)),
        jnp.asarray(cotangent_vector["compliance"], dtype=jnp.float64)
        if "compliance" in vjp_outputs else jnp.zeros(()),
    )
    d_E, d_tractions = pullback(*args, cotangents)
    grads = {"youngs_modulus": np.asarray(d_E), "tractions": np.asarray(d_tractions)}
    return {name: grads[name] for name in vjp_inputs}


def jacobian_vector_product(inputs: InputSchema, jvp_inputs: set[str], jvp_outputs: set[str],
                            tangent_vector: dict[str, Any]) -> dict[str, Any]:
    assert jvp_inputs <= {"youngs_modulus", "tractions"}
    assert jvp_outputs <= {"displacement", "compliance"}
    (_, _, pushforward), args = _arguments(inputs.model_dump())
    E, _, tractions = args[:3]
    tangents = (
        jnp.asarray(tangent_vector["youngs_modulus"], dtype=jnp.float64)
        if "youngs_modulus" in jvp_inputs else jnp.zeros_like(E),
        jnp.asarray(tangent_vector["tractions"], dtype=jnp.float64)
        if "tractions" in jvp_inputs else jnp.zeros_like(tractions),
    )
    d_displacement, d_compliance = pushforward(*args, tangents)
    out = {"displacement": np.asarray(d_displacement), "compliance": np.asarray(d_compliance)}
    return {name: out[name] for name in jvp_outputs}


def abstract_eval(abstract_inputs):
    n_nodes = abstract_inputs.points.shape[0]
    return {"displacement": ShapeDType(shape=(n_nodes, 3), dtype="float64"),
            "compliance": ShapeDType(shape=(), dtype="float64")}
