"""feax as a Tesseract: a voxel structure under a force on every voxel.

The solid side of a one-way fluid-structure example (``../run.py``). The structure is a set of
voxels, given by their integer indices, meshed with one HEX8 cell per voxel. It is clamped where
it stands on the floor (the voxels of the lowest y layer, on their bottom faces) and loaded by a
force on every voxel, applied as a uniform body force over that voxel's cell. Those forces are
what a fluid solver (``../fluid``) found on the same voxels.

``apply`` returns the displacement, the compliance (the work of the forces) and the mean
deflection of the top. ``vector_jacobian_product`` gives their gradients with respect to the
Young's modulus of every cell and the force on every voxel, through feax's adjoint.

SI units: the voxel size in metres, forces in newtons, moduli in pascals.
"""
from __future__ import annotations

import hashlib

import feax as fe
import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, Field
from tesseract_core.runtime import Array, Differentiable, Float64, Int32

jax.config.update("jax_enable_x64", True)


class InputSchema(BaseModel):
    voxels: Array[(None, 3), Int32] = Field(description="Integer (i, j, k) index of every voxel; y = j is up.")
    voxel_size: float = Field(description="Edge of a voxel, m.")
    youngs_modulus: Differentiable[Array[(None,), Float64]] = Field(description="Young's modulus of every voxel, Pa.")
    poisson_ratio: float = Field(default=0.45, description="Poisson's ratio (uniform).")
    force: Differentiable[Array[(None, 3), Float64]] = Field(description="Force on every voxel, N.")


class OutputSchema(BaseModel):
    points: Array[(None, 3), Float64] = Field(description="Node coordinates, m.")
    cells: Array[(None, 8), Int32] = Field(description="HEX8 connectivity (VTK order), one cell per voxel, in input order.")
    displacement: Differentiable[Array[(None, 3), Float64]] = Field(description="Nodal displacement, m.")
    compliance: Differentiable[Array[(), Float64]] = Field(description="Work of the forces, sum of F . u over the voxels, J.")
    top_deflection: Differentiable[Array[(3,), Float64]] = Field(description="Mean displacement of the top face, m.")


# ── Mesh from voxels ────────────────────────────────────────────────────────────

_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])     # VTK hexahedron order


def voxel_mesh(voxels: np.ndarray, h: float):
    """Nodes and HEX8 cells of a voxel set, one cell per voxel in input order."""
    corners = (voxels[:, None, :] + _CORNERS[None]).reshape(-1, 3)
    nodes, inverse = np.unique(corners, axis=0, return_inverse=True)
    return nodes * h, inverse.reshape(-1, 8).astype(np.int32), nodes


class VoxelElasticity(fe.Problem):
    """Isotropic linear elasticity; per cell: E and the body force (bx, by, bz)."""

    def get_tensor_map(self):
        def stress(u_grad, E, nu, bx, by, bz):
            mu = E / (2.0 * (1.0 + nu))
            lmbda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * jnp.trace(eps) * jnp.eye(3) + 2.0 * mu * eps
        return stress

    def get_mass_map(self):
        # feax adds the map to the residual: a body force b enters as -b.
        def body(u, x, E, nu, bx, by, bz):
            return -jnp.array([bx, by, bz])
        return body


_cache: dict = {}


def _setup(voxels: np.ndarray, h: float):
    key = hashlib.sha256(np.ascontiguousarray(voxels).tobytes() + np.float64(h).tobytes()).hexdigest()
    if _cache.get("key") == key:
        return _cache["setup"]
    points, cells, ijk = voxel_mesh(voxels, h)
    mesh = fe.Mesh(points, cells, ele_type="HEX8")
    problem = VoxelElasticity(mesh, vec=3, dim=3, ele_type="HEX8")
    floor = jnp.asarray(ijk[:, 1] == voxels[:, 1].min())              # nodes on the bottom face
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(location=lambda p, i: floor[i], component=c, value=0.0)
                               for c in range(3)]).create_bc(problem)
    ts = fe.TracedStructure.from_problem(problem)
    n = len(cells)
    sample = fe.TracedParams(volume_vars=tuple(jnp.ones(n) for _ in range(5)))
    solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(), linear=True,
                              traced_params=sample, traced_structure=ts)
    top = jnp.asarray(ijk[:, 1] == voxels[:, 1].max() + 1)            # nodes on the top face
    cells_j = jnp.asarray(cells)
    n_nodes = len(points)

    def forward(E, nu, force):
        b = force / h ** 3                                            # N/m^3, uniform over the voxel
        params = fe.TracedParams(volume_vars=(E, jnp.full_like(E, nu), b[:, 0], b[:, 1], b[:, 2]))
        sol = solver(params, None, bc=bc, traced_structure=ts)
        u = jnp.reshape(getattr(sol, "dofs", sol)[:3 * n_nodes], (n_nodes, 3))
        u_cell = jnp.mean(u[cells_j], axis=1)                         # exact cell average for HEX8
        compliance = jnp.sum(force * u_cell)
        tip = jnp.sum(jnp.where(top[:, None], u, 0.0), axis=0) / jnp.sum(top)
        return u, compliance, tip

    setup = dict(points=points, cells=cells, forward=jax.jit(forward))
    _cache.update(key=key, setup=setup)
    return setup


def apply(inputs: InputSchema) -> OutputSchema:
    s = _setup(np.asarray(inputs.voxels), float(inputs.voxel_size))
    u, c, tip = s["forward"](jnp.asarray(inputs.youngs_modulus), float(inputs.poisson_ratio),
                             jnp.asarray(inputs.force, jnp.float64))
    return OutputSchema(points=s["points"], cells=s["cells"], displacement=np.asarray(u),
                        compliance=np.asarray(c), top_deflection=np.asarray(tip))


def vector_jacobian_product(inputs: InputSchema, vjp_inputs: set[str], vjp_outputs: set[str],
                            cotangent_vector: dict):
    s = _setup(np.asarray(inputs.voxels), float(inputs.voxel_size))
    nu = float(inputs.poisson_ratio)
    E = jnp.asarray(inputs.youngs_modulus)
    F = jnp.asarray(inputs.force, jnp.float64)
    _, pullback = jax.vjp(lambda E_, F_: s["forward"](E_, nu, F_), E, F)
    names = ("displacement", "compliance", "top_deflection")
    zeros = jax.eval_shape(lambda: s["forward"](E, nu, F))
    cot = tuple(jnp.asarray(cotangent_vector[k]) if k in vjp_outputs else jnp.zeros(z.shape, z.dtype)
                for k, z in zip(names, zeros))
    gE, gF = pullback(cot)
    out = {"youngs_modulus": np.asarray(gE), "force": np.asarray(gF)}
    return {k: out[k] for k in vjp_inputs}
