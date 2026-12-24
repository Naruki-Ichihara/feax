# Flow meets structure: XLB and FEAX through Tesseract

A soft flap stands on the floor of a 3D channel, and the flow pushes it over. The flow is solved
by [XLB](https://github.com/Autodesk/XLB) (lattice Boltzmann) and the flap by FEAX (finite
elements). Each code is wrapped as its own [Tesseract](https://github.com/pasteurlabs/tesseract-core),
and one script connects the two. The coupling is one-way: the flow loads the flap, but the
flap's bend is not fed back to the flow. This example is the front page's "Combination"
block. It is run by `examples/coupling/xlb_feax_flap/run.py`.

## The problem

- **Channel.** $160 \times 64 \times 64$ cells of $\Delta x = 1$ mm, $y$ up.
  - The inlet ($x = 0$) has a parabolic profile in $y$ and $z$ with a peak of 0.1 m/s.
  - The outlet extrapolates.
  - The four walls are no-slip.
  - The fluid has a density of 1200 kg/m³ and a kinematic viscosity of $8.33 \times 10^{-5}$ m²/s.
- **Flap.** $4 \times 32 \times 24$ voxels standing on the floor at $x = 40$–$44$, which is
  3,072 voxels.
  - Its Young's modulus is $E = 1$ MPa and its Poisson's ratio is $\nu = 0.45$, a silicone-like
    rubber.
  - Its bottom face is clamped.
- **Reynolds number.** 38, on the peak inlet speed and the flap height.

## The fluid Tesseract (`fluid/`)

XLB runs D3Q19 BGK in single precision ($\omega = 1.6$, peak inlet speed 0.05 in lattice units).

- **Flap boundary.** The flap is a half-way bounce-back boundary.
- **Force on each voxel.** The momentum exchange on each fluid–solid link is moved onto the solid
  voxel at the other end of the link. It is measured against the rest state at the outlet
  density, so the ambient pressure, which would only push on opposite faces in balance, drops out.
- **Run length.** The flow runs for 12,000 steps. The per-voxel forces are averaged over the last
  3,000 steps, where the drag is steady to about 1%.
- **Endpoint.** `apply` returns:
  - the per-voxel force, in lattice units;
  - the drag history;
  - the time-averaged 3D velocity field, if asked for.

## The solid Tesseract (`solid/`)

FEAX meshes the voxels as HEX8 elements, one per voxel, with the corner nodes shared, and
solves linear elasticity in double precision.

- **Load.** Each voxel's force enters as a uniform body force $b = F / \Delta x^3$ on its element.
- **Outputs.** `apply` returns the displacement, the tip deflection and the compliance
  $C = \sum_e F_e \cdot \bar u_e$.
- **Gradients.** `vector_jacobian_product` returns $\partial C / \partial E_e$ for every element
  and $\partial C / \partial F_e$ for every voxel force. They come from `jax.vjp` through FEAX's
  differentiable solve, which is FEAX's adjoint.

## The script

`run.py` does the following:

1. It serves each Tesseract in its own process with `tesseract-runtime serve`, as it would be
   served from its container.
2. It calls each one over HTTP. The fluid's JAX runs in float32 and the solid's in float64, in
   separate processes on the same GPU.
3. It converts the lattice forces to newtons:
   $\Delta t = u_\text{lat}\,\Delta x / U$ and $F = F_\text{lat}\,\rho\,\Delta x^4 / \Delta t^2$.

```bash
pip install xlb warp-lang "tesseract-core[runtime]"
XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/coupling/xlb_feax_flap/run.py --out flap_out
```

`--in-process` loads both APIs into the script instead of serving them. `--plot-only` redraws
the figure from `flap_out/result.npz`.

## The complete code

Three files in `examples/coupling/xlb_feax_flap/` make up the working example. The first is the
driver. The other two are the Tesseracts' APIs, one folder each. `run.py` is the same driver with timing, checks, and the `result.npz`, `flap.vtu` and
`flap.png` outputs added.

```bash
pip install xlb warp-lang "tesseract-core[runtime]" feax
XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/coupling/xlb_feax_flap/couple.py --serve
```

Without `--serve`, both APIs load into the driver's own process. With `--serve`, each one runs
in its own `tesseract-runtime serve` process and is called over HTTP, as it would be from a
container. Building the containers with `tesseract build` needs a `tesseract_config.yaml` and
the requirements in each folder as well; this example has not been containerized.

The driver.

```python title="couple.py"
"""The shortest working version of run.py: the XLB flow loads the FEAX flap, through two Tesseracts.

    python examples/coupling/xlb_feax_flap/couple.py            # both Tesseracts in this process
    python examples/coupling/xlb_feax_flap/couple.py --serve    # each served over HTTP, as from its container
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from tesseract_core import Tesseract

HERE = Path(__file__).resolve().parent
dx, u_peak, u_lattice, rho = 1e-3, 0.1, 0.05, 1200.0     # voxel (m), inlet peak (m/s), lattice speed, kg/m^3
E, nu = 1.0e6, 0.45                                      # the flap: silicone-like rubber


def serve(name, port):
    p = subprocess.Popen(["tesseract-runtime", "serve", "--port", str(port)], cwd=HERE / name)
    while True:
        try:
            requests.get(f"http://127.0.0.1:{port}/health", timeout=1); return p
        except requests.ConnectionError:
            time.sleep(1)


procs = []
if "--serve" in sys.argv:
    procs = [serve("fluid", 8711), serve("solid", 8712)]
    fluid = Tesseract.from_url("http://127.0.0.1:8711", timeout=3600)
    solid = Tesseract.from_url("http://127.0.0.1:8712", timeout=600)
else:
    fluid = Tesseract.from_tesseract_api(HERE / "fluid" / "tesseract_api.py")
    solid = Tesseract.from_tesseract_api(HERE / "solid" / "tesseract_api.py")

try:
    # 1. the flow: time-averaged force on every flap voxel, lattice units
    flow = fluid.apply({"grid_shape": (160, 64, 64), "flap_lo": (40, 1, 20), "flap_hi": (44, 33, 44),
                        "u_max": u_lattice, "steps": 12000, "average_last": 3000})

    # 2. lattice units -> newtons, voxel for voxel
    dt = u_lattice * dx / u_peak
    F = np.asarray(flow["force"], np.float64) * rho * dx**4 / dt**2

    # 3. the structure
    voxels = np.asarray(flow["flap_voxels"])
    inputs = {"voxels": voxels, "voxel_size": dx, "youngs_modulus": np.full(len(voxels), E),
              "poisson_ratio": nu, "force": F}
    res = solid.apply(inputs)

    # 4. the compliance gradient, back through the solid Tesseract (FEAX's adjoint)
    g = solid.vector_jacobian_product(inputs, ["youngs_modulus"], ["compliance"],
                                      {"compliance": np.array(1.0)})
    dCdE = np.asarray(g["youngs_modulus"])

    print(f"Re {flow['reynolds']:.1f}; force on the flap {F.sum(0)} N")
    print(f"top deflection {np.asarray(res['top_deflection']) * 1e3} mm, "
          f"compliance {float(res['compliance']):.4e} J")
    print(f"sum dC/dE {dCdE.sum():.4e} (= -C/E: {-float(res['compliance']) / E:.4e})")
finally:
    for p in procs:
        p.terminate()
```

The fluid Tesseract: XLB, D3Q19, and the momentum exchange per flap voxel.

```python title="fluid/tesseract_api.py"
"""XLB as a Tesseract: flow through a channel past a flap standing on its floor.

The lattice Boltzmann fluid side of a one-way fluid-structure example
(``../run.py``). The flow runs to a steady state and returns the force the fluid
puts on every voxel of the flap, the time-averaged momentum exchange of its
bounced-back links. That force is what the structure (``../solid``) carries.

Lattice units throughout: one voxel is 1, one time step is 1, the density is 1.
The driver turns forces into newtons with its choice of physical scales.

Geometry (lattice indices; x along the flow, y up, z across):

    channel   (nx, ny, nz) voxels; walls at y = 0, ny-1 and z = 0, nz-1 (full-way bounce-back),
              a parabolic velocity profile in at x = 0, extrapolated outflow at x = nx-1
    flap      the box flap_lo <= index < flap_hi, standing on the floor
              (flap_lo[1] = 1), half-way bounce-back on its surface

D3Q19, BGK, single precision, the JAX backend of XLB.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, Field
from tesseract_core.runtime import Array, Float32, Int32

import xlb
from xlb.compute_backend import ComputeBackend
from xlb.grid import grid_factory
from xlb.operator.boundary_condition import (ExtrapolationOutflowBC, FullwayBounceBackBC,
                                             HalfwayBounceBackBC, RegularizedBC)
from xlb.operator.force.momentum_transfer import MomentumTransfer
from xlb.operator.macroscopic import Macroscopic
from xlb.operator.stepper import IncompressibleNavierStokesStepper
from xlb.precision_policy import PrecisionPolicy

BACKEND = ComputeBackend.JAX
PRECISION = PrecisionPolicy.FP32FP32


class InputSchema(BaseModel):
    grid_shape: tuple[int, int, int] = Field(default=(160, 64, 64), description="Lattice size (nx, ny, nz).")
    flap_lo: tuple[int, int, int] = Field(default=(40, 1, 20), description="First voxel of the flap.")
    flap_hi: tuple[int, int, int] = Field(default=(44, 33, 44), description="One past its last voxel.")
    u_max: float = Field(default=0.05, description="Peak inlet velocity, lattice units (keep below ~0.1).")
    omega: float = Field(default=1.6, description="BGK relaxation rate; viscosity (1/omega - 1/2)/3.")
    steps: int = Field(default=8000, description="Time steps in all.")
    average_last: int = Field(default=2000, description="Average the force over this many final steps.")
    sample_every: int = Field(default=10, description="Steps between force samples in the average.")
    return_velocity: bool = Field(default=False, description="Also return the time-averaged 3D velocity field.")


class OutputSchema(BaseModel):
    flap_voxels: Array[(None, 3), Int32] = Field(description="Lattice index of every flap voxel.")
    force: Array[(None, 3), Float32] = Field(
        description="Time-averaged force of the fluid on each flap voxel, lattice units.")
    drag_history: Array[(None,), Float32] = Field(
        description="Total x force on the flap at every sample, for checking the steady state.")
    speed_midplane: Array[(None, None), Float32] = Field(
        description="Time-averaged |u| on the plane z = nz/2, shape (nx, ny).")
    velocity: Array[(3, None, None, None), Float32] | None = Field(
        default=None, description="Time-averaged velocity, shape (3, nx, ny, nz), if asked for.")
    viscosity: float = Field(description="Kinematic viscosity, lattice units.")
    reynolds: float = Field(description="u_max * flap height / viscosity.")
    wall_time: float = Field(description="Seconds spent stepping.")


_initialised = False


def _init():
    global _initialised
    if not _initialised:
        vs = xlb.velocity_set.D3Q19(precision_policy=PRECISION, compute_backend=BACKEND)
        xlb.init(velocity_set=vs, default_backend=BACKEND, default_precision_policy=PRECISION)
        _initialised = True
    return xlb.velocity_set.D3Q19(precision_policy=PRECISION, compute_backend=BACKEND)


def _voxel_force(mt: MomentumTransfer, f_0, f_1, bc_mask, missing_mask, rho_ref):
    """The momentum exchange of ``MomentumTransfer``, link by link, put on the solid voxel each
    link points into: a (3, nx, ny, nz) field, zero outside the flap.

    XLB's half-way bounce-back marks the fluid nodes next to the solid; a direction ``i``
    missing at such a node ``n`` means its population would have streamed from the solid voxel
    ``n - c_i``. That link's force goes to that voxel, so the structure gets the load on its own
    cells. The exchange is taken relative to fluid at rest at the outlet's density, so the
    pressure is gauge pressure against the outlet. Links from the outermost layer of the lattice (channel walls, inlet, outlet) are
    left out."""
    f_post_collision, f_post_stream = mt.fetcher(f_0, f_1, bc_mask, missing_mask)
    vs = mt.velocity_set
    shape = bc_mask.shape[1:]
    inner = np.zeros(shape, bool)
    inner[tuple(slice(1, -1) for _ in shape)] = True
    node = jnp.logical_and(bc_mask[0] == mt.no_slip_bc_instance.id, jnp.asarray(inner))
    node = jnp.logical_and(node, ~missing_mask[0])          # a fluid node next to the flap
    opp = np.asarray(vs.opp_indices)
    c = np.asarray(vs.c)                                     # (d, q)
    # Exchange relative to fluid at rest at the outlet's density rho_ref, whose populations are
    # rho_ref * w: that takes off the uniform pressure rho_ref / 3, which pushes equally on every
    # face, leaving the gauge pressure against the outlet and the shear that load the structure.
    w = jnp.asarray(np.asarray(vs.w), f_post_stream.dtype).reshape((-1,) + (1,) * len(shape))
    phi = f_post_collision[opp] + f_post_stream - 2.0 * rho_ref * w
    phi = jnp.where(jnp.logical_and(missing_mask, node[None]), phi, 0.0)
    out = jnp.zeros((vs.d,) + shape, phi.dtype)
    for i in range(vs.q):
        if not c[:, i].any():
            continue
        link = jnp.asarray(c[:, opp[i]], phi.dtype)[:, None, None, None] * phi[i][None]
        out = out + jnp.roll(link, shift=tuple(int(-v) for v in c[:, i]), axis=(1, 2, 3))
    return out


def apply(inputs: InputSchema) -> OutputSchema:
    vs = _init()
    nx, ny, nz = inputs.grid_shape
    lo, hi = np.array(inputs.flap_lo), np.array(inputs.flap_hi)
    grid = grid_factory((nx, ny, nz), compute_backend=BACKEND)

    box = grid.bounding_box_indices()
    box_no_edge = grid.bounding_box_indices(remove_edges=True)
    walls = [box["bottom"][i] + box["top"][i] + box["front"][i] + box["back"][i] for i in range(vs.d)]
    walls = np.unique(np.array(walls), axis=-1).tolist()
    I, J, K = np.meshgrid(*(np.arange(a, b) for a, b in zip(lo, hi)), indexing="ij")
    flap_ijk = np.stack([I.ravel(), J.ravel(), K.ravel()], axis=1).astype(np.int32)
    flap = [tuple(flap_ijk[:, d].tolist()) for d in range(3)]

    u_max = float(inputs.u_max)

    def profile():
        y = jnp.arange(ny, dtype=jnp.float32)
        z = jnp.arange(nz, dtype=jnp.float32)
        Y, Z = jnp.meshgrid(y, z, indexing="ij")
        r2 = (2.0 * Y / (ny - 1) - 1.0) ** 2, (2.0 * Z / (nz - 1) - 1.0) ** 2
        ux = u_max * jnp.maximum(0.0, 1.0 - r2[0]) * jnp.maximum(0.0, 1.0 - r2[1])
        return jnp.stack([ux, jnp.zeros_like(ux), jnp.zeros_like(ux)])

    bc_walls = FullwayBounceBackBC(indices=walls)
    bc_in = RegularizedBC("velocity", profile=profile, indices=box_no_edge["left"])
    bc_out = ExtrapolationOutflowBC(indices=box_no_edge["right"])
    bc_flap = HalfwayBounceBackBC(indices=flap)
    stepper = IncompressibleNavierStokesStepper(grid=grid, boundary_conditions=[bc_walls, bc_in, bc_out, bc_flap],
                                                collision_type="BGK")
    f_0, f_1, bc_mask, missing_mask = stepper.prepare_fields()
    mt = MomentumTransfer(bc_flap, compute_backend=BACKEND)
    macro = Macroscopic(compute_backend=BACKEND, precision_policy=PRECISION, velocity_set=vs)
    nodal = jax.jit(lambda a, b, r: _voxel_force(mt, a, b, bc_mask, missing_mask, r))
    outlet_rho = jax.jit(lambda a: jnp.mean(macro(a)[0][0, nx - 2, 1:-1, 1:-1]))
    speed = jax.jit(lambda a: jnp.linalg.norm(macro(a)[1][:, :, :, nz // 2], axis=0))
    velocity = jax.jit(lambda a: macro(a)[1])

    omega = float(inputs.omega)
    start_avg = inputs.steps - inputs.average_last
    force_sum = jnp.zeros((3, nx, ny, nz), jnp.float32)
    speed_sum = jnp.zeros((nx, ny), jnp.float32)
    vel_sum = jnp.zeros((3, nx, ny, nz), jnp.float32) if inputs.return_velocity else None
    drag, n_avg = [], 0
    t0 = time.time()
    for step in range(inputs.steps):
        f_0, f_1 = stepper(f_0, f_1, bc_mask, missing_mask, omega, step)
        f_0, f_1 = f_1, f_0
        if step % inputs.sample_every == 0:
            fn = nodal(f_0, f_1, outlet_rho(f_0))
            drag.append(float(jnp.sum(fn[0])))      # all of it lands on the flap
            if step >= start_avg:
                force_sum, speed_sum, n_avg = force_sum + fn, speed_sum + speed(f_0), n_avg + 1
                if vel_sum is not None:
                    vel_sum = vel_sum + velocity(f_0)
    jax.block_until_ready(force_sum)
    wall = time.time() - t0

    fz = np.asarray(force_sum / max(n_avg, 1))
    force = fz[:, flap_ijk[:, 0], flap_ijk[:, 1], flap_ijk[:, 2]].T.astype(np.float32)
    nu = (1.0 / omega - 0.5) / 3.0
    return OutputSchema(flap_voxels=flap_ijk, force=force, drag_history=np.asarray(drag, np.float32),
                        speed_midplane=np.asarray(speed_sum / max(n_avg, 1), np.float32),
                        velocity=None if vel_sum is None else np.asarray(vel_sum / max(n_avg, 1), np.float32),
                        viscosity=nu, reynolds=u_max * float(hi[1] - lo[1]) / nu, wall_time=wall)
```

The solid Tesseract: FEAX HEX8 elasticity, with its VJP from `jax.vjp`.

```python title="solid/tesseract_api.py"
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
```

## Results

On one NVIDIA GB10:

| | |
|---|---|
| fluid | 655,360 lattice nodes, 12,000 steps in 108 s |
| force on the flap | $9.98 \times 10^{-3}$ N downstream |
| solid | 3,072 HEX8, 4,125 nodes, solve and gradient in 9.6 s |
| tip deflection | 0.316 mm |
| compliance | $1.51 \times 10^{-6}$ J |

Two checks:

- **The gradient with respect to $E$.** The compliance is proportional to $1/E$ for a uniform
  modulus, so $\sum_e \partial C / \partial E_e$ must equal $-C/E$. It does, to all printed digits.
- **The gradient with respect to the force.** $\partial C / \partial F$ agrees with finite
  differences.

**Why one-way coupling holds here.** The largest displacement, 0.32 mm, is under half a lattice
voxel. The lattice resolves the flap's surface to one voxel, so a bend this small does not
change the flow it sees, and ignoring the feedback is sound. The script prints a warning when the displacement passes half a voxel. A
softer flap, or a faster flow, would need two-way coupling.

## Outputs

`run.py` writes three files:

- `result.npz` holds the forces, displacement, gradients and the averaged velocity field.
- `flap.vtu` holds the flap with its displacement and $\partial C/\partial E$.
- `flap.png` holds a 3D overview, the mid-plane speed, and the sensitivity map.

The front page's animation is exported from `result.npz` by `docs/tools/flap_web_data.py`.
It shows streamlines integrated through the averaged velocity field, and the flap surface with its
displacement magnified 20×.
