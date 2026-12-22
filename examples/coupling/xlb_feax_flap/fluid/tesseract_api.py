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
