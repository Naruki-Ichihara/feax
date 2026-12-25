"""Potential flow past a circular cylinder: a pure-Neumann Laplace problem.

Inviscid, irrotational flow has a velocity potential, ``v = grad(phi)``, with

    laplace(phi) = 0                in Omega
    dphi/dn = v_inf . n             on the outer boundary
    dphi/dn = 0                     on the cylinder (no flow through the wall)

Every boundary condition is a flux, so ``phi`` is defined only up to a
constant: ``nullspace="constant"`` fixes it by a zero mean. Uniform flow ``U``
along x past a cylinder of radius ``a`` has the exact solution

    phi = U (r + a^2 / r) cos(theta),     Cp = 1 - 4 sin^2(theta) on r = a.

The domain is the square ``[-L, L]^2`` minus the cylinder, with the flux of the
exact solution on the square, so the FE solution converges to it: this example
checks the potential and the surface pressure coefficient against it.
"""
import os

import jax
import jax.numpy as np
import numpy as onp

import feax as fe

jax.config.update("jax_enable_x64", True)

U, a, L = 1.0, 0.5, 2.0


def exact_phi(x):
    r2 = x[..., 0] ** 2 + x[..., 1] ** 2
    return U * x[..., 0] * (1.0 + a**2 / r2)


def exact_velocity(x):
    X, Y = x[..., 0], x[..., 1]
    r4 = (X**2 + Y**2) ** 2
    return np.stack([U * (1.0 + a**2 * (Y**2 - X**2) / r4),
                     -2.0 * U * a**2 * X * Y / r4], axis=-1)


def o_grid(n_theta, n_r, ele_type="QUAD9", grading=1.6):
    """Structured O-grid from the circle r = a to the square |x|, |y| = L.

    Built on a (rho, theta) rectangle and mapped; the seam theta = 0 = 2 pi is
    merged. ``n_theta`` must be a multiple of 8 so the square's corners are
    element vertices."""
    assert n_theta % 8 == 0
    ref = fe.mesh.rectangle_mesh(Nx=n_r, Ny=n_theta, domain_x=1.0, domain_y=2 * onp.pi,
                                 ele_type=ele_type)
    rho, th = onp.asarray(ref.points).T
    circle = a * onp.stack([onp.cos(th), onp.sin(th)], axis=1)
    square = L * onp.stack([onp.cos(th), onp.sin(th)], axis=1)
    square /= onp.maximum(abs(onp.cos(th)), abs(onp.sin(th)))[:, None]
    w = rho**grading                       # finer elements near the cylinder
    pts = (1 - w)[:, None] * circle + w[:, None] * square

    # merge the seam: nodes at theta = 2 pi are the nodes at theta = 0
    key = onp.round(onp.stack([rho, onp.mod(th, 2 * onp.pi - 1e-12)], axis=1), 9)
    _, first, inverse = onp.unique(key, axis=0, return_index=True, return_inverse=True)
    cells = inverse.ravel()[onp.asarray(ref.cells)]
    return fe.Mesh(pts[first], cells.astype(onp.int32), ele_type=ele_type)


class Potential(fe.Problem):
    def get_tensor_map(self):
        return lambda grad_phi: grad_phi

    def get_surface_maps(self):
        # one map per side of the square, each with its outward normal; the
        # residual's surface term is minus the prescribed flux
        def side(normal):
            n = np.asarray(normal, dtype=float)
            return lambda u, x: -np.dot(exact_velocity(x), n) * np.ones_like(u)
        return [side(n) for n in ((-1, 0), (1, 0), (0, -1), (0, 1))]


def solve(n_theta, n_r, ele_type="QUAD9"):
    mesh = o_grid(n_theta, n_r, ele_type)
    sides = [lambda p: np.isclose(p[0], -L), lambda p: np.isclose(p[0], L),
             lambda p: np.isclose(p[1], -L), lambda p: np.isclose(p[1], L)]
    problem = Potential(mesh, vec=1, dim=2, ele_type=ele_type, location_fns=sides)
    bc = fe.DirichletBCConfig([]).create_bc(problem)
    params = fe.TracedParams()
    ts = fe.TracedStructure.from_problem(problem)
    solver = fe.create_solver(problem, bc, linear=True, traced_params=params,
                              traced_structure=ts, nullspace="constant")
    phi = onp.asarray(solver(params, traced_structure=ts).dofs)
    return mesh, problem, phi


def zero_mean(problem, values):
    from feax.solvers.nullspace import nodal_weights
    m = nodal_weights(problem.fes[0])
    return values - onp.sum(m * values) / onp.sum(m)


def surface_cp(mesh, phi):
    """Cp on the cylinder from the tangential derivative of phi along it
    (the wall nodes are uniform in theta: spectral differentiation)."""
    x = onp.asarray(mesh.points)
    wall = onp.isclose(onp.hypot(x[:, 0], x[:, 1]), a)
    th = onp.arctan2(x[wall, 1], x[wall, 0])
    order = onp.argsort(th)
    th, f = th[order], phi[wall][order]
    k = onp.fft.rfftfreq(len(f), d=1.0 / len(f))
    dphi_dth = onp.fft.irfft(1j * k * onp.fft.rfft(f), n=len(f))
    return th, 1.0 - (dphi_dth / (a * U)) ** 2


def main():
    print(f"{'elements':>9} {'dofs':>7} {'max |phi - exact|':>18} {'max |Cp - exact|':>17}")
    for n_theta, n_r in ((16, 4), (32, 8), (64, 16)):
        mesh, problem, phi = solve(n_theta, n_r)
        pe = zero_mean(problem, onp.asarray(exact_phi(onp.asarray(mesh.points))))
        th, cp = surface_cp(mesh, phi)
        cp_err = onp.max(abs(cp - (1 - 4 * onp.sin(th) ** 2)))
        print(f"{n_theta * n_r:>9} {len(phi):>7} {onp.max(abs(phi - pe)):>18.3e} {cp_err:>17.3e}")

    # Save the finest solution with its velocity (cell averages of grad phi)
    grad = onp.asarray(problem.fes[0].sol_to_grad(phi[:, None]))[:, :, 0, :]
    speed = onp.linalg.norm(grad.mean(axis=1), axis=1)
    data_dir = os.path.join(os.path.dirname(__file__), "data", "vtk")
    os.makedirs(data_dir, exist_ok=True)
    fe.utils.save_sol(mesh, os.path.join(data_dir, "potential_flow.vtu"),
                      point_infos=[("potential", phi), ("potential_exact", pe)],
                      cell_infos=[("speed", speed)])


if __name__ == "__main__":
    main()
