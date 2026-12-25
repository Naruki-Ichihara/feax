"""EIT forward problem: a pure-Neumann conductivity solve.

A known interface splits the square ``Omega`` into ``Omega_in`` (a disc) and
``Omega_out`` with piecewise-constant conductivity ``kappa``:

    -div(kappa grad u) = 0      in Omega
    kappa du/dn = g             on the boundary of Omega

Current enters through the left side and leaves through the right
(``integral(g) = 0``); the top and bottom are insulated. With no Dirichlet
condition the potential is defined only up to a constant, which
``nullspace="constant"`` fixes by a zero mean. The forward map is
differentiable in the conductivity.

The setting follows the interface-identification problem of
arXiv:2503.22872, Section 4.1. Example contributed by gd193 (feax PR #21).
"""
import os

import jax
import jax.numpy as np

import feax as fe

jax.config.update("jax_enable_x64", True)


class Conductivity(fe.Problem):
    def get_tensor_map(self):
        return lambda u_grad, kappa: kappa * u_grad

    def get_surface_maps(self):
        def current(u, x, value):
            return value * np.ones_like(u)
        return [current, current]


# Mesh and material
mesh = fe.mesh.rectangle_mesh(Nx=40, Ny=40, domain_x=1.0, domain_y=1.0,
                              origin=(-0.5, -0.5), ele_type="QUAD4")
left = lambda p: np.isclose(p[0], -0.5, atol=1e-12)
right = lambda p: np.isclose(p[0], 0.5, atol=1e-12)
problem = Conductivity(mesh, vec=1, dim=2, ele_type="QUAD4", location_fns=[left, right])

centers = np.asarray(mesh.points)[np.asarray(mesh.cells)].mean(axis=1)
omega_in = np.sum(centers**2, axis=1) <= 0.2**2
kappa = np.where(omega_in, 2.0, 0.5)

# Outward flux g = -1 on the left, +1 on the right. The residual's surface
# term has the opposite sign to g.
surface_vars = [(fe.TracedParams.create_uniform_surface_var(problem, -g, surface_index=i),)
                for i, g in enumerate((-1.0, 1.0))]
params = fe.TracedParams(volume_vars=(kappa,), surface_vars=surface_vars)
bc = fe.DirichletBCConfig([]).create_bc(problem)

# Pure-Neumann solve (any solver backend works: here the default direct solver)
ts = fe.TracedStructure.from_problem(problem)
solver = fe.create_solver(problem, bc, linear=True, traced_params=params,
                          traced_structure=ts, nullspace="constant")
potential = solver(params, traced_structure=ts).field(0)[:, 0]

left_nodes = jax.vmap(left)(np.asarray(mesh.points))
right_nodes = jax.vmap(right)(np.asarray(mesh.points))


def electrode_voltage(kappa_in):
    k = np.where(omega_in, kappa_in, 0.5)
    p = fe.TracedParams(volume_vars=(k,), surface_vars=surface_vars)
    u = solver(p, traced_structure=ts).field(0)[:, 0]
    return np.mean(u[right_nodes]) - np.mean(u[left_nodes])


print(f"electrode voltage:       {float(electrode_voltage(2.0)):.6f}")
print(f"d(voltage)/d(kappa_in):  {float(jax.grad(electrode_voltage)(2.0)):.6f}")

data_dir = os.path.join(os.path.dirname(__file__), "data", "vtk")
os.makedirs(data_dir, exist_ok=True)
fe.utils.save_sol(mesh, os.path.join(data_dir, "eit.vtu"),
                  cell_infos=[("conductivity", kappa)],
                  point_infos=[("potential", potential)])
