# Potential Flow: a Pure-Neumann Problem

import Figure from '@site/src/components/Figure';

Flow past a circular cylinder, solved as a Laplace problem whose boundary conditions are all fluxes. With no Dirichlet condition the potential is defined only up to a constant, and `create_solver(..., nullspace="constant")` fixes it. The domain carries the flux of the exact solution, so the result can be checked against it, in the potential and in the pressure on the cylinder.

The full script is [`examples/basic/potential_flow.py`](https://github.com/Naruki-Ichihara/feax/blob/main/examples/basic/potential_flow.py).

<Figure plot src="/img/tutorials/potential_flow.png" alt="Speed and equipotentials around the cylinder, and the surface pressure coefficient from FEAX on the exact curve">

**a**, Speed around the cylinder, $|\nabla\phi|/U$, with the equipotentials (lines): zero at the front and back stagnation points, twice the free stream at the top and bottom. **b**, Pressure coefficient on the cylinder wall, FEAX (dots) on the exact $1 - 4\sin^2\theta$ (line). Finest mesh, 1 024 QUAD9 elements.

</Figure>

## The problem

Inviscid, irrotational, incompressible flow has a velocity potential, $\mathbf{v} = \nabla\phi$, and incompressibility makes it harmonic:

$$
\nabla^2 \phi = 0 \quad \text{in } \Omega, \qquad
\frac{\partial \phi}{\partial n} = \mathbf{v}_\infty \cdot \mathbf{n} \quad \text{on the outer boundary}, \qquad
\frac{\partial \phi}{\partial n} = 0 \quad \text{on the cylinder}.
$$

The zero flux on the cylinder says that no fluid passes through its wall. Every condition prescribes $\partial\phi/\partial n$, so $\phi + c$ is a solution whenever $\phi$ is: the stiffness matrix is singular, with the constants as its null space. A solution exists only if the boundary flux sums to zero, $\oint \partial\phi/\partial n \, d\Gamma = 0$, which is conservation of mass: what flows in flows out.

Uniform flow $U$ along $x$ past a cylinder of radius $a$ has the exact solution

$$
\phi = U\left(r + \frac{a^2}{r}\right)\cos\theta, \qquad
C_p = 1 - \frac{|\mathbf{v}|^2}{U^2} = 1 - 4\sin^2\theta \quad \text{on } r = a .
$$

Here $\Omega$ is the square $[-2, 2]^2$ with the cylinder $a = 0.5$ removed, and the outer flux is that of the exact solution, so the finite element solution converges to it.

## Mesh: an O-grid

A structured grid on the rectangle $(\rho, \theta) \in [0, 1] \times [0, 2\pi]$ is mapped onto the ring between the circle and the square, with the elements graded towards the cylinder, and the seam $\theta = 0 = 2\pi$ is merged. QUAD9 elements put their midside nodes on the circle, so the curved wall is represented to second order.

```python
def o_grid(n_theta, n_r, ele_type="QUAD9", grading=1.6):
    ref = fe.mesh.rectangle_mesh(Nx=n_r, Ny=n_theta, domain_x=1.0,
                                 domain_y=2 * onp.pi, ele_type=ele_type)
    rho, th = onp.asarray(ref.points).T
    circle = a * onp.stack([onp.cos(th), onp.sin(th)], axis=1)
    square = L * onp.stack([onp.cos(th), onp.sin(th)], axis=1)
    square /= onp.maximum(abs(onp.cos(th)), abs(onp.sin(th)))[:, None]
    w = rho**grading
    pts = (1 - w)[:, None] * circle + w[:, None] * square
    # merge the seam theta = 2 pi onto theta = 0
    key = onp.round(onp.stack([rho, onp.mod(th, 2 * onp.pi - 1e-12)], axis=1), 9)
    _, first, inverse = onp.unique(key, axis=0, return_index=True, return_inverse=True)
    cells = inverse.ravel()[onp.asarray(ref.cells)]
    return fe.Mesh(pts[first], cells.astype(onp.int32), ele_type=ele_type)
```

## Problem and solve

The weak form is $\int_\Omega \nabla\phi \cdot \nabla v \, d\Omega - \oint g\, v \, d\Gamma = 0$ with $g = \partial\phi/\partial n$. A FEAX surface map adds its value to the residual, so it returns $-g$. Each side of the square gets its own map with its outward normal; the cylinder needs no map, because a zero flux is the natural condition.

```python
class Potential(fe.Problem):
    def get_tensor_map(self):
        return lambda grad_phi: grad_phi

    def get_surface_maps(self):
        def side(normal):
            n = np.asarray(normal, dtype=float)
            return lambda u, x: -np.dot(exact_velocity(x), n) * np.ones_like(u)
        return [side(n) for n in ((-1, 0), (1, 0), (0, -1), (0, 1))]

sides = [lambda p: np.isclose(p[0], -L), lambda p: np.isclose(p[0], L),
         lambda p: np.isclose(p[1], -L), lambda p: np.isclose(p[1], L)]
problem = Potential(mesh, vec=1, dim=2, ele_type="QUAD9", location_fns=sides)
bc = fe.DirichletBCConfig([]).create_bc(problem)          # no Dirichlet condition

params = fe.TracedParams()
ts = fe.TracedStructure.from_problem(problem)
solver = fe.create_solver(problem, bc, linear=True, traced_params=params,
                          traced_structure=ts, nullspace="constant")
phi = solver(params, traced_structure=ts).dofs             # ∫φ dΩ = 0
```

`nullspace="constant"` pins one node to zero, which makes the system nonsingular for any backend (here the default direct solver), and then shifts the solution to zero mean, $\phi \leftarrow \phi - \sum_i m_i \phi_i / \sum_i m_i$ with $m_i = \int_\Omega \varphi_i \, d\Omega$. Because the load is compatible, the result does not depend on which node was pinned. The shift is linear, so the solver stays differentiable and composes with `jax.jit` and `jax.vmap`. See [Pure-Neumann problems](../getting-started/solver.md#pure-neumann-problems-nullspaceconstant) in the solver guide.

## Checking against the exact solution

The exact potential is shifted to zero mean with the same weights before comparing. The speed on the wall comes from the tangential derivative, $|\mathbf{v}| = |\partial\phi/\partial\theta| / a$, since the normal velocity is zero there; the wall nodes are uniform in $\theta$, so the derivative is taken spectrally.

```python
def surface_cp(mesh, phi):
    x = onp.asarray(mesh.points)
    wall = onp.isclose(onp.hypot(x[:, 0], x[:, 1]), a)
    th = onp.arctan2(x[wall, 1], x[wall, 0])
    order = onp.argsort(th)
    th, f = th[order], phi[wall][order]
    k = onp.fft.rfftfreq(len(f), d=1.0 / len(f))
    dphi_dth = onp.fft.irfft(1j * k * onp.fft.rfft(f), n=len(f))
    return th, 1.0 - (dphi_dth / (a * U)) ** 2
```

| elements | DOFs | max $\lvert\phi - \phi_\text{exact}\rvert$ | max $\lvert C_p - C_{p,\text{exact}}\rvert$ |
|---:|---:|---:|---:|
| 64 | 288 | 1.1 × 10⁻³ | 1.5 × 10⁻² |
| 256 | 1 088 | 1.7 × 10⁻⁴ | 2.5 × 10⁻³ |
| 1 024 | 4 224 | 2.8 × 10⁻⁵ | 3.8 × 10⁻⁴ |

Each halving of the element size cuts both errors by about six. The figure shows the finest mesh: the flow stops at the front and back of the cylinder ($C_p = 1$) and reaches twice the free stream at the top and bottom ($C_p = -3$). The pressure is symmetric fore and aft, so the net force is zero, d'Alembert's paradox of inviscid flow.

## Notes

- **Compatibility.** On a closed domain the inflow must equal the outflow. An incompatible flux has no solution; the pinned solve then returns one that absorbs the mismatch at the pinned node, so check $\oint g \, d\Gamma = 0$ for the load you assemble.
- **Disconnected meshes.** Each connected piece has its own constant. The solver finds the pieces from the mesh, pins one node in each and gives each piece zero mean.
- **Scalar fields only.** `nullspace="constant"` is for one scalar field. A vector problem without supports, such as free-floating elasticity, has rigid-body modes as its null space instead.
