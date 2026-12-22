# The load is an argument

On the front page, Spot follows your pointer: move near the head and it is pulled towards it.
Each frame shows the displacement or the von Mises stress for the pull you are making. The
page does not run a finite element solve per frame. It combines three solves made in advance,
and that is exact because linear elasticity is linear in the load.

## The model

- **Geometry.** Spot, Keenan Crane's cow (CC0), from the triangulated surface in
  [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models). TetGen fills
  it with 37 573 linear tetrahedra (TET4) at a minimum dihedral angle of 15° and a
  radius–edge ratio of 1.4.
- **Supports.** Every node within 0.04 model units of the lowest point is clamped. These are
  the hooves.
- **Load.** A uniform traction on the head patch, the surface points with $z < -0.30$ in the
  model frame (y up, the head towards $-z$).
- **Material.** Isotropic linear elasticity with $E = 1$, $\nu = 0.45$. The magnitude is
  normalised away below; only the shape of the response matters.

## Three solves, any pull

For a unit traction along each axis $e_k$, solve once:

$$
K\,u_k = f_k, \qquad k = x, y, z .
$$

A pull of the head along a direction $d$ with magnitude $a$ is the traction $a\,d = a\sum_k d_k e_k$,
so its displacement is

$$
u(a, d) = a \sum_k d_k\, u_k ,
$$

and its stress is the same sum of the three stress fields. The page takes the von Mises
stress after summing, because von Mises is not linear. A weighted sum of three fields over the
surface nodes takes microseconds on the GPU, which is why the model can follow the
pointer.

The load enters the feax problem as a traced parameter: an argument of the solver, not a
constant baked into it.

```python
import jax.numpy as np
import feax as fe

E, nu = 1.0, 0.45

class LinearElasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, *args):
            mu = E / (2. * (1. + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(self.dim) + 2 * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, t: t * np.asarray(self.direction)]

mesh = fe.mesh.Mesh(points, cells, ele_type="TET4")   # from TetGen
y_min = points[:, 1].min()

head = lambda p: p[2] < -0.30
hooves = lambda p: p[1] < y_min + 0.04

def solve(direction):
    problem = LinearElasticity(mesh, vec=3, dim=3, ele_type="TET4", location_fns=[head])
    problem.direction = direction
    bc = fe.DirichletBC.from_specs(
        problem, [fe.DirichletBCSpec(location=hooves, component="all", value=0.)])
    t = fe.TracedParams.create_uniform_surface_var(problem, 1.0)
    params = fe.TracedParams(volume_vars=(), surface_vars=[(t,)])
    ts = fe.TracedStructure.from_problem(problem)
    solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(),
                              linear=True, traced_params=params, traced_structure=ts)
    return solver(params, fe.zero_like_initial_guess(problem, bc), traced_structure=ts)
```

feax adds the surface map to the residual, so the map $-e_k$ is a force along $+e_k$. The
export script passes $-e_k$ for each axis.

Each field is scaled so that the head's mean displacement along its own axis is 1. A weight of
1 on field $k$ then moves the head one model unit along $k$. The stress is scaled by one
factor so that the 90th percentile of the nodal von Mises stress fills the colour ramp. The
few nodes above it, at the clamped hooves and the edge of the loaded patch, saturate.

## When the load is not linear

Superposition is exact here and nowhere else. With a nonlinear material or large
deformation, each load is a new solve. In that case use the same traced parameter under `jax.vmap`
for a batch of loads (see [vmap transformation](../basic/vmap_transform.md) and
[batched solves](../advanced/batched_solves.md)), or under `jax.grad` for the sensitivity of a
response to the load.

## Run it

```bash
pip install tetgen pyvista
JAX_PLATFORMS=cpu python docs/tools/spot_neck_data.py spot.obj docs/static/data/spot_neck.bin
```

`spot.obj` is `data/spot.obj` of the repository above. The script writes the surface, the
three displacement fields and their nodal stresses (volume-weighted averages of the TET4
element stresses) as float16, in the binary format described in its docstring. The page
component is `src/components/SpotNeck`.
