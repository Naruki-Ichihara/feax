---
sidebar_label: Arc-Length Continuation
---

# Arc-Length Continuation

import Figure from '@site/src/components/Figure';

A nonlinear problem is usually solved in load steps: raise the load a little and let Newton's
method find the equilibrium nearby. That stops working where the equilibrium path turns back
in the load. Past such a turning point there is no equilibrium at a slightly larger load, and
Newton's method either diverges or jumps to a distant branch. Softening materials, kink bands,
buckling and snap-through all produce such paths.

Arc-length continuation makes the load factor one more unknown and prescribes the length of
each step *along the path* instead. This lets it follow the path round turning points in either
load or displacement. FEAX provides it as `fe.create_arclength_solver`. This tutorial covers
the method, the API, and a worked example with an exact solution:
[`examples/advance/arclength_snapback.py`](https://github.com/Naruki-Ichihara/feax/blob/main/examples/advance/arclength_snapback.py).

## The method

### Loading through the Dirichlet values

The load is the prescribed displacement, scaled by the **load factor** $\lambda$:

$$
\mathbf{u} = \lambda\,\bar{\mathbf{u}} \quad \text{on the Dirichlet rows},
$$

where $\bar{\mathbf{u}}$ is the `DirichletBC` you pass, read as its values at $\lambda = 1$.
Rows whose value is zero stay fixed. Loads given as tractions or body forces are not scaled:
to drive a problem by a force, prescribe the displacement of the loaded part instead and read
the force off as the reaction.

The unknowns are the reduced degrees of freedom $\mathbf{x}$ of a projection $\mathbf{P}$
($\mathbf{u} = \mathbf{P}\mathbf{x}$ off the Dirichlet rows, as in
[periodic boundary conditions](periodic_boundary_conditions.md)) together with $\lambda$.
For a problem without periodicity, $\mathbf{P}$ is the identity from
`pbc.prolongation_matrix_from_node_pairs(points, [], [])`. With the reduced residual and its
derivative with respect to the load factor,

$$
\mathbf{R}(\mathbf{x}, \lambda) = \mathbf{P}^\mathsf{T}\mathbf{r}, \qquad
\mathbf{q} = \frac{\partial \mathbf{R}}{\partial \lambda},
$$

equilibrium is $\mathbf{R} = \mathbf{0}$. That gives one equation fewer than there are
unknowns, and the arc-length constraint below supplies the last one. $\mathbf{q}$ is one
Jacobian-vector product of the residual along $\bar{\mathbf{u}}$.

### Predictor and corrector

Every iteration solves two linear systems with the same reduced tangent
$\mathbf{K} = \mathbf{P}^\mathsf{T}\mathbf{J}\mathbf{P}$:

$$
\mathbf{K}\,\mathbf{a} = -\mathbf{R}, \qquad \mathbf{K}\,\mathbf{b} = -\mathbf{q}.
$$

$\mathbf{a}$ is the ordinary Newton correction at fixed load, and $\mathbf{b}$ is the change of
$\mathbf{x}$ per unit change of $\lambda$. A change $\delta\lambda$ of the load factor
therefore moves the state by $\delta\mathbf{x} = \mathbf{a} + \delta\lambda\,\mathbf{b}$.

- **Predictor.** The step starts along the tangent of the path, $(\mathbf{b}, 1)$, scaled to
  the arc length $\Delta s$. Its sign follows the previous step, so the path is not retraced
  after a turning point.
- **Corrector.** The total increment of the step, $(\Delta\mathbf{x}, \Delta\lambda)$, is kept
  on a sphere of radius $\Delta s$ (Crisfield's spherical constraint):

$$
\|\Delta\mathbf{x}\|^2 + \psi^2\,\Delta\lambda^2 = \Delta s^2 .
$$

  Substituting $\Delta\mathbf{x} + \mathbf{a} + \delta\lambda\,\mathbf{b}$ gives a quadratic in
  $\delta\lambda$. Of its two roots, the solver takes the one whose increment turns least from
  the current one.
- **No real root.** Close to a limit point, $\mathbf{a}$ and $\mathbf{b}$ both become large and
  nearly parallel, and the sphere can miss the linearized path. The solver then uses the
  linearized constraint instead (Ramm's updated normal plane), which takes the correction
  orthogonal to the current increment.

The sphere bounds every step. A plane constraint is linear and simpler, but near a sharp
snap-back the plane can cut the path again on a far branch, and the corrector then lands
there.

A step has converged when

$$
\|\mathbf{R}\| \le \texttt{tol}\;\|\mathbf{q}\|\,\max(|\lambda|, |\Delta\lambda_0|)
\quad\text{or}\quad \|\mathbf{R}\| \le \texttt{atol},
$$

that is, relative to the force that the current load puts on the free degrees of freedom.
$\Delta\lambda_0$ is the predictor's load step, which sets the scale at the first step.

### Weighting the load factor

$\psi$ sets how much the load factor counts in the step length against the displacements.
By default, `psi=None` takes $\psi = \|\mathbf{b}\|$ at the first step, so that
$\mathbf{x}$ and $\lambda$ contribute equally there; the value is then kept for the whole
path. `psi=0` measures the displacements alone (the cylindrical constraint), which is the
usual choice when $\lambda$ and $\mathbf{x}$ have very different scales.

### The linear solver

Past a limit point the tangent is **indefinite**: one eigenvalue has crossed zero. A Cholesky
factorization fails there, and so does CG. The default `DirectSolverOptions()` therefore
resolves to a symmetric indefinite factorization. On the GPU that is cuDSS LDLᵀ; on the CPU,
UMFPACK, with `spsolve` as the fallback. The direct solver analyzes the sparsity once,
refactorizes at every linearization, and serves both right-hand sides from one factorization.

For meshes beyond the memory of a direct solver, use `KrylovSolverOptions(solver="gmres")`,
optionally with an `AMGPreconditioner`. An AMG hierarchy that is set to rebuild is rebuilt
once per iteration and shared by the two solves. An explicitly chosen direct solver must not
be Cholesky.

## The API

```python
import feax as fe
from feax.flat import pbc

P = pbc.prolongation_matrix_from_node_pairs(points, [], [])  # no pairs: identity

arc = fe.create_arclength_solver(
    problem, bc, P,                       # bc: the Dirichlet values at lam = 1
    fe.DirectSolverOptions(),             # or KrylovSolverOptions(solver="gmres")
    preconditioner=None,                  # e.g. an AMGPreconditioner for GMRES
    options=fe.ArcLengthOptions(tol=1e-6, atol=0.0, max_iter=12, psi=None, verbose=False),
)

state = arc.init()                        # u = 0 at lam = 0 (or arc.init(u0, lam0))
ds = 0.01
while state.lam < 1.0:
    new = arc.step(traced_params, state, ds)
    if not new.converged:                 # last iterate, not a point of the path:
        ds *= 0.5                         # retry from the same state, shorter
        continue
    state = new
    if state.iterations <= 4:             # easy step: lengthen the next one
        ds *= 1.5
```

`ArcLengthOptions`:

| Field | Default | Meaning |
|---|---|---|
| `tol` | `1e-6` | relative tolerance of the corrector (see above) |
| `atol` | `0.0` | absolute tolerance on $\lVert\mathbf{R}\rVert$ |
| `max_iter` | `12` | corrector iterations before the step is given up |
| `psi` | `None` | weight of $\lambda$ in the arc length; `None`: $\lVert\mathbf{b}\rVert$ of the first step |
| `verbose` | `False` | print $\lVert\mathbf{R}\rVert$ and $\lambda$ at every iteration |

`step` returns an `ArcLengthState` with:

- `u`: the full degree-of-freedom vector;
- `lam`: the load factor;
- `dx`, `dlam`: the last increment, which sets the direction of the next predictor;
- `psi`: the weight in use;
- `converged`, `iterations`: the outcome of the step.

`arc.bc_at(lam)` gives the Dirichlet condition at a load factor. `arc.residual(traced_params,
u, lam)` gives $(\mathbf{R}, \mathbf{q})$.

The step length is the caller's to control. The solver never changes `ds` itself. The loop
above, which halves on failure and grows by 1.5 after an easy step, is a common choice.

## A bar that snaps back

A bar of $N = 16$ HEX8 cells in series is pulled at its end. The load factor $\lambda$ is the
end displacement. The cell at the fixed end **softens**, with stress
$s(e) = E\,e\,e^{-e/e_0}$, which peaks at $e = e_0$. The other cells are linear elastic. Once
the soft cell is past its peak stress, the elastic cells unload and give back length. With
enough elastic length, the end must move *back* while the soft cell keeps stretching: the path
snaps back. With the soft cell's strain $e$ as the parameter and cell length $h$, the path is
known exactly:

$$
\lambda(e) = h\,e + (N-1)\,h\,\frac{s(e)}{E}, \qquad F = s(e).
$$

The material is an energy density with a per-cell flag `soft`:

```python
class Bar(fe.Problem):
    def get_energy_density(self):
        def psi(u_grad, soft):
            e = u_grad[2, 2]
            # w_soft is the integral of s(e)
            w_soft = E * E0 ** 2 * (1.0 - (1.0 + e / E0) * jnp.exp(-e / E0))
            w_lin = 0.5 * E * e * e
            # a little shear stiffness keeps the cross-sections plane
            shear = 0.5 * G * (u_grad[2, 0] ** 2 + u_grad[2, 1] ** 2)
            return jnp.where(soft > 0.5, w_soft, w_lin) + shear
        return psi
```

The end condition is written at $\lambda = 1$, a unit displacement:

```python
top = lambda p: jnp.isclose(p[2], LENGTH)
bottom = lambda p: jnp.isclose(p[2], 0.0)
bc = fe.DirichletBCConfig([
    fe.DirichletBCSpec(location=everywhere, component="x", value=0.0),
    fe.DirichletBCSpec(location=everywhere, component="y", value=0.0),
    fe.DirichletBCSpec(location=bottom, component="z", value=0.0),
    fe.DirichletBCSpec(location=top, component="z", value=1.0),
]).create_bc(problem)
```

**Displacement control** steps $\lambda$ by 0.005 with `fe.create_solver` and Newton's
method. It follows the path up to $\lambda = 0.040$. The next step, $\lambda = 0.045$, lies
beyond the peak of the path ($\lambda = 0.0414$), and there is no nearby equilibrium. Newton's
method runs into the indefinite tangent, and the CPU Cholesky factorization stops with "not
positive definite".

**Arc-length continuation** starts at $\Delta s = 0.005$, halves on failure, and grows by 1.5
up to 0.01 after a step of at most four iterations. It goes round both turning points:

<Figure plot width={460} src="/img/tutorials/arclength_snapback.png" alt="Force against end displacement of the softening bar: the exact path, the arc-length steps on it through the snap-back, and the displacement-control steps that stop before the peak">

Force $s(e)$ in the softening cell against the end displacement $\lambda$. The arc-length steps (dots) follow the exact path (line) over the peak, back through the snap-back and up again; displacement control (crosses) stops at $\lambda = 0.040$, before the peak.

</Figure>

| | arc-length | exact |
|---|---:|---:|
| peak of $\lambda$ (end displacement) | 0.0413 | 0.0414 |
| lowest $\lambda$ after the peak | 0.0317 | 0.0317 |
| largest $\lvert\lambda - \lambda(e)\rvert$ over all points | $6 \times 10^{-10}$ | |

It reaches a soft-cell strain of $8e_0$ in 56 steps. Every point lies on the exact path to the
tolerance of the corrector. The turning points are only resolved to the spacing of the steps
there, so the computed peak sits slightly below the exact one.

Run it with

```bash
JAX_PLATFORMS=cpu python examples/advance/arclength_snapback.py
```

It takes a few seconds on a CPU and writes the path as CSV and the figure above into
`examples/advance/data/`.

## A residual of your own

`fe.create_arclength_solver` linearizes through FEAX's own assembly of the problem. A model
whose energy couples elements in other ways has its own residual and tangent. Examples are
`feax.experimental.SmoothedStrainProblem`, a nonlocal term, or a model assembled outside FEAX.
For those, `feax.experimental.arclength_solver` builds the same `ArcLengthSolver`, with the
same predictor, corrector and step control, from:

- `residual(u, traced_params)`: the full residual, with no boundary conditions applied;
- either `tangent(u, traced_params)`: the reduced tangent as a `CSRMatrix`, solved with
  `solver_options`;
- or `linearize(u, traced_params)`: a function returning `solve(rhs)` for the reduced tangent,
  for anything else (a matrix-free Krylov solve, a Schur elimination, ...).

## Where it is used

- [Kink band in a fiber composite](../examples/kink_band.md): periodic compression of a unit
  cell past the peak stress. It runs on the reduced periodic tangent, with cuDSS LDLᵀ or
  AMG-preconditioned GMRES.

API reference: [`feax.solvers.continuation`](../api/reference/feax/solvers/continuation.md),
[`feax.experimental.arclength`](../api/reference/feax/experimental/arclength.md).
