# Nonlinear, past the peak: a kink band

A unidirectional carbon/epoxy composite compressed along its fibers does not fail by crushing
the fibers. The resin between them yields in shear, the slightly misaligned fibers rotate, and
the deformation collapses into a narrow band of bent fibers: a kink band. Following that in a
simulation means going over the peak load and through a snap-back, where both the load and the
applied strain fall. This is the front page's Nonlinearity block. It is run by
`examples/inspection/periodic_compression_nonlinear.py`.

## The model

- **The cell.** 24 fibers in their resin, $0.47 \times 0.47 \times 3.91$ mm, meshed with
  1 587 563 linear tetrahedra (282 514 nodes). The fiber paths are traced, and their small
  misalignment is the only imperfection. Nothing is seeded.
- **Periodic sides with free lateral strain.** A node on one side moves as its partner on the
  opposite side plus a macroscopic in-plane strain times the period. The three in-plane
  strains $E_{xx}, E_{yy}, E_{xy}$ are unknowns of the solve with no load on them, so the cell
  is in uniaxial stress, not confined. After the periodic reduction the problem has 810 291
  unknowns.
- **Loading.** Compression along the fibers ($z$) between frictionless platens.
- **Finite deformation.** Total Lagrangian, with the energy written in the Green–Lagrange strain
  $E = (F^\mathsf{T}F - I)/2$, so the fibers rotate with the deformation.

## The resin: J2 deformation theory

The resin follows a Ramberg–Osgood law in shear,

$$
\gamma = \frac{\tau}{G} + K\left(\frac{\tau}{\tau_y}\right)^{n},
$$

with $G = 1128$ MPa, $\tau_y = 45.6$ MPa, $K = 0.0173$, $n = 5.25$. In three dimensions it
acts on the equivalent shear strain of the deviatoric strain $e$, $\gamma_{eq} =
\sqrt{2\,e:e}$. The strain energy density is

$$
\psi_m = \tfrac{1}{2}\kappa\,(\operatorname{tr}E)^2 + \int_0^{\gamma_{eq}} \tau(g)\,dg .
$$

This is a nonlinear elastic law. It equals J2 plasticity as long as the loading is
proportional and nothing unloads, which holds up to and into the band. The fibers are
transversely isotropic Saint Venant–Kirchhoff in their own frame, with an axial modulus of
285 GPa.

In FEAX the whole material is one scalar function of the displacement gradient. The stress
and the consistent tangent come from JAX's automatic differentiation:

```python
def psi(u_grad, material, dx, dy, dz):
    F = u_grad + jnp.eye(3)
    E = 0.5 * (F.T @ F - jnp.eye(3))
    tr = jnp.trace(E)
    e = E - tr / 3.0 * jnp.eye(3)
    g_eq = jnp.sqrt(2.0 * jnp.sum(e * e) + 1e-24)
    psi_m = 0.5 * kappa * tr * tr + shear_energy(g_eq)          # resin
    q = _frame(dx, dy, dz)                                       # fibre frame
    el = q @ E @ q.T
    ev = jnp.array([el[i, j] * (1.0 if i == j else 2.0) for i, j in _VOIGT])
    psi_f = 0.5 * ev @ c_fibre @ ev                              # fibre
    return jnp.where(material > 0.5, psi_f, psi_m)
```

$\tau(\gamma)$ is the inverse of the Ramberg–Osgood law. It is solved by Newton's method
inside the energy and given an exact derivative with `jax.custom_jvp`, so the tangent stays
consistent.

## Over the peak: arc-length continuation

When you step the applied strain, there is no solution past the peak once the path turns back
on itself. `fe.create_arclength_solver` makes the applied strain one more unknown and
prescribes the length of each step along the path instead. At every corrector iteration the
reduced periodic tangent $P^\mathsf{T} K P$ is assembled and factorized by cuDSS's LDLᵀ,
which also handles the indefinite tangent beyond the peak. The step grows while the corrector
converges quickly and is halved when it does not.

| | strain | nominal stress |
|---|---:|---:|
| peak (step 9) | 1.167% | 1 665 MPa |
| strain at its lowest, the snap-back (step 16) | 1.082% | 1 421 MPa |
| last step shown (step 31) | 1.261% | 1 283 MPa |

After the peak the strain falls by 0.085 percentage points while the load drops by 15%. That
is the snap-back, where the kink band forms. From there the band widens at a slowly falling
stress. Every step converged in two corrector iterations. The 31 steps took 29 minutes.

## What the picture shows

The color is the resin's equivalent shear strain $\gamma_{eq}$ on the jet scale, from 0 to
0.8. The fibers are clear in the volume and grey in the cross-section. The cross-section is
taken where the band forms, at $z = 1.44$ mm. Displacements are magnified 3× in the volume.
The curve beside it is the load path above, with the dot at the frame on screen.

## Run it

```bash
python examples/inspection/periodic_compression_nonlinear.py mesh.npz --material resin.yml
```

By default the run ends when the load falls below 85% of its peak (`--drop 0.85`), which
here is step 17. The run above was given a lower limit and stopped by hand after step 31:
pass e.g. `--drop 0.7` to follow the band further.

The mesh `.npz` (points, TET4 cells, the material and fiber direction per element, the
periodic node pairs) and the material file are not part of the repository. The script's
docstring gives their format. It writes the load path as CSV, every step as XDMF for ParaView
(displacement, stress, $\gamma_{eq}$, kink angle and more), and the peak and last steps as VTU.
`docs/tools/kink_volume.py` turns those into the front page's volume and cross-section.
Options cover shear loading (`--load shear`), traction-free sides (`--sides free`), and an
AMG-preconditioned GMRES in place of the direct solver for meshes beyond its memory
(`--solver amg`).
