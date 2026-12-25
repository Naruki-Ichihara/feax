"""Figure for docs/basic/hyperelasticity.md: the twisted Neo-Hookean beam of the tutorial,
solved for a range of torsional loads and compared with linear (Saint-Venant) torsion.

    JAX_PLATFORMS=cpu PYTHONPATH=. python3 docs/figures/hyperelasticity.py [mesh_size]
"""
import sys
import time
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_cmap  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import feax as fe

# --- the tutorial's model -------------------------------------------------------------
Lx, Ly, Lz = 5., 1., 1.
_num = [a for a in sys.argv[1:] if not a.startswith('--')]
mesh_size = float(_num[0]) if _num else 0.05
y_c, z_c = Ly / 2., Lz / 2.
E, nu = 100., 0.3


class HyperElasticityFeax(fe.problem.Problem):
    def get_energy_density(self):
        def psi(u_grad, *_):
            mu = E / (2. * (1. + nu))
            kappa = E / (3. * (1. - 2. * nu))
            F = u_grad + np.eye(self.dim)
            J = np.linalg.det(F)
            I1 = np.trace(F.T @ F)
            return (mu / 2.) * (J ** (-2. / 3.) * I1 - 3.) + (kappa / 2.) * (J - 1.) ** 2.
        return psi

    def get_surface_maps(self):
        def traction_map(u, x, T):
            return np.array([0., -T * (x[2] - z_c), T * (x[1] - y_c)])
        return [traction_map]


mesh = fe.mesh.box_mesh((Lx, Ly, Lz), mesh_size=mesh_size)
left = lambda p: np.isclose(p[0], 0., atol=1e-5)
right = lambda p: np.isclose(p[0], Lx, atol=1e-5)
problem = HyperElasticityFeax(mesh, vec=3, dim=3, location_fns=[right])
bc = fe.DCboundary.DirichletBCConfig([
    fe.DCboundary.DirichletBCSpec(location=left, component="all", value=0.)]).create_bc(problem)
tp_of = lambda T: fe.TracedParams(
    volume_vars=[], surface_vars=[(fe.TracedParams.create_uniform_surface_var(problem, T),)])
ts = fe.TracedStructure.from_problem(problem)
solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(),
                          traced_params=tp_of(20.), traced_structure=ts)
x = onp.asarray(mesh.points)
tip = onp.isclose(x[:, 0], Lx)
r_tip = x[tip][:, 1:] - [y_c, z_c]
far = onp.linalg.norm(r_tip, axis=1) > 0.3                  # nodes well away from the axis


def twist(u):
    """Mean rotation of the end face about x, from the yz positions of its nodes."""
    d = r_tip[far] + u[tip][far][:, 1:]
    a = onp.arctan2(d[:, 1], d[:, 0]) - onp.arctan2(r_tip[far, 1], r_tip[far, 0])
    return float(onp.mean(onp.unwrap(onp.mod(a + onp.pi, 2 * onp.pi) - onp.pi)))


# Load stepping, each solve starting from the previous one: the applied traction is -t
# (see the page), so the twist is negative for T > 0; we plot its magnitude.
Ts = onp.linspace(0., 20., 11)[1:]
cache = HERE / ".cache" / f"hyperelasticity_{mesh_size:g}.npz"
cache.parent.mkdir(exist_ok=True)
if cache.exists() and "--replot" in sys.argv:
    z = onp.load(cache)
    phis, u_end = z["phis"], z["u_end"]
else:
    guess = fe.zero_like_initial_guess(problem, bc)
    phis, u_end = [], None
    for T in Ts:
        t0 = time.perf_counter()
        guess = solver(tp_of(T), guess, traced_structure=ts)
        u_end = onp.asarray(problem.unflatten_fn_sol_list(guess)[0])
        phis.append(abs(twist(u_end)))
        print(f"T = {T:5.1f}: twist {onp.degrees(phis[-1]):7.2f} deg "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)
    phis = onp.array(phis)
    onp.savez(cache, phis=phis, u_end=u_end)

# Saint-Venant torsion of a square a x a: M = T a^4 / 6, phi = M L / (G beta a^4), beta = 0.1406
G = E / (2 * (1 + nu))
phi_lin = lambda T: (T / 6.) * Lx / (G * 0.1406)


def phi_dead(T):
    """Linear torsional stiffness, but the dead traction keeps its reference direction, so
    its moment about the axis falls as cos(phi): solve phi = phi_lin cos(phi)."""
    from scipy.optimize import brentq
    return brentq(lambda p: p - phi_lin(T) * onp.cos(p), 0.0, onp.pi / 2)


print(f"{len(mesh.cells)} HEX8 cells; at T = 20: FE {onp.degrees(phis[-1]):.1f} deg, "
      f"linear theory {onp.degrees(phi_lin(20.)):.1f} deg, "
      f"with cos(phi) {onp.degrees(phi_dead(20.)):.1f} deg")
for T, p in zip(Ts, phis):
    print(f"  T = {T:4.1f}: FE {onp.degrees(p):6.2f}, phi_lin cos phi {onp.degrees(phi_dead(T)):6.2f}")

# --- figure ----------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
Tl = onp.linspace(0, 20, 50)
ax.plot(Tl, onp.degrees(phi_lin(Tl)), color="0.2", lw=1.0, label="linear torsion")
ax.plot(Tl, [onp.degrees(phi_dead(T)) for T in Tl], color="0.2", lw=1.0, ls="--",
        label=r"linear, $\varphi = \varphi_{\mathrm{lin}} \cos\varphi$")
ax.plot(Ts, onp.degrees(phis), "o", ms=4, color=NPG["red"], label="FEAX, Neo-Hookean")
ax.set(xlabel=r"traction magnitude $T$", ylabel=r"twist of the end face (deg)",
       xlim=(0, 20.5), ylim=(0, None))
ax.legend(frameon=False, loc="upper left")

# end face x = Lx: deformed yz grid, coloured by the axial displacement u_x
yi, zi = onp.unique(onp.round(x[tip, 1], 9)), onp.unique(onp.round(x[tip, 2], 9))
o = onp.lexsort((onp.round(x[tip, 2], 9), onp.round(x[tip, 1], 9)))
Ut = u_end[tip][o].reshape(len(yi), len(zi), 3)
Y, Z = onp.meshgrid(yi, zi, indexing="ij")
Yd, Zd = Y + Ut[..., 1] - y_c, Z + Ut[..., 2] - z_c
bx.plot([-.5, .5, .5, -.5, -.5], [-.5, -.5, .5, .5, -.5], color="0.6", lw=0.8)
pc = bx.pcolormesh(Yd, Zd, -Ut[..., 0], cmap=npg_cmap("navy"), shading="gouraud", rasterized=True)
step = max(1, len(yi) // 10)
for k in range(0, len(yi), step):
    bx.plot(Yd[k, :], Zd[k, :], color="w", lw=0.4)
    bx.plot(Yd[:, k], Zd[:, k], color="w", lw=0.4)
bx.set_aspect("equal")
bx.set(xlabel=r"$y - y_c$", ylabel=r"$z - z_c$", xlim=(-0.75, 0.75), ylim=(-0.75, 0.75))
cb = fig.colorbar(pc, ax=bx, fraction=0.05, pad=0.04)
cb.set_label(r"shortening $-u_x$")
clean_colorbar(cb)
panel_label(ax, "a", dx=-0.2)
panel_label(bx, "b", dx=-0.3)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/hyperelasticity.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
