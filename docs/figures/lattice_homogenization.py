"""Figure for docs/advanced/lattice_homogenization.md: the BCC unit cell of the complete code
and the directional Young's modulus of its homogenized stiffness, both in 3D.

    PYTHONPATH=. python3 docs/figures/lattice_homogenization.py
"""
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, panel_label, NPG, npg_cmap  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import feax as fe
import feax.flat as flat

# --- the page's complete code (without timing and file output) ----------------------------
E_base, nu, mesh_size = 210e9, 0.3, 0.1


class LinearElasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E, nu_val):
            mu = E / (2.0 * (1.0 + nu_val))
            lmbda = E * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))
            epsilon = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(epsilon) * np.eye(self.dim) + 2 * mu * epsilon
        return stress


class BCCUnitCell(flat.unitcell.UnitCell):
    def mesh_build(self, mesh_size):
        return fe.mesh.box_mesh(size=1.0, mesh_size=mesh_size, element_type='HEX8')


unitcell = BCCUnitCell(mesh_size=mesh_size)
mesh = unitcell.mesh
corners = np.array([[i, j, k] for i in [0, 1] for j in [0, 1] for k in [0, 1]], dtype=np.float32)
nodes = np.vstack([corners, np.array([[0.5, 0.5, 0.5]], dtype=np.float32)])
edges = np.array([[i, 8] for i in range(8)])
problem = LinearElasticity(mesh=mesh, vec=3, dim=3, ele_type='HEX8', location_fns=[])
lattice_func = flat.graph.create_lattice_function(nodes, edges, radius=0.1)
rho = flat.graph.create_lattice_density_field_nodal(problem, lattice_func, density_solid=1.0,
                                                    density_void=1e-6)
P = flat.pbc.prolongation_matrix(flat.pbc.periodic_bc_3D(unitcell, vec=3, dim=3), mesh, vec=3)
bc = fe.DCboundary.DirichletBCConfig([]).create_bc(problem)
traced_params = fe.traced_params.TracedParams(
    volume_vars=(E_base * rho, fe.traced_params.TracedParams.create_cell_var(problem, nu)),
    surface_vars=())
compute_C_hom = flat.solver.create_homogenization_solver(
    problem, bc, P, mesh,
    solver_options=fe.KrylovSolverOptions(solver="cg", tol=1e-10, atol=1e-10, maxiter=10000),
    dim=3)
C = onp.asarray(compute_C_hom(traced_params).C_hom)
C11, C12, C44 = C[0, 0], C[0, 1], C[3, 3]
E_eff = (C11 - C12) * (C11 + 2 * C12) / (C11 + C12)
zener = 2 * C44 / (C11 - C12)
rho_n = onp.asarray(rho)
print(f"E_eff/E_base = {E_eff / E_base:.4f}, Zener ratio 2C44/(C11-C12) = {zener:.2f}, "
      f"mean nodal density {rho_n.mean():.3f}")

# --- directional Young's modulus: 1/E(n) = v.S.v, Voigt with engineering shear -----------
S = onp.linalg.inv(C)


def E_dir(n):
    n1, n2, n3 = n
    v = onp.array([n1 * n1, n2 * n2, n3 * n3, n2 * n3, n1 * n3, n1 * n2])
    return 1.0 / (v @ S @ v)


th = onp.linspace(0, 2 * onp.pi, 721)                    # angle from [001] towards [110]
dirs = onp.stack([onp.sin(th) / onp.sqrt(2), onp.sin(th) / onp.sqrt(2), onp.cos(th)], 1)
Ed = onp.array([E_dir(n) for n in dirs]) / E_base
named = {"[001]": 0.0, "[111]": onp.arccos(1 / onp.sqrt(3)), "[110]": onp.pi / 2}
for k, a in named.items():
    print(f"E{k}/E_base = {E_dir([onp.sin(a) / onp.sqrt(2)] * 2 + [onp.cos(a)]) / E_base:.4f}")

# --- figure ------------------------------------------------------------------------------
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

# a: the strut geometry the density field is built from (distance to an edge <= radius),
# drawn as an isosurface on a fine grid
g = onp.linspace(0, 1, 97)
G = onp.stack(onp.meshgrid(g, g, g, indexing="ij"), -1)
nd = onp.asarray(nodes, dtype=float)
dist = onp.full(G.shape[:3], onp.inf)
for i, j in onp.asarray(edges):
    a, b = nd[i], nd[j]
    t = onp.clip(((G - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    dist = onp.minimum(dist, onp.linalg.norm(G - (a + t[..., None] * (b - a)), axis=-1))
verts, faces, normals, _ = marching_cubes(onp.pad(dist, 1, constant_values=1.0), level=0.1,
                                          spacing=(g[1] - g[0],) * 3)
verts -= g[1] - g[0]
light = colors.LightSource(azdeg=315, altdeg=40)
fn = onp.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
fn /= onp.linalg.norm(fn, axis=1, keepdims=True) + 1e-30
ldir = onp.array([-0.45, -0.6, 0.65]); ldir /= onp.linalg.norm(ldir)
I = onp.abs(fn @ ldir)                                    # two-sided Lambert shading
base = onp.array(colors.to_rgb(NPG["navy"]))
fc = onp.clip(base[None, :] * (0.55 + 0.9 * I[:, None]) + 0.12 * I[:, None] ** 8, 0, 1)

use_style()
fig = plt.figure(figsize=(7.2, 3.3))
a3 = fig.add_subplot(1, 2, 1, projection="3d")
a3.add_collection3d(Poly3DCollection(verts[faces], facecolors=fc, edgecolor="none"))
for e in [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 1)),
          ((1, 1, 1), (0, 1, 1)), ((1, 1, 1), (1, 0, 1)), ((1, 1, 1), (1, 1, 0)),
          ((1, 0, 0), (1, 1, 0)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (1, 1, 0)),
          ((0, 1, 0), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1))]:
    a3.plot(*onp.array(e).T, color="0.6", lw=0.6)
a3.set(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1))
a3.set_box_aspect((1, 1, 1), zoom=1.15)
a3.view_init(elev=22, azim=-58)
a3.set_axis_off()

# b: the directional Young's modulus as a surface, r and colour = E(n) / E_base
u, v = onp.meshgrid(onp.linspace(0, onp.pi, 91), onp.linspace(0, 2 * onp.pi, 181), indexing="ij")
N = onp.stack([onp.sin(u) * onp.cos(v), onp.sin(u) * onp.sin(v), onp.cos(u)], -1)
ES = onp.apply_along_axis(E_dir, -1, N) / E_base
b3 = fig.add_subplot(1, 2, 2, projection="3d")
norm = colors.Normalize(ES.min(), ES.max())
cmap = npg_cmap("red")
b3.plot_surface(*(ES[..., None] * N).transpose(2, 0, 1), facecolors=cmap(norm(ES)),
                rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
for lab, n in {"[001]": (0, 0, 1), "[100]": (1, 0, 0)}.items():
    n = onp.array(n, float) / onp.linalg.norm(n)
    p0 = 1.12 * E_dir(n) / E_base * n
    b3.text(*p0, lab, fontsize=8, ha="center", va="center")
m = 0.9 * ES.max()
b3.set(xlim=(-m, m), ylim=(-m, m), zlim=(-m, m))
b3.set_box_aspect((1, 1, 1), zoom=1.45)
b3.view_init(elev=22, azim=-58)
b3.set_axis_off()
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=b3, fraction=0.04, pad=0.0, shrink=0.7)
cb.set_label(r"$E(\mathbf{n}) / E_{\mathrm{base}}$")
cb.outline.set_visible(False)
fig.subplots_adjust(left=0.0, right=0.95, wspace=0.0, top=0.97, bottom=0.03)
fig.text(0.04, 0.92, "a", fontweight="bold", fontsize=11)
fig.text(0.50, 0.92, "b", fontweight="bold", fontsize=11)
out = ROOT / "docs/static/img/tutorials/lattice_homogenization.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
