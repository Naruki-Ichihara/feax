"""Export the "move the neck" demo data: Spot (Keenan Crane's CC0 cow) filled with TET4 elements
by TetGen, hooves clamped, and three FEAX linear-elastic solutions for a unit traction on the
head along +x, +y and +z. The page forms the response to a pull of the head in any direction
as a weighted sum of the three fields (linear elasticity superposes exactly).

    JAX_PLATFORMS=cpu python docs/tools/spot_neck_data.py spot.obj docs/static/data/spot_neck.bin

``spot.obj`` is the triangulated surface from https://github.com/alecjacobson/common-3d-test-models
(data/spot.obj; the original is https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/, CC0).
Model frame: y up, the head towards -z.

Binary layout (little endian): magic b"FXS2", uint32 n_nodes, n_tris, n_fields (= 3);
float32 head[3] (centroid of the loaded head patch); float32 positions[n_nodes, 3] (centred,
height 100); uint32 tris[n_tris, 3]; float16 fields[n_fields, n_nodes, 3] (field k = unit
load along axis k; the surface map passes -e_k because feax adds the map to the residual, so
the force acts along +e_k), each scaled so that the head's mean displacement along its own
axis is 1 — a weight of 1 on field k moves the head one model unit along k; float16
stress[n_fields, n_nodes, 6] (xx, yy, zz, xy, yz, zx: the nodal stress of each field, the
volume-weighted average of the element stresses around the node, scaled by one factor so
that the 90th percentile of the nodal von Mises stress over the three fields is 1; the few
nodes above it, at the stress concentrations, saturate the colour ramp). Stress is linear in the
load too, so the page sums the tensors with the same weights and takes von Mises after.
"""
import struct
import sys

import jax.numpy as np
import numpy as onp
import pyvista as pv
import tetgen

import feax as fe

src, out = sys.argv[1], sys.argv[2]
E, nu = 1.0, 0.45           # magnitude is normalised away; only the shape of the response matters
HEAD_Z = -0.30              # the head: every surface point with z < HEAD_Z (model frame)
HOOF_DY = 0.04              # the hooves: nodes within this of the lowest point

surface = pv.read(src).triangulate().clean()
tet = tetgen.TetGen(surface)
tet.tetrahedralize(order=1, mindihedral=15, minratio=1.4, quality=True, verbose=0)
grid = tet.grid
pts = onp.asarray(grid.points, dtype=onp.float64)
cells = onp.asarray(grid.cells_dict[10], dtype=onp.int32)
mesh = fe.mesh.Mesh(pts, cells, ele_type="TET4")
y_min = pts[:, 1].min()
print(f"TET4 mesh: {len(pts)} nodes, {len(cells)} cells", flush=True)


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


head = lambda p: p[2] < HEAD_Z
hooves = lambda p: p[1] < y_min + HOOF_DY


def solve(direction):
    problem = LinearElasticity(mesh, vec=3, dim=3, ele_type="TET4", location_fns=[head])
    problem.direction = direction
    bc = fe.DirichletBC.from_specs(problem, [fe.DirichletBCSpec(location=hooves, component="all", value=0.)])
    tr = fe.TracedParams.create_uniform_surface_var(problem, 1.0)
    tp = fe.TracedParams(volume_vars=(), surface_vars=[(tr,)])
    ts = fe.TracedStructure.from_problem(problem)
    solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(), linear=True,
                              traced_params=tp, traced_structure=ts)
    u = solver(tp, fe.zero_like_initial_guess(problem, bc), traced_structure=ts)
    return onp.asarray(u).reshape(-1, 3)


surf = grid.extract_surface(pass_pointid=True, algorithm="dataset_surface")
tris_full = onp.asarray(surf["vtkOriginalPointIds"])[surf.faces.reshape(-1, 4)[:, 1:]]
used = onp.unique(tris_full)
remap = -onp.ones(len(pts), dtype=onp.int64)
remap[used] = onp.arange(len(used))
tris = remap[tris_full].astype(onp.uint32)
n_hoof = int((pts[used, 1] < y_min + HOOF_DY).sum())
n_head = int((pts[used, 2] < HEAD_Z).sum())
print(f"surface: {len(used)} nodes, {len(tris)} triangles; clamped {n_hoof} hoof nodes, "
      f"head patch {n_head} nodes", flush=True)

def nodal_stress(u):
    """Volume-weighted nodal average of the constant TET4 element stress (xx, yy, zz, xy, yz, zx)."""
    mu = E / (2. * (1. + nu))
    lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
    X = pts[cells]                                                  # (n_cells, 4, 3)
    U = u[cells]
    D = onp.transpose(X[:, 1:] - X[:, :1], (0, 2, 1))              # columns x_i - x_0
    Ur = onp.transpose(U[:, 1:] - U[:, :1], (0, 2, 1))             # columns u_i - u_0
    H = Ur @ onp.linalg.inv(D)                                      # displacement gradient
    eps = 0.5 * (H + onp.transpose(H, (0, 2, 1)))
    tr = onp.trace(eps, axis1=1, axis2=2)
    sig = lmbda * tr[:, None, None] * onp.eye(3) + 2 * mu * eps
    vol = onp.abs(onp.linalg.det(D)) / 6.0
    comp = onp.stack([sig[:, 0, 0], sig[:, 1, 1], sig[:, 2, 2], sig[:, 0, 1], sig[:, 1, 2], sig[:, 2, 0]], 1)
    acc = onp.zeros((len(pts), 6))
    wsum = onp.zeros(len(pts))
    for j in range(4):
        onp.add.at(acc, cells[:, j], comp * vol[:, None])
        onp.add.at(wsum, cells[:, j], vol)
    return acc / wsum[:, None]


def von_mises(sig):
    xx, yy, zz, xy, yz, zx = sig.T
    return onp.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3 * (xy ** 2 + yz ** 2 + zx ** 2))


fields = onp.zeros((3, len(used), 3), dtype=onp.float64)
stress = onp.zeros((3, len(used), 6), dtype=onp.float64)
for k, axis in enumerate("xyz"):
    d = [0., 0., 0.]
    d[k] = -1.                                   # -e_k in the map = force along +e_k
    u = solve(d)
    fields[k] = u[used]
    stress[k] = nodal_stress(u)[used]
    tip = fields[k][pts[used, 2] < HEAD_Z].mean(0)
    print(f"load +{axis}: |u|max {onp.abs(fields[k]).max():.3e}, head mean u = "
          f"({tip[0]:+.2e}, {tip[1]:+.2e}, {tip[2]:+.2e})", flush=True)

height = pts[:, 1].max() - y_min
scale_geo = 100.0 / height
centre = 0.5 * (pts.min(0) + pts.max(0))
P = ((pts[used] - centre) * scale_geo).astype(onp.float32)
head_c = ((pts[used][pts[used, 2] < HEAD_Z].mean(0) - centre) * scale_geo).astype(onp.float32)
head_nodes = pts[used, 2] < HEAD_Z
for k in range(3):
    s_k = fields[k][head_nodes, k].mean()
    fields[k] /= s_k
    stress[k] /= s_k
# Scale the stress so that a pull of magnitude 1 fills the colour ramp over most of the body:
# the ramp saturates at the 90th percentile of the nodal von Mises stress (over the three
# unit fields), not at the few nodes of the stress concentrations at the clamped hooves and the
# edge of the loaded patch.
vm = onp.stack([von_mises(stress[k]) for k in range(3)])
for k in range(3):
    i = vm[k].argmax()
    print(f"field {k}: von Mises max {vm[k].max():.3g} at y={pts[used][i, 1]:+.2f} z={pts[used][i, 2]:+.2f}; "
          f"p50 {onp.percentile(vm[k], 50):.3g} p90 {onp.percentile(vm[k], 90):.3g} p98 {onp.percentile(vm[k], 98):.3g}",
          flush=True)
stress /= onp.percentile(vm.max(0), 90)
F = fields.astype(onp.float16)
S = stress.astype(onp.float16)
with open(out, "wb") as f:
    f.write(b"FXS2")
    f.write(struct.pack("<III", len(used), len(tris), 3))
    f.write(head_c.tobytes())
    f.write(P.tobytes())
    f.write(tris.tobytes())
    f.write(F.tobytes())
    f.write(S.tobytes())
import os
print("nodes", len(used), "tris", len(tris), "head", head_c.round(1), "bytes", os.path.getsize(out))
