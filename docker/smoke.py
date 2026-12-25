"""Image smoke test: a small cantilever with every solver the image ships.

usage: python smoke.py [cpu|cuda13]
CPU images solve with each CPU solver (and check they agree); CUDA images, which CI
builds on runners without a GPU, only check that cuDSS / feax-cudss are installed
unless a GPU is present, in which case they solve with cuDSS as well.
"""
import importlib.metadata, importlib.util, sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import feax as fe

variant = sys.argv[1] if len(sys.argv) > 1 else "cpu"
nx, ny, nz, lx, nu = 8, 2, 2, 4.0, 0.3


class LinearElasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E):
            mu = E / (2. * (1. + nu)); lam = E * nu / ((1. + nu) * (1. - 2. * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(3) + 2. * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, t: jnp.array([0., 0., t])]


mesh = fe.StructuredGrid((nx, ny, nz), spacing=(lx / nx, 0.5, 0.5)).to_mesh()
problem = LinearElasticity(mesh, vec=3, dim=3, ele_type="HEX8",
                           location_fns=[lambda p: jnp.isclose(p[0], lx, 1e-5 + 0.5 * lx / nx)])
bc = fe.DirichletBCConfig([fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0., 1e-5),
                                              component="all", value=0.)]).create_bc(problem)
tp = fe.TracedParams(volume_vars=(fe.TracedParams.create_node_var(problem, 70e3),),
                     surface_vars=[(fe.TracedParams.create_uniform_surface_var(problem, -1e-3),)])
u0 = fe.zero_like_initial_guess(problem, bc)


def run(opts):
    s = fe.create_solver(problem, bc, solver_options=opts, linear=True, traced_params=tp, return_solution=False)
    return np.asarray(jax.jit(lambda p: s(p, u0))(tp))


has_gpu = any(d.platform == "gpu" for d in jax.devices())
if variant == "cpu":
    cases = {name: fe.DirectSolverOptions(solver=name) for name in ("cholmod", "umfpack", "spsolve")}
    cases["cg+jacobi"] = fe.KrylovSolverOptions(solver="cg")
else:
    for mod in ("feax_cudss.cudss.solver", "pyamg", "amjax"):
        assert importlib.util.find_spec(mod) is not None, f"{mod} missing"
    importlib.metadata.version("nvidia-cudss-cu13")  # the cuDSS runtime wheel
    print("cuda13 image: feax-cudss, cuDSS, pyamg, amjax installed")
    cases = {"cudss": fe.DirectSolverOptions(solver="cudss")} if has_gpu else {}
    if not has_gpu:
        print("no GPU on this machine: skipping the cuDSS solve")

ref = None
for name, opts in cases.items():
    u = run(opts)
    ref = u if ref is None else ref
    err = np.abs(u - ref).max() / np.abs(ref).max()
    print(f"{name:10s} max|u| {np.abs(u).max():.6e}  rel diff {err:.1e}")
    assert err < 1e-6, f"{name} disagrees with the first solver"
print(f"feax {fe.__version__}  jax {jax.__version__}  devices {[d.platform for d in jax.devices()]}  OK")
