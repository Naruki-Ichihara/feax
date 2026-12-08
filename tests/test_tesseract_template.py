"""examples/tesseract/linear_elasticity: the feax Tesseract template.

Needs tesseract-core (``pip install "tesseract-core[runtime]"``); skipped without it.
No container is involved: the API module is imported directly.
"""
import importlib.util
import os

import numpy as onp
import pytest

pytest.importorskip("tesseract_core")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

API = os.path.join(os.path.dirname(__file__), "..", "examples", "tesseract",
                   "linear_elasticity", "tesseract_api.py")


def load_api():
    """A fresh copy of the API module (its caches start empty)."""
    spec = importlib.util.spec_from_file_location("feax_tesseract_template", API)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cantilever(nx=8, ny=3, nz=4, L=(2.0, 1.0, 1.0), warp=0.0, perm=None, flip=False, seed=0):
    """Inputs for a cantilever: x = 0 fixed, traction on x = L. ``warp`` distorts
    the geometry, ``flip`` swaps the fixed and the loaded face, ``perm`` renumbers
    the nodes (same sizes, another sparsity pattern)."""
    xs, ys, zs = (onp.linspace(0.0, l, n + 1) for l, n in zip(L, (nx, ny, nz)))
    Z, Y, X = onp.meshgrid(zs, ys, xs, indexing="ij")
    points = onp.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    fixed = onp.isclose(points[:, 0], 0.0).astype(onp.int32)
    loaded = onp.isclose(points[:, 0], L[0]).astype(onp.int32)
    if flip:
        fixed, loaded = loaded, fixed
    points[:, 2] += warp * onp.sin(onp.pi * points[:, 0] / L[0]) * points[:, 1]

    def nid(i, j, k):
        return k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
    cells = onp.array([[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                        nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                       for k in range(nz) for j in range(ny) for i in range(nx)], dtype=onp.int32)
    if perm is not None:
        inv = onp.empty_like(perm)
        inv[perm] = onp.arange(len(perm))
        points, fixed, loaded, cells = points[perm], fixed[perm], loaded[perm], inv[cells].astype(onp.int32)
    E = onp.random.default_rng(seed).uniform(20e3, 70e3, len(cells))
    return {"points": points, "cells": cells, "youngs_modulus": E, "poisson_ratio": 0.3,
            "fixed_nodes": fixed, "fixed_values": None, "loaded_nodes": loaded,
            "tractions": onp.array([[0.0, 0.0, -1.0]])}


def run(api, inputs):
    out = api.apply(api.InputSchema(**inputs))
    return onp.asarray(out["displacement"]), float(out["compliance"])


def test_physics():
    api = load_api()
    inp = cantilever()
    u, c = run(api, inp)
    tip = inp["loaded_nodes"] > 0
    assert u[tip, 2].mean() < 0.0                       # a downward traction bends the beam down
    assert onp.abs(u[inp["fixed_nodes"] > 0]).max() < 1e-12
    assert c > 0.0
    # linear in the load, inverse in the stiffness
    u2, c2 = run(api, {**inp, "tractions": 2.0 * inp["tractions"]})
    assert onp.allclose(u2, 2.0 * u, rtol=1e-10) and onp.isclose(c2, 4.0 * c, rtol=1e-10)
    u3, c3 = run(api, {**inp, "youngs_modulus": 2.0 * inp["youngs_modulus"]})
    assert onp.allclose(u3, 0.5 * u, rtol=1e-10) and onp.isclose(c3, 0.5 * c, rtol=1e-10)


def test_prescribed_displacement():
    api = load_api()
    inp = cantilever()
    inp["fixed_nodes"] = inp["fixed_nodes"] + 2 * inp["loaded_nodes"]     # group 2: the far face
    inp["fixed_values"] = onp.array([[0.0, 0.0, 0.0], [0.01, 0.0, -0.02]])
    inp["loaded_nodes"] = onp.zeros_like(inp["loaded_nodes"])
    inp["tractions"] = onp.zeros((0, 3))
    u, _ = run(api, inp)
    assert onp.allclose(u[inp["fixed_nodes"] == 2], [0.01, 0.0, -0.02], atol=1e-12)
    assert onp.abs(u[inp["fixed_nodes"] == 1]).max() < 1e-12


def test_one_compiled_solve_for_meshes_of_the_same_size():
    api = load_api()
    A = cantilever()
    n_nodes = len(A["points"])
    meshes = {
        "same mesh": A,
        "other geometry": cantilever(L=(3.0, 1.2, 0.8), warp=0.15),
        "other faces fixed and loaded": cantilever(flip=True),
        "nodes renumbered": cantilever(perm=onp.random.default_rng(1).permutation(n_nodes)),
    }
    run(api, A)
    assert api.stats == {"host_setups": 1, "traces": 1}
    # With cuDSS a solver is bound to its sparsity pattern: the renumbered mesh
    # is compiled once more there, and served by the first program on the CPU.
    expected = {"same mesh": 1, "other geometry": 1, "other faces fixed and loaded": 1,
                "nodes renumbered": 2 if api.PATTERN_BOUND else 1}
    for name, inp in meshes.items():
        u, c = run(api, inp)
        assert api.stats["traces"] == expected[name], name
        u_ref, c_ref = run(load_api(), inp)                   # a solver built for this mesh alone
        assert onp.allclose(u, u_ref, rtol=1e-9, atol=1e-13), name
        assert onp.isclose(c, c_ref, rtol=1e-10), name
    assert api.stats["host_setups"] == 4                      # A (cached once) and the three others
    n = api.stats["traces"]

    run(api, cantilever(nx=9))                                # other sizes: one more program
    assert api.stats["traces"] == n + 1
    run(api, A)                                               # the first program is still there
    assert api.stats["traces"] == n + 1


@pytest.mark.parametrize("wrt, h", [("youngs_modulus", 1.0), ("tractions", 1e-3)])
def test_vjp_against_finite_differences(wrt, h):
    api = load_api()
    inp = cantilever(warp=0.1)
    rng = onp.random.default_rng(3)
    w = rng.standard_normal((len(inp["points"]), 3))          # a linear functional of u, plus the compliance

    def value(x):
        u, c = run(api, {**inp, wrt: x})
        return float(onp.sum(w * u)) + 5.0 * c

    g = api.vector_jacobian_product(api.InputSchema(**inp), {wrt}, {"displacement", "compliance"},
                                    {"displacement": w, "compliance": onp.float64(5.0)})[wrt]
    assert g.shape == inp[wrt].shape
    for _ in range(3):
        v = rng.standard_normal(g.shape)
        v /= onp.linalg.norm(v)
        fd = (value(inp[wrt] + h * v) - value(inp[wrt] - h * v)) / (2 * h)
        assert onp.isclose(onp.sum(g * v), fd, rtol=1e-6), (onp.sum(g * v), fd)


def test_through_the_tesseract_interface():
    from tesseract_core import Tesseract
    t = Tesseract.from_tesseract_api(API)
    inp = cantilever()
    out = t.apply(inp)
    assert out["displacement"].shape == (len(inp["points"]), 3)
    g = t.vector_jacobian_product(inp, ["youngs_modulus"], ["compliance"], {"compliance": onp.float64(1.0)})
    assert g["youngs_modulus"].shape == inp["youngs_modulus"].shape
    assert (g["youngs_modulus"] < 0.0).all()                  # stiffer anywhere: lower compliance
