"""The feax Tesseract template called from JAX through Tesseract-JAX.

Needs tesseract-jax (``pip install tesseract-jax "tesseract-core[runtime]"``);
skipped without it. The Tesseract is served in its own process on this
interpreter (``Tesseract.from_source(..., python_executable=sys.executable)``):
its endpoints run JAX, which must not happen inside the caller's JAX program.
"""
import importlib.util
import os
import sys

import numpy as onp
import pytest

pytest.importorskip("tesseract_core")
pytest.importorskip("tesseract_jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from tesseract_core import Tesseract  # noqa: E402
from tesseract_jax import apply_tesseract  # noqa: E402

jax.config.update("jax_enable_x64", True)

_spec = importlib.util.spec_from_file_location(
    "test_tesseract_template", os.path.join(os.path.dirname(__file__), "test_tesseract_template.py"))
_template = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_template)
API, cantilever = _template.API, _template.cantilever


@pytest.fixture(scope="module")
def served():
    with Tesseract.from_source(API, python_executable=sys.executable, startup_timeout=300) as t:
        yield t


@pytest.fixture(scope="module")
def case():
    inp = cantilever(warp=0.1)
    return inp, jnp.asarray(inp["youngs_modulus"]), jnp.asarray(inp["tractions"])


def test_apply_tesseract_as_a_jax_primitive(served, case):
    """apply_tesseract gives the Tesseract's own outputs, under jit as well."""
    inp, E, _ = case
    ref = served.apply(inp)

    def run(E_):
        out = apply_tesseract(served, {**inp, "youngs_modulus": E_})
        return out["displacement"], out["compliance"]

    for f in (run, jax.jit(run)):
        u, c = f(E)
        assert onp.allclose(onp.asarray(u), ref["displacement"], rtol=1e-12, atol=1e-15)
        assert onp.isclose(float(c), float(ref["compliance"]), rtol=1e-12)


def test_grad_and_jvp_against_finite_differences(served, case):
    """jax.grad (the vector_jacobian_product endpoint) and jax.jvp (the
    jacobian_vector_product endpoint) of a functional of u and the compliance."""
    inp, E, tractions = case
    rng = onp.random.default_rng(3)
    w = rng.standard_normal((len(inp["points"]), 3))

    def value(E_, t_):
        out = apply_tesseract(served, {**inp, "youngs_modulus": E_, "tractions": t_})
        return jnp.sum(w * out["displacement"]) + 5.0 * out["compliance"]

    g_E, g_t = jax.jit(jax.grad(value, argnums=(0, 1)))(E, tractions)
    assert g_E.shape == E.shape and g_t.shape == tractions.shape
    for wrt, x, g, h in (("youngs_modulus", E, g_E, 1.0), ("tractions", tractions, g_t, 1e-3)):
        v = rng.standard_normal(x.shape)
        v /= onp.linalg.norm(v)
        v = jnp.asarray(v)
        args = {"youngs_modulus": E, "tractions": tractions}
        plus, minus = {**args, wrt: x + h * v}, {**args, wrt: x - h * v}
        fd = (float(value(plus["youngs_modulus"], plus["tractions"]))
              - float(value(minus["youngs_modulus"], minus["tractions"]))) / (2 * h)
        assert onp.isclose(float(jnp.sum(g * v)), fd, rtol=1e-6), (wrt, float(jnp.sum(g * v)), fd)
        tangents = {k: jnp.zeros_like(a) for k, a in args.items()}
        tangents[wrt] = v
        _, dv = jax.jvp(value, (E, tractions), (tangents["youngs_modulus"], tangents["tractions"]))
        assert onp.isclose(float(dv), fd, rtol=1e-6), (wrt, float(dv), fd)


def test_vmap_sequential(served, case):
    """A batch of designs, one call per design (the method that needs nothing
    of the Tesseract); the compliance is inverse in the stiffness."""
    inp, E, _ = case
    batch = jnp.stack([E, 2.0 * E, 4.0 * E])
    c = jax.vmap(lambda E_: apply_tesseract(served, {**inp, "youngs_modulus": E_},
                                            vmap_method="sequential")["compliance"])(batch)
    assert onp.allclose(onp.asarray(c), float(c[0]) / onp.array([1.0, 2.0, 4.0]), rtol=1e-10)
