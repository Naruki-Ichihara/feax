"""gene.adaptive.gradient_refinement: the element gradient of a linear field is exact."""
import numpy as onp
from scipy.spatial import Delaunay

from feax.gene.adaptive import gradient_refinement
from feax.mesh import Mesh


def test_linear_field_has_uniform_gradient_on_skewed_tets():
    rng = onp.random.default_rng(0)
    pts = rng.random((60, 3))
    cells = Delaunay(pts).simplices.astype(onp.int64)
    rho = pts @ onp.array([1.0, 2.0, -0.5])          # |grad| = const on every element
    g = gradient_refinement(rho, Mesh(pts, cells, ele_type="TET4"))
    onp.testing.assert_allclose(g, 1.0, rtol=1e-9)
