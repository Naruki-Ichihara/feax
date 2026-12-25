# Portions of this file are adapted from JAX-FEM
# (https://github.com/deepmodeling/jax-fem), Copyright (C) the JAX-FEM authors
# (Tianju Xue and contributors), licensed under the GNU General Public License
# v3.0. Modified for FEAX by Naruki Ichihara, 2025-2026. FEAX is distributed
# under the same license; see LICENSE.

"""
Finite element class implementation for FEAX framework.

This module provides the FiniteElement class that handles shape functions,
quadrature rules, and geometric computations for individual variables in
finite element problems.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import jax
import jax.numpy as np
from jax import Array

from feax.basis import get_face_shape_vals_and_grads, get_shape_hessians_ref, get_shape_vals_and_grads
from feax.mesh import Mesh


@dataclass
class FiniteElement:
    """Finite element class for a single variable with shape functions and quadrature.
    
    This class handles all geometric and computational aspects for one variable in
    a finite element problem, including shape functions, quadrature rules, and
    transformations between reference and physical domains.
    
    Parameters
    ----------
    mesh : Mesh
        Finite element mesh containing node coordinates and element connectivity
    vec : int
        Number of vector components in solution (e.g., 3 for 3D displacement, 1 for temperature)
    dim : int
        Spatial dimension of the problem (2D or 3D)
    ele_type : str, optional
        Element type identifier (default: 'HEX8')
        Supported: 'TET4', 'TET10', 'HEX8', 'HEX20', 'TRI3', 'TRI6', 'QUAD4', 'QUAD8', 'QUAD9'
    gauss_order : Optional[int], optional
        Gaussian quadrature order (default: determined by element type)
    hess : bool, optional
        Also compute second derivatives of the shape functions (default False)
    with_jxw : bool, optional
        Compute the physical geometry of this space: shape-function gradients,
        ``JxW`` and face Jacobians (default True). ``False`` makes a *DOF-only*
        space: the reference shape functions, node/cell counts and DOF layout
        are set up as usual, but ``shape_grads``, ``JxW`` and ``v_grads_JxW``
        are all-zero arrays of the standard shape and nothing is inverted, so
        ``mesh.points`` may be placeholders and cells may be degenerate (e.g.
        an XFEM enrichment space whose cells point at a phantom node where a
        node is not enriched). Such a space must not be variable 0 of a
        ``Problem``: the quadrature points, boundary faces and surface
        geometry are always taken from variable 0.

    Attributes
    ----------
    num_cells : int
        Number of elements in the mesh
    num_nodes : int
        Number of nodes per element
    num_total_nodes : int
        Total number of nodes in the mesh
    num_total_dofs : int
        Total degrees of freedom for this variable
    num_quads : int
        Number of quadrature points per element
    shape_vals : np.ndarray
        Shape function values at quadrature points
    shape_grads : np.ndarray
        Shape function gradients in physical coordinates
    JxW : np.ndarray
        Jacobian determinant times quadrature weights
    """
    mesh: Mesh
    vec: int
    dim: int
    ele_type: str = 'HEX8'
    gauss_order: Optional[int] = None
    hess: bool = False
    with_jxw: bool = True

    def __post_init__(self) -> None:
        self.points = self.mesh.points
        self.cells = self.mesh.cells
        self.num_cells = len(self.cells)
        self.num_total_nodes = len(self.mesh.points)
        self.num_total_dofs = self.num_total_nodes * self.vec

        self.shape_vals, self.shape_grads_ref, self.quad_weights = get_shape_vals_and_grads(self.ele_type, self.gauss_order)
        self.face_shape_vals, self.face_shape_grads_ref, self.face_quad_weights, self.face_normals, self.face_inds \
        = get_face_shape_vals_and_grads(self.ele_type, self.gauss_order)
        self.num_quads = self.shape_vals.shape[0]
        self.num_nodes = self.shape_vals.shape[1]
        self.num_faces = self.face_shape_vals.shape[0]
        if self.with_jxw:
            self.shape_grads, self.JxW = self.get_shape_grads()
        else:
            # DOF-only space: no physical geometry. Zero arrays keep every
            # consumer's shapes valid without touching mesh.points.
            self.shape_grads = np.zeros((self.num_cells, self.num_quads, self.num_nodes, self.dim))
            self.JxW = np.zeros((self.num_cells, self.num_quads))
        # Initialize empty BC lists - these are no longer used since BC is handled separately
        self.node_inds_list = []
        self.vec_inds_list = []
        self.vals_list = []

        # (num_cells, num_quads, num_nodes, 1, dim)
        self.v_grads_JxW = self.shape_grads[:, :, :, None, :] * self.JxW[:, :, None, None, None]
        self.num_face_quads = self.face_quad_weights.shape[1]

        # Optional: second derivatives of shape functions in physical coordinates
        self.shape_hessians = None
        if self.hess and self.with_jxw:
            self.shape_hessians = self._compute_shape_hessians()

    def _require_geometry(self, what: str) -> None:
        if not self.with_jxw:
            raise ValueError(
                f"{what} needs the physical geometry of this space, but it was "
                f"built with with_jxw=False (DOF-only). Use variable 0 of the "
                f"Problem (a with_jxw=True space) for geometry.")

    def get_shape_grads(self) -> Tuple[Array, Array]:
        """Compute shape function gradients in physical coordinates.

        Transforms shape function gradients from reference coordinates to physical
        coordinates using the Jacobian transformation. Also computes the Jacobian
        determinant times quadrature weights for integration.
        
        References
        ----------
        Hughes, Thomas JR. The finite element method: linear static and dynamic 
        finite element analysis. Courier Corporation, 2012. Page 147, Eq. (3.9.3)

        Returns
        -------
        shape_grads_physical : np.ndarray
            Shape function gradients in physical coordinates.
            Shape: (num_cells, num_quads, num_nodes, dim)
        JxW : np.ndarray
            Jacobian determinant times quadrature weights for integration.
            Shape: (num_cells, num_quads)
        """
        assert self.shape_grads_ref.shape == (self.num_quads, self.num_nodes, self.dim)
        physical_coos = np.take(self.points, self.cells, axis=0)  # (num_cells, num_nodes, dim)
        # (num_cells, num_quads, num_nodes, dim, dim) -> (num_cells, num_quads, 1, dim, dim)
        jacobian_dx_deta = np.sum(physical_coos[:, None, :, :, None] *
                                   self.shape_grads_ref[None, :, :, None, :], axis=2, keepdims=True)
        jacobian_det = np.linalg.det(jacobian_dx_deta)[:, :, 0]  # (num_cells, num_quads)
        jacobian_deta_dx = np.linalg.inv(jacobian_dx_deta)
        # (1, num_quads, num_nodes, 1, dim) @ (num_cells, num_quads, 1, dim, dim)
        # (num_cells, num_quads, num_nodes, 1, dim) -> (num_cells, num_quads, num_nodes, dim)
        shape_grads_physical = (self.shape_grads_ref[None, :, :, None, :]
                                @ jacobian_deta_dx)[:, :, :, 0, :]
        JxW = jacobian_det * self.quad_weights[None, :]
        return shape_grads_physical, JxW

    def _compute_shape_hessians(self) -> Array:
        r"""Compute second derivatives of shape functions in physical coordinates.

        Transforms reference-coordinate second derivatives to physical coordinates:

        .. math::
            \frac{\partial^2 h_a}{\partial X_K \partial X_L}
            = \frac{\partial^2 h_a}{\partial r_I \partial r_J}
              \frac{\partial r_I}{\partial X_K}
              \frac{\partial r_J}{\partial X_L}

        This neglects the term involving second derivatives of the coordinate
        mapping (valid for straight-edged elements or isoparametric elements
        where the mapping Hessian contribution is small).

        Returns
        -------
        shape_hessians : np.ndarray
            Shape: (num_cells, num_quads, num_nodes, dim, dim)
        """
        from feax.basis import get_shape_hessians_ref
        hess_ref = get_shape_hessians_ref(self.ele_type, self.gauss_order)
        # hess_ref: (num_quads, num_nodes, dim, dim)

        # Recompute drdX (inverse Jacobian) — same as in get_shape_grads
        physical_coos = np.take(self.points, self.cells, axis=0)
        jacobian_dx_deta = np.sum(
            physical_coos[:, None, :, :, None] *
            self.shape_grads_ref[None, :, :, None, :],
            axis=2, keepdims=True,
        )
        jacobian_deta_dx = np.linalg.inv(jacobian_dx_deta)[:, :, 0, :, :]
        # jacobian_deta_dx: (num_cells, num_quads, dim, dim)  = dr_I/dX_K

        # d2h/(dX_K dX_L) = d2h/(dr_I dr_J) * (dr_I/dX_K) * (dr_J/dX_L)
        # einsum: "qnIJ,cqIK,cqJL->cqnKL"
        shape_hessians = np.einsum(
            'qnIJ,cqIK,cqJL->cqnKL',
            hess_ref,
            jacobian_deta_dx,
            jacobian_deta_dx,
        )
        return shape_hessians

    def get_face_shape_grads(self, boundary_inds: Array) -> Tuple[Array, Array]:
        """Compute face shape function gradients and surface integration scaling.
        
        Uses Nanson's formula to transform surface integrals from physical domain
        to reference domain. Computes shape function gradients on boundary faces
        and the scaling factor needed for surface integration.
        
        References
        ----------
        Wikiversity: Continuum mechanics/Volume change and area change
        https://en.wikiversity.org/wiki/Continuum_mechanics/Volume_change_and_area_change

        Parameters
        ----------
        boundary_inds : np.ndarray
            Boundary face indices with shape (num_selected_faces, 2).
            First column: element index, Second column: local face index

        Returns
        -------
        face_shape_grads_physical : np.ndarray
            Face shape function gradients in physical coordinates.
            Shape: (num_selected_faces, num_face_quads, num_nodes, dim)
        nanson_scale : np.ndarray
            Surface integration scaling factor (Jacobian * weights).
            Shape: (num_selected_faces, num_face_quads)
        """
        if not self.with_jxw:
            n_sel = boundary_inds.shape[0]
            return (np.zeros((n_sel, self.num_face_quads, self.num_nodes, self.dim)),
                    np.zeros((n_sel, self.num_face_quads)))
        physical_coos = np.take(self.points, self.cells, axis=0)  # (num_cells, num_nodes, dim)
        selected_coos = physical_coos[boundary_inds[:, 0]]  # (num_selected_faces, num_nodes, dim)
        selected_f_shape_grads_ref = self.face_shape_grads_ref[boundary_inds[:, 1]]  # (num_selected_faces, num_face_quads, num_nodes, dim)
        selected_f_normals = self.face_normals[boundary_inds[:, 1]]  # (num_selected_faces, dim)

        # (num_selected_faces, 1, num_nodes, dim, 1) * (num_selected_faces, num_face_quads, num_nodes, 1, dim)
        # (num_selected_faces, num_face_quads, num_nodes, dim, dim) -> (num_selected_faces, num_face_quads, dim, dim)
        jacobian_dx_deta = np.sum(selected_coos[:, None, :, :, None] * selected_f_shape_grads_ref[:, :, :, None, :], axis=2)
        jacobian_det = np.linalg.det(jacobian_dx_deta)  # (num_selected_faces, num_face_quads)
        jacobian_deta_dx = np.linalg.inv(jacobian_dx_deta)  # (num_selected_faces, num_face_quads, dim, dim)

        # (1, num_face_quads, num_nodes, 1, dim) @ (num_selected_faces, num_face_quads, 1, dim, dim)
        # (num_selected_faces, num_face_quads, num_nodes, 1, dim) -> (num_selected_faces, num_face_quads, num_nodes, dim)
        face_shape_grads_physical = (selected_f_shape_grads_ref[:, :, :, None, :] @ jacobian_deta_dx[:, :, None, :, :])[:, :, :, 0, :]

        # (num_selected_faces, 1, 1, dim) @ (num_selected_faces, num_face_quads, dim, dim)
        # (num_selected_faces, num_face_quads, 1, dim) -> (num_selected_faces, num_face_quads)
        nanson_scale = np.linalg.norm((selected_f_normals[:, None, None, :] @ jacobian_deta_dx)[:, :, 0, :], axis=-1)
        selected_weights = self.face_quad_weights[boundary_inds[:, 1]]  # (num_selected_faces, num_face_quads)
        nanson_scale = nanson_scale * jacobian_det * selected_weights
        return face_shape_grads_physical, nanson_scale

    def get_physical_quad_points(self) -> Array:
        """Compute physical coordinates of quadrature points.
        
        Maps quadrature points from reference element to physical coordinates
        using shape function interpolation.

        Returns
        -------
        physical_quad_points : np.ndarray
            Physical coordinates of quadrature points.
            Shape: (num_cells, num_quads, dim)
        """
        self._require_geometry("get_physical_quad_points")
        physical_coos = np.take(self.points, self.cells, axis=0)
        # (1, num_quads, num_nodes, 1) * (num_cells, 1, num_nodes, dim) -> (num_cells, num_quads, dim)
        physical_quad_points = np.sum(self.shape_vals[None, :, :, None] * physical_coos[:, None, :, :], axis=2)
        return physical_quad_points

    def get_physical_surface_quad_points(self, boundary_inds: Array) -> Array:
        """Compute physical coordinates of surface quadrature points.
        
        Maps surface quadrature points from reference faces to physical coordinates
        using face shape function interpolation.

        Parameters
        ----------
        boundary_inds : np.ndarray
            Boundary face indices with shape (num_selected_faces, 2).
            First column: element index, Second column: local face index

        Returns
        -------
        physical_surface_quad_points : np.ndarray
            Physical coordinates of surface quadrature points.
            Shape: (num_selected_faces, num_face_quads, dim)
        """
        self._require_geometry("get_physical_surface_quad_points")
        physical_coos = np.take(self.points, self.cells, axis=0)
        selected_coos = physical_coos[boundary_inds[:, 0]]  # (num_selected_faces, num_nodes, dim)
        selected_face_shape_vals = self.face_shape_vals[boundary_inds[:, 1]]  # (num_selected_faces, num_face_quads, num_nodes)
        # (num_selected_faces, num_face_quads, num_nodes, 1) * (num_selected_faces, 1, num_nodes, dim) -> (num_selected_faces, num_face_quads, dim)
        physical_surface_quad_points = np.sum(selected_face_shape_vals[:, :, :, None] * selected_coos[:, None, :, :], axis=2)
        return physical_surface_quad_points


    def get_boundary_conditions_inds(self, location_fns: Optional[List[Callable]]) -> List[Array]:
        """Identify boundary faces that satisfy location function conditions.
        
        Determines which element faces lie on boundaries defined by location functions.
        Used internally for surface integral computations.

        Parameters
        ----------
        location_fns : list[callable] or None
            Location functions that define boundary regions. Each function takes
            a point coordinate and optionally a node index, returning True if the
            point is on the boundary.
            
            Examples:
            - Single argument: lambda x: np.isclose(x[0], 0.)
            - Two arguments: lambda x, ind: np.isclose(x[0], 0.) & np.isin(ind, [1, 3, 10])

        Returns
        -------
        boundary_inds_list : list[np.ndarray]
            List of boundary face indices for each location function.
            Each array has shape (num_selected_faces, 2) where:
            - [:, 0]: global element index
            - [:, 1]: local face index within element
        """

        # TODO: assume this works for all variables, and return the same result
        self._require_geometry("get_boundary_conditions_inds")
        cell_points = np.take(self.points, self.cells, axis=0)  # (num_cells, num_nodes, dim)
        cell_face_points = np.take(cell_points, self.face_inds, axis=1)  # (num_cells, num_faces, num_face_vertices, dim)
        cell_face_inds = np.take(self.cells, self.face_inds, axis=1) # (num_cells, num_faces, num_face_vertices)
        boundary_inds_list = []
        if location_fns is not None:
            for i in range(len(location_fns)):
                num_args = location_fns[i].__code__.co_argcount
                if num_args == 1:
                    location_fn = lambda point, ind: location_fns[i](point)
                elif num_args == 2:
                    location_fn = location_fns[i]
                else:
                    raise ValueError(f"Wrong number of arguments for location_fn: must be 1 or 2, get {num_args}")

                vmap_location_fn = jax.vmap(location_fn)
                def on_boundary(cell_points, cell_inds):
                    boundary_flag = vmap_location_fn(cell_points, cell_inds)
                    return np.all(boundary_flag)

                vvmap_on_boundary = jax.vmap(jax.vmap(on_boundary))
                boundary_flags = vvmap_on_boundary(cell_face_points, cell_face_inds)
                boundary_inds = np.argwhere(boundary_flags)  # (num_selected_faces, 2)
                boundary_inds_list.append(boundary_inds)

        return boundary_inds_list

    def convert_from_dof_to_quad(self, sol: Array) -> Array:
        """Interpolate nodal solution values to quadrature points.
        
        Uses shape functions to interpolate solution from nodes to quadrature
        points within each element.

        Parameters
        ----------
        sol : np.ndarray
            Nodal solution values with shape (num_total_nodes, vec)

        Returns
        -------
        u : np.ndarray
            Solution values at quadrature points.
            Shape: (num_cells, num_quads, vec)
        """
        # (num_total_nodes, vec) -> (num_cells, num_nodes, vec)
        cells_sol = sol[self.cells]
        # (num_cells, 1, num_nodes, vec) * (1, num_quads, num_nodes, 1) -> (num_cells, num_quads, num_nodes, vec) -> (num_cells, num_quads, vec)
        u = np.sum(cells_sol[:, None, :, :] * self.shape_vals[None, :, :, None], axis=2)
        return u

    def convert_from_dof_to_face_quad(self, sol: Array, boundary_inds: Array) -> Array:
        """Interpolate nodal solution to surface quadrature points.
        
        Uses face shape functions to interpolate solution from nodes to
        quadrature points on boundary faces.

        Parameters
        ----------
        sol : np.ndarray
            Nodal solution values with shape (num_total_nodes, vec)
        boundary_inds : np.ndarray
            Boundary face indices with shape (num_selected_faces, 2)

        Returns
        -------
        u : np.ndarray
            Solution values at surface quadrature points.
            Shape: (num_selected_faces, num_face_quads, vec)
        """
        cells_old_sol = sol[self.cells]  # (num_cells, num_nodes, vec)
        selected_cell_sols = cells_old_sol[boundary_inds[:, 0]]  # (num_selected_faces, num_nodes, vec))
        selected_face_shape_vals = self.face_shape_vals[boundary_inds[:, 1]]  # (num_selected_faces, num_face_quads, num_nodes)
        # (num_selected_faces, 1, num_nodes, vec) * (num_selected_faces, num_face_quads, num_nodes, 1)
        # -> (num_selected_faces, num_face_quads, vec)
        u = np.sum(selected_cell_sols[:, None, :, :] * selected_face_shape_vals[:, :, :, None], axis=2)
        return u

    def sol_to_grad(self, sol: Array) -> Array:
        """Compute solution gradients at quadrature points.
        
        Uses shape function gradients to compute spatial derivatives of the
        solution at quadrature points within each element.

        Parameters
        ----------
        sol : np.ndarray
            Nodal solution values with shape (num_total_nodes, vec)

        Returns
        -------
        u_grads : np.ndarray
            Solution gradients at quadrature points.
            Shape: (num_cells, num_quads, vec, dim)
        """
        # (num_cells, 1, num_nodes, vec, 1) * (num_cells, num_quads, num_nodes, 1, dim) -> (num_cells, num_quads, num_nodes, vec, dim)
        u_grads = np.take(sol, self.cells, axis=0)[:, None, :, :, None] * self.shape_grads[:, :, :, None, :]
        u_grads = np.sum(u_grads, axis=2)  # (num_cells, num_quads, vec, dim)
        return u_grads

    def print_BC_info(self) -> None:
        """Print boundary condition information for debugging.
        
        Note: This method is deprecated and may not work correctly.
        Use DirichletBC class from DCboundary module for BC handling.
        """
        if hasattr(self, 'neumann_boundary_inds_list'):
            print("\n\n### Neumann B.C. is specified")
            for i in range(len(self.neumann_boundary_inds_list)):
                print(f"\nNeumann Boundary part {i + 1} information:")
                print(self.neumann_boundary_inds_list[i])
                print(
                    f"Array.shape = (num_selected_faces, 2) = {self.neumann_boundary_inds_list[i].shape}"
                )
                print("Interpretation:")
                print(
                    "    Array[i, 0] returns the global cell index of the ith selected face"
                )
                print(
                    "    Array[i, 1] returns the local face index of the ith selected face"
                )
        else:
            print("\n\n### No Neumann B.C. found.")

        if len(self.node_inds_list) != 0:
            print("\n\n### Dirichlet B.C. is specified")
            for i in range(len(self.node_inds_list)):
                print(f"\nDirichlet Boundary part {i + 1} information:")
                bc_array = np.stack([
                    self.node_inds_list[i], self.vec_inds_list[i],
                    self.vals_list[i]
                ]).T
                print(bc_array)
                print(
                    f"Array.shape = (num_selected_dofs, 3) = {bc_array.shape}")
                print("Interpretation:")
                print(
                    "    Array[i, 0] returns the node index of the ith selected dof"
                )
                print(
                    "    Array[i, 1] returns the vec index of the ith selected dof"
                )
                print(
                    "    Array[i, 2] returns the value assigned to ith selected dof"
                )
        else:
            print("\n\n### No Dirichlet B.C. found.")
