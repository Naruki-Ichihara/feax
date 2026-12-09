"""Periodic boundary condition implementation for finite element analysis.

This module provides functionality for enforcing periodic boundary conditions (PBCs)
in finite element computations, particularly for unit cell-based homogenization and
multiscale analysis. It handles the construction of prolongation matrices that map
between reduced (independent) and full degree-of-freedom spaces.
"""

import itertools
from dataclasses import dataclass
from typing import Callable, Iterable, List

import jax
import jax.numpy as np
import numpy as onp
from jax.experimental.sparse import BCOO
from scipy.spatial import cKDTree

from feax.mesh import Mesh

from .unitcell import UnitCell


@dataclass
class PeriodicPairing:
    """Represents a single periodic boundary condition pair between master and slave regions.

    This class encapsulates the geometric and topological relationship between paired
    regions in a periodic boundary condition. It defines which nodes are considered
    'master' (independent) and 'slave' (dependent), along with the mapping function
    that relates their coordinates.

    Attributes:
        location_master (Callable[[onp.ndarray], bool]): Function that identifies points
            on the master side of the periodic boundary. Takes a point coordinate array
            and returns True if the point lies on the master boundary.
        location_slave (Callable[[onp.ndarray], bool]): Function that identifies points
            on the slave side of the periodic boundary. Takes a point coordinate array
            and returns True if the point lies on the slave boundary.
        mapping (Callable[[onp.ndarray], onp.ndarray]): Function that maps a point from
            the master boundary to its corresponding location on the slave boundary.
            Essential for establishing the periodic relationship.
        vec (int): Index of the degree-of-freedom component affected by this pairing.
            For vector problems: 0=x-component, 1=y-component, 2=z-component, etc.

    Example:
        >>> # Create a pairing for x-direction periodicity
        >>> pairing = PeriodicPairing(
        ...     location_master=lambda p: np.isclose(p[0], 0.0),  # Left face
        ...     location_slave=lambda p: np.isclose(p[0], 1.0),   # Right face
        ...     mapping=lambda p: p + np.array([1.0, 0.0, 0.0]),  # Translate by 1 in x
        ...     vec=0  # Apply to x-component of displacement
        ... )
    """

    location_master: Callable[[onp.ndarray], bool]
    location_slave: Callable[[onp.ndarray], bool]
    mapping: Callable[[onp.ndarray], onp.ndarray]
    vec: int


def prolongation_matrix(
    periodic_pairings: Iterable[PeriodicPairing], mesh: Mesh, vec: int, offset: int = 0
) -> BCOO:
    """Constructs the prolongation matrix P for applying periodic boundary conditions.

    The prolongation matrix P maps reduced (independent) degrees of freedom to the full
    set of DoFs, enforcing periodic constraints. This is essential for homogenization
    and multiscale analysis where opposite boundaries must have compatible displacements.

    The matrix enforces: u_slave = u_master for paired nodes, reducing the system size
    while maintaining periodicity. Given reduced DoFs ū, the full DoF vector is u = P @ ū.

    Args:
        periodic_pairings (Iterable[PeriodicPairing]): Collection of periodic constraint
            definitions specifying master/slave boundary pairs, their geometric mapping,
            and affected DoF components.
        mesh (Mesh): Finite element mesh containing node coordinates (points) and
            element connectivity information.
        vec (int): Number of degrees of freedom per node (e.g., 2 for 2D elasticity,
            3 for 3D elasticity).
        offset (int): Global DoF offset for constructing the matrix. Defaults to 0.

    Returns:
        BCOO: Prolongation matrix P with shape (N, M) where:
            - N = total number of DoFs before applying constraints
            - M = number of independent DoFs after applying constraints
            JAX BCOO sparse matrix format for compatibility with FEAX ecosystem.

    Raises:
        AssertionError: If master and slave boundary node counts don't match.
        ValueError: If the DoF reduction is inconsistent with the pairing structure.

    Example:
        >>> # Create prolongation matrix for 3D periodic unit cell
        >>> pairings = periodic_bc_3D(unit_cell, vec=3, dim=3)
        >>> P = prolongation_matrix(pairings, mesh, vec=3)
        >>> print(f"DoF reduction: {P.shape[0]} -> {P.shape[1]}")

    Note:
        The matrix construction process:
        1. Identifies master and slave nodes for each pairing
        2. Establishes point-to-point correspondence using geometric mapping
        3. Builds sparse matrix entries to enforce u_slave = u_master
        4. Results in a rectangular matrix for DoF space transformation
        5. Returns JAX BCOO sparse matrix for JAX transformations compatibility
    """
    points = onp.asarray(mesh.points)
    EPS = 1e-5

    inds_A_list = []
    inds_B_list = []
    for bc in periodic_pairings:
        node_inds_A = onp.flatnonzero(onp.asarray(jax.vmap(bc.location_master)(points)))
        node_inds_B = onp.flatnonzero(onp.asarray(jax.vmap(bc.location_slave)(points)))
        node_inds_B_ordered = _match_slave_nodes(bc.mapping, points, node_inds_A, node_inds_B, EPS)
        assert len(node_inds_A) == len(
            node_inds_B_ordered
        ), f"Mismatch in node pairing: {len(node_inds_A)} master nodes vs {len(node_inds_B_ordered)} slave nodes. Check your mapping."
        inds_A_list.append(onp.asarray(node_inds_A * vec + bc.vec + offset, dtype=onp.int32))
        inds_B_list.append(onp.asarray(node_inds_B_ordered * vec + bc.vec + offset, dtype=onp.int32))

    inds_A = onp.hstack(inds_A_list) if inds_A_list else onp.zeros(0, dtype=onp.int32)
    inds_B = onp.hstack(inds_B_list) if inds_B_list else onp.zeros(0, dtype=onp.int32)

    num_total_nodes = len(mesh.points)
    num_total_dofs = num_total_nodes * vec
    N = num_total_dofs
    M = num_total_dofs - len(inds_B)

    reduced_inds_map = onp.ones(num_total_dofs, dtype=onp.int32)
    reduced_inds_map[inds_B] = -(inds_A + 1)
    mask = reduced_inds_map == 1
    if onp.count_nonzero(mask) != M:
        raise ValueError(
            f"Inconsistent DoF reduction: expected {M} remaining DoFs "
            f"but found {onp.count_nonzero(mask)} unassigned entries in reduced_inds_map.\n"
            f"Possible cause: some mesh nodes are involved in multiple periodic pairings."
        )
    reduced_inds_map[mask] = onp.arange(M)

    # row i of P: slave DoFs point at the reduced index of their master DoF
    J = reduced_inds_map.copy()
    slave = J < 0
    J[slave] = reduced_inds_map[-J[slave] - 1]
    I = onp.arange(N, dtype=onp.int32)

    # Create JAX BCOO sparse matrix for compatibility with FEAX ecosystem
    # BCOO format: (values, indices) where indices shape is (nnz, 2)
    indices = np.asarray(onp.stack([I, J], axis=1))
    values = np.ones(N)
    P_mat = BCOO((values, indices), shape=(N, M))

    return P_mat


def prolongation_matrix_from_node_pairs(points, master, slave, vec=None, macro_strain=None):
    """Prolongation matrix of periodic node pairs, optionally with free macroscopic strains.

    Every pair ties a slave node to a master node. Without ``macro_strain`` the pair
    moves together, ``u(slave) = u(master)``. With it, the pair differs by a
    macroscopic strain ``E`` acting on the vector between the two nodes::

        u(slave) = u(master) + E . (x_slave - x_master)

    and the listed components of the symmetric ``E`` become unknowns of the solve:
    one extra reduced dof each, appended after the nodal ones. No load acts on them,
    so the average stress conjugate to each free component vanishes. Listing the
    in-plane components of a cell that is periodic in x and y, for instance, lets
    the cell expand sideways (uniaxial stress instead of confined compression).
    Components not listed are zero.

    Nodes joined by pairs form classes (a node on an edge of the cell is paired in
    two directions; chains are followed), and each class keeps the dofs of its
    lowest-numbered node. A node that appears in no pair keeps its own dofs.

    Args:
        points: Node coordinates, shape (n_nodes, dim).
        master: Master node of every pair, shape (n_pairs,).
        slave: Slave node of every pair, shape (n_pairs,).
        vec: Dofs per node. Defaults to ``dim``; ``macro_strain`` needs ``vec == dim``.
        macro_strain: Free components of the macroscopic strain as index pairs, e.g.
            ``[(0, 0), (1, 1), (0, 1)]`` for ``Exx``, ``Eyy`` and ``Exy``. ``(i, j)``
            and ``(j, i)`` are the same component. ``None``: plain periodicity.

    Returns:
        BCOO: ``P`` of shape ``(n_nodes * vec, n_reduced)`` with ``u = P @ u_reduced``
        and ``n_reduced = vec * n_classes + len(macro_strain)``. The macroscopic
        strains are the last ``len(macro_strain)`` reduced dofs, in the order given
        (an off-diagonal entry is the tensor component ``E_ij``, half the
        engineering shear strain).

    Note:
        A free macroscopic strain leaves rigid motions that plain periodicity does
        not: pin them with Dirichlet conditions on unpaired nodes. The rotation
        that an unsymmetric ``E`` would allow is already excluded, since ``E`` is
        symmetric.

    Example:
        >>> # cell periodic in x and y, free to expand sideways
        >>> P = prolongation_matrix_from_node_pairs(
        ...     mesh.points, master, slave, macro_strain=[(0, 0), (1, 1), (0, 1)])
        >>> solver = fe.create_solver(problem, bc, options, linear=True, projection=P)
        >>> exx, eyy, exy = ...  # read back from the jumps of u across the sides
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = onp.asarray(points, dtype=onp.float64)
    master = onp.asarray(master, dtype=onp.int64).ravel()
    slave = onp.asarray(slave, dtype=onp.int64).ravel()
    n, dim = points.shape
    vec = dim if vec is None else int(vec)
    components = [tuple(sorted((int(i), int(j)))) for i, j in (macro_strain or [])]
    if components:
        if vec != dim:
            raise ValueError(f"macro_strain needs vec == dim (a displacement field), got "
                             f"vec={vec}, dim={dim}.")
        if len(set(components)) != len(components):
            raise ValueError(f"macro_strain lists a component twice: {macro_strain}.")
        if any(not (0 <= i < dim and 0 <= j < dim) for i, j in components):
            raise ValueError(f"macro_strain component out of range for dim={dim}: {macro_strain}.")

    graph = coo_matrix((onp.ones(len(master)), (master, slave)), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    root_of_label = onp.full(label.max() + 1, -1, dtype=onp.int64)
    root_of_label[label[::-1]] = onp.arange(n)[::-1]       # lowest node of every class
    root = root_of_label[label]
    is_root = root == onp.arange(n)
    reduced_node = onp.cumsum(is_root) - 1
    n_nodal = vec * int(is_root.sum())

    rows, cols, vals = [], [], []
    if components:
        # Offset of every node from its root, as a sum of pair vectors along the
        # chain. Averaging the pair vectors of each direction first makes nodes of
        # one class differ by exact multiples of the periods.
        offset = _class_offsets(points, master, slave, root)
        moved = onp.flatnonzero(~is_root)
        d = offset[moved]
        for k, (i, j) in enumerate(components):
            col = n_nodal + k
            # u_i += E_ij d_j, and for i != j also u_j += E_ij d_i
            for comp, other in ((i, j),) if i == j else ((i, j), (j, i)):
                keep = d[:, other] != 0
                rows.append(vec * moved[keep] + comp)
                cols.append(onp.full(int(keep.sum()), col, dtype=onp.int64))
                vals.append(d[keep, other])
    # The nodal entries last: the reduced solver's check of Dirichlet rows reads
    # the last entry of every row as its class.
    rows.append((vec * onp.arange(n)[:, None] + onp.arange(vec)).ravel())
    cols.append((vec * reduced_node[root][:, None] + onp.arange(vec)).ravel())
    vals.append(onp.ones(vec * n))

    indices = onp.stack([onp.concatenate(rows), onp.concatenate(cols)], axis=1)
    return BCOO((np.asarray(onp.concatenate(vals)), np.asarray(indices)),
                shape=(vec * n, n_nodal + len(components)))


def _class_offsets(points, master, slave, root):
    """``x_node - x_root`` of every node in periodic images of the cell: the sum of
    the pair vectors along the chain from the root, with the pair vectors of one
    direction replaced by their mean (the period)."""
    n, dim = points.shape
    d = points[slave] - points[master]
    # Group the pairs by direction: the dominant axis and sign of their vector.
    axis = onp.argmax(onp.abs(d), axis=1)
    sign = onp.sign(d[onp.arange(len(d)), axis])
    period = onp.zeros_like(d)
    for a in range(dim):
        for sg in (-1.0, 1.0):
            sel = (axis == a) & (sign == sg)
            if sel.any():
                period[sel] = d[sel].mean(axis=0)
    spread = onp.abs(d - period).max() if len(d) else 0.0
    scale = onp.abs(period).max() if len(d) else 1.0
    period[onp.abs(period) < 1e-9 * scale] = 0.0   # round-off in the other directions
    # Mesh generators place paired nodes to about single precision: accept that,
    # and reject pairs that plainly do not share a period.
    if spread > 1e-4 * scale:
        raise ValueError(
            "the node pairs of one direction are not separated by a common vector "
            f"(largest deviation {spread:.3g}): macro_strain needs a periodic mesh.")

    # Spread the offsets outwards from the roots (offset 0): +period along
    # master -> slave, -period along slave -> master. Chains are a few pairs
    # long (the edges and corners of the cell), so a few sweeps reach every node.
    offset = onp.zeros((n, dim))
    known = onp.ones(n, dtype=bool)
    known[onp.concatenate([master, slave])] = False
    known[root] = True
    for _ in range(len(master) + 1):
        fwd = known[master] & ~known[slave]
        offset[slave[fwd]] = offset[master[fwd]] + period[fwd]
        known[slave[fwd]] = True
        bwd = known[slave] & ~known[master]
        offset[master[bwd]] = offset[slave[bwd]] - period[bwd]
        known[master[bwd]] = True
        if not (fwd.any() or bwd.any()):
            break
    return offset


def _match_slave_nodes(mapping, points, node_inds_A, node_inds_B, eps):
    """Slave node index of every master node (in master order): the slave
    node(s) within ``eps`` of ``mapping(master point)``, via a KD-tree.

    Vectorized on the host: no per-node device dispatch, so the cost is the
    same on CPU and GPU."""
    if len(node_inds_A) == 0 or len(node_inds_B) == 0:
        return onp.zeros(0, dtype=node_inds_A.dtype)
    pts_A = points[node_inds_A]
    try:
        mapped = onp.asarray(jax.vmap(mapping)(pts_A))
    except Exception:  # mapping not vmappable: evaluate point by point
        mapped = onp.stack([onp.asarray(mapping(p)) for p in pts_A])
    tree = cKDTree(points[node_inds_B])
    matches = tree.query_ball_point(mapped, r=eps)
    hits = [node_inds_B[onp.asarray(m, dtype=onp.int64)] for m in matches]
    return onp.concatenate(hits) if hits else onp.zeros(0, dtype=node_inds_A.dtype)


def cyclic_prolongation_matrix(
    mesh: Mesh,
    vec: int,
    location_master: Callable[[onp.ndarray], bool],
    location_slave: Callable[[onp.ndarray], bool],
    rotation: onp.ndarray,
    mapping: Callable[[onp.ndarray], onp.ndarray],
    tol: float = 1e-5,
) -> BCOO:
    """Prolongation matrix for *cyclic* (rotational) symmetry between two cut faces.

    Unlike :func:`prolongation_matrix` — which enforces the translational relation
    ``u_slave = u_master`` component-by-component — this builds the rotation-coupled
    constraint

    .. math:: \\mathbf{u}_{\\text{slave}} = \\mathbf{R}\\,\\mathbf{u}_{\\text{master}},

    where ``R`` is the sector rotation. This is what a 1/N angular sector of a body
    of revolution requires on its two radial cut planes: the slave-plane DoF block of
    each node is expressed as a linear combination (via ``R``) of the matching
    master-plane node's *independent* DoF block, so the whole slave plane is removed
    from the reduced system.

    Args:
        mesh (Mesh): Finite element mesh (provides ``points``).
        vec (int): DoFs per node (3 for 3D elasticity).
        location_master (Callable): Predicate selecting master-plane nodes.
        location_slave (Callable): Predicate selecting slave-plane nodes.
        rotation (array): ``(vec, vec)`` rotation matrix ``R`` relating the master
            DoF block to the slave DoF block (e.g. rotation by the sector angle about
            the symmetry axis).
        mapping (Callable): Maps a master-plane *point* onto its matching slave-plane
            *point* (typically the same physical rotation as ``rotation`` applied to
            coordinates). Used only to pair nodes geometrically.
        tol (float): Geometric matching tolerance.

    Returns:
        BCOO: Prolongation matrix ``P`` of shape ``(N, M)`` with ``u = P @ u_reduced``;
        ``N`` is the full DoF count, ``M = N - vec * (#slave nodes)``.

    Notes:
        Master nodes must themselves be independent (they must not also be slaves of
        another pairing); for a single radial sector with a polar opening the two cut
        planes share no nodes, so this holds. Nodes carrying a Dirichlet BC should be
        disjoint from the slave (eliminated) set to avoid conflicting constraints.
    """
    points = onp.asarray(mesh.points)
    num_nodes = points.shape[0]
    R = onp.asarray(rotation, dtype=onp.float64)
    if R.shape != (vec, vec):
        raise ValueError(f"rotation must be ({vec}, {vec}), got {R.shape}")

    master_nodes = onp.argwhere(jax.vmap(location_master)(mesh.points)).reshape(-1)
    slave_nodes_all = onp.argwhere(jax.vmap(location_slave)(mesh.points)).reshape(-1)
    slave_pts = points[slave_nodes_all]

    # Pair each master node with the slave node sitting at its rotated image.
    slave_ordered = []
    for m in master_nodes:
        target = onp.asarray(mapping(points[m]))
        dist = onp.linalg.norm(target[None, :] - slave_pts, axis=-1)
        hit = onp.argwhere(dist < tol).reshape(-1)
        assert hit.size == 1, (
            f"Master node {m} at {points[m]} matched {hit.size} slave nodes "
            f"(expected exactly 1). Check the mapping/rotation or tolerance."
        )
        slave_ordered.append(int(slave_nodes_all[hit[0]]))
    slave_ordered = onp.array(slave_ordered, dtype=onp.int64)
    assert len(master_nodes) == len(slave_ordered), (
        f"Mismatch in node pairing: {len(master_nodes)} master vs "
        f"{len(slave_ordered)} slave nodes."
    )

    is_slave = onp.zeros(num_nodes, dtype=bool)
    is_slave[slave_ordered] = True
    indep_nodes = onp.where(~is_slave)[0]
    reduced_node_index = -onp.ones(num_nodes, dtype=onp.int64)
    reduced_node_index[indep_nodes] = onp.arange(len(indep_nodes))

    master_of_slave = {s: int(m) for m, s in zip(master_nodes, slave_ordered)}

    N = num_nodes * vec
    M = len(indep_nodes) * vec

    I, J, V = [], [], []
    for node in range(num_nodes):
        if is_slave[node]:
            m = master_of_slave[node]
            rm = reduced_node_index[m]
            assert rm >= 0, "Master node was eliminated; nested pairing not supported."
            for a in range(vec):
                row = node * vec + a
                for b in range(vec):
                    if R[a, b] != 0.0:
                        I.append(row)
                        J.append(int(rm * vec + b))
                        V.append(float(R[a, b]))
        else:
            rn = reduced_node_index[node]
            for a in range(vec):
                I.append(node * vec + a)
                J.append(int(rn * vec + a))
                V.append(1.0)

    indices = np.stack([np.array(I), np.array(J)], axis=1)
    values = np.array(V)
    return BCOO((values, indices), shape=(N, M))


def periodic_bc_3D(
    unitcell: UnitCell, vec: int = 1, dim: int = 3
) -> List[PeriodicPairing]:
    """Generate periodic boundary condition pairings for a 3D unit cell.

    Creates a complete set of periodic pairings for all faces, edges, and corners of a
    3D unit cell. This ensures full periodicity where opposite boundaries are constrained
    to have compatible displacements, essential for RVE-based homogenization.

    The function systematically pairs:
    - Opposite faces (6 face pairs for 3D)
    - Corresponding edges (12 edge pairs for 3D)
    - Corresponding corners (7 corner pairs for 3D, excluding origin)

    Args:
        unitcell (UnitCell): The unit cell object providing boundary identification
            functions and geometric mapping capabilities.
        vec (int): Number of degrees of freedom per node. Defaults to 1.
        dim (int): Spatial dimension of the problem. Defaults to 3.

    Returns:
        List[PeriodicPairing]: Complete list of periodic pairings ordered as:
            1. Corner pairings (excluding origin as master)
            2. Edge pairings (excluding corners)
            3. Face pairings (excluding edges and corners)

    Example:
        >>> unit_cell = UnitCell()
        >>> ...
        >>> pairings = periodic_bc_3D(unit_cell, vec=3)  # 3D elasticity
        >>> print(f"Total pairings: {len(pairings)}")
        >>> # Should be: 7 corners + 12 edges + 6 faces = 25 per DoF component

    Note:
        - The origin corner serves as the master for all other corners
        - Edge and face exclusions prevent double-counting of constraints
        - Each geometric pairing is replicated for each DoF component
    """

    L = unitcell.ub - unitcell.lb

    face_pairs = []
    for axis in range(dim):
        master_fn = unitcell.face_function(axis, 0, excluding_edge=True)
        slave_fn = unitcell.face_function(axis, L[axis], excluding_edge=True)
        for i in range(vec):
            face_pairs.append(
                PeriodicPairing(
                    master_fn, slave_fn, unitcell.mapping(master_fn, slave_fn), i
                )
            )

    edge_pairs = []
    for axes in [[1, 2], [0, 2], [0, 1]]:
        for values in [[L[axes[0]], 0], [L[axes[0]], L[axes[1]]], [0, L[axes[1]]]]:
            master_fn = unitcell.edge_function(axes, [0, 0], excluding_corner=True)
            slave_fn = unitcell.edge_function(axes, values, excluding_corner=True)
            for i in range(vec):
                edge_pairs.append(
                    PeriodicPairing(
                        master_fn, slave_fn, unitcell.mapping(master_fn, slave_fn), i
                    )
                )

    corner_origin = unitcell.lb
    corner_pairs = []
    for corner in itertools.product(
        *[[corner_origin[i], corner_origin[i] + L[i]] for i in range(dim)]
    ):
        if np.allclose(np.array(corner), corner_origin):
            continue
        master_fn = unitcell.corner_function(corner_origin)
        slave_fn = unitcell.corner_function(corner)
        for i in range(vec):
            corner_pairs.append(
                PeriodicPairing(
                    master_fn, slave_fn, unitcell.mapping(master_fn, slave_fn), i
                )
            )
    return corner_pairs + edge_pairs + face_pairs


def periodic_bc_2D(
    unitcell: UnitCell, vec: int = 1, dim: int = 2
) -> List[PeriodicPairing]:
    """Generate periodic boundary condition pairings for a 2D unit cell.

    Creates a complete set of periodic pairings for all edges and corners of a
    2D unit cell. This ensures full periodicity where opposite boundaries are
    constrained to have compatible displacements.

    The function systematically pairs:
    - Opposite edges (2 edge pairs, excluding corners)
    - Corresponding corners (3 corner pairs, excluding origin)

    Args:
        unitcell (UnitCell): The unit cell object providing boundary identification
            functions and geometric mapping capabilities.
        vec (int): Number of degrees of freedom per node. Defaults to 1.
        dim (int): Spatial dimension of the problem. Defaults to 2.

    Returns:
        List[PeriodicPairing]: Complete list of periodic pairings ordered as:
            1. Corner pairings (excluding origin as master)
            2. Edge pairings (excluding corners)
    """

    L = unitcell.ub - unitcell.lb

    # Edge pairs: pair opposite edges, excluding corners
    edge_pairs = []
    for axis in range(dim):
        master_fn = unitcell.face_function(axis, unitcell.lb[axis],
                                           excluding_corner=True)
        slave_fn = unitcell.face_function(axis, unitcell.lb[axis] + L[axis],
                                          excluding_corner=True)
        for i in range(vec):
            edge_pairs.append(
                PeriodicPairing(
                    master_fn, slave_fn,
                    unitcell.mapping(master_fn, slave_fn), i
                )
            )

    # Corner pairs: origin to all other corners
    corner_origin = unitcell.lb
    corner_pairs = []
    for corner in itertools.product(
        *[[corner_origin[i], corner_origin[i] + L[i]] for i in range(dim)]
    ):
        if np.allclose(np.array(corner), corner_origin):
            continue
        master_fn = unitcell.corner_function(corner_origin)
        slave_fn = unitcell.corner_function(corner)
        for i in range(vec):
            corner_pairs.append(
                PeriodicPairing(
                    master_fn, slave_fn,
                    unitcell.mapping(master_fn, slave_fn), i
                )
            )

    return corner_pairs + edge_pairs
