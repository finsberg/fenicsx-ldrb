"""Test helper: a hexahedral mesh split into conforming tetrahedra on the same domain.

Each hexahedron is split into 24 tetrahedra around a centre point, with a centre point on each of
its faces shared by the neighbouring cell, so the tetrahedral mesh is conforming whatever the
orientation of the cells. The hexahedral mesh's nodes are all nodes of the tetrahedral mesh, so
P1 functions on the two meshes can be compared node by node (`p1_values_at_nodes`). Serial only:
the split builds the global mesh on one rank.
"""

from __future__ import annotations

import basix.ufl
import dolfinx
import fenicsx_compat
import numpy as np

# The faces of a DOLFINx hexahedron (vertices numbered lexicographically), each in cyclic order
HEX_FACES = ((0, 1, 3, 2), (0, 1, 5, 4), (0, 2, 6, 4), (1, 3, 7, 5), (2, 3, 7, 6), (4, 5, 7, 6))
# A DOLFINx quadrilateral (lexicographic) in cyclic order
QUAD_CYCLE = (0, 1, 3, 2)


def split_hexahedra(
    mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags
) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, np.ndarray]:
    """The mesh split into 24 tetrahedra per hexahedron, its facet tags (each tagged quadrilateral
    as 4 tagged triangles) and, for each geometry node of `mesh` (in ``geometry.x`` order), the
    index of the same point in the tetrahedral mesh's ``geometry.x``."""
    if mesh.comm.size > 1:
        raise ValueError("split_hexahedra is serial only")
    if mesh.topology.cell_name() != "hexahedron":
        raise ValueError(f"Expected a hexahedral mesh, got {mesh.topology.cell_name()}")
    if mesh.geometry.cmap.degree != 1:
        raise ValueError(
            f"Only meshes of order 1 can be split, got order {mesh.geometry.cmap.degree}"
        )

    x = mesh.geometry.x
    cells = fenicsx_compat.dofmap(mesh)
    points: list[np.ndarray] = [x]
    count = len(x)
    face_centres: dict[tuple[int, ...], int] = {}

    def add_point(p: np.ndarray) -> int:
        nonlocal count
        points.append(p[None])
        count += 1
        return count - 1

    def face_centre(quad: list[int]) -> int:
        key = tuple(sorted(quad))
        if key not in face_centres:
            face_centres[key] = add_point(x[quad].mean(axis=0))
        return face_centres[key]

    tets: list[list[int]] = []
    for cell in cells:
        centre = add_point(x[cell].mean(axis=0))
        for face in HEX_FACES:
            quad = [int(cell[i]) for i in face]
            fc = face_centre(quad)
            tets.extend([quad[k], quad[(k + 1) % 4], fc, centre] for k in range(4))

    mesh.topology.create_connectivity(2, 3)
    quads = dolfinx.mesh.entities_to_geometry(mesh, 2, ffun.indices)
    triangles: list[list[int]] = []
    values: list[int] = []
    for quad, value in zip(quads, ffun.values):
        cycle = [int(quad[i]) for i in QUAD_CYCLE]
        fc = face_centres[tuple(sorted(cycle))]
        triangles.extend([cycle[k], cycle[(k + 1) % 4], fc] for k in range(4))
        values.extend([value] * 4)

    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(x.shape[1],))
    tet = dolfinx.mesh.create_mesh(
        mesh.comm, np.array(tets, dtype=np.int64), element, np.vstack(points)
    )

    # input point -> tet geometry node -> tet topology vertex
    node_of_input = np.empty(count, dtype=np.int64)
    node_of_input[tet.geometry.input_global_indices] = np.arange(count)
    tet.topology.create_connectivity(3, 0)
    c2v = tet.topology.connectivity(3, 0).array.reshape(-1, 4)
    vertex_of_node = np.empty(count, dtype=np.int32)
    vertex_of_node[fenicsx_compat.dofmap(tet).ravel()] = c2v.ravel()
    facet_vertices = vertex_of_node[node_of_input[np.array(triangles, dtype=np.int64)]]
    tet.topology.create_connectivity(2, 0)
    tet.topology.create_connectivity(2, 3)
    tet_ffun = dolfinx.mesh.meshtags_from_entities(
        tet,
        2,
        dolfinx.graph.adjacencylist(facet_vertices.astype(np.int32)),
        np.array(values, dtype=np.int32),
    )
    return tet, tet_ffun, node_of_input[: len(x)]


def p1_values_at_nodes(f: dolfinx.fem.Function) -> np.ndarray:
    """The values of a P1 function at the geometry nodes of its order-1 mesh, in ``geometry.x``
    order: shape (number of nodes, block size)."""
    V = f.function_space
    bs = V.dofmap.index_map_bs
    cell_dofs = V.dofmap.list
    cell_nodes = fenicsx_compat.dofmap(V.mesh)
    if cell_dofs.shape != cell_nodes.shape:
        raise ValueError("p1_values_at_nodes needs a P1 function on an order-1 mesh")
    dof_of_node = np.empty(len(V.mesh.geometry.x), dtype=np.int64)
    dof_of_node[cell_nodes.ravel()] = cell_dofs.ravel()
    return f.x.array.reshape(-1, bs)[dof_of_node]


def angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise angles in degrees between the unit vectors in `a` and `b`, ignoring their sign
    (a fiber direction has none)."""
    cos = np.abs(np.sum(a * b, axis=1))
    return np.degrees(np.arccos(np.minimum(cos, 1.0)))
