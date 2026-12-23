"""The test helper `hexsplit`: a hexahedral mesh split into conforming tetrahedra (24 per cell)
on the same domain, and P1 values at the geometry nodes."""

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import ufl
from hexsplit import angles, p1_values_at_nodes, split_hexahedra

comm = MPI.COMM_WORLD
serial_only = pytest.mark.skipif(
    comm.size > 1, reason="the split builds the global mesh on one rank"
)


def unit_cube():
    mesh = dolfinx.mesh.create_unit_cube(comm, 2, 2, 2, cell_type=dolfinx.mesh.CellType.hexahedron)
    mesh.topology.create_connectivity(2, 3)
    left = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[0], 0))
    right = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[0], 1))
    facets = np.concatenate([left, right])
    values = np.concatenate([np.full(len(left), 1), np.full(len(right), 2)]).astype(np.int32)
    order = np.argsort(facets)
    return mesh, dolfinx.mesh.meshtags(mesh, 2, facets[order], values[order])


def assemble(form) -> float:
    return comm.allreduce(dolfinx.fem.assemble_scalar(dolfinx.fem.form(form)), op=MPI.SUM)


@serial_only
def test_split_unit_cube():
    mesh, ffun = unit_cube()
    tet, tet_ffun, nodes = split_hexahedra(mesh, ffun)
    assert tet.topology.cell_name() == "tetrahedron"
    assert tet.topology.index_map(3).size_global == 8 * 24
    assert np.isclose(assemble(1 * ufl.dx(domain=tet)), 1.0, atol=1e-12)
    ds = ufl.Measure("ds", domain=tet, subdomain_data=tet_ffun)
    for tag in (1, 2):
        assert np.isclose(assemble(1 * ds(tag)), 1.0, atol=1e-12)
        assert np.sum(tet_ffun.values == tag) == 4 * np.sum(ffun.values == tag)
    assert np.array_equal(tet.geometry.x[nodes], mesh.geometry.x)


@serial_only
def test_p1_values_at_nodes_linear():
    mesh, ffun = unit_cube()
    tet, _, nodes = split_hexahedra(mesh, ffun)
    for m in (mesh, tet):
        x = m.geometry.x
        u = dolfinx.fem.Function(dolfinx.fem.functionspace(m, ("Lagrange", 1)))
        u.interpolate(lambda p: p[0] + 2 * p[1] + 3 * p[2])
        assert np.allclose(
            p1_values_at_nodes(u)[:, 0], x[:, 0] + 2 * x[:, 1] + 3 * x[:, 2], atol=1e-12
        )
        v = dolfinx.fem.Function(dolfinx.fem.functionspace(m, ("Lagrange", 1, (3,))))
        v.interpolate(lambda p: p)
        assert np.allclose(p1_values_at_nodes(v), x, atol=1e-12)
    hu = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)))
    tu = dolfinx.fem.Function(dolfinx.fem.functionspace(tet, ("Lagrange", 1)))
    for f in (hu, tu):
        f.interpolate(lambda p: np.sin(p[0]) + p[1] * p[2])
    assert np.allclose(p1_values_at_nodes(hu), p1_values_at_nodes(tu)[nodes], atol=1e-12)


@serial_only
def test_split_refuses_order_2(tmp_path):
    import cardiac_geometries

    geo = cardiac_geometries.mesh.lv_ellipsoid(
        outdir=tmp_path, comm=comm, order=2, cell_type="hexahedron"
    )
    with pytest.raises(ValueError, match="order 1"):
        split_hexahedra(geo.mesh, geo.ffun)


def test_angles_sign_free():
    v = np.array([[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(angles(v, -v), 0.0)
    assert np.allclose(angles(np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]])), 90.0)
