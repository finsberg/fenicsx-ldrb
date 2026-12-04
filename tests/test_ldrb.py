import math

from mpi4py import MPI

import dolfinx
import numpy as np
import pytest
import scifem
import ufl
from cardiac_coordinates import fiber_laplace

import cardiac_geometries
import ldrb

tol = 1e-12


@pytest.fixture(scope="session", params=["marker_is_int", "marker_is_list"])
def lv_geometry_markers(request, tmpdir_factory):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp("lv"), root=0)
    geo = cardiac_geometries.mesh.lv_ellipsoid(outdir=outdir, comm=comm)
    if request.param == "marker_is_int":
        markers = {
            "base": geo.markers["BASE"][0],
            "epi": geo.markers["EPI"][0],
            "lv": geo.markers["ENDO"][0],
        }
    else:
        markers = {
            "base": [geo.markers["BASE"][0]],
            "epi": [geo.markers["EPI"][0]],
            "lv": [geo.markers["ENDO"][0]],
        }

    geo.markers.update(markers)
    return geo


@pytest.fixture(scope="session")
def lv_geometry(tmpdir_factory):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp("lv"), root=0)
    geo = cardiac_geometries.mesh.lv_ellipsoid(outdir=outdir, comm=comm)
    geo.markers.update(
        {
            "base": [geo.markers["BASE"][0]],
            "epi": [geo.markers["EPI"][0]],
            "lv": [geo.markers["ENDO"][0]],
        }
    )

    return geo


@pytest.fixture(scope="session")
def biv_geometry(tmpdir_factory):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp("biv"), root=0)
    geo = cardiac_geometries.mesh.biv_ellipsoid(outdir=outdir)
    return geo


def norm(v):
    return np.linalg.norm(v)


def owned_vectors(f):
    n = f.function_space.dofmap.index_map.size_local
    return f.x.array[: 3 * n].reshape(-1, 3)


def assert_orthonormal_fiber_system(system, atol=1e-10):
    f0, s0, n0 = (owned_vectors(f) for f in (system.f0, system.s0, system.n0))
    for v in (f0, s0, n0):
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=atol, rtol=0)
    for u, v in ((f0, s0), (f0, n0), (s0, n0)):
        assert np.allclose(np.sum(u * v, axis=1), 0.0, atol=atol, rtol=0)


def test_scalar_laplacians():
    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_cube(comm, nx=2, ny=2, nz=2)
    endo_facets = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[0], 0.0))
    epi_facets = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[0], 1.0))
    base_facets = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[1], 0.0))
    endo_marker = 10
    epi_marker = 20
    base_marker = 30
    tags = dolfinx.mesh.meshtags(
        mesh,
        2,
        np.hstack([endo_facets, epi_facets, base_facets]),
        np.hstack(
            [
                np.full_like(endo_facets, endo_marker),
                np.full_like(epi_facets, epi_marker),
                np.full_like(base_facets, base_marker),
            ],
            dtype=np.int32,
        ),
    )

    solutions = fiber_laplace.bayer_laplacians(
        mesh=mesh,
        ffun=tags,
        markers=dict(lv=[endo_marker], epi=[epi_marker], base=[base_marker]),
    )
    assert len(solutions) == 3
    # Check apex to base - apex will be located at (1, 1, 1)
    assert np.isclose(scifem.evaluate_function(solutions["apex"], np.array([[1.0, 1.0, 1.0]])), 0.0)
    assert np.isclose(scifem.evaluate_function(solutions["apex"], np.array([[0.0, 0.0, 0.0]])), 1.0)

    # Check LV
    assert np.isclose(scifem.evaluate_function(solutions["lv"], np.array([[0.0, 0.0, 0.0]])), 1.0)
    assert np.isclose(scifem.evaluate_function(solutions["lv"], np.array([[0.5, 0.5, 0.5]])), 0.5)
    assert np.isclose(scifem.evaluate_function(solutions["lv"], np.array([[0.5, 0.1, 0.1]])), 0.5)
    assert np.isclose(scifem.evaluate_function(solutions["lv"], np.array([[1.0, 1.0, 1.0]])), 0.0)

    # Check EPI (which should be opposite of LV)
    assert np.isclose(scifem.evaluate_function(solutions["epi"], np.array([[0.0, 0.0, 0.0]])), 0.0)
    assert np.isclose(scifem.evaluate_function(solutions["epi"], np.array([[0.5, 0.5, 0.5]])), 0.5)
    assert np.isclose(scifem.evaluate_function(solutions["epi"], np.array([[0.5, 0.1, 0.1]])), 0.5)
    assert np.isclose(scifem.evaluate_function(solutions["epi"], np.array([[1.0, 1.0, 1.0]])), 1.0)


def test_apex_to_base(lv_geometry):
    apex = fiber_laplace.apex_to_base(
        lv_geometry.mesh, lv_geometry.ffun, lv_geometry.markers["base"]
    )
    assert np.isclose(lv_geometry.mesh.comm.allreduce(apex.x.array.max(), op=MPI.MAX), 1.0)
    assert np.isclose(lv_geometry.mesh.comm.allreduce(apex.x.array.min(), op=MPI.MIN), 0.0)

    # Base is located at x=5.0
    x_base = np.array([[5.0, 8.0, 0.0]])
    # Value at base should be 1.0
    assert np.isclose(scifem.evaluate_function(apex, x_base), 1.0)

    # Apex is located at x=-20.0
    x_apex = np.array([[-20.0, 0.0, 0.0]])
    # Value at apex should be 0.0
    assert np.isclose(scifem.evaluate_function(apex, x_apex), 0.0)


@pytest.mark.parametrize("fiber_space", ["P_1", "P_2", "dP_0", "dP_1", "Q_1", "Q_2"])
def test_lv_regression(lv_geometry, fiber_space):
    system = ldrb.dolfinx_ldrb(
        mesh=lv_geometry.mesh,
        ffun=lv_geometry.ffun,
        markers=lv_geometry.markers,
        fiber_space=fiber_space,
    )
    assert_orthonormal_fiber_system(system)


@pytest.mark.parametrize(
    "fiber_space",
    [
        "P_1",
        "P_2",
        "dP_0",
        "dP_1",
        "Q_1",
        "Q_2",
    ],
)
def test_biv_regression(biv_geometry, fiber_space):
    system = ldrb.dolfinx_ldrb(
        mesh=biv_geometry.mesh,
        ffun=biv_geometry.ffun,
        markers=biv_geometry.markers,
        fiber_space=fiber_space,
    )
    assert_orthonormal_fiber_system(system)


def degree(f: dolfinx.fem.Function) -> int:
    return f.function_space.element.basix_element.degree


@pytest.fixture(scope="session", params=[2, 3])
def lv_geometry_higher_order(request, tmpdir_factory):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp(f"lv_order{request.param}"), root=0)
    geo = cardiac_geometries.mesh.lv_ellipsoid(
        outdir=outdir, comm=comm, psize_ref=6.0, order=request.param
    )
    geo.markers.update(
        {
            "base": [geo.markers["BASE"][0]],
            "epi": [geo.markers["EPI"][0]],
            "lv": [geo.markers["ENDO"][0]],
        }
    )
    return geo


def test_apex_to_base_higher_order(lv_geometry_higher_order):
    geo = lv_geometry_higher_order
    apex = fiber_laplace.apex_to_base(geo.mesh, geo.ffun, geo.markers["base"])
    assert degree(apex) == geo.mesh.ufl_domain().ufl_coordinate_element().degree
    assert np.isclose(geo.mesh.comm.allreduce(apex.x.array.max(), op=MPI.MAX), 1.0)
    assert np.isclose(geo.mesh.comm.allreduce(apex.x.array.min(), op=MPI.MIN), 0.0)
    assert np.isclose(scifem.evaluate_function(apex, np.array([[5.0, 8.0, 0.0]])), 1.0)
    assert np.isclose(scifem.evaluate_function(apex, np.array([[-20.0, 0.0, 0.0]])), 0.0)


def test_scalar_laplacians_are_as_accurate_as_the_geometry(tmp_path):
    # In a spherical shell cut through the centre the transmural solution is
    # u = (1 / r - 1 / R_epi) / (1 / R_endo - 1 / R_epi)
    comm = MPI.COMM_WORLD
    errors = []
    for order in [1, 2, 3]:
        geo = cardiac_geometries.mesh.lv_ellipsoid(
            outdir=comm.bcast(tmp_path / f"order{order}", root=0),
            comm=comm,
            r_short_endo=7.0,
            r_long_endo=7.0,
            r_short_epi=10.0,
            r_long_epi=10.0,
            mu_base_endo=-math.pi / 2,
            mu_base_epi=-math.pi / 2,
            order=order,
        )
        m = geo.markers
        solutions = fiber_laplace.bayer_laplacians(
            mesh=geo.mesh,
            ffun=geo.ffun,
            markers={"lv": [m["ENDO"][0]], "epi": [m["EPI"][0]], "base": [m["BASE"][0]]},
        )
        assert all(degree(f) == order for f in solutions.values())
        x = ufl.SpatialCoordinate(geo.mesh)
        exact = (1 / ufl.sqrt(ufl.dot(x, x)) - 1 / 10) / (1 / 7 - 1 / 10)
        error = dolfinx.fem.assemble_scalar(
            dolfinx.fem.form((solutions["lv"] - exact) ** 2 * ufl.dx)
        )
        errors.append(math.sqrt(comm.allreduce(error)))
    assert errors[1] < errors[0] / 5
    assert errors[2] < errors[1] / 5


@pytest.mark.parametrize("fiber_space", ["P_1", "P_2"])
def test_biv_higher_order(tmpdir_factory, fiber_space):
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp("biv_order2"), root=0)
    geo = cardiac_geometries.mesh.biv_ellipsoid(outdir=outdir, comm=comm, order=2)
    system = ldrb.dolfinx_ldrb(
        mesh=geo.mesh, ffun=geo.ffun, markers=geo.markers, fiber_space=fiber_space
    )
    assert degree(system.lv) == 2
    n = system.f0.function_space.dofmap.index_map.size_local
    f0 = system.f0.x.array[: 3 * n].reshape(-1, 3)
    s0 = system.s0.x.array[: 3 * n].reshape(-1, 3)
    assert np.allclose(np.linalg.norm(f0, axis=1), 1)
    assert np.allclose(np.linalg.norm(s0, axis=1), 1)
    assert np.allclose(np.sum(f0 * s0, axis=1), 0)


@pytest.fixture(scope="session")
def slab_geometry(tmpdir_factory):
    """A 20 x 7 x 3 slab: endo at y = 0, epi at y = 7, apex face z = 0, base face z = 3."""
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp("slab"), root=0)
    geo = cardiac_geometries.mesh.slab(outdir=outdir, comm=comm, create_fibers=False)
    geo.markers.update(
        {
            "lv": [geo.markers["Y0"][0]],
            "epi": [geo.markers["Y1"][0]],
            "base": [geo.markers["Z1"][0]],
            "apex": [geo.markers["Z0"][0]],
        }
    )
    return geo


def test_apex_to_base_with_apex_surface(slab_geometry):
    geo = slab_geometry
    apex = fiber_laplace.apex_to_base(
        geo.mesh, geo.ffun, geo.markers["base"], apex_markers=geo.markers["apex"]
    )
    z = apex.function_space.tabulate_dof_coordinates()[:, 2]
    # Dirichlet 0 on the whole apex face and 1 on the base face: the exact solution is z / 3
    assert np.allclose(apex.x.array, z / 3.0, atol=1e-10)


def test_slab_with_apex_surface_matches_bayer_closed_form(slab_geometry):
    geo = slab_geometry
    alpha_endo, alpha_epi = 30.0, -30.0
    markers = {k: geo.markers[k] for k in ("lv", "epi", "base", "apex")}
    system = ldrb.dolfinx_ldrb(
        mesh=geo.mesh,
        ffun=geo.ffun,
        markers=markers,
        alpha_endo_lv=alpha_endo,
        alpha_epi_lv=alpha_epi,
        beta_endo_lv=0.0,
        beta_epi_lv=0.0,
    )
    assert_orthonormal_fiber_system(system)

    # Exact LDRB inputs on the slab: phi_epi = y / 7, apicobasal e1 = +z, transmural e2 = +y,
    # circumferential e0 = e1 x e2 = -x. Without an RV, Algorithm 1 of Bayer et al. (2012) gives
    # F = bislerp(Q_lv(alpha_endo), Q_epi(alpha_w(t)), t), a rotation about e2 by
    # alpha(t) = alpha_endo + t * (alpha_w(t) - alpha_endo),
    # with alpha_w(t) = alpha_endo (1 - t) + alpha_epi t.
    n = system.f0.function_space.dofmap.index_map.size_local
    x = system.f0.function_space.tabulate_dof_coordinates()[:n]
    t = x[:, 1] / 7.0
    alpha = np.radians(alpha_endo + t * (alpha_endo * (1 - t) + alpha_epi * t - alpha_endo))
    e0, e1 = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    expected = np.cos(alpha)[:, None] * e0 + np.sin(alpha)[:, None] * e1
    f0 = owned_vectors(system.f0)
    assert np.allclose(np.abs(np.sum(f0 * expected, axis=1)), 1.0, atol=1e-8)


@pytest.fixture(scope="session")
def cylinder_geometry(tmpdir_factory):
    """Open cylinder from r = 10 (endo) to r = 15 (epi).

    phi_epi = ln(r / 10) / ln(1.5), so grad phi_epi is parallel to e_r.
    """
    comm = MPI.COMM_WORLD
    outdir = comm.bcast(tmpdir_factory.mktemp("cylinder"), root=0)
    geo = cardiac_geometries.mesh.cylinder(outdir=outdir, char_length=2.5, comm=comm)
    geo.markers.update(
        {
            "lv": [geo.markers["INSIDE"][0]],
            "epi": [geo.markers["OUTSIDE"][0]],
            "base": [geo.markers["TOP"][0]],
            "apex": [geo.markers["BOTTOM"][0]],
        }
    )
    return geo


def test_transmural_gradient_is_projected(cylinder_geometry):
    # Interpolating the cell-wise gradient into a continuous space takes the value of one
    # arbitrary neighbouring cell at each node, which depends on the cell order and the MPI
    # partition (mean error about 5 degrees here). The L2 projection does not (about 1 degree).
    geo = cylinder_geometry
    markers = {k: geo.markers[k] for k in ("lv", "epi", "base", "apex")}
    system = ldrb.dolfinx_ldrb(mesh=geo.mesh, ffun=geo.ffun, markers=markers, fiber_space="P_1")
    g = owned_vectors(system.epi_gradient)
    n = len(g)
    x = system.epi_gradient.function_space.tabulate_dof_coordinates()[:n]
    e_r = np.c_[x[:, 0], x[:, 1], np.zeros(n)] / np.hypot(x[:, 0], x[:, 1])[:, None]
    cos = np.abs(np.sum(g * e_r, axis=1)) / np.linalg.norm(g, axis=1)
    angle = np.degrees(np.arccos(np.minimum(cos, 1.0)))
    comm = geo.mesh.comm
    mean = comm.allreduce(angle.sum(), op=MPI.SUM) / comm.allreduce(n, op=MPI.SUM)
    assert mean < 1.5


@pytest.mark.parametrize("fiber_space", ["Quadrature_2", "DG_1", "P_2"])
def test_gradient_is_projected_into_laplace_space(cylinder_geometry, fiber_space):
    # Inside the cells the gradient of the P1 Laplace solution is only cell-wise constant (about
    # 3-5 degrees off here), and projecting it into P_2 adds cost but no information. Evaluating
    # its L2 projection into P1 at the points of the fiber space is about 3 times as accurate.
    geo = cylinder_geometry
    markers = {k: geo.markers[k] for k in ("lv", "epi", "base", "apex")}
    system = ldrb.dolfinx_ldrb(
        mesh=geo.mesh, ffun=geo.ffun, markers=markers, fiber_space=fiber_space
    )
    grad = system.epi_gradient
    V = grad.function_space
    points = V.element.interpolation_points
    points = points() if callable(points) else points
    ncells = geo.mesh.topology.index_map(3).size_local
    cells = np.arange(ncells, dtype=np.int32)
    x = dolfinx.fem.Expression(ufl.SpatialCoordinate(geo.mesh), points).eval(geo.mesh, cells)
    g = dolfinx.fem.Expression(grad, points).eval(geo.mesh, cells)
    x, g = x.reshape(-1, 3), g.reshape(-1, 3)
    e_r = np.c_[x[:, 0], x[:, 1], np.zeros(len(x))] / np.hypot(x[:, 0], x[:, 1])[:, None]
    cos = np.abs(np.sum(g * e_r, axis=1)) / np.linalg.norm(g, axis=1)
    angle = np.degrees(np.arccos(np.minimum(cos, 1.0)))
    comm = geo.mesh.comm
    mean = comm.allreduce(angle.sum(), op=MPI.SUM) / comm.allreduce(len(angle), op=MPI.SUM)
    assert mean < 1.0  # 0.4.1: 1.5-4.6 degrees


def test_transform_markers_base_and_valves():
    # A patient BiV with a basal cap (BASE) and the four valves: the base is all of them
    markers = {
        "LV_ENDO": [1, 2],
        "RV_ENDO": [2, 2],
        "EPI": [3, 2],
        "BASE": [4, 2],
        "MV": [5, 2],
        "AV": [6, 2],
        "TV": [7, 2],
        "PV": [8, 2],
    }
    assert ldrb.ldrb.transform_markers(markers)["base"] == [4, 5, 6, 7, 8]


@pytest.mark.parametrize(
    "markers, base",
    [
        # UKB with outflow tracts: the valves only
        ({"LV_ENDO": [1, 2], "EPI": [3, 2], "MV": [5, 2], "AV": [6, 2]}, [5, 6]),
        # UKB clipped: BASE only
        ({"LV_ENDO": [1, 2], "EPI": [3, 2], "BASE": [4, 2]}, [4]),
    ],
)
def test_transform_markers_ukb_unchanged(markers, base):
    assert ldrb.ldrb.transform_markers(markers)["base"] == base
