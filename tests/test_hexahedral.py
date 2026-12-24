"""The fiber methods on hexahedral meshes (cardiac-geometriesx ``cell_type="hexahedron"``):
orthonormal systems in every fiber space, the exact slab solution, order 2, Doste on the UKB atlas
and the CLI; and agreement with the same mesh split into tetrahedra (`hexsplit`), node by node."""

from mpi4py import MPI

import io4dolfinx
import numpy as np
import pytest
from hexsplit import angles, p1_values_at_nodes, split_hexahedra

import cardiac_geometries
import ldrb
import ldrb.cli
from ldrb.utils import fiber_laplace

HEX = {"cell_type": "hexahedron"}
comm = MPI.COMM_WORLD

try:
    import ukb.cli  # noqa: F401

    HAS_UKB = True
except ImportError:
    HAS_UKB = False

UKB_VALVES = ("MV", "AV", "TV", "PV")


def owned_vectors(f):
    n = f.function_space.dofmap.index_map.size_local
    return f.x.array[: 3 * n].reshape(-1, 3)


def assert_orthonormal_fiber_system(system, atol=1e-10):
    f0, s0, n0 = (owned_vectors(f) for f in (system.f0, system.s0, system.n0))
    for v in (f0, s0, n0):
        assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=atol, rtol=0)
    for u, v in ((f0, s0), (f0, n0), (s0, n0)):
        assert np.allclose(np.sum(u * v, axis=1), 0.0, atol=atol, rtol=0)


def degree(f) -> int:
    return f.function_space.element.basix_element.degree


def outdir(tmpdir_factory, name):
    return comm.bcast(tmpdir_factory.mktemp(name), root=0)


@pytest.fixture(scope="session")
def hex_lv(tmpdir_factory):
    geo = cardiac_geometries.mesh.lv_ellipsoid(
        outdir=outdir(tmpdir_factory, "hex_lv"), comm=comm, **HEX
    )
    geo.markers.update(
        {
            "base": [geo.markers["BASE"][0]],
            "epi": [geo.markers["EPI"][0]],
            "lv": [geo.markers["ENDO"][0]],
        }
    )
    return geo


@pytest.fixture(scope="session")
def hex_biv(tmpdir_factory):
    return cardiac_geometries.mesh.biv_ellipsoid(
        outdir=outdir(tmpdir_factory, "hex_biv"), comm=comm, **HEX
    )


@pytest.fixture(scope="session")
def hex_slab(tmpdir_factory):
    """A 20 x 7 x 3 slab: endo at y = 0, epi at y = 7, apex face z = 0, base face z = 3."""
    geo = cardiac_geometries.mesh.slab(
        outdir=outdir(tmpdir_factory, "hex_slab"), comm=comm, create_fibers=False, **HEX
    )
    geo.markers.update(
        {
            "lv": [geo.markers["Y0"][0]],
            "epi": [geo.markers["Y1"][0]],
            "base": [geo.markers["Z1"][0]],
            "apex": [geo.markers["Z0"][0]],
        }
    )
    return geo


@pytest.fixture(scope="session")
def hex_ukb(tmpdir_factory):
    if not HAS_UKB:
        pytest.skip("ukb-atlas is not installed")
    return cardiac_geometries.mesh.ukb(
        outdir(tmpdir_factory, "hex_ukb"), comm=comm, create_fibers=False, **HEX
    )


@pytest.fixture(scope="session")
def hex_ukb_order2(tmpdir_factory):
    if not HAS_UKB:
        pytest.skip("ukb-atlas is not installed")
    return cardiac_geometries.mesh.ukb(
        outdir(tmpdir_factory, "hex_ukb_order2"), comm=comm, create_fibers=False, order=2, **HEX
    )


def doste_markers(geo) -> dict[str, int]:
    m = {name: value[0] for name, value in geo.markers.items()}
    missing = [name for name in ("LV_ENDO", "RV_ENDO", "EPI", *UKB_VALVES) if name not in m]
    if missing:
        pytest.skip(f"The UKB hex mesh has no {', '.join(missing)} marker(s)")
    return {
        "lv": m["LV_ENDO"],
        "rv": m["RV_ENDO"],
        "epi": m["EPI"],
        **{valve.lower(): m[valve] for valve in UKB_VALVES},
    }


@pytest.mark.mpi
@pytest.mark.parametrize("fiber_space", ["P_1", "P_2", "dP_0", "dP_1", "Quadrature_2"])
@pytest.mark.parametrize("geometry", ["lv", "biv"])
def test_hex_ldrb_orthonormal(geometry, fiber_space, request):
    geo = request.getfixturevalue(f"hex_{geometry}")
    assert geo.mesh.topology.cell_name() == "hexahedron"
    system = ldrb.dolfinx_ldrb(
        mesh=geo.mesh, ffun=geo.ffun, markers=geo.markers, fiber_space=fiber_space
    )
    assert_orthonormal_fiber_system(system)


@pytest.mark.mpi
def test_hex_slab_matches_bayer_closed_form(hex_slab):
    geo = hex_slab
    assert geo.mesh.topology.cell_name() == "hexahedron"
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

    # As in test_ldrb.test_slab_with_apex_surface_matches_bayer_closed_form: phi_epi = y / 7,
    # e1 = +z, e2 = +y, e0 = -x, and the fiber is a rotation about e2 by alpha(t). Q1 represents
    # the linear Laplace solutions exactly, so the fibers are exact on hexahedra too.
    n = system.f0.function_space.dofmap.index_map.size_local
    x = system.f0.function_space.tabulate_dof_coordinates()[:n]
    t = x[:, 1] / 7.0
    alpha = np.radians(alpha_endo + t * (alpha_endo * (1 - t) + alpha_epi * t - alpha_endo))
    e0, e1 = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    expected = np.cos(alpha)[:, None] * e0 + np.sin(alpha)[:, None] * e1
    f0 = owned_vectors(system.f0)
    assert np.allclose(np.abs(np.sum(f0 * expected, axis=1)), 1.0, atol=1e-8)


@pytest.mark.mpi
@pytest.mark.parametrize("fiber_space", ["P_1", "P_2"])
def test_hex_biv_higher_order(tmpdir_factory, fiber_space):
    geo = cardiac_geometries.mesh.biv_ellipsoid(
        outdir=outdir(tmpdir_factory, "hex_biv_order2"), comm=comm, order=2, **HEX
    )
    assert geo.mesh.topology.cell_name() == "hexahedron"
    system = ldrb.dolfinx_ldrb(
        mesh=geo.mesh, ffun=geo.ffun, markers=geo.markers, fiber_space=fiber_space
    )
    assert degree(system.lv) == 2
    assert_orthonormal_fiber_system(system)


def assert_doste_system(geo, fiber_space):
    assert geo.mesh.topology.cell_name() == "hexahedron"
    system = ldrb.dolfinx_doste(geo.mesh, geo.ffun, doste_markers(geo), fiber_space=fiber_space)
    assert_orthonormal_fiber_system(system, atol=1e-8)
    f0, s0, n0 = (owned_vectors(f) for f in (system.f0, system.s0, system.n0))
    assert np.allclose(n0, np.cross(f0, s0))
    return system


@pytest.mark.mpi
@pytest.mark.parametrize("fiber_space", ["P_1", "P_2", "dP_0", "dP_1", "Quadrature_2"])
def test_hex_doste_orthonormal(hex_ukb, fiber_space):
    assert_doste_system(hex_ukb, fiber_space)


@pytest.mark.mpi
def test_hex_doste_higher_order(hex_ukb_order2):
    # One case: the order-2 solve takes about a minute; P_2 fibers cover a higher-order space too
    assert hex_ukb_order2.mesh.geometry.cmap.degree == 2
    system = assert_doste_system(hex_ukb_order2, "P_2")
    # The Laplace problems are solved in Lagrange of the geometry's degree
    assert degree(system.phi) == 2


@pytest.fixture(scope="session")
def hex_ukb_coordinates(hex_ukb):
    """Cobiveco coordinates of the hex UKB mesh with the Laplace solutions of both fiber methods
    (cardiac-coordinates >= 0.5.0 computes them on hexahedra)."""
    compute = pytest.importorskip("cardiac_coordinates").compute
    return compute(hex_ukb.mesh, hex_ukb.ffun, hex_ukb.markers, fiber_methods=("bayer", "doste"))


def fibers_from(method, geo, coordinates):
    if method == "doste":
        return ldrb.dolfinx_doste(geo.mesh, geo.ffun, doste_markers(geo), coordinates=coordinates)
    markers = bayer_markers("ukb", geo)
    return ldrb.dolfinx_ldrb(mesh=geo.mesh, ffun=geo.ffun, markers=markers, coordinates=coordinates)


@pytest.mark.mpi
@pytest.mark.filterwarnings("ignore:Optimization of lambda failed")
@pytest.mark.parametrize("method", ["ldrb", "doste"])
def test_hex_coordinates_argument(method, hex_ukb, hex_ukb_coordinates, monkeypatch):
    """The fibers from the coordinates are those of the fiber method's own Laplace solves."""
    expected = fibers_from(method, hex_ukb, None)

    def no_solve(*args, **kwargs):
        raise AssertionError("the Laplace problems are solved again")

    monkeypatch.setattr(fiber_laplace, "bayer_laplacians", no_solve)
    monkeypatch.setattr(fiber_laplace, "doste_laplacians", no_solve)
    system = fibers_from(method, hex_ukb, hex_ukb_coordinates)
    for vector in ("f0", "s0", "n0"):
        a, b = owned_vectors(getattr(system, vector)), owned_vectors(getattr(expected, vector))
        assert np.allclose(a, b, rtol=0, atol=1e-12), vector


@pytest.mark.mpi
@pytest.mark.parametrize("suffix", [".bp", ".h5"])
def test_cli_hex_io4dolfinx(tmp_path, suffix):
    geodir = comm.bcast(tmp_path / "biv", root=0)
    geo = cardiac_geometries.mesh.biv_ellipsoid(outdir=geodir, comm=comm, **HEX)
    mesh_file = geodir / f"mesh{suffix}"
    backend = ldrb.cli.IO4DOLFINX_BACKENDS[suffix]
    io4dolfinx.write_mesh(filename=mesh_file, mesh=geo.mesh, backend=backend)
    io4dolfinx.write_meshtags(
        filename=mesh_file,
        mesh=geo.mesh,
        meshtags=geo.ffun,
        meshtag_name="Facet tags",
        backend=backend,
    )
    out = comm.bcast(tmp_path / "out", root=0)
    ldrb.cli.main([str(mesh_file), "--markers-file", str(geodir / "markers.json"), "-o", str(out)])
    f0 = ldrb.io.load(comm, out / "microstructure.bp")["f0"]
    assert f0.function_space.mesh.topology.cell_name() == "hexahedron"
    values = owned_vectors(f0)
    assert np.allclose(np.linalg.norm(values, axis=1), 1.0)


serial_only = pytest.mark.skipif(
    comm.size > 1, reason="the split builds the global mesh on one rank"
)

# Bounds on the fiber angles (degrees) between the hex mesh and the same mesh split into tets, at
# the hex nodes: the 95th percentile and the share (%) of nodes above 45 degrees, for each of f0,
# s0 and n0 at the default mesh sizes. Measured (worst of f0, s0, n0; 2026-12-23): lv 14.45 and
# 1.15%, biv 11.17 and 0.49%, ukb (LDRB) 6.40 and 0.23%, ukb (Doste) 7.10 and 0.43%. The bounds are
# ceil(1.5 x the 95th percentile) and max(1%, 2 x the share); the BiV's are the design's 15 and 1%.
AGREEMENT_BOUNDS = {
    "lv": (22.0, 2.3),
    "biv": (15.0, 1.0),
    "ukb": (10.0, 1.0),
    "ukb-doste": (11.0, 1.0),
}
# Bound on the 95th percentile of |difference| of the Laplace solutions at the hex nodes (measured
# at most 0.032, the LV apex-to-base field)
LAPLACE_BOUND = 0.05


def bayer_markers(geometry, geo) -> dict[str, list[int]]:
    m = {name: value[0] for name, value in geo.markers.items()}
    if geometry == "lv":
        return {"lv": [m["ENDO"]], "epi": [m["EPI"]], "base": [m["BASE"]]}
    if geometry == "biv":
        return {"lv": [m["LV"]], "rv": [m["RV"]], "epi": [m["EPI"]], "base": [m["BASE"]]}
    return {
        "lv": [m["LV_ENDO"]],
        "rv": [m["RV_ENDO"]],
        "epi": [m["EPI"]],
        "base": [m[valve] for valve in UKB_VALVES],
    }


def assert_agrees(name, hex_system, tet_system, nodes):
    p95_bound, share_bound = AGREEMENT_BOUNDS[name]
    for field in ("f0", "s0", "n0"):
        a = p1_values_at_nodes(getattr(hex_system, field))
        b = p1_values_at_nodes(getattr(tet_system, field))[nodes]
        angle = angles(a, b)
        p95 = float(np.percentile(angle, 95))
        share = 100.0 * float(np.mean(angle > 45.0))
        print(f"{name} {field}: median {np.median(angle):.2f} p95 {p95:.2f} >45deg {share:.2f}%")
        assert p95 < p95_bound, f"{name} {field}: 95th percentile {p95:.2f} >= {p95_bound}"
        assert share < share_bound, f"{name} {field}: {share:.2f}% above 45 degrees"


@serial_only
@pytest.mark.parametrize("geometry", ["lv", "biv", "ukb"])
def test_hex_ldrb_agrees_with_tet_split(geometry, request):
    geo = request.getfixturevalue(f"hex_{geometry}")
    markers = bayer_markers(geometry, geo)
    tet, tet_ffun, nodes = split_hexahedra(geo.mesh, geo.ffun)
    hex_system = ldrb.dolfinx_ldrb(mesh=geo.mesh, ffun=geo.ffun, markers=markers)
    tet_system = ldrb.dolfinx_ldrb(mesh=tet, ffun=tet_ffun, markers=markers)
    assert_agrees(geometry, hex_system, tet_system, nodes)

    hex_phi = fiber_laplace.bayer_laplacians(geo.mesh, geo.ffun, markers)
    tet_phi = fiber_laplace.bayer_laplacians(tet, tet_ffun, markers)
    for key, phi in hex_phi.items():
        diff = np.abs(p1_values_at_nodes(phi) - p1_values_at_nodes(tet_phi[key])[nodes])
        p95 = float(np.percentile(diff, 95))
        print(f"{geometry} laplace {key}: p95 {p95:.4f} max {diff.max():.4f}")
        assert p95 < LAPLACE_BOUND, f"{geometry} {key}: 95th percentile {p95:.4f}"


@serial_only
def test_hex_doste_agrees_with_tet_split(hex_ukb):
    geo = hex_ukb
    markers = doste_markers(geo)
    tet, tet_ffun, nodes = split_hexahedra(geo.mesh, geo.ffun)
    hex_system = ldrb.dolfinx_doste(geo.mesh, geo.ffun, markers)
    tet_system = ldrb.dolfinx_doste(tet, tet_ffun, markers)
    assert_agrees("ukb-doste", hex_system, tet_system, nodes)
