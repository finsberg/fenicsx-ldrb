"""The fiber methods on hexahedral meshes (cardiac-geometriesx ``cell_type="hexahedron"``):
orthonormal systems in every fiber space, the exact slab solution, order 2, Doste on the UKB atlas
and the CLI."""

from mpi4py import MPI

import io4dolfinx
import numpy as np
import pytest

import cardiac_geometries
import ldrb
import ldrb.cli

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


@pytest.mark.mpi
@pytest.mark.parametrize("fiber_space", ["P_1", "P_2"])
def test_hex_doste_orthonormal(hex_ukb, fiber_space):
    geo = hex_ukb
    assert geo.mesh.topology.cell_name() == "hexahedron"
    system = ldrb.dolfinx_doste(geo.mesh, geo.ffun, doste_markers(geo), fiber_space=fiber_space)
    assert_orthonormal_fiber_system(system, atol=1e-8)
    f0, s0, n0 = (owned_vectors(f) for f in (system.f0, system.s0, system.n0))
    assert np.allclose(n0, np.cross(f0, s0))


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
