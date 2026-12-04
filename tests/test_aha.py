import inspect
import re
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest
from integration_reference import load

import cardiac_geometries
import ldrb

comm = MPI.COMM_WORLD


@pytest.mark.skipif(comm.size > 1, reason="Test only for single process")
def test_aha_biv_clipped(tmp_path: Path):
    mode = -1
    std = 0
    geodir = comm.bcast(tmp_path / "out", root=0)

    char_length = 10.0
    geo = cardiac_geometries.mesh.ukb(
        outdir=geodir,
        comm=comm,
        mode=mode,
        std=std,
        case="ED",
        create_fibers=False,
        char_length_max=char_length,
        char_length_min=char_length,
        clipped=True,
    )
    with pytest.warns(DeprecationWarning):
        aha = ldrb.aha.gernerate_aha_biv(
            mesh=geo.mesh,
            ffun=geo.ffun,
            markers=ldrb.ldrb.transform_markers(geo.markers),
            function_space="DG_0",
            base_max=0.748,
            mid_base=0.71,
            apex_mid=0.65,
        )

    assert set(np.hstack(comm.allgather(aha.x.array))) == {0, 1, 2, 3, 4, 5, 6}


def test_aha_biv_full(tmp_path: Path):
    comm = MPI.COMM_WORLD

    mode = -1
    std = 0
    geodir = comm.bcast(tmp_path / "out", root=0)

    char_length = 10.0
    geo = cardiac_geometries.mesh.ukb(
        outdir=geodir,
        comm=comm,
        mode=mode,
        std=std,
        case="ED",
        create_fibers=False,
        char_length_max=char_length,
        char_length_min=char_length,
        clipped=False,
    )
    with pytest.warns(DeprecationWarning):
        aha = ldrb.aha.gernerate_aha_biv(
            mesh=geo.mesh,
            ffun=geo.ffun,
            markers=ldrb.ldrb.transform_markers(geo.markers),
            function_space="DG_0",
            base_max=0.748,
            mid_base=0.71,
            apex_mid=0.65,
        )

    assert set(np.hstack(comm.allgather(aha.x.array))) == {0, 1, 2, 3, 4, 5, 6}


@pytest.mark.mpi
@pytest.mark.parametrize("case", ["test_aha_args", "defaults"])
def test_gernerate_aha_biv_warns_and_matches_release(case):
    """Deprecated, and equal to the released function (serial values, by original cell index),
    also on 2 ranks (`mpirun -n 2 python -m pytest -m mpi`)."""
    r = load("ukb_biv_clipped_10", comm)
    kwargs = r.params[f"ldrb_aha_{case}_kwargs"]
    message = (
        "ldrb.aha.gernerate_aha_biv is deprecated and will be removed in the next major release; "
        "use cardiac_coordinates.aha.ldrb_aha"
    )
    with pytest.warns(DeprecationWarning, match=re.escape(message)):
        f = ldrb.aha.gernerate_aha_biv(r.mesh, r.ffun, r.params["ldrb_markers"], **kwargs)
    n = r.mesh.topology.index_map(r.mesh.topology.dim).size_local
    assert np.array_equal(f.x.array[:n], r.cell_values(f"ldrb_aha_{case}"))


def test_gernerate_aha_biv_signature():
    recorded = load("ukb_biv_clipped_10", comm).signatures["ldrb.aha.gernerate_aha_biv"]
    assert str(inspect.signature(ldrb.aha.gernerate_aha_biv)) == recorded


def _numpy_markers(markers):
    """The markers with every integer a numpy integer."""
    return {k: tuple(np.int32(v) for v in values) for k, values in markers.items()}


@pytest.mark.mpi
@pytest.mark.parametrize("form", ["cardiac-geometriesx names", "numpy integers", "ldrb scalars"])
def test_gernerate_aha_biv_accepts_the_markers_of_the_release(form):
    """Like 0.5.0, the wrapper converts the markers with `transform_markers(process_markers(..))`:
    cardiac-geometriesx names (``LV_ENDO``: (tag, dim), ...), numpy integers, and single
    integers all give the released result; also on 2 ranks."""
    r = load("ukb_biv_clipped_10", comm)
    if form == "cardiac-geometriesx names":
        markers = r.markers
        assert "LV_ENDO" in markers
    elif form == "numpy integers":
        markers = _numpy_markers(r.markers)
    else:
        markers = {k: np.int64(v[0]) for k, v in r.params["ldrb_markers"].items()}
    kwargs = r.params["ldrb_aha_defaults_kwargs"]
    with pytest.warns(DeprecationWarning):
        f = ldrb.aha.gernerate_aha_biv(r.mesh, r.ffun, markers, **kwargs)
    n = r.mesh.topology.index_map(r.mesh.topology.dim).size_local
    assert np.array_equal(f.x.array[:n], r.cell_values("ldrb_aha_defaults"))


@pytest.mark.mpi
def test_gernerate_aha_biv_default_markers():
    """``markers=None`` means fenicsx-ldrb's default markers (base 10, rv 20, lv 30, epi 40), as
    in 0.5.0: the reference mesh with its facets retagged so gives the released result."""
    import dolfinx

    r = load("ukb_biv_clipped_10", comm)
    ours = ldrb.utils.default_markers()
    retag = {r.params["ldrb_markers"][name][0]: ours[name][0] for name in ours}
    values = np.array([retag.get(int(v), 0) for v in r.ffun.values], dtype=np.int32)
    ffun = dolfinx.mesh.meshtags(r.mesh, r.ffun.dim, r.ffun.indices, values)
    kwargs = r.params["ldrb_aha_defaults_kwargs"]
    with pytest.warns(DeprecationWarning):
        f = ldrb.aha.gernerate_aha_biv(r.mesh, ffun, None, **kwargs)
    n = r.mesh.topology.index_map(r.mesh.topology.dim).size_local
    assert np.array_equal(f.x.array[:n], r.cell_values("ldrb_aha_defaults"))


def test_gernerate_aha_biv_requires_ffun():
    r = load("ukb_biv_clipped_10", comm)
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="ffun must be provided"):
        ldrb.aha.gernerate_aha_biv(r.mesh, None, r.markers)
