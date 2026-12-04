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
