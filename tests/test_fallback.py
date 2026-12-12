"""The fallback for cardiac-coordinates (``ldrb._fallback``): used when cardiac-coordinates is not
installed, and equal to cardiac-coordinates' functions when it is (run the ``mpi`` tests with
``mpirun -n 2 python -m pytest -m mpi tests/test_fallback.py``)."""

import subprocess
import sys
from pathlib import Path

from mpi4py import MPI

import numpy as np
import pytest
from integration_reference import load

from ldrb import _fallback

FIBERS = Path(__file__).parent / "data" / "fibers"

WITHOUT = """
import sys
sys.modules["cardiac_coordinates"] = None  # import cardiac_coordinates raises ImportError
import ldrb, ldrb.utils
assert ldrb.utils.fiber_laplace.__name__ == "ldrb._fallback", ldrb.utils.fiber_laplace
assert ldrb.utils.ldrb_aha.__module__ == "ldrb._fallback", ldrb.utils.ldrb_aha
assert ldrb.utils.FALLBACK
# the deprecation wrappers are silent: their replacements are in cardiac-coordinates
import warnings
import dolfinx
from mpi4py import MPI
warnings.simplefilter("error", DeprecationWarning)
ldrb.utils.laplace_space(dolfinx.mesh.create_unit_cube(MPI.COMM_SELF, 2, 2, 2))
"""


def test_without_cardiac_coordinates_the_fallback_is_used():
    if MPI.COMM_WORLD.size > 1:
        pytest.skip("a serial subprocess (it cannot initialise MPI inside mpirun)")
    subprocess.run([sys.executable, "-c", WITHOUT], check=True)


def test_with_cardiac_coordinates_it_is_used():
    pytest.importorskip("cardiac_coordinates")
    import ldrb.utils

    assert ldrb.utils.fiber_laplace.__name__ == "cardiac_coordinates.fiber_laplace"
    assert ldrb.utils.ldrb_aha.__module__ == "cardiac_coordinates.aha"


def _parameters(f):
    """Names, kinds and defaults (annotations are strings in one module and not the other)."""
    import inspect

    return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]


def test_same_names_and_signatures():
    fiber_laplace = pytest.importorskip("cardiac_coordinates.fiber_laplace")
    aha = pytest.importorskip("cardiac_coordinates.aha")
    for name in _fallback.__all__:
        new = aha.ldrb_aha if name == "ldrb_aha" else getattr(fiber_laplace, name)
        old = getattr(_fallback, name)
        if callable(new):
            assert _parameters(old) == _parameters(new), name
        else:
            assert old == new, name


def _same(a, b):
    """Bit for bit on one rank; on several ranks to 1e-12 (independent parallel solves are not
    bit-reproducible)."""
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            _same(a[k], b[k])
        return
    if hasattr(a, "x"):
        n = a.function_space.dofmap.index_map.size_local * a.function_space.dofmap.index_map_bs
        a, b = a.x.array[:n], b.x.array[:n]
    a, b = np.asarray(a), np.asarray(b)
    if MPI.COMM_WORLD.size == 1:
        assert np.array_equal(a, b)
    else:
        assert np.allclose(a, b, rtol=0, atol=1e-12)


@pytest.mark.mpi
def test_equal_to_cardiac_coordinates():
    fiber_laplace = pytest.importorskip("cardiac_coordinates.fiber_laplace")
    aha = pytest.importorskip("cardiac_coordinates.aha")
    ukb = load("ukb_biv_10", MPI.COMM_WORLD, FIBERS)
    mesh, ffun = ukb.mesh, ukb.ffun
    bayer, doste = ukb.params["ldrb_markers"], ukb.params["doste_markers"]

    def both(name, *args, **kwargs):
        _same(
            getattr(_fallback, name)(*args, **kwargs), getattr(fiber_laplace, name)(*args, **kwargs)
        )

    both("bayer_laplacians", mesh, ffun, bayer)
    apex_lv = fiber_laplace.find_apex(mesh, ffun, doste["lv"], doste["mv"])
    apex_rv = fiber_laplace.find_apex(mesh, ffun, doste["rv"], doste["tv"])
    both("find_apex", mesh, ffun, doste["lv"], doste["mv"])
    both("doste_laplacians", mesh, ffun, doste, apex_lv, apex_rv)
    both("endo_epi_laplace", mesh, ffun, bayer["lv"][0], bayer["epi"][0], "Quadrature_4")
    V = fiber_laplace.laplace_space(mesh)
    both("closest_dofs", V, apex_lv)
    _same(_fallback.ldrb_aha(mesh, ffun, bayer), aha.ldrb_aha(mesh, ffun, bayer))
