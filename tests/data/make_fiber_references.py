"""Reference fibers of the released fenicsx-ldrb, for ``tests/test_delegation.py``: the fibers
``f0, s0, n0`` of ``dolfinx_ldrb`` (default angles, ``fiber_space`` ``"P_1"`` and
``"Quadrature_4"``) and of ``dolfinx_doste`` (``"P_1"``) on the geometries of ``tests/test_ldrb.py``
(the LV and BiV ellipsoids of cardiac-geometriesx; the BiV with ``char_length=1.0``, a coarser
mesh than the tests', and the UKB mesh with ``P_1`` only, to keep the files under 5 MB) and
``tests/test_doste.py`` (the UKB biventricle, ``tests/data/integration/ukb_biv_10.npz``, made once
by cardiac-coordinates' ``tests/data/make_integration_references.py``).

The meshes of gmsh vary from run to run and the Laplace solves are moving to cardiac-coordinates,
so the new code is tested against these files. Run once, serially, with the released packages
(fenicsx-ldrb 0.5.0, cardiac-geometriesx 0.23.2; the worktree's ``src`` and cardiac-coordinates
must NOT be on the path)::

    python tests/data/make_fiber_references.py --scratch /tmp/claude-0/ldrb-refs

Files are written to ``tests/data/fibers/<name>.npz`` in the format read by
``tests/integration_reference.py``: the mesh in the order of the original input, the facet tags as
sorted vertex triples of original vertex indices, and ``expected__<name>`` arrays: P1 vectors by
original vertex index, ``Quadrature_4`` vectors by original cell index (cells, points, 3).
``meta`` is a JSON string with the markers, the versions and the signatures of the functions that
become deprecation wrappers.
"""

import argparse
import inspect
import json
from importlib.metadata import version
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np

HERE = Path(__file__).parent
OUT = HERE / "fibers"
SPACES = ("P_1", "Quadrature_4")


def mesh_arrays(mesh, ffun):
    """The mesh and facet tags in the order of the original input (serial)."""
    assert mesh.comm.size == 1
    inp = mesh.geometry.input_global_indices
    x = np.zeros_like(mesh.geometry.x)
    x[inp] = mesh.geometry.x
    cells = np.zeros(mesh.geometry.dofmaps[0].shape, dtype=np.int64)
    cells[mesh.topology.original_cell_index] = inp[mesh.geometry.dofmaps[0]]
    fdim = mesh.topology.dim - 1
    geo = dolfinx.mesh.entities_to_geometry(mesh, fdim, ffun.indices)
    facets = np.sort(inp[geo], axis=1).astype(np.int64)
    order = np.lexsort(facets.T[::-1])
    return dict(
        points=x,
        cells=cells,
        facets=facets[order],
        facet_values=ffun.values[order].astype(np.int32),
    )


def vector_data(f, space):
    """Vector function of ``dolfinx_ldrb``/``dolfinx_doste`` -> P1: (vertices, 3) by original
    vertex index; Quadrature: (cells, points, 3) by original cell index."""
    V = f.function_space
    mesh = V.mesh
    values = f.x.array.reshape(-1, 3)
    ncells = mesh.topology.index_map(mesh.topology.dim).size_local
    if space == "P_1":
        gdm = mesh.geometry.dofmaps[0]
        inp = mesh.geometry.input_global_indices
        out = np.full((mesh.geometry.x.shape[0], 3), np.nan)
        for c in range(ncells):
            out[inp[gdm[c]]] = values[V.dofmap.cell_dofs(c)]
        assert not np.isnan(out).any()
        return out
    first = values[V.dofmap.cell_dofs(0)]
    out = np.zeros((ncells, len(first), 3))
    out[mesh.topology.original_cell_index] = [values[V.dofmap.cell_dofs(c)] for c in range(ncells)]
    return out


def signatures():
    import ldrb.doste
    import ldrb.ldrb
    import ldrb.utils

    funcs = {
        "ldrb.ldrb.scalar_laplacians": ldrb.ldrb.scalar_laplacians,
        "ldrb.ldrb.apex_to_base": ldrb.ldrb.apex_to_base,
        "ldrb.doste.scalar_laplacians": ldrb.doste.scalar_laplacians,
        "ldrb.doste.find_apex": ldrb.doste.find_apex,
        "ldrb.utils.laplace_space": ldrb.utils.laplace_space,
        "ldrb.utils.closest_dofs": ldrb.utils.closest_dofs,
    }
    return {k: str(inspect.signature(f)) for k, f in sorted(funcs.items())}


def save(name, mesh, ffun, expected, markers, params):
    meta = dict(
        params=params
        | {
            "versions": {
                p: version(p) for p in ("fenicsx-ldrb", "cardiac-geometriesx", "ukb-atlas")
            }
            | {"dolfinx": dolfinx.__version__}
        },
        markers=markers,
        landmarks=None,
        signatures=signatures(),
    )
    arrays = mesh_arrays(mesh, ffun) | {f"expected__{k}": v for k, v in expected.items()}
    np.savez_compressed(OUT / f"{name}.npz", meta=np.array(json.dumps(meta)), **arrays)
    print(name, {k: v.shape for k, v in arrays.items()})


def fibers(mesh, ffun, markers, spaces=SPACES, doste=False):
    import ldrb

    out = {}
    for space in spaces:
        if doste:
            system = ldrb.dolfinx_doste(mesh, ffun, markers, fiber_space=space)
        else:
            system = ldrb.dolfinx_ldrb(mesh, space, ffun, markers)
        for key in ("f0", "s0", "n0"):
            out[f"{space}_{key}"] = vector_data(getattr(system, key), space)
    return out


def raw(markers):
    return {k: [int(v[0]), int(v[1])] for k, v in markers.items()}


def lv_ellipsoid(scratch):
    import cardiac_geometries as cg

    geo = cg.mesh.lv_ellipsoid(scratch / "lv_ellipsoid", create_fibers=False)
    m = {k: v[0] for k, v in geo.markers.items()}
    int_markers = {"base": m["BASE"], "epi": m["EPI"], "lv": m["ENDO"]}
    list_markers = {k: [v] for k, v in int_markers.items()}
    # the markers of cardiac-geometriesx as they are: (value, dimension)
    expected = fibers(geo.mesh, geo.ffun, geo.markers)
    # the three forms of markers give the same fibers
    for markers in (int_markers, list_markers):
        other = fibers(geo.mesh, geo.ffun, markers)
        assert all(np.array_equal(expected[k], other[k]) for k in expected)
    save(
        "lv_ellipsoid", geo.mesh, geo.ffun, expected, raw(geo.markers), {"geometry": "lv_ellipsoid"}
    )


def biv_ellipsoid(scratch):
    import cardiac_geometries as cg

    # coarser than the default (0.5), to keep the Quadrature_4 data of the three vectors small
    geo = cg.mesh.biv_ellipsoid(scratch / "biv_ellipsoid", char_length=1.0, create_fibers=False)
    expected = fibers(geo.mesh, geo.ffun, geo.markers)
    save("biv_ellipsoid", geo.mesh, geo.ffun, expected, raw(geo.markers), {"geometry": "biv"})


def ukb_biv(name="ukb_biv_10"):
    from integration_reference import load

    ref = load(name, MPI.COMM_SELF, HERE / "integration")
    p = ref.params
    # P_1 only: the Quadrature_4 data of this mesh would be 5 MB
    bayer = fibers(ref.mesh, ref.ffun, p["ldrb_markers"], spaces=("P_1",))
    doste = fibers(ref.mesh, ref.ffun, p["doste_markers"], spaces=("P_1",), doste=True)
    expected = {f"bayer_{k}": v for k, v in bayer.items()} | {
        f"doste_{k}": v for k, v in doste.items()
    }
    params = {"ldrb_markers": p["ldrb_markers"], "doste_markers": p["doste_markers"]}
    save(name, ref.mesh, ref.ffun, expected, {k: list(v) for k, v in ref.markers.items()}, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    assert MPI.COMM_WORLD.size == 1, "run serially"
    OUT.mkdir(exist_ok=True)
    import sys

    sys.path.insert(0, str(HERE.parent))
    lv_ellipsoid(args.scratch)
    biv_ellipsoid(args.scratch)
    ukb_biv()
