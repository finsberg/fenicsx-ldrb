"""The numbers in docs/hexahedral.md: LDRB fibers on hexahedral meshes against tetrahedral ones.

Run (serial) from the repository root::

    python docs/hexahedral_agreement.py

It prints markdown tables:

(a) the hexahedral LV and BiV ellipsoids of cardiac-geometriesx against the same meshes split
    into tetrahedra (24 per hexahedron, `tests/hexsplit.py`, so this script puts `tests/` on
    `sys.path`), compared node by node at two mesh sizes;
(b) hexahedral and tetrahedral ellipsoids against a fine tetrahedral one, at the nearest dof;
(c) the versions used.

LDRB uses alpha = +-60 degrees and beta = 0 with P_1 fibers. Angles ignore the sign of a fiber.
"""

from __future__ import annotations

import importlib.metadata
import sys
import tempfile
from pathlib import Path

from mpi4py import MPI

import dolfinx
import numpy as np
from scipy.spatial import cKDTree

import cardiac_geometries
import ldrb
from ldrb.utils import fiber_laplace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from hexsplit import angles, p1_values_at_nodes, split_hexahedra  # noqa: E402

comm = MPI.COMM_WORLD
GENERATORS = {
    "LV": cardiac_geometries.mesh.lv_ellipsoid,
    "BiV": cardiac_geometries.mesh.biv_ellipsoid,
}
SIZE = {"LV": "psize_ref", "BiV": "char_length"}


def markers(geo) -> dict[str, list[int]]:
    m = {name: value[0] for name, value in geo.markers.items()}
    if "ENDO" in m:
        return {"lv": [m["ENDO"]], "epi": [m["EPI"]], "base": [m["BASE"]]}
    return {"lv": [m["LV"]], "rv": [m["RV"]], "epi": [m["EPI"]], "base": [m["BASE"]]}


def fibers(mesh, ffun, marker_ids):
    return ldrb.dolfinx_ldrb(
        mesh=mesh,
        ffun=ffun,
        markers=marker_ids,
        alpha_endo_lv=60,
        alpha_epi_lv=-60,
        beta_endo_lv=0,
        beta_epi_lv=0,
    )


def build(name: str, folder: Path, size: float | None = None, **kwargs):
    if size is not None:
        kwargs[SIZE[name]] = size
    return GENERATORS[name](outdir=folder, comm=comm, create_fibers=False, **kwargs)


def cells(geo) -> int:
    return geo.mesh.topology.index_map(3).size_global


def same_domain(name: str, size: float, folder: Path) -> str:
    geo = build(name, folder, size, cell_type="hexahedron")
    ids = markers(geo)
    tet, tet_ffun, nodes = split_hexahedra(geo.mesh, geo.ffun)
    angle = angles(
        p1_values_at_nodes(fibers(geo.mesh, geo.ffun, ids).f0),
        p1_values_at_nodes(fibers(tet, tet_ffun, ids).f0)[nodes],
    )
    hex_phi = fiber_laplace.bayer_laplacians(geo.mesh, geo.ffun, ids)
    tet_phi = fiber_laplace.bayer_laplacians(tet, tet_ffun, ids)
    laplace = max(
        np.percentile(np.abs(p1_values_at_nodes(phi) - p1_values_at_nodes(tet_phi[key])[nodes]), 95)
        for key, phi in hex_phi.items()
    )
    return (
        f"| {name} | {SIZE[name]} = {size} | {cells(geo)} | {laplace:.3f} | "
        f"{np.median(angle):.2f}° | {np.percentile(angle, 95):.1f}° | "
        f"{100 * np.mean(angle > 45):.2f}% |"
    )


def against_fine(name: str, fine: float, folder: Path) -> list[str]:
    reference = build(name, folder / "fine", fine)
    ref = fibers(reference.mesh, reference.ffun, markers(reference)).f0
    tree = cKDTree(ref.function_space.tabulate_dof_coordinates())
    ref_values = ref.x.array.reshape(-1, 3)
    rows = []
    for label, cell_type in (("tetrahedra", "tetrahedron"), ("hexahedra", "hexahedron")):
        geo = build(name, folder / label, cell_type=cell_type)
        f0 = fibers(geo.mesh, geo.ffun, markers(geo)).f0
        _, nearest = tree.query(f0.function_space.tabulate_dof_coordinates())
        angle = angles(f0.x.array.reshape(-1, 3), ref_values[nearest])
        rows.append(
            f"| {name} | {label} | {cells(geo)} | {np.median(angle):.1f}° | "
            f"{np.percentile(angle, 95):.1f}° | {100 * np.mean(angle > 45):.1f}% |"
        )
    return rows


def main() -> None:
    if comm.size > 1:
        raise SystemExit("Run serially: the split builds the global mesh on one rank")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        print("(a) Hexahedra against the same mesh split into tetrahedra, at the hex nodes\n")
        print(
            "| Geometry | Size | Hex cells | Laplace, 95th pct | f0 median | f0 95th pct | > 45° |"
        )
        print("|---|---|---|---|---|---|---|")
        for name, sizes in (("LV", (3.0, 1.5)), ("BiV", (0.5, 0.2))):
            for size in sizes:
                print(same_domain(name, size, folder / f"{name}-{size}"), flush=True)

        print("\n(b) Default meshes against a fine tetrahedral mesh, at the nearest dof\n")
        print("| Geometry | Mesh | Cells | f0 median | f0 95th pct | > 45° |")
        print("|---|---|---|---|---|---|")
        for name, fine in (("LV", 1.5), ("BiV", 0.15)):
            for row in against_fine(name, fine, folder / f"{name}-fine"):
                print(row, flush=True)

    print("\n(c) Versions\n")
    for package in ("fenicsx-ldrb", "cardiac-geometriesx", "cardiac-geometries-core", "ukb-atlas"):
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = "not installed"
        print(f"- {package} {version}")
    print(f"- DOLFINx {dolfinx.__version__}")


if __name__ == "__main__":
    main()
