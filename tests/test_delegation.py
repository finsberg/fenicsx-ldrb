"""The Laplace solves are done by cardiac-coordinates: the fibers equal those of the released
fenicsx-ldrb 0.5.0 (``tests/data/fibers``, made by ``tests/data/make_fiber_references.py``), the
old solve functions are deprecation wrappers, and the results do not depend on the number of
ranks (run the ``mpi`` tests with ``mpirun -n 2 python -m pytest -m mpi tests/test_delegation.py``).
"""

import inspect
import re
import warnings
from pathlib import Path

from mpi4py import MPI

import fenicsx_compat
import numpy as np
import pytest
from deprecation import deprecated
from integration_reference import load

import ldrb
from ldrb.utils import fiber_laplace

FIBERS = Path(__file__).parent / "data" / "fibers"
TOL = 1e-8

# dofs (by original vertex index, or (original cell index, point) for Quadrature) where the fibers
# of the package differ from the release's, and why: ties that the package breaks differently from
# fenicsx-ldrb (see the module docstring of cardiac_coordinates.fiber_laplace). Keys are
# "<geometry>-<form>-<space>-<vector>"; none were found.
TIES: dict[str, dict[tuple, str]] = {}


def old_name(name: str) -> str:
    return f"ldrb.{name}"


def deprecation(old: str, new: str) -> str:
    return f"{old} is deprecated and will be removed in the next major release; use {new}"


# --- cases ---------------------------------------------------------------------------------------


def lv_markers(ref, form):
    m = {k: v[0] for k, v in ref.markers.items()}
    ints = {"base": m["BASE"], "epi": m["EPI"], "lv": m["ENDO"]}
    return {
        "int": ints,
        "list": {k: [v] for k, v in ints.items()},
        "tuple": dict(ref.markers),  # (value, dimension), as cardiac-geometriesx gives them
    }[form]


CASES = [
    ("lv_ellipsoid", "int", ("P_1", "Quadrature_4")),
    ("lv_ellipsoid", "list", ("P_1", "Quadrature_4")),
    ("lv_ellipsoid", "tuple", ("P_1", "Quadrature_4")),
    ("biv_ellipsoid", "tuple", ("P_1", "Quadrature_4")),
    ("ukb_biv_10", "list", ("P_1",)),
    ("ukb_biv_10", "tuple", ("P_1",)),
]


def bayer_markers(ref, name, form):
    if name == "lv_ellipsoid":
        return lv_markers(ref, form)
    if form == "list":
        return ref.params["ldrb_markers"]
    return dict(ref.markers)


def reference(name, comm):
    return load(name, comm, FIBERS)


def by_original(f, space):
    """The vectors of the dofs of this rank by original vertex (P_1) or by (original cell, point)
    (Quadrature_4); NaN where this rank has no dof."""
    V = f.function_space
    mesh = V.mesh
    topology = mesh.topology
    ncells = topology.index_map(topology.dim).size_local
    values = f.x.array.reshape(-1, 3)
    if space == "P_1":
        out = np.full((topology.index_map(0).size_global, 3), np.nan)
        gdm, inp = fenicsx_compat.dofmap(mesh), mesh.geometry.input_global_indices
        for c in range(ncells):
            out[inp[gdm[c]]] = values[V.dofmap.cell_dofs(c)]
        return out
    nq = len(V.dofmap.cell_dofs(0))
    out = np.full((ncells_total(mesh), nq, 3), np.nan)
    for c in range(ncells):
        out[topology.original_cell_index[c]] = values[V.dofmap.cell_dofs(c)]
    return out


def ncells_total(mesh):
    return mesh.comm.allreduce(mesh.topology.index_map(mesh.topology.dim).size_local)


def differing(a, b):
    """The indices where the unit vectors ``a`` (NaN where undefined) and ``b`` are not parallel."""
    dots = np.abs(np.sum(a * b, axis=-1))
    return np.argwhere(np.isfinite(dots) & (dots <= 1 - TOL))


def fibers(ref, markers, space, doste=False):
    if doste:
        return ldrb.dolfinx_doste(ref.mesh, ref.ffun, markers, fiber_space=space)
    return ldrb.dolfinx_ldrb(ref.mesh, space, ref.ffun, markers)


# --- fibers equal the release's ----------------------------------------------------------------


def quadrature_points(mesh, space: str) -> int:
    """The number of points per cell of the default quadrature rule of ``Quadrature_<degree>``."""
    import basix

    points, _ = basix.make_quadrature(mesh.basix_cell(), int(space.split("_")[1]))
    return len(points)


def check_equal_up_to_ties(ref, system, space, prefix, comm, label):
    failures = []
    for vector in ("f0", "s0", "n0"):
        key = f"{label}-{space}-{vector}"
        mine = by_original(getattr(system, vector), space)
        expected = ref.expected[f"{prefix}{space}_{vector}"]
        ties = TIES.get(key, {})
        bad = {tuple(int(i) for i in idx) for idx in differing(mine, expected)}
        unexplained = sorted(bad - set(ties))
        if unexplained:
            failures.append((key, unexplained[:10], len(unexplained)))
    failures = [f for rank in comm.allgather(failures) for f in rank]
    assert not failures, failures


@pytest.mark.parametrize("name, form, spaces", CASES, ids=[f"{n}-{f}" for n, f, _ in CASES])
def test_fibers_match_release(name, form, spaces):
    comm = MPI.COMM_WORLD
    ref = reference(name, comm)
    markers = bayer_markers(ref, name, form)
    prefix = "bayer_" if name == "ukb_biv_10" else ""
    not_compared = []
    for space in spaces:
        if space.startswith("Quadrature"):
            nq = quadrature_points(ref.mesh, space)
            stored = ref.expected[f"{prefix}{space}_f0"].shape[1]
            if nq != stored:
                not_compared.append(f"{space} ({nq} points per cell, the reference {stored})")
                continue
        system = fibers(ref, markers, space)
        check_equal_up_to_ties(ref, system, space, prefix, comm, f"{name}-{form}")
    if not_compared:
        pytest.skip(
            f"compared in {[s for s in spaces if not s.startswith('Quadrature')]}, not in "
            f"{not_compared}: basix's default quadrature rule differs from the one of the "
            "reference fibers (fenicsx-ldrb 0.5.0)"
        )


@pytest.mark.parametrize("form", ["int", "list"])
def test_doste_fibers_match_release(form):
    comm = MPI.COMM_WORLD
    ref = reference("ukb_biv_10", comm)
    markers = ref.params["doste_markers"]
    if form == "int":
        markers = {k: v[0] for k, v in markers.items()}
    system = fibers(ref, markers, "P_1", doste=True)
    check_equal_up_to_ties(ref, system, "P_1", "doste_", comm, f"ukb_biv_10-doste-{form}")


# --- the deprecation wrappers ------------------------------------------------------------------


def same_functions(a, b):
    assert set(a) == set(b)
    for key in a:
        assert a[key].function_space.element == b[key].function_space.element
        n = a[key].function_space.dofmap.index_map.size_local
        assert np.allclose(a[key].x.array[:n], b[key].x.array[:n], rtol=0, atol=1e-12), key


def wrapper_cases():
    """name -> (wrapper, package function, call of the wrapper, call of the package function)"""
    lv = reference("lv_ellipsoid", MPI.COMM_WORLD)
    ukb = reference("ukb_biv_10", MPI.COMM_WORLD)
    m = {k: [v[0]] for k, v in lv.markers.items()}
    bayer = {"lv": m["ENDO"], "epi": m["EPI"], "base": m["BASE"]}
    doste = ukb.params["doste_markers"]
    apex_lv = fiber_laplace.find_apex(ukb.mesh, ukb.ffun, doste["lv"], doste["mv"])
    apex_rv = fiber_laplace.find_apex(ukb.mesh, ukb.ffun, doste["rv"], doste["tv"])
    return {
        "ldrb.scalar_laplacians": (
            ldrb.ldrb.scalar_laplacians,
            fiber_laplace.bayer_laplacians,
            lambda f: f(lv.mesh, bayer, lv.ffun),
            lambda f: f(lv.mesh, lv.ffun, bayer),
            same_functions,
            "cardiac_coordinates.fiber_laplace.bayer_laplacians",
        ),
        "ldrb.apex_to_base": (
            ldrb.ldrb.apex_to_base,
            fiber_laplace.apex_to_base,
            lambda f: f(lv.mesh, bayer["base"], lv.ffun),
            lambda f: f(lv.mesh, lv.ffun, bayer["base"]),
            lambda a, b: same_functions({"u": a}, {"u": b}),
            "cardiac_coordinates.fiber_laplace.apex_to_base",
        ),
        "doste.scalar_laplacians": (
            ldrb.doste.scalar_laplacians,
            fiber_laplace.doste_laplacians,
            lambda f: f(ukb.mesh, ukb.ffun, doste, apex_lv, apex_rv),
            lambda f: f(ukb.mesh, ukb.ffun, doste, apex_lv, apex_rv),
            same_functions,
            "cardiac_coordinates.fiber_laplace.doste_laplacians",
        ),
        "doste.find_apex": (
            ldrb.doste.find_apex,
            fiber_laplace.find_apex,
            lambda f: f(ukb.mesh, ukb.ffun, doste["lv"], doste["mv"]),
            lambda f: f(ukb.mesh, ukb.ffun, doste["lv"], doste["mv"]),
            lambda a, b: np.testing.assert_array_equal(a, b),
            "cardiac_coordinates.fiber_laplace.find_apex",
        ),
        "utils.laplace_space": (
            ldrb.utils.laplace_space,
            fiber_laplace.laplace_space,
            lambda f: f(lv.mesh),
            lambda f: f(lv.mesh),
            lambda a, b: np.testing.assert_equal(a.ufl_element(), b.ufl_element()),
            "cardiac_coordinates.fiber_laplace.laplace_space",
        ),
        "utils.closest_dofs": (
            ldrb.utils.closest_dofs,
            fiber_laplace.closest_dofs,
            lambda f: f(fiber_laplace.laplace_space(lv.mesh), np.array([1.0, 2.0, 3.0])),
            lambda f: f(fiber_laplace.laplace_space(lv.mesh), np.array([1.0, 2.0, 3.0])),
            lambda a, b: np.testing.assert_array_equal(a, b),
            "cardiac_coordinates.fiber_laplace.closest_dofs",
        ),
    }


WRAPPERS = [
    "ldrb.scalar_laplacians",
    "ldrb.apex_to_base",
    "doste.scalar_laplacians",
    "doste.find_apex",
    "utils.laplace_space",
    "utils.closest_dofs",
]


@pytest.mark.parametrize("name", WRAPPERS)
def test_wrapper_warns_and_matches(name):
    wrapper, new, call_old, call_new, compare, new_name = wrapper_cases()[name]
    qualified = old_name(name)
    with deprecated(match=re.escape(deprecation(qualified, new_name))):
        result = call_old(wrapper)
    compare(result, call_new(new))
    recorded = reference("lv_ellipsoid", MPI.COMM_WORLD).signatures
    assert pep604(str(inspect.signature(wrapper))) == pep604(recorded[qualified])


def pep604(signature: str) -> str:
    """``signature`` with ``Union[A, B]`` written ``A | B`` and ``Optional[A]`` written
    ``A | None``: Python 3.14 prints the old forms in the new way, and the signatures were recorded
    with an earlier Python."""
    out, i = "", 0
    while True:
        starts = [(signature.find(w, i), w) for w in ("Union[", "Optional[")]
        starts = [
            (j, w) for j, w in starts if j >= 0 and (j == 0 or not signature[j - 1].isalnum())
        ]
        if not starts:
            return out + signature[i:]
        j, word = min(starts)
        if signature[j - 7 : j] == "typing.":
            out += signature[i : j - 7]
        else:
            out += signature[i:j]
        k, depth, parts, start = j + len(word), 1, [], j + len(word)
        while depth:
            c = signature[k]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
            elif c == "," and depth == 1:
                parts.append(signature[start:k])
                start = k + 1
            k += 1
        parts.append(signature[start : k - 1])
        parts = [pep604(p.strip()) for p in parts]
        if word == "Optional[":
            parts.append("None")
        out += " | ".join(parts)
        i = k


def test_pep604():
    old = "(V: X, point: Union[Sequence[float], numpy.ndarray], a: typing.Optional[dict[str, int]])"
    new = "(V: X, point: Sequence[float] | numpy.ndarray, a: dict[str, int] | None)"
    assert pep604(old) == new
    assert pep604(new) == new


def test_wrapper_maps_the_old_argument_order_of_apex_to_base(monkeypatch):
    """Old order: (mesh, base_marker, ffun, petsc_options, apex_marker); new order: (mesh, ffun,
    base_markers, apex_markers, petsc_options). Sentinels pin where each argument ends up."""
    calls = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return "result"

    monkeypatch.setattr(fiber_laplace, "apex_to_base", spy)
    mesh, ffun, base, options, apex = "mesh", "ffun", [1], {"ksp_type": "preonly"}, [2]
    with deprecated():
        assert ldrb.ldrb.apex_to_base(mesh, base, ffun, options, apex) == "result"
    with deprecated():
        ldrb.ldrb.apex_to_base(mesh, base, ffun, petsc_options=options, apex_marker=apex)
    for args, kwargs in calls:
        bound = inspect.signature(_new).bind(*args, **kwargs)
        bound.apply_defaults()
        assert dict(bound.arguments) == {
            "mesh": mesh,
            "ffun": ffun,
            "base_markers": base,
            "apex_markers": apex,
            "petsc_options": options,
        }


def _new(mesh, ffun, base_markers, apex_markers=None, petsc_options=None):
    """The signature of cardiac_coordinates.fiber_laplace.apex_to_base."""


def test_apex_to_base_signature_of_the_package_is_the_assumed_one():
    assert list(inspect.signature(fiber_laplace.apex_to_base).parameters) == list(
        inspect.signature(_new).parameters
    )


# The signatures of the two helpers that fenicsx-ldrb 0.5.0 exported and the package replaces.
RELEASE_SIGNATURES = {
    "solve_with_exact_bcs": "(problem: 'LinearProblem', bcs: 'list') -> 'dolfinx.fem.Function'",
    "find_cases_and_boundaries": (
        "(markers: 'dict[str, list[int]]') -> 'tuple[list[str], list[str]]'"
    ),
}


@pytest.mark.mpi
def test_solve_with_exact_bcs_warns_and_matches_release():
    """Deprecated; solves, then sets the Dirichlet values exactly, as 0.5.0 did."""
    import dolfinx
    import ufl
    from dolfinx.fem.petsc import LinearProblem

    mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 3, 3, 3)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    mesh.topology.create_connectivity(2, 3)
    facets = dolfinx.mesh.locate_entities_boundary(mesh, 2, lambda x: np.isclose(x[0], 0.0))
    dofs = dolfinx.fem.locate_dofs_topological(V, 2, facets)
    bcs = [dolfinx.fem.dirichletbc(1.0, dofs, V)]
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = dolfinx.fem.Constant(mesh, 0.0) * v * ufl.dx
    # A loose iterative solve, so that the exact Dirichlet values make a difference
    options = {"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-2}
    problem = LinearProblem(a, L, bcs=bcs, petsc_options=options, petsc_options_prefix="t_exact_")

    message = deprecation(
        "ldrb.ldrb.solve_with_exact_bcs", "cardiac_coordinates.fiber_laplace.bayer_laplacians"
    )
    with deprecated(match=re.escape(message)):
        uh = ldrb.ldrb.solve_with_exact_bcs(problem, bcs)
    assert isinstance(uh, dolfinx.fem.Function)
    assert np.all(uh.x.array[dofs] == 1.0)
    assert (
        str(inspect.signature(ldrb.ldrb.solve_with_exact_bcs))
        == RELEASE_SIGNATURES["solve_with_exact_bcs"]
    )


def test_find_cases_and_boundaries_warns_and_matches_release():
    """Deprecated; returns what 0.5.0 returned (in the order of the markers)."""
    message = deprecation(
        "ldrb.ldrb.find_cases_and_boundaries",
        "cardiac_coordinates.fiber_laplace.bayer_laplacians",
    )
    markers = {"base": [1], "lv": [2], "rv": [3], "epi": [4], "apex": [5], "other": [6]}
    with deprecated(match=re.escape(message)):
        cases, boundaries = ldrb.ldrb.find_cases_and_boundaries(markers)
    assert cases == ["lv", "rv", "epi"]
    assert boundaries == ["base", "lv", "rv", "epi", "apex"]
    assert (
        str(inspect.signature(ldrb.ldrb.find_cases_and_boundaries))
        == RELEASE_SIGNATURES["find_cases_and_boundaries"]
    )


def test_no_deprecation_warning_internally():
    comm = MPI.COMM_WORLD
    lv = reference("lv_ellipsoid", comm)
    ukb = reference("ukb_biv_10", comm)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ldrb.dolfinx_ldrb(lv.mesh, "P_1", lv.ffun, lv_markers(lv, "list"))
        ldrb.dolfinx_doste(ukb.mesh, ukb.ffun, ukb.params["doste_markers"])


# --- ranks -------------------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("name, space", [("lv_ellipsoid", "Quadrature_4"), ("ukb_biv_10", "P_1")])
def test_fibers_rank_independent(name, space):
    """The fibers on every rank equal those of the serial run (the whole mesh on each rank)."""
    comm = MPI.COMM_WORLD
    runs = {"bayer": bayer_markers, "doste": None}
    failures = []
    for method, markers_of in runs.items():
        if method == "doste" and name != "ukb_biv_10":
            continue
        results = []
        for c in (MPI.COMM_SELF, comm):
            ref = reference(name, c)
            if method == "doste":
                system = fibers(ref, ref.params["doste_markers"], space, doste=True)
            else:
                system = fibers(ref, markers_of(ref, name, "list"), space)
            results.append((ref, system))
        for vector in ("f0", "s0", "n0"):
            serial = by_original(getattr(results[0][1], vector), space)
            parallel = by_original(getattr(results[1][1], vector), space)
            assert np.isfinite(serial).all()
            bad = differing(parallel, serial)
            if len(bad):
                failures.append((method, vector, bad[:5].tolist(), len(bad)))
    failures = [f for rank in comm.allgather(failures) for f in rank]
    assert not failures, failures


# --- coordinates= ------------------------------------------------------------------------------

SPACES = ["P_1", "Quadrature_4", "DG_1"]


@pytest.fixture(scope="module")
def ukb_coordinates():
    """The UKB BiV of the references and its Cobiveco coordinates with both fiber methods."""
    compute = pytest.importorskip("cardiac_coordinates").compute

    ref = reference("ukb_biv_10", MPI.COMM_WORLD)
    return ref, compute(ref.mesh, ref.ffun, ref.markers, fiber_methods=("bayer", "doste"))


def _fibers_from(ref, method, space, coordinates):
    if method == "doste":
        return ldrb.dolfinx_doste(
            ref.mesh,
            ref.ffun,
            ref.params["doste_markers"],
            fiber_space=space,
            coordinates=coordinates,
        )
    return ldrb.dolfinx_ldrb(
        ref.mesh, space, ref.ffun, ref.params["ldrb_markers"], coordinates=coordinates
    )


@pytest.mark.parametrize("space", SPACES)
@pytest.mark.parametrize("method", ["ldrb", "doste"])
def test_coordinates_argument(method, space, ukb_coordinates, monkeypatch):
    ref, coordinates = ukb_coordinates
    expected = _fibers_from(ref, method, space, None)

    def no_solve(*args, **kwargs):
        raise AssertionError("the Laplace problems are solved again")

    monkeypatch.setattr(fiber_laplace, "bayer_laplacians", no_solve)
    monkeypatch.setattr(fiber_laplace, "doste_laplacians", no_solve)
    system = _fibers_from(ref, method, space, coordinates)
    for vector in ("f0", "s0", "n0"):
        a, b = getattr(system, vector), getattr(expected, vector)
        n = a.function_space.dofmap.index_map.size_local * a.function_space.dofmap.bs
        assert np.allclose(a.x.array[:n], b.x.array[:n], rtol=0, atol=1e-12), vector


@pytest.mark.parametrize("method", ["ldrb", "doste"])
def test_coordinates_missing_keys(method):
    compute = pytest.importorskip("cardiac_coordinates").compute

    ref = reference("ukb_biv_10", MPI.COMM_WORLD)
    other = "doste" if method == "ldrb" else "bayer"
    coordinates = compute(ref.mesh, ref.ffun, ref.markers, fiber_methods=(other,))
    wanted = "bayer" if method == "ldrb" else "doste"
    with pytest.raises(ValueError, match=rf"lack.*{wanted}/.*fiber_methods=\(\"{wanted}\",\)"):
        _fibers_from(ref, method, "P_1", coordinates)


def test_coordinates_of_another_mesh():
    compute = pytest.importorskip("cardiac_coordinates").compute

    ref = reference("ukb_biv_10", MPI.COMM_WORLD)
    coordinates = compute(ref.mesh, ref.ffun, ref.markers, fiber_methods=("bayer",))
    other = reference("ukb_biv_10", MPI.COMM_WORLD)
    with pytest.raises(ValueError, match="another mesh"):
        ldrb.dolfinx_ldrb(
            other.mesh, "P_1", other.ffun, other.params["ldrb_markers"], coordinates=coordinates
        )


def test_ignored_arguments_with_coordinates_are_warned_about(ukb_coordinates, caplog):
    """The apices and the PETSc options only matter for solves, which the coordinates replace."""
    ref, coordinates = ukb_coordinates
    lv = np.array(coordinates.options["doste_apex"]["lv"])
    with caplog.at_level("WARNING", logger="ldrb"):
        ldrb.dolfinx_doste(
            ref.mesh,
            ref.ffun,
            ref.params["doste_markers"],
            apex_lv=lv + 5.0,
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
            coordinates=coordinates,
        )
    counts = MPI.COMM_WORLD.allgather(caplog.text.count("ignored"))
    assert counts[0] == 1 and sum(counts) == 1  # once, on rank 0
    if MPI.COMM_WORLD.rank == 0:
        assert "apex_lv" in caplog.text and "petsc_options" in caplog.text


def test_ignored_arguments_of_ldrb_with_coordinates_are_warned_about(ukb_coordinates, caplog):
    ref, coordinates = ukb_coordinates
    markers = {**ref.params["ldrb_markers"], "apex": [1]}
    with caplog.at_level("WARNING", logger="ldrb"):
        ldrb.dolfinx_ldrb(
            ref.mesh,
            "P_1",
            ref.ffun,
            markers,
            petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
            coordinates=coordinates,
        )
    counts = MPI.COMM_WORLD.allgather(caplog.text.count("ignored"))
    assert counts[0] == 2 and sum(counts) == 2  # petsc_options and apex, on rank 0 only
    if MPI.COMM_WORLD.rank == 0:
        assert "petsc_options is ignored" in caplog.text and "apex marker is ignored" in caplog.text
