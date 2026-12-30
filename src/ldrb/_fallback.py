# Copied from cardiac-coordinates 0.1.0
# (https://github.com/ComputationalPhysiology/cardiac-coordinates), Copyright 2026 Henrik Finsberg,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0):
# src/cardiac_coordinates/fiber_laplace.py (all but `bayer_markers` and `doste_markers`), aha.py
# (`ldrb_aha`), and the helpers they use from parallel.py and solvers.py. solvers.py is ported from
# Cobiveco v1.1.1 (https://github.com/KIT-IBT/Cobiveco), Copyright 2021 Steffen Schuler, Karlsruhe
# Institute of Technology, licensed under Apache-2.0. fiber_laplace.py and `ldrb_aha` are ported
# from fenicsx-ldrb 0.5.0 (this package, MIT).
# Modified: the modules are joined into one, keeping only what fenicsx-ldrb uses; nothing else is
# changed, so the results equal cardiac-coordinates 0.1.0's.
"""Fallback for :mod:`cardiac_coordinates.fiber_laplace` and
:func:`cardiac_coordinates.aha.ldrb_aha`, used when cardiac-coordinates is not installed (it is
an optional dependency until it is on conda-forge). The names and signatures are those of
cardiac-coordinates 0.1.0, and so are the results.

The functions log to the ``cardiac_coordinates`` logger, as the package's do. To be removed once
cardiac-coordinates is a required dependency."""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from mpi4py import MPI
from petsc4py import PETSc

import basix.ufl
import dolfinx
import dolfinx.fem.petsc
import fenicsx_compat
import numpy as np
import ufl

logger = logging.getLogger("cardiac_coordinates")
_T = TypeVar("_T")

__all__ = [
    "BAYER_MARKERS",
    "DOSTE_MARKERS",
    "apex_to_base",
    "bayer_laplacians",
    "closest_dofs",
    "doste_laplacians",
    "endo_epi_laplace",
    "find_apex",
    "laplace_space",
    "ldrb_aha",
]


# --- helpers (parallel.py) -----------------------------------------------------------------------


#: distances within this relative tolerance of the nearest one are ties (see `nearest`)
TIE_RTOL = 1e-9


def num_dofs(V: dolfinx.fem.FunctionSpace) -> int:
    """Number of local dofs, owned and ghost."""
    im = V.dofmap.index_map
    return im.size_local + im.num_ghosts


def gather(comm: MPI.Comm, array: np.ndarray) -> np.ndarray:
    """Concatenate ``array`` of all ranks (in rank order) on every rank."""
    return np.concatenate(comm.allgather(np.asarray(array)))


def _exact_terms(values: list[float]) -> list[float]:
    """Floats whose sum is exactly ``sum(values)`` (non-overlapping, largest first).

    Each term is the correctly rounded (`math.fsum`) remainder of the previous ones; the remainder
    is a multiple of the smallest subnormal, so it rounds to 0 only when it is 0. Two or three
    terms for values of similar size.
    """
    terms: list[float] = []
    while True:
        r = math.fsum(values + [-t for t in terms])
        if r == 0.0:
            return terms
        terms.append(r)


def exact_sum(comm: MPI.Comm, values: np.ndarray) -> np.ndarray:
    """Sum of ``values`` over all ranks, correctly rounded, so the same bits on any partition.

    ``values`` is (n,) or (n, k) (summed over the rows, per column). Each rank reduces its values
    to a few floats with the same exact sum (`_exact_terms`); these are gathered on every rank and
    summed with `math.fsum`, which is exact and then rounds once: the order of the values (rank
    order, local order) cannot change the result. Collective. Returns a float, or a (k,) array.

    A column with a NaN or inf on any rank, or whose partial sums overflow, gets the plain sum of
    the gathered values instead (NaN or inf, as an allreduce would give), the same on every rank:
    no rank loops, raises or warns while the others wait in the gather. (Such a plain sum is not
    exact and can depend on the partition.)
    """
    values = np.asarray(values, dtype=float)
    cols = values.T if values.ndim == 2 else values.reshape(1, -1)
    mine: list[list[float] | None] = []
    for c in cols:
        if not np.isfinite(c).all():
            mine.append(None)
            continue
        try:
            mine.append(_exact_terms(c.tolist()))
        except OverflowError:  # an intermediate sum beyond the float range
            mine.append(None)
    # the plain sums travel with the terms, for the columns that cannot be summed exactly
    with np.errstate(all="ignore"):  # a warning raised as an error here would be rank-local
        plain = [float(np.sum(c)) for c in cols]
    parts = comm.allgather((mine, plain))
    out = np.empty(len(cols))
    for j in range(len(cols)):
        terms = [p[0][j] for p in parts]
        with np.errstate(all="ignore"):
            if any(t is None for t in terms):
                out[j] = float(np.sum([p[1][j] for p in parts]))
                continue
            try:
                out[j] = math.fsum(t for ts in terms for t in ts)
            except OverflowError:  # a partial sum beyond the float range
                out[j] = float(np.sum([t for ts in terms for t in ts]))
    return out if values.ndim == 2 else out[0]


def mean_edge_length(mesh: dolfinx.mesh.Mesh) -> float:
    """Mean edge length of the whole (distributed) mesh, each edge counted once.

    The lengths are summed exactly (`exact_sum`), so the result has the same bits on any number of
    ranks (an edge's length does not depend on the partition: ``geometry.x`` is the input).
    """
    mesh.topology.create_entities(1)
    mesh.topology.create_connectivity(1, 0)
    mesh.topology.create_connectivity(1, mesh.topology.dim)
    n_owned = mesh.topology.index_map(1).size_local
    edges = np.arange(n_owned, dtype=np.int32)
    dofs = dolfinx.mesh.entities_to_geometry(mesh, 1, edges)
    x = mesh.geometry.x[dofs]
    length = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
    total = float(exact_sum(mesh.comm, length))
    count = mesh.comm.allreduce(int(n_owned))
    return total / count


def dof_coordinates(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Exact coordinates of the P1 dofs (owned and ghost), (n, 3).

    Taken from ``mesh.geometry.x`` (the input coordinates, copied bit for bit to every rank)
    through the cell dofmaps: a P1 cell's dofs and the first geometry nodes of the cell are its
    vertices in the same order, also on higher-order meshes. ``tabulate_dof_coordinates`` instead
    pushes the reference points forward, which leaves last-bit noise that depends on the cell (so
    on the partition), and breaks exact ties differently on different numbers of ranks.
    """
    mesh = V.mesh
    cd = V.dofmap.list
    gd = fenicsx_compat.dofmap(mesh)[:, : cd.shape[1]]
    out = np.full((num_dofs(V), 3), np.nan)
    gx = mesh.geometry.x
    out[cd.ravel(), : gx.shape[1]] = gx[gd.ravel(), :3]
    if np.isnan(out).any():
        raise RuntimeError("a P1 dof without a cell")
    return out


# --- solvers (solvers.py) ------------------------------------------------------------------------


_counter = itertools.count()


class SolveError(RuntimeError):
    """A linear solve did not converge. Raised on every rank (the KSP convergence reason is the
    same on all of them)."""


def default_petsc_options() -> dict[str, Any]:
    """PETSc options used for all solves (as fenicsx-ldrb 0.5.0)."""
    return {
        "ksp_type": "cg",
        "pc_type": "gamg",
        "ksp_rtol": 1e-10,
        "ksp_error_if_not_converged": True,
    }


def retry_petsc_options(nonzero_initial_guess: bool = False) -> dict[str, Any]:
    """A direct solve (MUMPS LU). With a nonzero initial guess (a warm-started solve) as GMRES
    preconditioned by LU, which converges in one iteration (``preonly`` refuses a guess)."""
    opts: dict[str, Any] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
        "ksp_error_if_not_converged": True,
    }
    if nonzero_initial_guess:
        opts.update(ksp_type="gmres", ksp_rtol=1e-12)
    return opts


def solve_with_retry(
    comm: MPI.Comm,
    run: Callable[[dict[str, Any]], _T],
    petsc_options: dict | None,
    name: str,
    nonzero_initial_guess: bool = False,
) -> _T:
    """``run(options)`` with the caller's ``petsc_options``, or, when they are None, with
    `default_petsc_options` and on failure (any rank) once more with `retry_petsc_options`.

    ``run`` must be collective and restartable (set up its own solver from the options). A failure
    is a `petsc4py.PETSc.Error` or a `RuntimeError` from ``run``; the decision to retry is reduced
    over ``comm`` so every rank retries together. Caller options are never retried.
    """
    if petsc_options is not None:
        return run(dict(petsc_options))
    error: Exception | None = None
    out: Any = None
    try:
        out = run(default_petsc_options())
    except (PETSc.Error, RuntimeError) as err:
        error = err
    if not comm.allreduce(error is not None, op=MPI.LOR):
        return out
    # the reason from the lowest failing rank, logged once (rank 0); never raises here, so no
    # rank can be left behind in the collective retry
    reason = None if error is None else (str(error).strip().splitlines() or [repr(error)])[-1]
    reasons = comm.gather(reason, root=0)
    if comm.rank == 0:
        failed = [r for r in (reasons or []) if r is not None]
        logger.warning(
            "solve %s: the default solver (CG + GAMG) failed (%s); retrying with a direct solve "
            "(MUMPS LU)",
            name,
            failed[0] if failed else "unknown",
        )
    return run(retry_petsc_options(nonzero_initial_guess))


def _solve(a, L, V, bcs, petsc_options, name) -> dolfinx.fem.Function:
    """Linear solve; with ``petsc_options`` None the defaults with one direct retry
    (`solve_with_retry`)."""

    def run(opts: dict[str, Any]) -> dolfinx.fem.Function:
        prefix = f"cc_{name}_{next(_counter)}_"  # the same on every rank
        problem = dolfinx.fem.petsc.LinearProblem(
            a, L, bcs=bcs, petsc_options=opts, petsc_options_prefix=prefix
        )
        u = problem.solve()
        assert isinstance(u, dolfinx.fem.Function)
        # PETSc raises for ksp_error_if_not_converged only once per process (after a first error
        # it returns silently), so the reason is checked here
        reason: Any = problem.solver.getConvergedReason()
        if reason < 0:
            raise SolveError(f"solve {name} did not converge (KSP reason {reason})")
        return u

    u = solve_with_retry(V.mesh.comm, run, petsc_options, name)
    # exact Dirichlet values (the solver only reaches them to its tolerance)
    for bc in bcs:
        bc.set(u.x.array)
    u.x.scatter_forward()
    return u


def laplace(
    V: dolfinx.fem.FunctionSpace,
    conditions: Sequence[tuple[np.ndarray, float]],
    petsc_options: dict | None = None,
    name: str = "laplace",
) -> dolfinx.fem.Function:
    """Solve ``-div grad u = 0``: Dirichlet ``(dofs, value)`` pairs, zero Neumann elsewhere."""
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    bcs = [
        dolfinx.fem.dirichletbc(float(value), np.asarray(dofs, dtype=np.int32), V)
        for dofs, value in conditions
    ]
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = dolfinx.fem.Constant(V.mesh, 0.0) * v * ufl.dx
    return _solve(a, L, V, bcs, petsc_options, name)


# --- fiber_laplace.py ----------------------------------------------------------------------------


#: fenicsx-ldrb's marker names of the Bayer problems (``mv`` and ``av`` accepted, not used)
BAYER_MARKERS = ("base", "lv", "rv", "epi", "apex", "mv", "av")


#: fenicsx-ldrb's marker names of the Doste problems
DOSTE_MARKERS = ("lv", "rv", "epi", "mv", "av", "tv", "pv")


def geometry_degree(mesh: dolfinx.mesh.Mesh) -> int:
    """The degree of the coordinate element of the mesh."""
    domain = mesh.ufl_domain()
    assert domain is not None
    return int(domain.ufl_coordinate_element().degree)


def laplace_space(mesh: dolfinx.mesh.Mesh) -> dolfinx.fem.FunctionSpace:
    """The space of the fiber-method Laplace problems: Lagrange elements of the geometry's
    degree (fenicsx-ldrb's ``laplace_space``)."""
    return dolfinx.fem.functionspace(mesh, ("Lagrange", geometry_degree(mesh)))


def _dof_coordinates(V: dolfinx.fem.FunctionSpace) -> np.ndarray:
    """Coordinates of the dofs (owned and ghost), (n, 3). Collective.

    P1: the exact vertex coordinates (`parallel.dof_coordinates`). Lagrange of the geometry's
    degree: the exact geometry nodes when the dofs are the geometry nodes (checked against
    ``tabulate_dof_coordinates`` to 1e-8 mean edge lengths on all ranks), else
    ``tabulate_dof_coordinates`` (then only owned dofs may be compared between ranks).
    """
    if V.element.basix_element.degree == 1:
        return dof_coordinates(V)
    mesh = V.mesh
    n = num_dofs(V)
    tab = V.tabulate_dof_coordinates()[:n]
    cd = V.dofmap.list
    gd = fenicsx_compat.dofmap(mesh)
    gx = mesh.geometry.x
    out = np.full((n, 3), np.nan)
    ok = gd.shape == cd.shape
    if ok:
        out[cd.ravel(), : gx.shape[1]] = gx[gd.ravel(), :3]
        ok = not np.isnan(out).any()
    h = mean_edge_length(mesh)
    if ok:
        ok = bool(np.abs(out - tab).max(initial=0.0) <= 1e-8 * h)
    if mesh.comm.allreduce(ok, op=MPI.LAND):
        return out
    return tab


def _local_dofs_of_global(V: dolfinx.fem.FunctionSpace, index: int) -> np.ndarray:
    """The local (owned and ghost) dofs with global index ``index``."""
    local_to_global = V.dofmap.index_map.local_to_global(np.arange(num_dofs(V), dtype=np.int32))
    return np.flatnonzero(local_to_global == index).astype(np.int32)


def _pick(V: dolfinx.fem.FunctionSpace, x: np.ndarray, candidates: np.ndarray, largest: bool):
    """Among the owned ``candidates`` of all ranks, the dof with the lexicographically smallest
    (or largest) coordinates ``x``; its local dofs on this rank. Collective."""
    im = V.dofmap.index_map
    local = None
    if len(candidates):
        key, i = (max if largest else min)((tuple(map(float, x[i])), int(i)) for i in candidates)
        local = (key, int(im.local_to_global(np.array([i], dtype=np.int32))[0]))
    found = [c for c in V.mesh.comm.allgather(local) if c is not None]
    if not found:
        raise RuntimeError("no dof found")
    _, g = (max if largest else min)(found)
    return _local_dofs_of_global(V, g)


def closest_dofs(V: dolfinx.fem.FunctionSpace, point: Sequence[float] | np.ndarray) -> np.ndarray:
    """The local (owned and ghost) dofs of the node closest to ``point``. Collective.

    As fenicsx-ldrb's ``closest_dofs`` (the node is chosen among the owned nodes of all ranks and
    identified by its global index), but partition-independent: exact coordinates (see
    `_dof_coordinates`) and distances within `parallel.TIE_RTOL` of the smallest are ties, broken
    by the lexicographically smallest coordinates.
    """
    comm = V.mesh.comm
    n = V.dofmap.index_map.size_local
    x = _dof_coordinates(V)
    p = np.zeros(3)
    q = np.asarray(point, dtype=float).ravel()
    p[: len(q)] = q
    d = np.linalg.norm(x[:n] - p, axis=1)
    dmin = comm.allreduce(float(d.min(initial=np.inf)), op=MPI.MIN)
    tied = np.flatnonzero(d <= dmin * (1.0 + TIE_RTOL) + 1e-300)
    return _pick(V, x, tied, largest=False)


def _space_from_string(space: str, mesh: dolfinx.mesh.Mesh, dim: int) -> dolfinx.fem.FunctionSpace:
    """The function space named ``{family}_{degree}`` (fenicsx-ldrb 0.5.0's ``space_from_string``):
    family ``Lagrange``, ``P`` or ``CG``; ``DG``, ``dP`` or ``Discontinuous Lagrange``;
    ``Quadrature``, ``Q`` or ``Quad`` (default scheme); ``dim`` is 1 for a scalar space and 3
    for a vector space (the value shape of a quadrature space).

    Raises
    ------
    ValueError
        For an unknown family.
    """
    family, degree = space.split("_")
    kwargs: dict = {"degree": int(degree), "cell": mesh.basix_cell()}
    quadrature = family in ("Quadrature", "Q", "Quad")
    if dim > 1:
        kwargs["value_shape" if quadrature else "shape"] = (dim,)
    # The common base of the Lagrange and quadrature elements (basix narrows `element`'s return
    # type on newer versions, so the first assignment alone would be too narrow for mypy).
    el: basix.ufl._ElementBase
    if family in ("Lagrange", "P", "CG"):
        el = basix.ufl.element(family=basix.ElementFamily.P, discontinuous=False, **kwargs)
    elif family in ("Discontinuous Lagrange", "DG", "dP"):
        el = basix.ufl.element(family=basix.ElementFamily.P, discontinuous=True, **kwargs)
    elif quadrature:
        el = basix.ufl.quadrature_element(scheme="default", **kwargs)
    else:
        families = list(basix.ElementFamily.__members__.keys())
        raise ValueError(f"Unknown element family: {family}, available families: {families}")
    return dolfinx.fem.functionspace(mesh, el)


def _facets(ffun: dolfinx.mesh.MeshTags, markers: Sequence[int]) -> np.ndarray:
    return np.hstack([ffun.find(int(m)) for m in markers]).astype(np.int32)


def _locate(V: dolfinx.fem.FunctionSpace, ffun: dolfinx.mesh.MeshTags, markers: Sequence[int]):
    fdim = V.mesh.topology.dim - 1
    V.mesh.topology.create_connectivity(fdim, V.mesh.topology.dim)
    return dolfinx.fem.locate_dofs_topological(V, fdim, _facets(ffun, markers))


def _as_lists(markers: Mapping[str, Sequence[int] | int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for name, values in markers.items():
        if isinstance(values, (int, np.integer)):
            out[name] = [int(values)]
        else:
            out[name] = [int(v) for v in values]
    return out


def _check(
    comm: MPI.Comm,
    markers: dict[str, list[int]],
    required: Sequence[str],
    known: Sequence[str],
    method: str,
) -> dict[str, list[int]]:
    """The known markers; unknown names are ignored with a warning (logged once, on rank 0), as
    in fenicsx-ldrb. Missing required markers raise `ValueError`."""
    unknown = sorted(set(markers) - set(known))
    if unknown and comm.rank == 0:
        logger.warning(
            "%s: ignoring unknown markers %s; fenicsx-ldrb's names are %s",
            method,
            unknown,
            list(known),
        )
    missing = [k for k in required if k not in markers]
    if missing:
        msg = f"{method}: missing markers {missing}, got {sorted(markers)}"
        if set(missing) & {"mv", "av", "tv", "pv"}:
            msg += " (Doste needs the CobivecoX valve markers)"
        raise ValueError(msg)
    return {k: v for k, v in markers.items() if k in known}


def _apex_point_dofs(
    V: dolfinx.fem.FunctionSpace,
    ffun: dolfinx.mesh.MeshTags,
    base: Sequence[int],
    petsc_options: dict | None,
) -> np.ndarray:
    """The dofs at the apex point: the maximum of ``-div grad u = 1``, ``u = 1`` on the base
    (the point farthest from the base). Ties within `parallel.TIE_RTOL` go to the
    lexicographically largest coordinates."""
    mesh = V.mesh
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = v * dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(1.0)) * ufl.dx
    bc = dolfinx.fem.dirichletbc(1.0, _locate(V, ffun, base), V)
    uh = _solve(a, L, V, [bc], petsc_options, "bayer_apex_point")
    n = V.dofmap.index_map.size_local
    vals = uh.x.array[:n]
    vmax = mesh.comm.allreduce(float(vals.max(initial=-np.inf)), op=MPI.MAX)
    tied = np.flatnonzero(vals >= vmax - TIE_RTOL * abs(vmax))
    return _pick(V, _dof_coordinates(V), tied, largest=True)


def apex_to_base(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    base_markers: Sequence[int],
    apex_markers: Sequence[int] | None = None,
    petsc_options: dict | None = None,
) -> dolfinx.fem.Function:
    """The apex-to-base solution of the method of Bayer et al. (fenicsx-ldrb's
    ``ldrb.apex_to_base``): the Laplace equation with 0 at the apex and 1 on the base, in Lagrange
    of the geometry's degree (`laplace_space`). Collective.

    The apex is the facets marked ``apex_markers`` if given (Bayer et al. define it as a
    surface; use this for a slab or a cylinder), else the point farthest from the base: the
    maximum of ``-div grad u = 1``, ``u = 1`` on the base, ties to the lexicographically largest
    coordinates (`parallel.TIE_RTOL`), the same on any number of ranks.

    ``petsc_options`` default to `solvers.default_petsc_options`, with one direct retry of a failed
    solve.
    """
    V = laplace_space(mesh)
    base = [int(m) for m in base_markers]
    if apex_markers is None:
        apex_dofs = _apex_point_dofs(V, ffun, base, petsc_options)
    else:
        apex_dofs = _locate(V, ffun, [int(m) for m in apex_markers])
    return laplace(
        V, [(apex_dofs, 0.0), (_locate(V, ffun, base), 1.0)], petsc_options, "bayer_apex"
    )


def endo_epi_laplace(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    endo_marker: int,
    epi_marker: int,
    function_space: str = "P_1",
    petsc_options: dict | None = None,
) -> dolfinx.fem.Function:
    """The transmural Laplace solution: 0 on the facets marked ``endo_marker``, 1 on those marked
    ``epi_marker`` (cardiac-geometriesx's ``fibers.utils.laplace``). Collective.

    Solved in P1, with the Dirichlet values set exactly after the solve (the solver reaches them
    only to its tolerance), then interpolated into ``function_space`` (``"P_1"``, ``"DG_0"``,
    ``"Quadrature_4"``, ...; see `_space_from_string`) when that is not ``"P_1"``.
    ``petsc_options`` default to CG with GAMG, relative tolerance 1e-10 and an error when not
    converged (cardiac-geometriesx's ``LAPLACE_PETSC_OPTIONS``, `solvers.default_petsc_options`),
    with one direct retry of a failed solve.
    """
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    u = laplace(
        V,
        [(_locate(V, ffun, [endo_marker]), 0.0), (_locate(V, ffun, [epi_marker]), 1.0)],
        petsc_options,
        "endo_epi",
    )
    if function_space == "P_1":
        return u
    W = _space_from_string(function_space, mesh, dim=1)
    t = dolfinx.fem.Function(W)
    t.interpolate(dolfinx.fem.Expression(u, W.element.interpolation_points))
    return t


def bayer_laplacians(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, list[int]],
    petsc_options: dict | None = None,
) -> dict[str, dolfinx.fem.Function]:
    """The Laplace solutions of the method of Bayer et al. (fenicsx-ldrb's
    ``ldrb.scalar_laplacians``). Collective.

    ``markers`` with fenicsx-ldrb's names: ``base``, ``lv``, ``epi`` (required), ``rv`` and
    ``apex`` (optional; ``mv`` and ``av`` are accepted and not used; other names are ignored with
    a logged warning). Returns, in Lagrange of the
    geometry's degree:

    - ``apex``: 0 at the apex, 1 on the base; the apex is the ``apex`` facets if given, else the
      point farthest from the base;
    - ``lv``, ``epi`` (and ``rv``): 1 on that surface and 0 on the other two (one) of them;
    - ``lv_rv`` (with ``rv``): 1 on ``lv`` and 0 on ``rv``.

    ``petsc_options`` default to `solvers.default_petsc_options` (fenicsx-ldrb's), with one direct
    retry of a failed solve.

    Raises
    ------
    ValueError
        If a required marker is missing (unknown names are ignored with a logged warning).
    """
    markers = _check(mesh.comm, _as_lists(markers), ("base", "lv", "epi"), BAYER_MARKERS, "Bayer")
    V = laplace_space(mesh)
    cases = [k for k in markers if k in ("rv", "lv", "epi")]

    def dofs(names: Sequence[str]) -> np.ndarray:
        return _locate(V, ffun, [m for k in names for m in markers[k]])

    solutions: dict[str, dolfinx.fem.Function] = {}
    apex = apex_to_base(mesh, ffun, markers["base"], markers.get("apex"), petsc_options)
    for case in cases:
        others = [k for k in cases if k != case]
        solutions[case] = laplace(
            V, [(dofs([case]), 1.0), (dofs(others), 0.0)], petsc_options, f"bayer_{case}"
        )
    solutions["apex"] = apex
    if "rv" in cases:
        solutions["lv_rv"] = laplace(
            V, [(dofs(["lv"]), 1.0), (dofs(["rv"]), 0.0)], petsc_options, "bayer_lv_rv"
        )
    return solutions


def find_apex(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    endo_markers: Sequence[int],
    valve_markers: Sequence[int],
) -> np.ndarray:
    """The apex of a ventricle: the geometry node on the endocardium farthest from the centre
    of the inflow valve (fenicsx-ldrb's ``doste.find_apex``). Collective.

    The centre is the mean of the geometry nodes of the valve facets (each node once per facet),
    summed exactly over the owned facets of all ranks; ties of the largest distance (within
    `parallel.TIE_RTOL`) go to the lexicographically smallest coordinates.
    """
    comm = mesh.comm
    fdim = mesh.topology.dim - 1
    mesh.topology.create_connectivity(fdim, mesh.topology.dim)
    n_owned = mesh.topology.index_map(fdim).size_local

    def points(markers: Sequence[int]) -> np.ndarray:
        facets = _facets(ffun, markers)
        facets = facets[facets < n_owned]
        nodes = dolfinx.mesh.entities_to_geometry(mesh, fdim, facets)
        return mesh.geometry.x[nodes.reshape(-1)][:, :3]

    valve = gather(comm, points(valve_markers))
    if len(valve) == 0:
        raise ValueError(f"No facets marked with {list(valve_markers)}")
    centre = np.array([math.fsum(valve[:, j]) for j in range(3)]) / len(valve)

    endo = points(endo_markers)
    d = np.linalg.norm(endo - centre, axis=1)
    dmax = comm.allreduce(float(d.max(initial=-np.inf)), op=MPI.MAX)
    if dmax == -np.inf:
        raise ValueError(f"No facets marked with {list(endo_markers)}")
    tied = endo[d >= dmax * (1.0 - TIE_RTOL)]
    local = min((tuple(float(c) for c in p) for p in tied), default=None)
    best = min(c for c in comm.allgather(local) if c is not None)
    return np.asarray(best, dtype=np.float64)


def doste_laplacians(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, list[int]],
    apex_lv: Sequence[float] | np.ndarray,
    apex_rv: Sequence[float] | np.ndarray | None = None,
    petsc_options: dict | None = None,
) -> dict[str, dolfinx.fem.Function]:
    """The Laplace solutions of the method of Doste et al. (fenicsx-ldrb's
    ``doste.scalar_laplacians``). Collective.

    ``markers`` with fenicsx-ldrb's names: ``lv``, ``epi``, ``mv``, ``av``, and for a
    biventricular mesh ``rv``, ``tv``, ``pv`` (the CobivecoX valves); other boundaries get zero
    Neumann conditions. ``apex_lv`` (and ``apex_rv``, required with ``rv``) are points; the
    closest dof is used (`closest_dofs`), see `find_apex`. Returns, in Lagrange of the geometry's
    degree, each named by its key:

    - ``phi``: -2 on ``lv``, 1 on ``rv``, 0 on ``epi``;
    - ``lv_rv`` (with ``rv``): 1 on ``lv``, 0 on ``rv``;
    - per ventricle (``lv``; ``rv``): ``psi_{v}_basal`` and ``psi_{v}_ot`` (0 at the apex, 1 on
      the inflow valve ``mv``/``tv`` and the outflow valve ``av``/``pv``) and ``w_{v}`` (1 at
      the apex and the inflow valve, 0 at the outflow valve).

    Raises
    ------
    ValueError
        If a marker (the valves of CobivecoX) is missing or ``apex_rv`` is missing with ``rv``
        (unknown names are ignored with a logged warning).
    """
    markers = _as_lists(markers)
    required = ["lv", "epi", "mv", "av"] + (["rv", "tv", "pv"] if "rv" in markers else [])
    markers = _check(mesh.comm, markers, required, DOSTE_MARKERS, "Doste")
    if "rv" in markers and apex_rv is None:
        raise ValueError("Doste: apex_rv is required with an rv marker")
    V = laplace_space(mesh)

    def dofs(name: str) -> np.ndarray:
        return _locate(V, ffun, markers[name])

    transmural = [(dofs("lv"), -2.0), (dofs("epi"), 0.0)]
    ventricles: dict[str, tuple[str, str, Sequence[float] | np.ndarray]] = {
        "lv": ("mv", "av", apex_lv)
    }
    if "rv" in markers:
        assert apex_rv is not None
        transmural.append((dofs("rv"), 1.0))
        ventricles["rv"] = ("tv", "pv", apex_rv)

    def solve(conditions, name: str) -> dolfinx.fem.Function:
        u = laplace(V, conditions, petsc_options, f"doste_{name}")
        u.name = name
        return u

    solutions = {"phi": solve(transmural, "phi")}
    if "rv" in markers:
        solutions["lv_rv"] = solve([(dofs("lv"), 1.0), (dofs("rv"), 0.0)], "lv_rv")
    for v, (inflow, outflow, apex) in ventricles.items():
        a, i, o = closest_dofs(V, apex), dofs(inflow), dofs(outflow)
        solutions[f"psi_{v}_basal"] = solve([(a, 0.0), (i, 1.0)], f"psi_{v}_basal")
        solutions[f"psi_{v}_ot"] = solve([(a, 0.0), (o, 1.0)], f"psi_{v}_ot")
        solutions[f"w_{v}"] = solve([(a, 1.0), (i, 1.0), (o, 0.0)], f"w_{v}")
    return solutions


# --- aha.py --------------------------------------------------------------------------------------


def ldrb_aha(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, int] | dict[str, list[int]] | dict[str, tuple[int, ...]],
    base_max: float = 0.75,
    mid_base: float = 0.7,
    apex_mid: float = 0.65,
    function_space: str = "DG_0",
    petsc_options: dict[str, Any] | None = None,
) -> dolfinx.fem.Function:
    """The basal and mid levels of a biventricular mesh in fenicsx-ldrb's AHA function
    (``ldrb.aha.gernerate_aha_biv``), from the Laplace solutions of the method of Bayer et al.
    Collective.

    ``markers`` are fenicsx-ldrb's (``base``, ``lv``, ``epi``, ``rv``, optionally ``apex``; the
    output of ``ldrb.ldrb.transform_markers``), each an integer or a sequence of integers (Python
    or numpy). In each dof of ``function_space`` the region
    (1 LV, 2 RV, 3 septum) is taken from the epi and lv_rv solutions as the fibers'
    ``marker_scalar`` is, and the level from the apex-to-base solution normalised by its extremes:
    values with apex-to-base in (``mid_base``, ``base_max``) (times the sum of the extremes) keep
    the region (LV 1, RV 2, septum 3), those in (``apex_mid``, ``mid_base``) get region + 3
    (LV 4, RV 5, septum 6); the other dofs are 0. The extremes are taken over all ranks, so that
    the result does not depend on the number of ranks.
    """
    solutions = bayer_laplacians(mesh, ffun, _as_lists(markers), petsc_options)
    V = _space_from_string(function_space, mesh, dim=1)
    points = V.element.interpolation_points
    points = points() if callable(points) else points

    def interpolated(u):
        f = dolfinx.fem.Function(V)
        f.interpolate(dolfinx.fem.Expression(u, points))
        return f.x.array

    epi, lv_rv = interpolated(solutions["epi"]), interpolated(solutions["lv_rv"])
    region = np.where(
        epi > 0.5,
        np.where(lv_rv >= 0.5, 1, 2),
        np.where(lv_rv >= 0.9, 1, np.where(lv_rv <= 0.1, 2, 3)),
    ).astype(float)

    apex_fun = dolfinx.fem.Function(V, name="apex_to_base")
    apex_fun.interpolate(solutions["apex"])
    apex = apex_fun.x.array
    owned = apex[: V.dofmap.index_map.size_local * V.dofmap.index_map_bs]
    comm = mesh.comm
    apex_max = comm.allreduce(owned.max(initial=-np.inf), op=MPI.MAX)
    apex_min = comm.allreduce(owned.min(initial=np.inf), op=MPI.MIN)

    aha = dolfinx.fem.Function(V, name="aha")
    total = apex_max + apex_min
    basal = (apex > mid_base * total) & (apex < base_max * total)
    mid = (apex > apex_mid * total) & (apex < mid_base * total)
    n_basal = comm.allreduce(int(basal[: len(owned)].sum()), op=MPI.SUM)
    n_mid = comm.allreduce(int(mid[: len(owned)].sum()), op=MPI.SUM)
    if comm.rank == 0:
        logger.info("Basal region: %d dofs, mid region: %d dofs", n_basal, n_mid)
    values = np.zeros_like(aha.x.array)
    values[basal] = region[basal]
    values[mid] = region[mid] + 3
    aha.x.array[:] = values
    aha.x.scatter_forward()
    return aha
