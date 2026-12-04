r"""Rule-based fibers for biventricular geometries with outflow tracts.

This is the outflow tract extended rule-based method (OT-RBM) from

    Doste R, Soto-Iglesias D, Bernardino G, et al. A rule-based method to
    model myocardial fiber orientation in cardiac biventricular geometries
    with outflow tracts. Int J Numer Meth Biomed Engng. 2019;35:e3185.
    https://doi.org/10.1002/cnm.3185

Unlike the method of Bayer et al. in :func:`ldrb.dolfinx_ldrb`, the
longitudinal direction is defined separately in each ventricle, as a blend of
the direction from the apex to the inflow valve (mitral or tricuspid) and the
direction from the apex to the outflow valve (aortic or pulmonary). The blend
also interpolates the fiber angles between the values in the ventricle and in
the outflow tract.

The angles follow the convention of :func:`ldrb.dolfinx_ldrb`: the
longitudinal direction points from the apex towards the valves, the
transmural direction points from the endocardium to the epicardium in both
ventricles, and :math:`\alpha` is the angle from the circumferential
direction towards the longitudinal direction. In this convention the values
in the paper are, with the opposite sign of the paper's LV values,

.. math::

    \alpha_{\text{endo}} = 60, \alpha_{\text{epi}} = -60 \quad \text{(LV)}, \qquad
    \alpha_{\text{endo}} = 90, \alpha_{\text{epi}} = -25 \quad \text{(RV)}, \qquad
    \alpha_{\text{endo}} = 90, \alpha_{\text{epi}} = 0 \quad \text{(outflow tracts)}.

The transverse angle :math:`\beta` rotates the fiber about the longitudinal
direction, as in the paper, and its values here also have the opposite sign
of the paper's. The septal interpolation of the paper (Section 2.3.2) is not
implemented.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Sequence

import dolfinx
import numba
import numpy as np
from cardiac_coordinates import fiber_laplace

from . import io, utils
from .calculus import axis, normalize
from .ldrb import (
    TIMER_FRAMES,
    TIMER_GRADIENTS,
    TIMER_LAPLACE,
    array_to_function,
    dofs_from_function_space,
    laplace_from_coordinates,
    process_markers,
    project_gradients,
)

if TYPE_CHECKING:
    from cardiac_coordinates import Coordinates

logger = logging.getLogger(__name__)


def find_apex(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    endo_markers: list[int],
    valve_markers: list[int],
) -> np.ndarray:
    """Deprecated: use :func:`cardiac_coordinates.fiber_laplace.find_apex`."""
    utils.deprecated("ldrb.doste.find_apex", "cardiac_coordinates.fiber_laplace.find_apex")
    return fiber_laplace.find_apex(mesh, ffun, endo_markers, valve_markers)


def scalar_laplacians(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, list[int]],
    apex_lv: Sequence[float] | np.ndarray,
    apex_rv: Sequence[float] | np.ndarray | None = None,
    petsc_options: dict[str, Any] | None = None,
) -> dict[str, dolfinx.fem.Function]:
    """Deprecated: use :func:`cardiac_coordinates.fiber_laplace.doste_laplacians`."""
    utils.deprecated(
        "ldrb.doste.scalar_laplacians", "cardiac_coordinates.fiber_laplace.doste_laplacians"
    )
    return fiber_laplace.doste_laplacians(mesh, ffun, markers, apex_lv, apex_rv, petsc_options)


@numba.njit
def _rotate(u: np.ndarray, k: np.ndarray, angle: float) -> np.ndarray:
    """Rotate `u` counterclockwise about the unit vector `k` by `angle` (degrees)."""
    c = np.cos(np.radians(angle))
    s = np.sin(np.radians(angle))
    return c * u + s * np.cross(k, u) + (1 - c) * k.dot(u) * k


@numba.njit
def compute_fiber_sheet_system(
    f0,
    s0,
    n0,
    marker_scalar,
    xdofs,
    ydofs,
    zdofs,
    sdofs,
    phi_scalar,
    phi_gradient,
    lv_rv_scalar,
    w_lv_scalar,
    psi_lv_basal_gradient,
    psi_lv_ot_gradient,
    w_rv_scalar,
    psi_rv_basal_gradient,
    psi_rv_ot_gradient,
    angles,
    has_rv,
):
    """Compute the fiber, sheet and sheet-normal directions at each dof.

    `angles` has shape (2, 2, 4): ventricle (LV, RV), region (ventricle,
    outflow tract) and angle (alpha endo, alpha epi, beta endo, beta epi).
    """
    grad_phi = np.zeros(3)
    grad_basal = np.zeros(3)
    grad_ot = np.zeros(3)

    for i in range(len(xdofs)):
        phi = phi_scalar[sdofs[i]]
        grad_phi[0] = phi_gradient[xdofs[i]]
        grad_phi[1] = phi_gradient[ydofs[i]]
        grad_phi[2] = phi_gradient[zdofs[i]]

        if has_rv and abs(phi) < 1e-10:
            # On the epicardium, where phi is zero in both ventricles
            in_lv = lv_rv_scalar[sdofs[i]] >= 0.5
        else:
            in_lv = phi < 0 or not has_rv

        if in_lv:
            # LV, where phi goes from -2 on the endocardium to 0
            ventricle = 0
            depth = 1 + phi / 2
            w = w_lv_scalar[sdofs[i]]
            grad_basal[0] = psi_lv_basal_gradient[xdofs[i]]
            grad_basal[1] = psi_lv_basal_gradient[ydofs[i]]
            grad_basal[2] = psi_lv_basal_gradient[zdofs[i]]
            grad_ot[0] = psi_lv_ot_gradient[xdofs[i]]
            grad_ot[1] = psi_lv_ot_gradient[ydofs[i]]
            grad_ot[2] = psi_lv_ot_gradient[zdofs[i]]
            transmural = grad_phi.copy()
        else:
            # RV, where phi goes from 1 on the endocardium to 0
            ventricle = 1
            depth = 1 - phi
            w = w_rv_scalar[sdofs[i]]
            grad_basal[0] = psi_rv_basal_gradient[xdofs[i]]
            grad_basal[1] = psi_rv_basal_gradient[ydofs[i]]
            grad_basal[2] = psi_rv_basal_gradient[zdofs[i]]
            grad_ot[0] = psi_rv_ot_gradient[xdofs[i]]
            grad_ot[1] = psi_rv_ot_gradient[ydofs[i]]
            grad_ot[2] = psi_rv_ot_gradient[zdofs[i]]
            transmural = -grad_phi

        depth = min(max(depth, 0.0), 1.0)
        w = min(max(w, 0.0), 1.0)
        marker_scalar[sdofs[i]] = ventricle + 1

        # Angles at the endocardium and epicardium, interpolated between the
        # ventricle (w = 1) and the outflow tract (w = 0), and then transmurally
        a = w * angles[ventricle, 0] + (1 - w) * angles[ventricle, 1]
        alpha = a[0] * (1 - depth) + a[1] * depth
        beta = a[2] * (1 - depth) + a[3] * depth

        longitudinal = w * grad_basal + (1 - w) * grad_ot
        # Columns: circumferential, longitudinal and transmural directions
        Q = axis(longitudinal, transmural)
        e_c = Q[:, 0].copy()
        e_l = Q[:, 1].copy()
        e_t = Q[:, 2].copy()

        fiber = np.cos(np.radians(alpha)) * e_c + np.sin(np.radians(alpha)) * e_l
        fiber = normalize(_rotate(fiber, e_l, beta))
        sheet = normalize(e_t - e_t.dot(fiber) * fiber)
        normal = np.cross(fiber, sheet)

        f0[xdofs[i]] = fiber[0]
        f0[ydofs[i]] = fiber[1]
        f0[zdofs[i]] = fiber[2]

        s0[xdofs[i]] = sheet[0]
        s0[ydofs[i]] = sheet[1]
        s0[zdofs[i]] = sheet[2]

        n0[xdofs[i]] = normal[0]
        n0[ydofs[i]] = normal[1]
        n0[zdofs[i]] = normal[2]


def _solve_laplace(mesh, ffun, processed_markers, has_rv, apex_lv, apex_rv, petsc_options):
    if apex_lv is None:
        lv_apex = fiber_laplace.find_apex(
            mesh, ffun, processed_markers["lv"], processed_markers["mv"]
        )
    else:
        lv_apex = np.asarray(apex_lv, dtype=np.float64)
    logger.info(f"LV apex: {lv_apex}")
    rv_apex = None
    if has_rv:
        if apex_rv is None:
            rv_apex = fiber_laplace.find_apex(
                mesh, ffun, processed_markers["rv"], processed_markers["tv"]
            )
        else:
            rv_apex = np.asarray(apex_rv, dtype=np.float64)
        logger.info(f"RV apex: {rv_apex}")

    logger.info("Calculating scalar fields")
    with dolfinx.common.Timer(TIMER_LAPLACE):
        return fiber_laplace.doste_laplacians(
            mesh, ffun, processed_markers, lv_apex, rv_apex, petsc_options=petsc_options
        )


def dolfinx_doste(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags,
    markers: dict[str, list[int]] | dict[str, tuple[int, ...]] | dict[str, int],
    fiber_space: str = "P_1",
    apex_lv: Sequence[float] | None = None,
    apex_rv: Sequence[float] | None = None,
    alpha_endo_lv: float = 60,
    alpha_epi_lv: float = -60,
    beta_endo_lv: float = 20,
    beta_epi_lv: float = -20,
    alpha_endo_rv: float = 90,
    alpha_epi_rv: float = -25,
    beta_endo_rv: float = 0,
    beta_epi_rv: float = -20,
    alpha_endo_ot: float = 90,
    alpha_epi_ot: float = 0,
    beta_endo_ot: float = 0,
    beta_epi_ot: float = 0,
    petsc_options: dict[str, Any] | None = None,
    coordinates: Coordinates | None = None,
) -> io.DosteOutput:
    r"""
    Create fiber, sheet and sheet-normal directions with the rule-based
    method for geometries with outflow tracts of Doste et al. (2019).

    See :mod:`ldrb.doste` for the method and the convention of the angles.

    Arguments
    ---------
    mesh : dolfinx.mesh.Mesh
        The mesh
    ffun : dolfinx.mesh.MeshTags
        A facet function containing markers for the boundaries.
    markers : dict[str, int | list[int]]
        The markers of the boundaries in `ffun`: 'lv' (LV endocardium),
        'epi' (epicardium), 'mv' (mitral valve) and 'av' (aortic valve), and
        for biventricular geometries also 'rv' (RV endocardium), 'tv'
        (tricuspid valve) and 'pv' (pulmonary valve). Other boundaries get
        zero Neumann conditions.
    fiber_space : str
        A string on the form {family}_{degree} which determines the space of
        the fibers, by default "P_1".
    apex_lv : Sequence[float] (optional)
        The coordinates of the LV endocardial apex. The closest dof is used.
        If not provided, the point on the LV endocardium farthest from the
        centre of the mitral valve is used, see :func:`find_apex`.
    apex_rv : Sequence[float] (optional)
        The coordinates of the RV endocardial apex. If not provided, the point
        on the RV endocardium farthest from the centre of the tricuspid valve
        is used.
    alpha_endo_lv, alpha_epi_lv, beta_endo_lv, beta_epi_lv : float
        Fiber and transverse angles at the LV endocardium and epicardium.
    alpha_endo_rv, alpha_epi_rv, beta_endo_rv, beta_epi_rv : float
        Fiber and transverse angles at the RV endocardium and epicardium.
    alpha_endo_ot, alpha_epi_ot, beta_endo_ot, beta_epi_ot : float
        Fiber and transverse angles at the endocardium and epicardium of the
        outflow tracts.
    petsc_options : dict (optional)
        A dictionary with petsc options to pass to the linear solvers.
        If not provided, :func:`ldrb.ldrb.default_petsc_options` is used (conjugate gradients
        with algebraic multigrid). The stages are timed with the same dolfinx timers as
        :func:`ldrb.dolfinx_ldrb`.
    coordinates : cardiac_coordinates.Coordinates (optional)
        The result of ``cardiac_coordinates.compute(mesh, ffun, markers,
        fiber_methods=("doste",))`` on this mesh. Its Laplace solutions, computed with the apices
        of :func:`find_apex` (stored in ``coordinates.options["doste_apex"]``), are used instead of
        solving the problems again. The solutions fix the apices, so ``apex_lv``, ``apex_rv`` and
        ``petsc_options`` are ignored with a warning. Raises ``ValueError`` if the coordinates were
        computed on another mesh or lack the keys ``doste/...``.
    """
    processed_markers = process_markers(markers)
    required = ["lv", "epi", "mv", "av"]
    has_rv = "rv" in processed_markers
    if has_rv:
        required += ["rv", "tv", "pv"]
    missing = [name for name in required if name not in processed_markers]
    if missing:
        raise ValueError(f"Missing markers {missing}, got {list(processed_markers)}")

    if coordinates is not None:
        ignored = [
            n
            for n, v in (
                ("apex_lv", apex_lv),
                ("apex_rv", apex_rv),
                ("petsc_options", petsc_options),
            )
            if v is not None
        ]
        if ignored and mesh.comm.rank == 0:
            logger.warning(
                f"{', '.join(ignored)} ignored: the Laplace solutions are taken from coordinates"
            )
        keys = ["phi", "psi_lv_basal", "psi_lv_ot", "w_lv"]
        if has_rv:
            keys += ["lv_rv", "psi_rv_basal", "psi_rv_ot", "w_rv"]
        if mesh.comm.rank == 0:
            logger.info(f"Apices of the coordinates: {coordinates.options.get('doste_apex')}")
        with dolfinx.common.Timer(TIMER_LAPLACE):
            solutions = laplace_from_coordinates(coordinates, mesh, "doste", keys)
    else:
        solutions = _solve_laplace(
            mesh, ffun, processed_markers, has_rv, apex_lv, apex_rv, petsc_options
        )

    logger.info("Calculating gradients")
    with dolfinx.common.Timer(TIMER_GRADIENTS):
        data, _ = project_gradients(mesh=mesh, scalar_solutions=solutions, fiber_space=fiber_space)
    if not has_rv:
        for name in ["lv_rv_scalar", "w_rv_scalar", "psi_rv_basal_gradient", "psi_rv_ot_gradient"]:
            reference = "w_lv_scalar" if name.endswith("scalar") else "psi_lv_basal_gradient"
            data[name] = np.zeros_like(data[reference])

    angles = np.array(
        [
            [
                [alpha_endo_lv, alpha_epi_lv, beta_endo_lv, beta_epi_lv],
                [alpha_endo_ot, alpha_epi_ot, beta_endo_ot, beta_epi_ot],
            ],
            [
                [alpha_endo_rv, alpha_epi_rv, beta_endo_rv, beta_epi_rv],
                [alpha_endo_ot, alpha_epi_ot, beta_endo_ot, beta_epi_ot],
            ],
        ],
        dtype=np.float64,
    )

    dofs = dofs_from_function_space(mesh, fiber_space)
    f0 = np.zeros_like(data["phi_gradient"])
    s0 = np.zeros_like(f0)
    n0 = np.zeros_like(f0)
    marker_scalar = np.zeros_like(data["phi_scalar"])
    with dolfinx.common.Timer(TIMER_FRAMES):
        compute_fiber_sheet_system(
            f0,
            s0,
            n0,
            marker_scalar,
            dofs[:, 0],
            dofs[:, 1],
            dofs[:, 2],
            dofs[:, 3],
            data["phi_scalar"],
            data["phi_gradient"],
            data["lv_rv_scalar"],
            data["w_lv_scalar"],
            data["psi_lv_basal_gradient"],
            data["psi_lv_ot_gradient"],
            data["w_rv_scalar"],
            data["psi_rv_basal_gradient"],
            data["psi_rv_ot_gradient"],
            angles,
            has_rv,
        )

    Vv = utils.space_from_string(fiber_space, mesh, dim=3)
    V = utils.space_from_string(fiber_space, mesh, dim=1)
    functions = {
        "f0": array_to_function(Vv, f0, "f0"),
        "s0": array_to_function(Vv, s0, "s0"),
        "n0": array_to_function(Vv, n0, "n0"),
        "markers_scalar": array_to_function(V, marker_scalar, "markers_scalar"),
    }
    # Only the owned dofs are computed above
    for f in functions.values():
        f.x.scatter_forward()

    return io.DosteOutput(**functions, **solutions)
