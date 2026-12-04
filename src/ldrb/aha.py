import dolfinx

from . import utils


def gernerate_aha_biv(
    mesh: dolfinx.mesh.Mesh,
    ffun: dolfinx.mesh.MeshTags | None = None,
    markers: (dict[str, list[int]] | dict[str, tuple[int, ...]] | dict[str, int] | None) = None,
    base_max: float = 0.75,
    mid_base: float = 0.7,
    apex_mid: float = 0.65,
    function_space: str = "DG_0",
) -> dolfinx.fem.Function:
    """Generate an AHA regions for a biventricle mesh.

    Parameters
    ----------
    mesh : dolfinx.mesh.Mesh
        The mesh to generate the AHA function on.
    ffun : dolfinx.mesh.MeshTags | None, optional
        Facet function, by default None
    markers : dict[str, list[int]]  |  dict[str, tuple[int, ...]]  |  dict[str, int]  |  None
        Markers for the mesh, by default None
    base_max : float, optional
        Maximum value for the base region, by default 0.75
    mid_base : float, optional
        Maximum value for the mid region, by default 0.7
    apex_mid : float, optional
        Maximum value for the apex region, by default 0.65
    function_space : str, optional
        Function space for the AHA function, by default "DG_0"

    Returns
    -------
    dolfinx.fem.Function
        The AHA biventricle function.


    Notes
    -----
    Deprecated: use :func:`cardiac_coordinates.aha.ldrb_aha`, which this function calls. The
    result equals the earlier one on one rank; on several ranks the apex-to-base range is taken
    over all ranks, so the result no longer depends on the number of ranks.

    """
    utils.deprecated("ldrb.aha.gernerate_aha_biv", "cardiac_coordinates.aha.ldrb_aha")
    from cardiac_coordinates.aha import ldrb_aha

    if ffun is None or markers is None:
        raise ValueError("ffun and markers are required")

    return ldrb_aha(
        mesh,
        ffun,
        markers,
        base_max=base_max,
        mid_base=mid_base,
        apex_mid=apex_mid,
        function_space=function_space,
    )
