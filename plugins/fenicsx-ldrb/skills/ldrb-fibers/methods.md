# Methods, markers and outputs

## Markers

`markers` maps a boundary to its facet tag or tags in `ffun`.

| Method | Required keys | Optional |
|---|---|---|
| `ldrb.dolfinx_ldrb` | `lv`, `epi`, `base` | `rv` (makes it a BiV), `apex` |
| `ldrb.dolfinx_doste` | `lv`, `epi`, `mv`, `av` | `rv` (makes it a BiV, and then `tv` and `pv` are required) |

`ldrb.dolfinx_ldrb` also takes the markers of cardiac-geometriesx and ukb-atlas as they are
(`geo.markers`). `ldrb.dolfinx_doste` does not: rename them.

```python
import cardiac_geometries
import ldrb

geo = cardiac_geometries.mesh.ukb("ukb", mode=-1, case="ED", create_fibers=False)
tags = {name: tag for name, (tag, dim) in geo.markers.items()}
system = ldrb.dolfinx_doste(
    mesh=geo.mesh,
    ffun=geo.ffun,
    markers={
        "lv": tags["LV_ENDO"],
        "rv": tags["RV_ENDO"],
        "epi": tags["EPI"],
        "mv": tags["MV"],
        "av": tags["AV"],
        "tv": tags["TV"],
        "pv": tags["PV"],
    },
    fiber_space="P_1",
)
```

### Check the markers

Print the extent of each marked surface, here for `markers` with this package's own keys and lists
of tags:

```python
import dolfinx
import numpy as np

mesh.topology.create_connectivity(2, 0)
for name, tags in markers.items():
    for tag in tags:
        assert tag in ffun.values, f"{name}: no facets with tag {tag}"
    facets = np.concatenate([ffun.find(tag) for tag in tags])
    nodes = dolfinx.mesh.entities_to_geometry(mesh, 2, facets)
    print(name, len(facets), np.ptp(mesh.geometry.x[nodes.ravel()], axis=0))
```

`epi` encloses the cavities, so it must have the largest extent; if `lv` or `rv` is larger, they are
swapped. The extents do not tell `lv` from `rv`: view the facet tags in ParaView for that.

## Angles, in degrees

alpha is the fiber angle (0 is circumferential, 90 is longitudinal) and beta the sheet angle.
Arguments are named `alpha_endo_lv`, `alpha_epi_lv`, `beta_endo_lv`, `beta_epi_lv`, and the same
with `_rv`, `_sept` (Bayer) or `_ot` (Doste, the outflow tracts).

| Default | alpha endo | alpha epi | beta endo | beta epi |
|---|---|---|---|---|
| Bayer in Python, LV (RV and septum follow the LV) | 40 | -50 | -65 | 25 |
| Doste, LV | 60 | -60 | 20 | -20 |
| Doste, RV | 90 | -25 | 0 | -20 |
| Doste, outflow tracts | 90 | 0 | 0 | 0 |

The `ldrb` command has other defaults, and its RV and septum alphas do not follow the LV: see
[Command line](#command-line).

## Function spaces

`fiber_space` is `family_degree` with an underscore: `P_1`, `P_2`, `DG_0`, `DG_1`, `Quadrature_4`.
Both methods work on tetrahedra and hexahedra, on meshes of order 1 and 2, and under MPI.

## Output

`ldrb.dolfinx_ldrb` and `ldrb.dolfinx_doste` return a named tuple with `f0`, `s0`, `n0`,
`markers_scalar` and the Laplace solutions. Write `P_1` or `P_2` fields for ParaView with
`dolfinx.io.VTXWriter`; quadrature fields cannot be written that way.

## Sharing the Laplace solutions with the coordinates

When the user also needs Cobiveco coordinates, compute those first and pass them on; the fibers are
the same:

```python
import cardiac_coordinates
import cardiac_geometries
import ldrb

geo = cardiac_geometries.mesh.ukb("ukb", mode=-1, case="ED", create_fibers=False)
coordinates = cardiac_coordinates.compute(geo.mesh, geo.ffun, geo.markers, fiber_methods=("bayer",))
system = ldrb.dolfinx_ldrb(
    mesh=geo.mesh, ffun=geo.ffun, markers=geo.markers, coordinates=coordinates
)
```

Use the same mesh object, and `"doste"` in `fiber_methods` for `ldrb.dolfinx_doste`.

## Command line

Bayer's method only. The mesh is an XDMF file or an io4dolfinx file (`.h5`, `.bp`), such as the
`geometry.h5` of cardiac-geometriesx.

```bash
ldrb biv/geometry.h5 --markers-file markers.json \
    --alpha-endo-lv 50 --alpha-epi-lv -50 \
    --alpha-endo-rv 50 --alpha-epi-rv -50 \
    --alpha-endo-sept 50 --alpha-epi-sept -50 \
    --fiber-space P_1 --output fibers --overwrite
```

For a BiV, give all six alphas: those of the RV and the septum are 60/-60 unless given, whatever the
LV angles are.

It writes `fibers/microstructure.bp`. Without `--overwrite` an existing file is kept, so a rerun with
new angles leaves the old fibers in it. `markers.json` holds this package's own keys, for example
`{"lv": [3], "rv": [4], "epi": [1], "base": [2]}`. To put fibers into a cardiac-geometriesx file,
use that package's `geox` command `fibers` instead.
