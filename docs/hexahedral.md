# Hexahedral meshes

Both fiber methods, the one of Bayer et al. (`ldrb.dolfinx_ldrb`) and the one of Doste et al. (`ldrb.dolfinx_doste`), work on hexahedral meshes as well as on tetrahedral ones. Nothing changes in how you call them. Everything else works on hexahedra too:

- the fiber spaces `P_1`, `P_2`, `dP_0`, `dP_1` and `Quadrature_2`;
- meshes of order 2;
- the command line interface (`ldrb mesh.h5 --markers-file markers.json`);
- the Laplace solutions, both from [cardiac-coordinates](https://github.com/ComputationalPhysiology/cardiac-coordinates) and from the copy in fenicsx-ldrb that is used when it is not installed.
- the `coordinates=` argument, with Cobiveco coordinates computed on the hexahedral mesh by cardiac-coordinates 0.5.0 or later.

This is tested in serial and on 2 MPI processes (`tests/test_hexahedral.py`).

## Getting a hexahedral mesh

[cardiac-geometriesx](https://github.com/ComputationalPhysiology/cardiac-geometriesx) (0.27 or later) makes its meshes in hexahedra with `cell_type="hexahedron"`, or `--cell-type hex` on the command line:

```python
import cardiac_geometries
import ldrb

geo = cardiac_geometries.mesh.biv_ellipsoid("biv-hex", cell_type="hexahedron")
system = ldrb.dolfinx_ldrb(mesh=geo.mesh, ffun=geo.ffun, markers=geo.markers)
```

The UK Biobank atlas meshes come in hexahedra with `cardiac_geometries.mesh.ukb(..., cell_type="hexahedron")`, or with `ukb-atlas mesh --cell-type hex` from [ukb-atlas](https://github.com/ComputationalPhysiology/ukb-atlas) (2.4 or later).

## How close are hexahedral fibers to tetrahedral ones?

The fairest comparison uses one domain in both cell types. Each hexahedron of a mesh is split into 24 tetrahedra, around its centre and the centres of its faces, which gives a tetrahedral mesh of the same domain with all the nodes of the hexahedral one. The fibers on the two meshes are then compared node by node.

The tables use LDRB with α = ±60° and β = 0, `P_1` fibers, and the ellipsoids of cardiac-geometriesx. An angle is the angle between two fiber directions, whatever their sign.

### Same domain, hexahedra against tetrahedra

| Geometry | Size | Hex cells | Laplace, 95th pct | f0 median | f0 95th pct | > 45° |
|---|---|---|---|---|---|---|
| LV | psize_ref = 3.0 | 552 | 0.032 | 0.66° | 12.6° | 0.23% |
| LV | psize_ref = 1.5 | 3024 | 0.024 | 0.25° | 1.6° | 0.65% |
| BiV | char_length = 0.5 | 804 | 0.025 | 0.80° | 9.8° | 0.42% |
| BiV | char_length = 0.2 | 10819 | 0.018 | 0.18° | 2.5° | 0.06% |

The "Laplace" column is the largest, over the Laplace solutions, of the 95th percentile of their difference. The solutions run from 0 to 1.

The two meshes agree, and the median and the 95th percentile shrink as the mesh is refined. On the finer LV the share above 45° grows a little: those nodes are all within about 4 mm of the apex, where the direction from the apex to the base is not defined, and most of them are just above 45°.

### Different meshes of the same shape

The table compares each default mesh with a fine tetrahedral mesh of the same ellipsoid (LV: `psize_ref = 1.5`, 12637 cells; BiV: `char_length = 0.15`, 66062 cells), at the nearest node of the fine mesh:

| Geometry | Mesh | Cells | f0 median | f0 95th pct | > 45° |
|---|---|---|---|---|---|
| LV | tetrahedra | 2808 | 2.3° | 25.3° | 3.1% |
| LV | hexahedra | 552 | 2.8° | 25.1° | 1.8% |
| BiV | tetrahedra | 3163 | 1.4° | 8.4° | 0.2% |
| BiV | hexahedra | 804 | 1.6° | 19.5° | 1.7% |
| BiV | hexahedra | 10819 | 2.7° | 31.2° | 4.0% |

For the LV, the hexahedral mesh is as close to the fine mesh as the tetrahedral one, with a fifth of the cells. Comparing at the nearest node adds an error of its own wherever the fibers turn quickly through the wall.

For the BiV, the hexahedral mesh is further away, and refining it (the last row) does not bring it closer. This is not because of the cell type: on one domain the two agree (the first table). The hexahedral and tetrahedral BiV ellipsoids are slightly different shapes, built in different ways (structured blocks against gmsh):

| Mesh | Volume | LV area | RV area | EPI area | BASE area |
|---|---|---|---|---|---|
| tetrahedra | 43.17 | 46.00 | 49.95 | 87.55 | 9.36 |
| hexahedra | 42.84 | 46.04 | 49.87 | 87.31 | 9.31 |

Their volumes agree within 1% and their surface areas within 0.6%. LDRB is sensitive to that difference in a thin band in the outer RV free wall, where the fiber direction changes quickly. So compare fibers on the same geometry, not on two meshes that only look alike.

### Reproducing the numbers

The tables come from

```
python docs/hexahedral_agreement.py
```

run serially from the repository root, with this checkout installed (e.g. `pip install -e .`), fenicsx-ldrb 0.6.0, cardiac-geometriesx 0.27.0, cardiac-geometries-core 2.3.0, ukb-atlas 2.4.0 and DOLFINx 0.12.0.
