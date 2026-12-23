# fenicsx-ldrb on hexahedral meshes (piece 2)

Piece 2 of hexahedral support across the cardiac toolchain. The pieces are:

- 0: cardiac-geometries-core 2.3 (released);
- 4: ukb-atlas 2.4 (released);
- 1: cardiac-geometriesx 0.27 (released);
- 2: fenicsx-ldrb (this piece);
- 3: cardiac-coordinates, for UVC and Cobiveco on hexahedra.

## Intent

The paper should state that the rule-based fiber methods (Bayer's LDRB and Doste's method) support hexahedral meshes, with evidence, instead of listing "no hexahedra" as a limitation. Users have asked for this too.

Piece 2 makes this an official, tested and documented feature of fenicsx-ldrb:

- tests on hexahedra run in CI, serial and on 2 ranks, with and without cardiac-coordinates;
- a docs page says what works and gives numbers for how hex fibers compare with tet fibers.

## What we know (checked 2026-12-23)

### The code is cell-generic

Every step builds on `mesh.basix_cell()` and facet tags, with nothing specific to tetrahedra:

- the element parsing (`utils.parse_element`, `_fallback._space_from_string`, Quadrature included);
- the gradient projection (`ldrb._gradient`);
- the apex search (`find_apex`, `apex_to_base`);
- the Dirichlet conditions (`_locate`);
- the readers (`cli`: XDMF, io4dolfinx `.bp` and `.h5`).

The Laplace solves come from `cardiac_coordinates.fiber_laplace` when cardiac-coordinates is installed, and from the vendored copy in `ldrb/_fallback.py` otherwise. Both copies are the same generic code. Piece 3 (UVC and Cobiveco) is not needed for fibers.

### Spike: LDRB on hex vs tet

LDRB used α = ±60° and β = 0, with P_1 fibers. Angles are `arccos |f·g|`, because fibers are only defined up to sign. The scripts were throwaway, and the method is described below.

**LV ellipsoid.** Each mesh is compared with a fine tet LV (12637 cells) at the nearest dof:

| Mesh | Median | 95th percentile |
|---|---|---|
| Default tet (2808 cells) | 2.3° | 25° |
| Default hex (552 cells) | 2.8° | 25° |

Hex and tet agree.

**BiV ellipsoid, against a fine tet BiV (66062 cells):**

| Mesh | Median | 95th percentile | Share > 45° |
|---|---|---|---|
| Tet, 3163 cells | 1.4° | 8.4° | 0.2% |
| Hex, 804 cells | 1.6° | 19.6° | 1.7% |
| Hex, 10819 cells | 2.7° | 31.2° | 4.0% |

The hex BiV does not converge to the tet BiV. The disagreement is a thin band in the outer RV free wall, about 60° off, which matches the helix angle changing sign. The two geometries agree in volume within 1% and in surface areas within 0.6%.

**BiV, same domain.** Each hex is split into 24 tets (a hex centre and face centres), so the two meshes cover the same domain and share every hex node. They are compared node by node:

| Hex mesh | Laplace solutions, 95th pct difference | f0 median | f0 95th pct | Share > 45° |
|---|---|---|---|---|
| 804 hexes | ≤ 0.025 | 0.80° | 9.8° | 0.42% |
| 10819 hexes | ≤ 0.018 | 0.18° | 2.5° | 0.06% |

On the same domain hex and tet converge to each other.

Conclusion: LDRB is correct on hexahedra. The BiV gap above comes from the two geometries: core's structured hex BiV and gmsh's BiV differ slightly near the RV epicardium, and LDRB's blending of the LV, RV and epicardial frames amplifies that in a thin band. That is a property of the geometries (piece 0), not of fenicsx-ldrb.

## Goals

1. **Tests on hexahedra** in a new `tests/test_hexahedral.py`. The meshes come from cardiac-geometriesx 0.27 (`cell_type="hexahedron"`).
   1. Orthonormal fiber systems on the hex LV and BiV ellipsoids, for the fiber spaces `P_1`, `P_2`, `dP_0`, `dP_1` and `Quadrature_2`. Serial and on 2 ranks.
   2. The exact slab check on the hex slab: the closed form of `test_slab_with_apex_surface_matches_bayer_closed_form`, to 1e-8. The Laplace solutions there are linear, which Q1 represents exactly. Serial and on 2 ranks.
   3. Same-domain agreement: LDRB on the hex LV and BiV ellipsoids, and on the UKB hex BiV, against the same mesh split into 24 tets per hex. The bounds are set from the spike's default-size numbers with margin: f0 95th percentile below 15° and share above 45° below 1% for the BiV; the LV bound is measured the same way. Serial only, because the split builds the global mesh on one rank. A hex-specific bug (a wrong gradient, misplaced boundary conditions) would break this test.
   4. Doste on the UKB hex BiV (`ukb(cell_type="hexahedron")`, with outflow tracts): an orthonormal system, and same-domain agreement as in 3. Serial and on 2 ranks for orthonormality.
   5. Higher order: `biv_ellipsoid(order=2, cell_type="hexahedron")` with `P_1` and `P_2` fibers, orthonormal (mirrors `test_biv_higher_order`).
   6. The CLI on a hex mesh file: a cgx hex `biv_ellipsoid` saved through io4dolfinx (`.h5`, and `.bp` if adios2 is present) gives a `microstructure.bp` (mirrors `test_cli_biv_io4dolfinx`).
2. **A test helper** `tests/hexsplit.py` with `split_hexahedra(mesh, ffun) -> (tet_mesh, tet_ffun)`. It is serial and conforming: it adds a centre per hex and per face, and fans each tagged boundary quad into 4 tagged triangles. Tests 1.3 and 1.4 and the docs script use it.
3. **Docs page `docs/hexahedral.md`**, in `_toc.yml` after the demos (my call: a static page, not a notebook, so the docs build doesn't run large meshes). It says:
   - what works on hexahedra: LDRB and Doste, every fiber space, order 2, the CLI, and both Laplace paths (cardiac-coordinates and the fallback);
   - how to get hex meshes (cgx `cell_type="hexahedron"`, ukb-atlas `--cell-type hex`);
   - the same-domain agreement table at two sizes, showing convergence;
   - the LV hex vs tet table;
   - the BiV geometry note: hex and tet BiV ellipsoids are slightly different shapes, so their fibers differ in a thin RV epicardial band. Compare on the same domain.

   A committed script, `docs/hexahedral_agreement.py`, regenerates the tables (like `tests/data/make_fiber_references.py`), and the page names the command and the versions.
4. **README:** one line pointing to the page.
5. **Dependencies:** in the `test`, `demos` and `docs` extras, `cardiac-geometriesx>=0.27.0` and `ukb-atlas>=2.4.0`.

## Non-goals

- Changes to the library code, unless a test finds a bug. Then fix it test-first and say so in the PR.
- The BiV geometry difference between core's hex BiV and gmsh's BiV. It is noted in the docs and in the PR for Henrik to take up in core if he wants.
- UVC and Cobiveco on hexahedra (piece 3). The `coordinates=` argument with a hex mesh is not tested here.
- A hex demo notebook, mixed meshes, and stored hex regression references (`tests/data/fibers` stays tet only: the same-domain and exact checks carry the evidence).
- A fenicsx-ldrb release. Henrik bumps the version.

## Anti-goals

- No bounds loose enough to pass a broken hex path. Each new test must fail if, for example, the gradients or the boundary conditions were wrong on hexahedra. The same-domain bounds come from measured numbers with a modest margin, and the slab is exact.
- No change to the behaviour or results on tetrahedra. The existing regression tests stay as they are.
- No skipped tests disguised as coverage. Serial-only tests say why in the skip reason.

## Constraints

- CI runs on the DOLFINx stable and nightly images (`main.yml`), on 2 ranks (`mpi.yml`), and once without cardiac-coordinates. The new tests run in all of them.
- cgx 0.27 needs DOLFINx ≥ 0.10. That is fine for the CI images. The leftover `v0.9.0` condition on the coverage upload in `main.yml` never matches, and is out of scope.
- Keep the runtime modest. The split tests use the default sizes (about 800 hexes and 19k tets for the BiV).
- Run pre-commit twice and gate on the second run. Commit and push only with Henrik's OK.

## Approaches

- **A. Tests only.** Cheapest, but the paper gets no numbers.
- **B. Tests plus a docs section with numbers.** Chosen by Henrik (2026-12-23). The spike changed what "numbers" means: the evidence is the same-domain comparison, because comparing the hex and tet BiV ellipsoids mixes in a geometry difference.
- **Stored hex regression references** (like the tet ones in `tests/data`): rejected. They detect change but not correctness, and the same-domain and exact checks do both.

## Left to the builder

- The exact LV and UKB bounds for goal 1.3. Measure at the default sizes and add margin, the same way as for the BiV.
- Fixture layout (session-scoped hex geometries, as in `test_ldrb.py`) and test names.
- Whether `docs/hexahedral_agreement.py` also prints the s0 and n0 rows.
