# LDRB and Doste on Hexahedral Meshes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Test and document fenicsx-ldrb's fiber methods on hexahedral meshes, with same-domain evidence that hex fibers are correct.

**Architecture:** No library changes are expected, because the code is cell-generic. The work has four parts:

- a serial test helper splits a hex mesh into a conforming tet mesh on the same domain (24 tets per hex);
- new tests compare LDRB and Doste on the two meshes node by node, and check orthonormality, an exact slab solution, order 2 and the CLI on hexahedra;
- a docs page reports the agreement numbers;
- a committed script regenerates them.

**Tech Stack:** DOLFINx 0.12 (container `/dolfinx-env`), cardiac-geometriesx 0.27 (`cell_type="hexahedron"`), cardiac-geometries-core 2.3, ukb-atlas 2.4, pytest, numpy.

**Spec:** `docs/superpowers/specs/2026-12-23-hexahedral-meshes-design.md`

## Global Constraints

- Branch `feat/hexahedral-meshes` in `third_party/fenicsx-ldrb`. Commit only with Henrik's OK, and confirm before pushing.
- **Test environment:**
  - Python is `/dolfinx-env/bin/python`.
  - A deps folder `/home/shared/sandbox/deps-ldrb-hex` holds `cardiac-geometriesx==0.27.0` (`pip install --no-deps --target`).
  - Test command (always extend `$PYTHONPATH`, never replace it):
    `PYTHONPATH=/home/shared/third_party/fenicsx-ldrb/src:/home/shared/sandbox/deps-ldrb-hex:/home/shared/sandbox/deps-hex:$PYTHONPATH /dolfinx-env/bin/python -m pytest -q -p no:cacheprovider`
  - Prefix `mpirun -n 2` for 2 ranks.
- **The fallback run:** to test without cardiac-coordinates, put `/tmp/claude-0/s/607233395835/scratchpad/nocoords` first on `PYTHONPATH`. It holds a stub package that raises `ImportError`.
- **Dependencies:** in the `test` and `demos` extras of `pyproject.toml`, `cardiac-geometriesx>=0.27.0` and `ukb-atlas>=2.4.0`. `docs` gets them through `fenicsx-ldrb[demos]`.
- **No library changes**, unless a test finds a bug. Then fix it test-first and ledger it as a ruling.
- **Tets unchanged:** the existing tests and `tests/data` stay as they are.
- **Serial-only tests** skip on more than one rank with the reason `"the split builds the global mesh on one rank"`. Tests that must also pass on 2 ranks get `@pytest.mark.mpi`.
- **Angles** are `degrees(arccos(min(|f·g|, 1)))`, because fibers are only defined up to sign.
- **The BiV same-domain bound:** f0 95th percentile < 15°, share above 45° < 1% (the spike measured 9.8° and 0.42%).
- Run pre-commit twice and gate on the second run's exit status. Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Node matching in the split:** P1 dofs are not geometry nodes. `p1_values_at_nodes` must map through the cell dofmaps. A wrong map would make every agreement test meaningless. The helper test pins it with a known linear field.
2. **The split's facet tags:** every tagged quad must give exactly 4 triangles with the same tag, and untagged facets none. The helper test checks the tagged area per tag.
3. **Bounds that pass a broken hex path:** the agreement test must fail if the hex fibers were wrong. Task 3 checks this by perturbing the hex fibers (a 90° rotation in one region, or a swap of f0 and s0) and watching the test fail.
4. **UKB hex with valves (Doste):** the hex mesh must have all four valve markers. Otherwise skip with a clear reason; don't fail on a missing key.
5. **Runtime:** the default sizes keep each new test under about a minute. Note any test above that in the ledger.

---

### Task 1: Dependency floors and the split helper

**Files:**
- Modify: `pyproject.toml` (the `test` and `demos` extras)
- Create: `tests/hexsplit.py`
- Test: `tests/test_hexsplit.py`

**Interfaces:**
- Produces:
  - `split_hexahedra(mesh: dolfinx.mesh.Mesh, ffun: dolfinx.mesh.MeshTags) -> tuple[dolfinx.mesh.Mesh, dolfinx.mesh.MeshTags, np.ndarray]`. It returns the tet mesh, its facet tags, and `nodes`: for each geometry node of the hex mesh (in `mesh.geometry.x` order), the index of the same point in the tet mesh's `geometry.x`. It is serial only and order 1 only (raises `ValueError` otherwise).
  - `p1_values_at_nodes(f: dolfinx.fem.Function) -> np.ndarray`: shape `(num_geometry_nodes, block_size)`. These are the values of a P1 (scalar or vector) function at the geometry nodes, in `geometry.x` order. It uses `f.function_space.dofmap.list` and `mesh.geometry.dofmaps[0]`, which have the same shape for P1 on an order-1 mesh.
  - `angles(a: np.ndarray, b: np.ndarray) -> np.ndarray`: row-wise angles in degrees as in Global Constraints.

- [ ] **Step 1: Install the deps folder**
  - Run `/dolfinx-env/bin/python -m pip install -q --no-deps --target /home/shared/sandbox/deps-ldrb-hex "cardiac-geometriesx==0.27.0"`.
  - Expected: with the test `PYTHONPATH`, `importlib.metadata.version("cardiac-geometriesx")` is `0.27.0`, and `ukb-atlas` is `2.4.0` (from deps-hex).
- [ ] **Step 2: Raise the floors**
  - In `pyproject.toml`, both `"cardiac-geometriesx>=0.16.0"` become `"cardiac-geometriesx>=0.27.0"`, and both `"ukb-atlas>=2.1.0"` become `"ukb-atlas>=2.4.0"`.
- [ ] **Step 3: Write the failing tests** in `tests/test_hexsplit.py`. Each is serial-only.
  - `test_split_unit_cube`: `dolfinx.mesh.create_unit_cube(comm, 2, 2, 2, cell_type=hexahedron)`, with the boundary facets at x = 0 tagged 1 and those at x = 1 tagged 2. Assert:
    - the tet mesh has `8 * 24` cells;
    - its volume is 1 to 1e-12;
    - the tagged facet area per tag is 1.0 to 1e-12;
    - the tag count is `4 *` the hex count per tag;
    - `tet.geometry.x[nodes]` equals `mesh.geometry.x` exactly.
  - `test_p1_values_at_nodes_linear`: on both meshes, interpolate `x + 2y + 3z` into P1 and a vector field `(x, y, z)` into vector P1. Assert that `p1_values_at_nodes` equals the field at `geometry.x`, and that the hex values equal the tet values at `nodes`, to 1e-12.
  - `test_split_refuses_order_2`: an order-2 hex mesh (for example a cgx `lv_ellipsoid(order=2, cell_type="hexahedron")`) raises `ValueError` matching `"order 1"`.
  - `test_angles_sign_free`: `angles(v, -v)` is 0, and `angles(e_x, e_y)` is 90.
- [ ] **Step 4: Check that they fail.** Run the test command on `tests/test_hexsplit.py`.
  - Expected: `ModuleNotFoundError: No module named 'hexsplit'` (or collection errors).
- [ ] **Step 5: Implement `tests/hexsplit.py`.**
  - Vertices are lexicographic. Each face is listed in cyclic order: `[(0, 1, 3, 2), (0, 1, 5, 4), (0, 2, 6, 4), (1, 3, 7, 5), (2, 3, 7, 6), (4, 5, 7, 6)]`.
  - The new points are a hex centre (the mean of its 8 nodes) and, once per face keyed by the sorted node tuple, a face centre (the mean of its 4 nodes).
  - Tets are `[q[k], q[k+1], face_centre, hex_centre]` for k = 0..3 on each face.
  - Facets: `entities_to_geometry(mesh, 2, ffun.indices)` gives each quad in dolfinx order. Reorder it cyclically (0, 1, 3, 2) and fan it into 4 triangles around its face centre.
  - `create_mesh` with a P1 tet coordinate element.
  - `nodes` comes from `geometry.input_global_indices`.
  - The triangles map to tet vertices through the cell closures. The facet tags come from `meshtags_from_entities`.
- [ ] **Step 6: Check that they pass.** Run the same command. Expected: 4 passed.
- [ ] **Step 7: Commit:** `git commit -m "tests: hexsplit helper (hex -> 24 conforming tets per cell); require cgx>=0.27, ukb-atlas>=2.4"` with `pyproject.toml tests/hexsplit.py tests/test_hexsplit.py`.

### Task 2: Fiber methods on hexahedra (orthonormality, exact slab, order 2, CLI)

**Files:**
- Create: `tests/test_hexahedral.py`

**Interfaces:**
- Consumes: the cgx generators with `cell_type="hexahedron"`.
- Produces: session fixtures `hex_lv`, `hex_biv`, `hex_slab` and `hex_ukb`. Each is a cgx `Geometry`, built as in `test_ldrb.py` / `test_doste.py`:
  - `outdir` comes from `comm.bcast(tmpdir_factory.mktemp(...))`;
  - `hex_lv` adds the `lv`/`epi`/`base` marker aliases;
  - `hex_slab` adds `lv`=Y0, `epi`=Y1, `base`=Z1, `apex`=Z0;
  - `hex_ukb` is `cardiac_geometries.mesh.ukb(outdir, cell_type="hexahedron", create_fibers=False)`.

  Task 3 reuses them.

- [ ] **Step 1: Write the tests.** All are `@pytest.mark.mpi`. Copy `owned_vectors` and `assert_orthonormal_fiber_system` from `test_ldrb.py` into the file, as the existing test files do.
  - `test_hex_ldrb_orthonormal[lv|biv][P_1|P_2|dP_0|dP_1|Quadrature_2]`: run `ldrb.dolfinx_ldrb`; `assert_orthonormal_fiber_system`. The BiV uses `markers=geo.markers`, as `test_biv_higher_order` does.
  - `test_hex_slab_matches_bayer_closed_form`: the body of `test_slab_with_apex_surface_matches_bayer_closed_form` on `hex_slab`, with the same `atol=1e-8`.
  - `test_hex_biv_higher_order[P_1|P_2]`: `biv_ellipsoid(order=2, cell_type="hexahedron")`; `degree(system.lv) == 2`; orthonormal.
  - `test_hex_doste_orthonormal[P_1|P_2]`:
    - run `ldrb.dolfinx_doste` on `hex_ukb`, with the markers of `test_doste.biv_markers` (LV_ENDO, RV_ENDO, EPI, MV, AV, TV, PV);
    - assert it is orthonormal and `n0 == f0 × s0`;
    - skip with a clear reason if a valve marker is missing.
  - `test_cli_hex_io4dolfinx[.h5|.bp]`: as `test_cli_biv_io4dolfinx` with `order=1` and `cell_type="hexahedron"`; `microstructure.bp` loads. Skip `.bp` if adios2 is missing, as the existing test does.
- [ ] **Step 2: Run them, serial and on 2 ranks.**
  - Expected: all pass, because the code is cell-generic.
  - A failure is a real hex bug. Use superpowers:systematic-debugging, fix it test-first in `src/ldrb`, and ledger it.
  - These tests have no RED step against missing code: they pin existing behaviour. Ledger that as a ruling.
- [ ] **Step 3: Run them in the fallback environment** (serial). Expected: all pass.
- [ ] **Step 4: Commit:** `git commit -m "tests: LDRB and Doste on hexahedra (orthonormal, exact slab, order 2, CLI)"` with `tests/test_hexahedral.py`.

### Task 3: Same-domain agreement (hex vs its tet split)

**Files:**
- Modify: `tests/test_hexahedral.py`

**Interfaces:**
- Consumes: `split_hexahedra`, `p1_values_at_nodes` and `angles` (Task 1), and the fixtures (Task 2).

- [ ] **Step 1: Write the tests.** All are serial-only.
  - `test_hex_ldrb_agrees_with_tet_split[lv|biv|ukb]`:
    - split the hex mesh, and run `dolfinx_ldrb` (P_1, the defaults) on both meshes, with the same markers;
    - for UKB the markers are `lv`=LV_ENDO, `rv`=RV_ENDO, `epi`=EPI, `base`=[MV, AV, TV, PV];
    - compare f0, s0 and n0 at the hex nodes: `angles(p1_values_at_nodes(hex.f0), p1_values_at_nodes(tet.f0)[nodes])`;
    - assert the 95th percentile and the share above 45° are below that geometry's bounds;
    - also compare `fiber_laplace.bayer_laplacians` on both meshes: 95th percentile of `|difference|` below 0.05 for every field.
  - `test_hex_doste_agrees_with_tet_split`: the same comparison with `dolfinx_doste` on `hex_ukb` and its split.
- [ ] **Step 2: Measure.** Run the tests with the bounds printed (and the assertions temporarily disabled) and read the numbers.
  - Expected for the BiV: near 9.8° and 0.42%.
  - Set the bounds from the measurements:
    - BiV: < 15° and < 1%, per Global Constraints;
    - LV and UKB: the 95th percentile bound is `ceil(1.5 * measured)` degrees, and the share bound is `max(1%, 2 * measured)`.
  - Ledger each measured number and bound as a ruling.
- [ ] **Step 3: Check that the tests can fail.** Temporarily rotate the hex f0 by 90° about n0 wherever the hex mesh's `x > 0`, in a local edit of the test. Watch the BiV agreement test fail, then revert the edit.
  - Expected: FAIL on the f0 bound.
  - Ledger it as `Task 3: RED by perturbation`.
- [ ] **Step 4: Run** `tests/test_hexahedral.py` serially, and in the fallback environment. Expected: all pass.
- [ ] **Step 5: Commit:** `git commit -m "tests: hex fibers agree with the same mesh split into tets (LDRB lv/biv/ukb, Doste ukb)"`.

### Task 4: Docs page, agreement script, README

**Files:**
- Create: `docs/hexahedral_agreement.py`, `docs/hexahedral.md`
- Modify: `_toc.yml` (a caption `Hexahedral meshes` with `docs/hexahedral.md`, after the Demo part), `README.md` (a `### Hexahedral meshes` section after `### Higher order meshes`)

**Interfaces:**
- Consumes: `tests/hexsplit.py`. The script adds `Path(__file__).parents[1] / "tests"` to `sys.path` and says so in its docstring.

- [ ] **Step 1: Write `docs/hexahedral_agreement.py`** (serial). `python docs/hexahedral_agreement.py` prints markdown tables:
  - (a) same-domain agreement, hex vs its tet split. BiV at `char_length` 0.5 and 0.2; LV at `psize_ref` 3 and 1.5. Columns: hex cells, Laplace 95th percentile max over fields, f0 median, f0 95th percentile, share above 45°.
  - (b) LV hex vs tet against a fine tet LV (`psize_ref=1.5`), at the nearest dof (`scipy.spatial.cKDTree`). Columns: mesh, cells, median, 95th percentile.
  - (c) the versions of fenicsx-ldrb, cardiac-geometriesx, cardiac-geometries-core, ukb-atlas and DOLFINx.
- [ ] **Step 2: Run it.** Expected: the BiV rows are close to the spec's (0.80° / 9.8° / 0.42% at 804 hexes; 0.18° / 2.5° / 0.06% at 10819 hexes). Paste the output into the page.
- [ ] **Step 3: Write `docs/hexahedral.md`.**
  - What works on hexahedra: LDRB and Doste, every fiber space, order 2, the CLI, and both Laplace paths.
  - How to make hex meshes: cgx `cell_type="hexahedron"` / `--cell-type hex`; ukb-atlas `mesh --cell-type hex`.
  - The two tables, with the command and the versions.
  - The BiV geometry note: core's hex BiV ellipsoid and gmsh's tet BiV are slightly different shapes. Their LDRB fibers differ in a thin band in the outer RV free wall, where the helix angle changes sign; compare on the same domain.
  - Write it in plain words, for users of the package.
- [ ] **Step 4: Add the README section.** Two to four sentences: both methods work on hexahedral meshes, plus a link to the page. Then add the `_toc.yml` entry.
- [ ] **Step 5: Check.**
  - `python -c "import yaml; yaml.safe_load(open('_toc.yml'))"` succeeds.
  - `jupyter-book build` is not run, because the container cannot render pyvista.
  - pre-commit passes on the new files.
- [ ] **Step 6: Commit:** `git commit -m "docs: hexahedral meshes (what works, same-domain agreement numbers, BiV geometry note)"`.

## Final checks

- [ ] Full suite, serial. Expected: all pass, with no new failures against `origin/main`.
- [ ] Full suite on 2 ranks (`mpirun -n 2`). Expected: all pass; the serial-only tests are skipped with the reason.
- [ ] Full suite in the fallback environment. Expected: all pass.
- [ ] pre-commit on all changed files: run it twice, and the second run must exit 0.
- [ ] Write the PR body to `/home/shared/pr-ldrb-hexahedral-meshes.md`, ending with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.
