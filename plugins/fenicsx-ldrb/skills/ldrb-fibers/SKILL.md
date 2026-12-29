---
name: ldrb-fibers
description: Assign rule-based myocardial fiber, sheet and sheet-normal directions on LV and BiV dolfinx meshes with fenicsx-ldrb, using the Laplace-Dirichlet method of Bayer et al. 2012 or the outflow-tract method of Doste et al. 2019, from Python or the ldrb command line. Use when the user wants fibers (f0, s0, n0) on a heart mesh they already have, asks which fiber angles, method or function space to use, or gets missing-marker errors from ldrb.
---

# Myocardial fibers with fenicsx-ldrb

fenicsx-ldrb solves a few Laplace problems between the heart's surfaces and turns their gradients,
with prescribed angles, into fiber (`f0`), sheet (`s0`) and sheet-normal (`n0`) fields on a dolfinx
mesh. It needs a mesh whose endocardial, epicardial and basal facets are tagged.

If the user has no mesh yet, start with the skill **cardiac-geometries**: its generators call this
package with `create_fibers=True`, so the user may not need this skill at all.

Work through the five steps in order. Ask one question at a time.

Reference files (read when a step needs them):
- [install.md](install.md): pip, conda, Docker, and the optional cardiac-coordinates
- [methods.md](methods.md): the two methods, markers, angles, outputs and the command line
- [gotchas.md](gotchas.md): settings that fail or silently give other fibers than intended

## Step 1: Check the environment

```bash
python3 -c "import dolfinx, ldrb, importlib.metadata as m; print(dolfinx.__version__, m.version('fenicsx-ldrb'))"
```

This skill describes fenicsx-ldrb 0.7. If the import fails, go to [install.md](install.md). Ask
before you install anything.

## Step 2: Interview the user

Skip a topic when the answer is clear or would not change what you compute.

1. **The mesh**: how it is loaded, LV or BiV, and which facet tags mark which surface. List them
   (`np.unique(ffun.values)`) instead of trusting a description.
2. **The base**: one flat base, or separately tagged valves with outflow tracts? This decides the method.
3. **The angles**, for the fibers (alpha) and the sheets (beta), at the endocardium and
   epicardium, and whether the RV and the septum differ from the LV.
4. **The function space** their solver evaluates the fibers in.

## Step 3: Propose alternatives

Propose options with trade-offs, recommend one, and wait for a yes. The choices that matter:

- **Method.** `ldrb.dolfinx_ldrb` (Bayer) works for an LV or a BiV and treats all of the base as
  one. `ldrb.dolfinx_doste` needs each valve tagged separately (mitral and aortic for an LV, all
  four for a BiV), and gives realistic fibers in the RV and the outflow tracts.
- **Angles.** The defaults of `ldrb.dolfinx_ldrb` are those of the paper (alpha 40/-50, beta
  -65/25), not the 60/-60 with beta 0 that many studies use. State the angles in every call.
- **Space.** `P_1` for viewing and simple use; a quadrature space of the solver's degree for
  mechanics, which avoids interpolated fibers that are no longer unit length.

## Step 4: Compute

```python
import cardiac_geometries
import ldrb

geo = cardiac_geometries.mesh.biv_ellipsoid("biv", create_fibers=False)
system = ldrb.dolfinx_ldrb(
    mesh=geo.mesh,
    ffun=geo.ffun,
    markers=geo.markers,
    alpha_endo_lv=60,
    alpha_epi_lv=-60,
    beta_endo_lv=0,
    beta_epi_lv=0,
    fiber_space="P_1",
)
f0, s0, n0 = system.f0, system.s0, system.n0
```

With another mesh, pass `markers` as `{"lv": [1], "rv": [2], "epi": [3], "base": [4]}` (leave out
`rv` for an LV). See [methods.md](methods.md) for Doste's markers.

## Step 5: Check, then hand over

1. The markers are right: every tag occurs in `ffun.values`, and each tag is on the surface it is
   named after ([methods.md](methods.md), "Check the markers"). The fibers do not show this: with
   swapped or absent tags they can still be finite, unit length and orthogonal.
2. The transmural turn is right: view `f0` in ParaView, or compare the angle on `lv` and `epi` with
   the angles asked for.
3. For a BiV, `system.markers_scalar` splits LV, RV and septum where the user expects.

Hand over the fields with the method, all the angles, the function space and the version.

## Related skills

These packages are made to work together, and each has a skill of its own. Hand over to it when the
task moves there.

| Skill | Repository | Use it when |
|---|---|---|
| **cardiac-geometries-core-meshing** | `ComputationalPhysiology/cardiac-geometries-core` | an idealised shape is wanted as a gmsh `.msh` file, for a solver other than dolfinx; or what an ellipsoid or cylinder parameter means |
| **cardiac-geometries** | `ComputationalPhysiology/cardiac-geometriesx` | the task needs a dolfinx mesh with markers, fibers, regions or coordinates in one file; the place to start when several packages are involved |
| **ukb-atlas-meshing** | `ComputationalPhysiology/ukb-atlas` | an anatomical heart from the UK Biobank atlas is wanted as surfaces, a `.msh` file or corresponding points, without dolfinx |
| **mesh-warping** | `ComputationalPhysiology/fenicsx-warp` | many shapes with the same mesh topology are wanted, or an extreme shape cannot be meshed directly |
| **ventricular-coordinates** | `ComputationalPhysiology/cardiac-coordinates` | apicobasal, transmural or rotational coordinates, or AHA and RV regions, are needed on a BiV or LV mesh |

If a skill is not installed, offer the user its install command,
`npx skills add REPOSITORY --skill SKILL`, or read it at
`https://raw.githubusercontent.com/REPOSITORY/main/plugins/PACKAGE/skills/SKILL/SKILL.md`, where
`PACKAGE` is the last part of `REPOSITORY`.

## Ground rules

- Take arguments from the installed signature
  (`python3 -c "import ldrb; help(ldrb.dolfinx_ldrb)"`).
- Say which convention the angles follow; other codes flip the sign.
- Recompute fibers whenever the mesh is refined, warped or replaced. Rotate them with the mesh when
  it is rotated.
- Cite the paper of the method used.
