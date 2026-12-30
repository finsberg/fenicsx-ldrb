![_](https://raw.githubusercontent.com/finsberg/fenicsx-ldrb/main/docs/_static/fenicsx-ldrb-logo.png)

[![Create and publish a Docker image](https://github.com/finsberg/fenicsx-ldrb/actions/workflows/docker-image.yml/badge.svg)](https://github.com/finsberg/fenicsx-ldrb/actions/workflows/docker-image.yml)
[![pre-commit](https://github.com/finsberg/fenicsx-ldrb/actions/workflows/pre-commit.yml/badge.svg)](https://github.com/finsberg/fenicsx-ldrb/actions/workflows/pre-commit.yml)
[![Test package](https://github.com/finsberg/fenicsx-ldrb/actions/workflows/main.yml/badge.svg)](https://github.com/finsberg/fenicsx-ldrb/actions/workflows/main.yml)
[![PyPI version](https://badge.fury.io/py/fenicsx-ldrb.svg)](https://badge.fury.io/py/fenicsx-ldrb)
![GitHub License](https://img.shields.io/github/license/finsberg/fenicsx-ldrb)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

# Laplace-Dirichlet Rule-Based (LDRB) algorithm for assigning myocardial fiber orientations


A software for assigning myocardial fiber orientations with Laplace-Dirichlet rule-based algorithms, based on FEniCSx. Two methods are implemented:

- `ldrb.dolfinx_ldrb`: the method of Bayer et al. (2012), for left ventricular and biventricular geometries with a single base

  > Bayer, J.D., Blake, R.C., Plank, G. and Trayanova, N.A., 2012.
  > A novel rule-based algorithm for assigning myocardial fiber orientation
  > to computational heart models. Annals of biomedical engineering, 40(10),
  > pp.2243-2254. https://doi.org/10.1007/s10439-012-0593-5

- `ldrb.dolfinx_doste`: the method of Doste et al. (2019), for biventricular geometries with outflow tracts and four valves (see [Geometries with outflow tracts](#geometries-with-outflow-tracts))

  > Doste, R., Soto-Iglesias, D., Bernardino, G., Alcaine, A., Sebastian, R., Giffard-Roisin, S.,
  > Sermesant, M., Berruezo, A., Sanchez-Quintana, D. and Camara, O., 2019.
  > A rule-based method to model myocardial fiber orientation in cardiac biventricular
  > geometries with outflow tracts. International Journal for Numerical Methods in
  > Biomedical Engineering, 35(4), e3185. https://doi.org/10.1002/cnm.3185


## Getting started
For example if you have a bi-ventricular geometry (e.g from [`cardiac-geometries`](https://github.com/ComputationalPhysiology/cardiac-geometriesx)), you can generate fibers as follows
```python
import cardiac_geometries
import ldrb
import dolfinx

# Generate an idealized BiV geometry
geo = cardiac_geometries.mesh.biv_ellipsoid(outdir=geodir)
# Generate fibers with 60/-60 fibers angles on the endo- and epicardium
system = ldrb.dolfinx_ldrb(
    mesh=geo.mesh,
    ffun=geo.ffun,
    markers=geo.markers,
    alpha_endo_lv=60,
    alpha_epi_lv=-60,
    beta_endo_lv=0,
    beta_epi_lv=0,
    fiber_space="P_2",
)
# Visualize fibers in Paraview
with dolfinx.io.VTXWriter(
    geo.mesh.comm,
    outdir / f"microstructure-viz.bp",
    [system.f0, system.s0, system.n0],
    engine="BP4",
) as vtx:
    vtx.write(0.0)
```
If you now open the file `microstructure-viz.bp` in Paraview (using the ADIOS2VTXReader), select Glyph and choose `f0` as orientation array you can see the fiber orientations similar to the following figure (here I have also added a Calculator to compute the fiber angle)
![_](docs/_static/idealized_biv.png)

Note that you can achieve the the same results using the command line interface
```
ldrb mesh.xdmf --markers-file markers.json --fiber-space P_2 --alpha-endo-lv 60 --alpha-epi-lv -60 --beta-endo-lv 0 --beta-epi-lv 0
```
Note that if you don't specify a different angle for the RV or Septum, then the same angle as the LV will be used.
The mesh file can be an XDMF file (`.xdmf`) or a file written by [io4dolfinx](https://github.com/scientificcomputing/io4dolfinx) with the adios2 (`.bp`) or h5py (`.h5`) backend, e.g. the `geometry.bp` written by [cardiac-geometriesx](https://github.com/ComputationalPhysiology/cardiac-geometriesx). Use the latter for meshes of order higher than 2, which XDMF does not support
```
ldrb geometry.bp --markers-file markers.json
```

### Higher order meshes
Both methods work on meshes of any order. The Laplace problems are solved with Lagrange elements of the same degree as the geometry, so with a curved, higher order mesh the scalar fields, and hence the fibers, are as accurate as the geometry. The fibers can still be represented in any space with `fiber_space`, e.g. `P_2` for a quadratic mesh.

### Hexahedral meshes
Both methods work on hexahedral meshes too, with the fiber spaces `P_1`, `P_2`, `dP_0`, `dP_1` and `Quadrature_2` and on meshes of order 1 and 2, e.g. the meshes [`cardiac-geometries`](https://github.com/ComputationalPhysiology/cardiac-geometriesx) makes with `cell_type="hexahedron"`. See [docs/hexahedral.md](docs/hexahedral.md) for how closely the fibers agree with those on tetrahedral meshes.

### Geometries with outflow tracts
For biventricular geometries that include the outflow tracts and the four valves, such as the [UK Biobank atlas](https://github.com/ComputationalPhysiology/ukb-atlas), you can use the rule-based method of [Doste et al. (2019)](https://doi.org/10.1002/cnm.3185). With `ldrb.dolfinx_ldrb` the four valves have to be marked together as the base, so there is one longitudinal direction from the apex to the base. `ldrb.dolfinx_doste` needs each valve as a separate marker. In each ventricle it blends the direction from the apex to the inflow valve (mitral or tricuspid) with the direction from the apex to the outflow valve (aortic or pulmonary), and it uses separate fiber angles in the LV, the RV and the outflow tracts
```python
import cardiac_geometries
import ldrb

# Mean shape of the UK Biobank atlas at end diastole
geo = cardiac_geometries.mesh.ukb(outdir="ukb", case="ED", create_fibers=False)
m = {name: value[0] for name, value in geo.markers.items()}
system = ldrb.dolfinx_doste(
    mesh=geo.mesh,
    ffun=geo.ffun,
    markers={
        "lv": m["LV_ENDO"],
        "rv": m["RV_ENDO"],
        "epi": m["EPI"],
        "mv": m["MV"],  # mitral valve
        "av": m["AV"],  # aortic valve
        "tv": m["TV"],  # tricuspid valve
        "pv": m["PV"],  # pulmonary valve
    },
    fiber_space="P_2",
)
```
The blend uses a function $w$ that is 1 at the apex and the inflow valve and 0 at the outflow valve. It is returned as `system.w_lv` and `system.w_rv`, together with the other Laplace solutions
![_](docs/_static/ukb_doste_markers_w.png)

The default angles are the ones from the paper, written in the same convention as `ldrb.dolfinx_ldrb` (see `ldrb.doste` for the details). Each of them can be changed with keyword arguments such as `alpha_endo_rv` or `beta_epi_ot`

| | $\alpha$ endo | $\alpha$ epi | $\beta$ endo | $\beta$ epi |
|---|---|---|---|---|
| LV | 60 | -60 | 20 | -20 |
| RV | 90 | -25 | 0 | -20 |
| Outflow tracts | 90 | 0 | 0 | 0 |

The figure below compares the two methods on the UK Biobank mesh, with 60/-60 degrees for `ldrb.dolfinx_ldrb`. The colour shows how far each fiber is inclined from the short-axis plane (0 is circumferential, 90 is longitudinal). Doste et al. give near-circumferential fibers on the RV epicardium and in the outflow tracts, as observed in histology
![_](docs/_static/ukb_doste_fibers.png)

The apex of each ventricle is the point on its endocardium farthest from the inflow valve, unless you pass its coordinates with `apex_lv` and `apex_rv`. The septal interpolation of the paper is not implemented. See the [demo](https://finsberg.github.io/fenicsx-ldrb/demo_doste.html) for a full comparison of the two methods. Note that the command line interface currently only supports `ldrb.dolfinx_ldrb`.

### Laplace solutions come from cardiac-coordinates
The Laplace problems of both methods are solved by [cardiac-coordinates](https://github.com/ComputationalPhysiology/cardiac-coordinates) (`cardiac_coordinates.fiber_laplace`); fenicsx-ldrb builds the fibers from the solutions. cardiac-coordinates is an optional dependency until it is on conda-forge (`pip install fenicsx-ldrb[coordinates]`): without it, fenicsx-ldrb uses a copy of the functions it needs (`ldrb._fallback`, from cardiac-coordinates 0.1.0, with the same results), and the `coordinates=` argument below is not available. The fibers equal those of fenicsx-ldrb 0.5.0, except at dofs where the choice of the apex point is a tie that the old code broke by the MPI partition and the new code breaks the same way on any number of ranks. The functions that solved the problems are deprecated and raise a `DeprecationWarning` when cardiac-coordinates is installed (with the fallback they are silent, since their replacements are in cardiac-coordinates); they will be removed in the next major release:

| Deprecated | Use |
|---|---|
| `ldrb.ldrb.scalar_laplacians(mesh, markers, ffun)` (also `ldrb.scalar_laplacians`) | `cardiac_coordinates.fiber_laplace.bayer_laplacians(mesh, ffun, markers)` |
| `ldrb.ldrb.apex_to_base(mesh, base_marker, ffun, ...)` | `cardiac_coordinates.fiber_laplace.apex_to_base(mesh, ffun, base_markers, ...)` |
| `ldrb.doste.scalar_laplacians` | `cardiac_coordinates.fiber_laplace.doste_laplacians` |
| `ldrb.doste.find_apex` | `cardiac_coordinates.fiber_laplace.find_apex` |
| `ldrb.utils.laplace_space`, `ldrb.utils.closest_dofs` | the functions of the same names in `cardiac_coordinates.fiber_laplace` |
| `ldrb.ldrb.solve_with_exact_bcs`, `ldrb.ldrb.find_cases_and_boundaries` | `cardiac_coordinates.fiber_laplace.bayer_laplacians` (which solves with exact Dirichlet values and finds the cases itself) |
| `ldrb.aha.gernerate_aha_biv(mesh, ffun, markers, ...)` | `cardiac_coordinates.aha.ldrb_aha(mesh, ffun, ldrb.ldrb.transform_markers(markers), ...)` |

To solve the Laplace problems only once when you also need the Cobiveco coordinates, compute them with the fiber methods you need and pass the result with `coordinates=` (the solutions are those of the package's markers, and `petsc_options` of cardiac-coordinates are used):
```python
import cardiac_coordinates, ldrb

coordinates = cardiac_coordinates.compute(mesh, ffun, markers, fiber_methods=("bayer", "doste"))
bayer = ldrb.dolfinx_ldrb(mesh, "P_1", ffun, ldrb_markers, coordinates=coordinates)
doste = ldrb.dolfinx_doste(mesh, ffun, doste_markers, coordinates=coordinates)
```
The fibers equal those of the calls without `coordinates`. The coordinates must have been computed on the same mesh object, with `fiber_methods` containing `"bayer"` (for `dolfinx_ldrb`) or `"doste"` (for `dolfinx_doste`); otherwise a `ValueError` says what is missing. With `coordinates`, `petsc_options`, `apex_lv` and `apex_rv` are ignored with a warning, since the solutions are given (the apices are those stored in the coordinates).

## Installation
## pip
Note that you can install the package with `pip`, but then you need to install FEniCSx separatly, see [download](https://fenicsproject.org/download/)
```
python3 -m pip install fenicsx-ldrb
```

## conda
The package can also be installed with conda, i.e
```
conda install -c conda-forge fenicsx-ldrb
```

## Docker
To pull the latest docker image you can do
```
docker pull ghcr.io/finsberg/fenicsx-ldrb:latest
```
or choose a specific version, e.g. `v0.7.0`, or `main` for the main branch. The entry point of the image is the
`ldrb` command, so give only its arguments:
```
docker run --rm -v $PWD:/home/shared -w /home/shared ghcr.io/finsberg/fenicsx-ldrb:latest --help
```
(Images up to v0.7.0 have no entry point: there, write `ldrb --help`.) To work in Python, start a shell instead:
```
docker run --rm -it -v $PWD:/home/shared -w /home/shared --entrypoint /bin/bash ghcr.io/finsberg/fenicsx-ldrb:latest
```

## AI agent skill

fenicsx-ldrb ships an [agent skill](https://agentskills.io) that helps you assign fibers
on a cardiac mesh: it checks your environment, your facet markers and which method fits the
geometry, asks for the angles and the function space, and computes and checks the fibers. It also
points to the skills of the related packages, e.g. for making the mesh.

- **Claude Code:** `/plugin marketplace add finsberg/fenicsx-ldrb` then
  `/plugin install fenicsx-ldrb@fenicsx-ldrb`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add finsberg/fenicsx-ldrb --skill ldrb-fibers`
- **Manually:** copy [`plugins/fenicsx-ldrb/skills/ldrb-fibers`](https://github.com/finsberg/fenicsx-ldrb/tree/main/plugins/fenicsx-ldrb/skills/ldrb-fibers)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

Then ask for what you want in plain words, for example

> Add fibers with 60/-60 degrees to my biventricular mesh

and the agent loads the skill on its own; or invoke it explicitly (`/fenicsx-ldrb:ldrb-fibers` in Claude Code,
`/ldrb-fibers` if you copied the folder). Update it with `/plugin marketplace update fenicsx-ldrb` or
`npx skills update`.

# Documentation
See https://finsberg.github.io/fenicsx-ldrb


# License
MIT

# Contributors
Henrik Finsberg (henriknf@simula.no)
