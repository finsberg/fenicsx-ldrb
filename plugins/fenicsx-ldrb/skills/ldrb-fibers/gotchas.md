# Gotchas

Checked with fenicsx-ldrb 0.7.0 and DOLFINx 0.12.

## An RV or septum angle of 0 is ignored

`ldrb.dolfinx_ldrb` replaces an RV or septum angle of `0` by the LV angle, without a warning, because it
reads 0 as "not given". For a real zero that differs from the LV, pass a tiny number such as `1e-6`.
`ldrb.dolfinx_doste` is not affected.

## The Python and command-line defaults differ

`ldrb.dolfinx_ldrb` defaults to alpha 40/-50 and beta -65/25; the `ldrb` command defaults to alpha
60/-60 and beta 0. Give all angles in both.

## Misspelt arguments pass silently

`ldrb.dolfinx_ldrb` takes any keyword. An argument it does not know, such as `alpha_endo`, only gives
the log message "The following arguments were not used", and the default angle is used.

## `ldrb.dolfinx_doste` raises "Missing markers"

It got the marker names of a mesh generator (`LV_ENDO`, ...) instead of `lv`, `rv`, `epi`, `mv`,
`av`, `tv`, `pv` ([methods.md](methods.md)), or the mesh is clipped and has no valves. Use
`ldrb.dolfinx_ldrb` for a clipped mesh.

## `fiber_space="P2"` raises a ValueError

The family and the degree need an underscore: `P_2`.

## Fibers near the apex look disordered

The apex-to-base direction is undefined at the apex, so directions within a few millimetres of it
depend on the mesh. Compare two meshes away from the apex.
