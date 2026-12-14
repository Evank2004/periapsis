# How it works

You can use periapsis without deriving the orbit. This page gives a little
context for interpreting your data and choosing a fitter.

## From orbit to measurements

An orbit is described by elements such as its period, shape, size and
orientation. periapsis uses them to predict what we observe: a star's
position on the sky, its velocity along the line of sight, or both. A
joint fit combines the data sets to constrain an orbit. 

## Full and linearized fitters

Period, eccentricity and time of periapsis (or parameters that can transform to them) enter the model non-linearly.
Other parameters enter linearly and can be solved for directly once
those three are specified.

Linearized fitters sample the non-linear parameters and solve for the
linear ones at each step. This means fewer sampled dimensions. Full
fitters sample the free parameters directly, which is more flexible when you need to
set priors on additional parameters. See [Fitting an orbit](fitting.md#fitters)
to choose between them.

## Units and conventions

Give each data set its units; you don't need to convert measurements
yourself. Priors can also have specified units, or will default to the units attached to the data. All parameters are returned in the results object [Results and plots](results.md#results-diagnostics) with the unit specified in the priors or data class, or any unit specified. 

<div class="table-wrap" markdown="1">

| Quantity/Parameter | Unit used when no prior unit is specified|
| --- | --- |
| Times and periods (`P`, `Tp`) | Input `t` unit |
| Physical positions and orbit sizes (`a1`, `dalpha`, ...) | Input `x` unit when `x` is a length; otherwise AU |
| Angular positions and orbit sizes (`a1_ang`, `dalpha_ang`,...) | Input `x` unit when `x` is angular; otherwise radians|
|Proper motions | Matching position unit per input time unit (`x`/`t`); otherwise canonical units |
| Radial velocities (`K1`, `gamma`, ...) | Input `rv` unit if specified; otherwise canonical units |
| Angles (`omega`, `Omega`, `M0`, `i`) | Radians |
| Masses | Solar masses |
| Distance | Input `x` unit when `x` is a length; otherwise AU |

</div>

## Bodies and reference time

The `system` argument says which body a data set describes:

- `system=1`: body 1, usually the visible star.
- `system=2`: body 2, usually its companion.
- `system="relative"`: the separation between the two bodies.

The same labels apply to orbit sizes: `a1` describes body 1's orbit,
`a2` describes body 2's, and `a` describes the relative orbit. Be
consistent about the system label across data sets.

Position offsets and proper motions are measured relative to a reference
time. By default, periapsis uses the mean astrometry time; set
`ref_epoch=...` to choose another epoch. 
For 'JointData', a consistent reference epoch across the datasets must be specified. 

For the full derivation, see the [periapsis paper](reference.md#citing).
