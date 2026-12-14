# Fitting an orbit


## Priors

Priors describe what values are plausible for model parameters before fitting. A prior can define a distribution to sample from, hold a parameter fixed, or constrain a derived quantity. During fitting, `periapsis` combines the prior information with the data likelihood to estimate the posterior distribution. If a prior doesn't specify a unit, `periapsis` uses the corresponding data unit when available; otherwise, it uses the parameter's canonical unit. 

<div class="table-wrap" markdown="1">

| Prior                        | Use it when                                                                                      | Example                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------- |
| `UniformPrior(low, high)`    | Any value in a range is equally likely.                                                          | `K1=p.UniformPrior(-100, 100, unit='km/s')`         |
| `LogUniformPrior(low, high)` | The value could be anywhere across orders of magnitude (periods, masses, sizes).                 | `P=p.LogUniformPrior(1, 1e4)`       |
| `NormalPrior(mean, std)`     | You have a measurement with a Gaussian uncertainty.                                              | `distance=p.NormalPrior(5100, 100, unit='pc')` |
| `LogNormalPrior(mean, std)`  | A Gaussian in *log<sub>10</sub>* of the value. Note that `mean` and `std` here are in log space. | `M1=p.LogNormalPrior(0, 0.2)`       |
| `BetaPrior(alpha, beta)`     | You want a flexible, bounded distribution whose shape is controlled by two positive parameters. | `e=p.BetaPrior(0.867, 3.03)`               |
| `FixedPrior(value)`          | You know the value exactly, or want to hold the parameter constant.                                         | `M1=p.FixedPrior(0.78)`             |
| `Bounds(lower, upper)`       | Restrict a *derived* quantity without sampling it. Either bound can be omitted.                  | `M2=p.Bounds(upper=50)`             |

</div>

### Priors on derived parameters

You can put a prior on any parameter, not only the ones being sampled.
`periapsis` converts between parameterizations automatically, so a prior
on `cosi`, a prior on `a1` and a fixed `M1` can together determine the
sampling. Use `Bounds` to apply a hard limit on a derived parameter,
such as rejecting any orbit whose companion would be above a certain
mass.

### Choosing priors wisely

  - Use **uniform in `cosi`** rather than uniform in `i` when
    orientation is random.
  - Use **log-uniform** for quantities that could span orders of
    magnitude.
  - The range of your `P` prior also sets the periods searched when
    building the initial guess, so don't make it wider than necessary.
  - Never give two priors that both determine the same quantity (for
    example a prior on `a1`, a prior on `a` and priors on both masses).
    periapsis stops with an error. See
    [Troubleshooting](reference.md#troubleshooting).

## Fitters

A fitter holds your priors and the sampler settings. Create one, then
call `.fit(data, rng=...)` to get a [FitResults](results.md#results) object.

### Which one should I use?

<div class="table-wrap" markdown="1">

<table>
<thead>
<tr class="header">
<th></th>
<th>Linear</th>
<th>Full</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Nested sampling</strong><br />
(UltraNest)</td>
<td><code>UltranestLinearFitter</code><br />
A good first choice. Explores the prior range without an initial guess.</td>
<td><code>UltranestFitter</code></td>
</tr>
<tr class="even">
<td><strong>MCMC</strong><br />
(emcee)</td>
<td><code>MCMCLinearFitter</code></td>
<td><code>MCMCFitter</code></td>
</tr>
</tbody>
</table>

</div>

  - **Nested sampling** explores the whole prior range without needing a
    starting point and copes well with posteriors that have several
    separate peaks, which happens when the period is ambiguous.
  - **MCMC** starts a group of "walkers" from an initial guess. It can
    be faster on well-behaved problems, but you must check that it has
    converged.
  - **Linear** fitters sample fewer parameters and are usually the
    fastest route to a clean answer.

### UltranestLinearFitter

```python
fitter = p.UltranestLinearFitter(
    output_params=("P", "e", "Tp"),
    linear_params=(),            # extra linear terms: "dgamma", "dmu_alpha", "dmu_delta"
    ref_epoch=None,
    min_num_live_points=400, min_ess=400, dlogz=0.5,
    max_ncalls=None,
    quiet=False,
    **priors,
)
results = fitter.fit(data, rng=np.random.default_rng(0))
```

### UltranestFitter

```python
fitter = p.UltranestFitter(
    output_params=["P", "a1", "e", "M0", "omega", "cosi", "Omega"],
    ref_epoch=None,
    min_num_live_points=400, min_ess=400, quiet=False,
    **priors,
)
results = fitter.fit(data, rng=np.random.default_rng(0))
```

`output_params` are the parameters reported in the results. Every prior
that is not a `FixedPrior` or `Bounds` becomes a sampled dimension.

<div class="callout" markdown="1">

<span class="t">Sampler settings</span> `min_num_live_points` sets how
many points explore the space (more is slower but more thorough, and
better for tricky or multi-peaked posteriors). `min_ess` is the minimum
effective sample size you want in the results. `max_ncalls` stops the
run after that many likelihood evaluations, which is useful for quick
tests.

</div>

### MCMCLinearFitter

```python
fitter = p.MCMCLinearFitter(
    nwalkers=32, niter=10000,
    sampled_params=("P", "e", "t0"),
    linear_params=(),
    npeaks=1,
    ref_epoch=None,
    **priors,
)
results = fitter.fit(joint_data, rng=np.random.default_rng(0))
```

### MCMCFitter

```python
fitter = p.MCMCFitter(
    nwalkers=32, niter=10000,
    sample_params=["P", "t0", "a1", "e", "cosi", "omega1", "Omega1", "dalpha", "ddelta", "mu_alpha", "mu_delta"], npeaks=1, ref_epoch=None, pool=None,
    **priors,
)
results = fitter.fit(data, rng=np.random.default_rng(0))
```

`nwalkers` is the number of walkers (use at least twice the number of
sampled parameters) and `niter` the number of steps each takes.
`sample_params` lists the parameters that are sampled, and every one
needs a prior, directly or through a parameter it can be converted from.
Pass a `multiprocessing` pool to `pool` to parallelize.

For MCMC, `fit()` takes a random-number generator (`rng`) so results are
reproducible. Choose a different initial-guess class with the
`initial` argument when creating the fitter.

### Initial guesses

MCMC needs a place to start, and a good starting period makes
convergence far faster and keeps the sampler out of false solutions. By
default periapsis picks a starter based on your data type:

<div class="table-wrap" markdown="1">

| Class | Data | Method |
| --- | --- | --- |
| `AstrometryInitialGuess`, `AstrometryLinearInitialGuess` | 2D astrometry | Lomb-Scargle periodogram on both axes to estimate the period and orbit size. |
| `GaiaInitialGuess`, `GaiaLinearInitialGuess` | Gaia scan data | A general linear periodogram designed for one-dimensional scanning astrometry. |
| `RVInitialGuess`, `RVLinearInitialGuess` | Radial velocities | A periodogram suited to uneven sampling and eccentric orbits. |
| `JointInitialGuess`, `JointLinearInitialGuess` | Joint data | A periodogram that uses all data sets at once. |

</div>

For sparse data, set `npeaks` greater than one to try several periodogram candidates. This can help avoid starting near a local minimum or period alias, though it does not guarantee convergence.
Each one finishes by running a global optimizer and a local minimizer,
then scatters the walkers in a small ball around that solution. In the case that multiple peaks were selected from the periodogram, the best solution from the global optimizers is selected to seed the sampler. Pass
your own by passing `initial=p.RVInitialGuess` when creating a fitter.

<a id="nuisance"></a>

## Jitter, offsets & trends

Real data are messier than a clean orbit. These optional terms absorb
the mess so it doesn't distort the orbit. Each is described in more
detail in the [parameter reference](parameters.md#parameters).

### Jitter

Add extra scatter in quadrature to your error bars. Give it a prior
named by data type, and by instrument if you set `instrument=`:

```python
fitter = p.UltranestLinearFitter(
    P=p.LogUniformPrior(1, 100), e=p.UniformPrior(0, 0.99), Tp=p.UniformPrior(-10, 30),
    rv_jitter=p.LogUniformPrior(0.01, 5),            # all RV data
    # rv_HARPS_jitter=...                             # one named instrument
    # astro_jitter=..., astro_HST_jitter=...          # astrometry
)
```

### Instrument offsets

```python
data = p.JointData([rv_harps, rv_uves], instrument_offsets=True, ref_rv_instrument="HARPS")
```

With `instrument_offsets=True`, `JointData` automatically includes an offset for each non-reference instrument. To constrain an offset, give the parameter a prior -- for example, `rv_UVES_offset` or `astro_HST_x_offset` and `astro_HST_y_offset`.

### Trends

For a distant, unseen companion that causes a slow drift in velocity or
proper motion, add the trend terms to the linear solve:

```python
p.UltranestLinearFitter(..., linear_params=["dgamma", "dmu_alpha", "dmu_delta"])
```

### Flux ratios

When both stars contribute light, the measured position is a blend.
For 2D or Gaia astrometry, set `band` to the filter used and include a prior for the matching flux-ratio parameter. For example, `band="F814W"` with `f_F814W`, or for Gaia, `band="G"`, with an `f_G` prior. This affects the astrometry for the specified component (`system=1` or `system=2`); relative astrometry is unchanged. A flux-ratio consistent with zero means the companion contributes negligible light in that band or is entirely dark. 

### Companion mass

For fits that include astrometry, give the visible star a fixed mass and
periapsis derives the companion mass (`M2`) for every sample.
`all_stats` reports it, and you can plot it with
`p.mass_distribution(results)`.

```python
fitter = p.UltranestLinearFitter(..., M1=p.FixedPrior(0.78))
```

Radial velocity data alone only give a minimum mass (`minM2`) because
the inclination is unknown.

### Null hypothesis

Every fit also fits a no-companion model (a single star with only the
straight-line motion and constant velocity) by least squares and reports
how much better the orbit does. This is the \\(\\Delta\\chi^2\\) in the
output of `all_stats`.
