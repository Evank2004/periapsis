# Results and plots


<a id="results"></a>

## Results & diagnostics

### FitResults

`fitter.fit()` returns a `FitResults` object.

<div class="table-wrap" markdown="1">

| Member                                             | What it holds                                                                                                                         |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `results["P", "days"]` | Posterior samples for `P`, converted to a supported `astropy` unit. Other parameters can also be accessed when they were sampled or can be derived from the fit. |
| `results.median_params` | Medians of the parameters reported for this fit, including fixed or linear-solved values where applicable. This is not every parameter that could be derived. |
| `results.MAP_params` | Best sample according to the fitter: highest posterior probability for emcee, highest likelihood for UltraNest. |
| `results.param_names` | Names of the parameter sample arrays stored in the result; these may include linear-solved or derived values. |
| `results.null_hypothesis` | The no-companion fit, including its parameters, χ² and degrees of freedom. |
| `results.Ess` | Effective sample-size estimate from the backend; its meaning and format are sampler-specific. |
| `results.tau`, `results.mean_acceptance_fraction` | MCMC convergence diagnostics (emcee only). |
| `results.backend` | `"emcee"` or `"ultranest"`. |

</div>

### Statistics

```python
stats, fit_summary = p.all_stats(results, data)   # prints and returns two dictionaries
intervals = p.credible_intervals(results)          # 1 and 2 sigma ranges per parameter
red_chi2_values = p.red_chi2(results, data)
delta_chi2_values = p.delta_chi2(results, data)
```

`stats` contains goodness-of-fit and model-comparison values.
`fit_summary` contains `MAP_params`, `median_params` and
`credible_intervals`.

<div class="table-wrap" markdown="1">

| Key | How to read it |
| --- | --- |
| `stats["red_chi2_map"]`, `stats["red_chi2_med"]` | Reduced χ² for the best and median fits. Values near 1 are consistent with the quoted errors; a much larger value can indicate a poor fit or underestimated errors (consider [jitter](fitting.md#nuisance)). |
| `stats["dof"]`, `stats["uwe_map"]`, `stats["uwe_med"]` | Degrees of freedom and unit-weight errors for the best and median fits. |
| `stats["delta_chi2_map"]`, `stats["delta_chi2_med"]` | Improvement in χ² over the no-companion fit; larger positive values mean a better fit relative to that null model. |
| `stats["p_value_map"]`, `stats["p_value_med"]` | P-values for the χ² comparison with the null model. Interpret them in light of the assumptions of that comparison. |
| `stats["sigma_significance"]` | The null model's standardized χ² offset, `(chi2_null - dof_null) / sqrt(2 * dof_null)`; it is not the significance of the orbit detection. |
| `fit_summary["credible_intervals"]` | For reported parameters: median and central 1σ and 2σ intervals. |
| `stats["Ess"]`, `stats["tau"]`, `stats["mean_acceptance_fraction"]` | MCMC-only fields in `stats` (emcee). `results.Ess` is also available for UltraNest. |

</div>

`all_stats` also prints the values as LaTeX, ready to paste into a
paper. Pass `savepath=Path("out")` (a `pathlib.Path`) to write
`stats.json` and `fit_results.json`.

### Checking MCMC convergence

  - **Autocorrelation time** (`tau`): how many steps the chain takes to
    "forget" where it was. A chain should be at least about 50 times
    longer than `tau`. emcee warns you when it isn't.
  - **Effective sample size** (`Ess`): the number of independent
    samples. Hundreds or more per parameter is a good target.
  - **Acceptance fraction**: the share of proposed steps that were
    accepted. Interpret it alongside the other diagnostics; there is no
    single acceptance fraction that proves a chain has converged.

If the chain has not converged, run it longer and inspect its mixing.
Revisit the parameterization or choose another fitter if appropriate;
change priors only when the scientific constraints justify doing so.

## Plots

Generate every relevant diagnostic and orbit plot at once, or pick the
ones you want. Pass `savepath=` to save instead of just showing.

```python
p.all_plots(results, data)                 # everything that applies to this data
p.corner_plot(results)                     # posteriors and correlations for reported parameters
p.orbit_plot(results, data)                # the best-fit orbit against astrometry
p.multi_orbit_plot(results, data, Nplot=100)   # many posterior draws overlaid
```

<div class="table-wrap" markdown="1">

| Plot                                                                      | Shows                                                                                                               |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `corner_plot`                                                             | Posterior distributions and pairwise correlations for the parameters stored in the fit results.                      |
| `posterior_over_prior`                                                    | The posterior compared to the prior, so you can see what the data taught you.                                       |
| `distribution(results, "P")`                                              | One parameter's posterior.                                                                                          |
| `mass_distribution`                                                       | The available mass posterior, preferring `M2` and falling back to `M1`, `minM2` or `minM1`.                         |
| `orbit_plot`, `sky_motion_plot`, `multi_orbit_plot`                       | The orbit and path of the star on the sky.                                                                          |
| `mcmc_autocorrelation_plot`, `ess_distribution_plot`                      | MCMC convergence (emcee only).                                                                                      |
| `prior_dist_plot`, `prior_histogram_2d`, `prior_conditional_histogram_2d` | What your priors imply for each parameter, before seeing the data. Use them to check that your priors are sensible. |
| `rv_fit_plot`, `phase_fold_rv_plot`                                       | Radial velocity data and the fitted model over time or orbital phase.                                               |
| `rv_multi_fit_plot`, `multi_phase_plot`                                   | Posterior draws overlaid with the MAP and median radial velocity fits, over time or orbital phase.                  |
| `astrometry_phase_plot`, `residuals_plot`                                 | Astrometric residuals by orbital phase, or residuals over time for the available data.                              |

</div>

Radial velocity plots and `astrometry_phase_plot` are available from
`periapsis.plotting`. `all_plots` calls the applicable fit and residual
plots for you.

`prior_conditional_histogram_2d` takes sampled priors. Create them from
the results object, then pass the samples and parameter names:

```python
from periapsis.plotting import prior_conditional_histogram_2d

sampled_priors = results.sample_priors(np.random.RandomState(0), size=10_000)
prior_conditional_histogram_2d(sampled_priors, "P", "e")
```
