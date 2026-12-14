# Reference


## Troubleshooting

<div class="table-wrap" markdown="1">

| Message                                                                         | What it means and what to do                                                                                                                                |
| ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Sampled parameters must have an explicit or implicit prior defined`            | A parameter you asked to sample has no prior, and none of your other priors can produce it. Add a prior for it, or for a parameter it can be computed from. |
| `Some priors are contradictory and must be removed or replaced with a Bounds`   | Two or more of your priors both pin down the same quantity. Remove one, or turn it into a `Bounds` so it only restricts rather than samples.                |
| `Some priors are not reachable from the sampled parameters and will be ignored` | A warning. A prior you gave doesn't connect to anything being sampled. Check for typos or add the parameter it relates to.                                  |
| `Sampled parameters cannot be fixed`                                            | You gave a `FixedPrior` for something that is also in `sample_params`. Remove one.                                                                          |
| `Missing units for ... data`                                                    | The `units` dictionary is missing a key. Astrometry needs `t, x, y, x_err, y_err`; RV needs `t, rv, rv_err`; Gaia needs `t, x, err`.                        |
| `` `system` must be provided ... '1', '2', or 'relative' ``                     | Every data set needs `system=`.                                                                                                                             |
| `Cannot determine unit or dimension for parameter ...`                          | You gave a prior on something that can't be given units from your data, for example a position-based parameter when no astrometry unit exists.              |
| `... requires sampled_params to define 'P', 'e', and 'Tp'`                      | The linear fitters need period, eccentricity and time of periapsis (or parameters that convert to them) in the sampled set.                                 |
| `The chain is shorter than 50 times the integrated autocorrelation time`        | emcee warning: the MCMC has not run long enough. Increase `niter`.                                                                                          |

</div>

### Common questions

  - My posterior has two peaks in the period.  
    That usually means your data sampling can't tell two periods apart.
    It is a real feature of the data, not a bug. Nested sampling handles
    it well. More observations at the right phase break the degeneracy.
  - My fit is stuck or gives nonsense with MCMC.  
    Tighten the period prior, give the sampler a better start, or use a
    linear or nested-sampling fitter.
  - My reduced χ² is much larger than 1.  
    Add a [jitter](fitting.md#nuisance) term, check that your error bars are
    right, and confirm you've used the correct `system` labels.
  - I get masses of NaN.  
    Converting a sky orbit in angular units to physical size requires a
    `distance` or `parallax`, and a mass for the visible star is needed
    to get the companion's mass.

## Glossary

  - Astrometry  
    Precise measurement of where a star is on the sky, and how that
    position changes over time.
  - Radial velocity (RV)  
    The speed at which a star moves toward or away from us, measured
    from the Doppler shift of its light.
  - Binary system  
    Two objects bound by gravity, orbiting a shared center of mass.
  - Barycenter  
    The center of mass of the system. Both bodies orbit it.
  - Periapsis / apoapsis  
    The points of an orbit where the two bodies are closest / farthest
    from each other.
  - Compact object  
    A dense stellar remnant: a white dwarf, neutron star or black hole.
  - Keplerian orbit  
    An orbit described by Kepler's laws: a perfect ellipse traced by two
    bodies that only interact through gravity.
  - Prior  
    What you assume about a parameter before looking at the data.
  - Posterior  
    What you believe about a parameter after combining the prior with
    the data. It's the output of a Bayesian fit.
  - MCMC  
    Markov Chain Monte Carlo. A way to map out a posterior by taking
    many random steps that tend toward likely values.
  - Nested sampling  
    An alternative way to map out a posterior that works through the
    whole prior range, good for several peaks.
  - Walker  
    One of many parallel explorers in an ensemble MCMC.
  - Periodogram  
    A tool for finding repeating signals in unevenly spaced data.
    periapsis uses it to guess the period.
  - Parallax  
    The small yearly shift in a star's apparent position caused by
    Earth's orbit. Closer stars shift more, so it measures distance.
  - Proper motion  
    A star's steady drift across the sky.
  - Mass function  
    A combination of masses fixed by radial velocity data alone. It sets
    a lower limit on the companion's mass.
  - χ² (chi-squared)  
    A measure of how far a model is from the data, in units of the
    measurement errors.
  - Jitter  
    Extra scatter beyond the quoted errors, caused by stellar activity
    or instrument effects.
  - Gaia  
    The European Space Agency's mission that has measured positions,
    motions and distances for billions of stars.

<a id="citing"></a>

## Citing & credits

If you use `periapsis`, please cite [our paper](https://scixplorer.org/abs/2026arXiv261134753K/abstract), E. Kerr, et al. (2026):

```bibtex
@ARTICLE{2026arXiv261134753K,
       author = {{Kerr}, Evan and {Whitaker}, Matthew and {Seth}, Anil and {Strader}, Jay and {H{\"a}berle}, Maximilian and {Kamann}, Sebastian},
        title = "{periapsis: A Comprehensive Orbital Fitting Package}",
      journal = {arXiv e-prints},
     keywords = {Solar and Stellar Astrophysics, Earth and Planetary Astrophysics, Instrumentation and Methods for Astrophysics},
         year = 2026,
        month = nov,
          eid = {arXiv:2611.34753},
        pages = {arXiv:2611.34753},
          doi = {10.48550/arXiv.2611.34753},
archivePrefix = {arXiv},
       eprint = {2611.34753},
 primaryClass = {astro-ph.SR},
       adsurl = {https://scixplorer.org/abs/2026arXiv261134753K},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

periapsis was created by **Evan Kerr** and **Matthew Whitaker** at the
University of Utah, in the research group of **Prof. Anil Seth**. It builds
on [emcee](https://emcee.readthedocs.io),
[UltraNest](https://johannesbuchner.github.io/UltraNest/),
[astropy](https://www.astropy.org), [SciPy](https://scipy.org) and
[corner](https://corner.readthedocs.io). It is released under the MIT
license.

Found a bug or have a question? [Open an issue on
GitHub](https://github.com/Evank2004/periapsis/issues) or write to
<evan.kerr@utah.edu>.
