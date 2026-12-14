# periapsis

<div class="hero">
<div class="eyebrow">Python package · Open source · MIT license</div>

<p class="lead">
<code>periapsis</code> fits Keplerian orbits to 2D astrometry, Gaia one-dimensional scan  astrometry, and radial velocity measurements, individually or jointly.  
</p>
</div>

**Current release:** `1.0.1` · **Python:** `3.11+`

## Citations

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

## What periapsis does

In a binary system, a visible star moves across the sky and toward or away from us as it orbits its companion. Astrometric and radial velocity measurements track these motions; together, they can constrain the companion's mass, the orbit's size, and its period.

`periapsis` combines these observations with prior information using Bayesian inference. Rather than returning only one best-fit orbital solution, it returns a posterior distribution of plausible parameter values, including their uncertainties and correlations. 

<div class="card-grid">
  <a class="tile" href="getting-started/"><i class="bi bi-lightning-charge"></i><b>Get started</b><span>Install periapsis and fit your first set of data.</span></a>
  <a class="tile" href="concepts/"><i class="bi bi-diagram-3"></i><b>How it works</b><span>See how an orbit maps to sky positions and velocity.</span></a>
  <a class="tile" href="data/"><i class="bi bi-table"></i><b>Build a fit</b><span>Prepare data, choose priors and select a fitter.</span></a>
  <a class="tile" href="examples/"><i class="bi bi-journal-code"></i><b>Explore examples</b><span>Browse research notebooks and their source data.</span></a>
</div>

## Features

- Fit astrometry, Gaia one-dimensional scan data, radial velocities, or joint combinations.
- Sample with `emcee` Markov chain Monte Carlo or UltraNest nested sampling.
- Choose from multiple orbital parameterizations and convert between them.
- Model jitter, instrument offsets, flux ratios, proper-motion trends and velocity trends.
- Inspect posterior summaries, convergence diagnostics, goodness-of-fit statistics and plots.

## Explore an orbit

Change the orbital elements and see how the orbit looks on the sky and in
radial velocity. North is up and East is left in the sky view. The red dot
follows the star, the accent-colored marker shows periapsis, and the dashed
line marks where the orbit crosses the sky plane.

<div class="playground" id="playground">
<div class="pg-grid">
<div><canvas aria-label="Orbit on the sky" id="pgSky"></canvas>
<div class="pg-cap">On the sky</div>
</div>
<div><canvas aria-label="Radial velocity curve" id="pgRv"></canvas>
<div class="pg-cap">Radial velocity over one period</div>
</div>
</div>
<div class="pg-controls">
<div><label for="pg-e">Eccentricity <b id="pg-e-v"></b></label><input id="pg-e" max="0.95" min="0" step="0.01" type="range" value="0.5"/></div>
<div><label for="pg-inc">Inclination <b id="pg-inc-v"></b></label><input id="pg-inc" max="90" min="0" step="1" type="range" value="60"/></div>
<div><label for="pg-om">Argument of periapsis ω <b id="pg-om-v"></b></label><input id="pg-om" max="360" min="0" step="1" type="range" value="40"/></div>
<div><label for="pg-Om">Longitude of node Ω <b id="pg-Om-v"></b></label><input id="pg-Om" max="360" min="0" step="1" value="30" type="range"/></div>
<div><label for="pg-phase">Orbital phase <b id="pg-phase-v"></b></label><input id="pg-phase" max="1" min="0" step="0.005" type="range" value="0"/></div>
<div class="d-flex align-items-end"><button class="chip" id="pgPlay" type="button">Pause</button></div>
</div>
</div>

<div class="callout tip" markdown="1">

<span class="t">Things to notice</span> Set the inclination to 0°
(face-on): the radial velocity curve goes flat, because the star never
moves toward or away from us. Change Ω: the orbit spins on the sky but
the velocity curve does not change at all. That is why radial velocities
alone can't determine Ω or the inclination.

</div>

Want the model details and data conventions? See [How it works](concepts.md).

For detailed definitions, see the [parameter reference](parameters.md). For terms used in orbital fitting, see the [glossary](reference.md#glossary). For a detailed description of the methods, see [the periapsis paper](https://arxiv.org/abs/2611.34753).
