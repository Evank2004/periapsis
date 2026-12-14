# Getting started


## Installation

`periapsis` requires Python 3.11 or newer.

```bash
pip install periapsis
```

This also installs its dependencies: `numpy`, `scipy`, `astropy`,
`matplotlib`, `corner`, `emcee` and `ultranest`.

### From source

```bash
git clone https://github.com/Evank2004/periapsis
cd periapsis
pip install -e .
```

The usual convention is to import it as `p`:

```python
import periapsis as p
```

## Quick start

The shortest path to an orbit: radial velocity measurements of one star,
fit with the linearized nested-sampling fitter. You supply three arrays:
observation times, velocities and velocity uncertainties.

```python
import numpy as np
import periapsis as p

# your measurements (here: times in years, velocities in km/s)
t, rv, rv_err = np.loadtxt("my_star.txt", unpack=True)

data = p.RadialVelocityData(
    t, rv, rv_err,
    units={"t": "yr", "rv": "km/s", "rv_err": "km/s"},
    system=1,                      # these velocities belong to body 1
)

fitter = p.UltranestLinearFitter(
    P=p.LogUniformPrior(1, 100),   # period, in years (the unit of t)
    e=p.UniformPrior(0, 0.99),     # eccentricity
    t0=p.UniformPrior(-0.5,0.5),    # time of periapsis / period
)

results = fitter.fit(data, rng=np.random.default_rng(0))

results # displays a table of parameter results in a notebook
p.all_stats(results, data)         # goodness of fit, intervals, significance
p.corner_plot(results)             # posterior distributions
```

You only gave priors for the three *non-linear* parameters (`P`, `e`,
`Tp`). periapsis solved for the rest (`gamma`, and the velocity
constants `h1` and `c1` that encode the amplitude and orientation)
analytically at every step. See [How it works](concepts.md#how-it-works) for why
that is a good idea.

### Joint astrometry and radial velocity

Combine data sets in a `JointData`. Here the astrometry is in
milliarcseconds, so periapsis needs a distance or parallax to turn angular sizes
into physical ones. That connects the sky orbit to the velocities.

```python
data = p.JointData([
    p.AstrometryData(
        t_astro, x, y, x_err, y_err,
        plxf_x=plx_factor_x, plxf_y=plx_factor_y,   # parallax factors (optional)
        units={"t": "yr", "x": "mas", "y": "mas", "x_err": "mas", "y_err": "mas"},
        system=1,
    ),
    p.RadialVelocityData(
        t_rv, rv, rv_err,
        units={"t": "yr", "rv": "km/s", "rv_err": "km/s"},
        system=1,
    ),
])

fitter = p.UltranestLinearFitter(
    P=p.LogUniformPrior(1, 50, unit='yr'), #prior unit can be specified
    e=p.UniformPrior(0, 0.99),
    Tp=p.UniformPrior(-2, 8)
) # The linear fitter will automatically solve for parallax

results = fitter.fit(data, rng=np.random.default_rng(0))
stats, fit_summary = p.all_stats(results, data)

p.all_plots(results, data) # All plots offered 
```

<div class="callout warn" markdown="1">

<span class="t">Heads up</span> Time `t` must use the same unit in every
data set inside a `JointData`. 

</div>
