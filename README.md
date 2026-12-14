# periapsis

Package for efficiently modeling and fitting orbits with various parameterizations and priors with support for data from a variety of sources. 

**Documentation:** [periapsis documentation](https://evank2004.github.io/periapsis/)

## Installing

### pip

```bash
pip install periapsis
```

## Usage Example

```python
import periapsis as p
import numpy as np

fit_data = p.JointData([
    p.AstrometryData(t_astro, x, y,x_err,y_err,units={'t':'day','x':'mas','y':'mas','x_err':'mas','y_err':'mas'},system=1),
    p.RadialVelocityData(t_rv, rv,rv_err,units={'t':'day','rv':'km/s','rv_err':'km/s'},system=1)
])

fitter = p.MCMCFitter(
    nwalkers=32,
    niter=10000,
    P=p.UniformPrior(10, 20000,unit='day'), # orbital period, days
    t0=p.UniformPrior(-0.5, 0.5), # Tp/P, 
    # where Tp is time of periapsis passage
    a1=p.UniformPrior(0.01, 1000,unit='AU'), # semi-major axis, AU
    e=p.UniformPrior(0, 1), # eccentricity
    cosi=p.UniformPrior(-1, 1), # cos(inclination)
    omega1=p.UniformPrior(0, 2*np.pi), # argument of periapsis
    Omega1=p.UniformPrior(0, 2*np.pi), # longitude of ascending node
    K1 = p.UniformPrior(-100,100,unit = 'km/s') #radial velocity semi-amplitude 
    gamma = p.UniformPrior(-300,300, unit='km/s') # systemic velocity
)

result = fitter.fit(fit_data)
```

## Citations

If you use `periapsis`, please cite [our paper](https://scixplorer.org/abs/2026arXiv261134753K/abstract), E. Kerr, et al. (2026):

```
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

We also encourage you to cite the papers for [emcee](https://scixplorer.org/abs/2013PASP..125..306F/abstract) and/or [UltraNest](https://scixplorer.org/abs/2021JOSS....6.3001B/abstract) if you use those methods.

