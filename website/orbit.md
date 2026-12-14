# Orbit model


<a id="orbit"></a>

## The `Orbit` class

The `Orbit` class represents an orbit and calculates its observable predictions. You can use
it directly to simulate data, test a hypothesis or check a published
solution. Give it any set of parameters that defines an orbit, and it
works out the rest.

```python
orbit = p.Orbit(P=20.0, e=0.4, Tp=1.0, K1=5.0, omega1=1.0, gamma=10.0)

t = np.linspace(0, 40, 200)
velocity = orbit.rv(t, system=1)        # radial velocity of body 1

orbit["omega2"]                         # derived parameters are available by name
```

Methods: `rv` (radial velocity), `astrometry` (2D sky positions or relative sky position),
`gaia_astrometry` (along-scan position), `pure_orbit`.
