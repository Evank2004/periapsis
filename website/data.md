# Data


## Data classes

Wrap your measurements in one of the data classes. Each one needs a
`units` dictionary and a `system`. Errors can be a single number or one
value per measurement.

### RadialVelocityData

```python
p.RadialVelocityData(t, rv, rv_err, units={"t": "day", "rv": "km/s", "rv_err": "km/s"},
                     system=1, instrument="HARPS")
```

Times, velocities and their errors. `instrument` is an optional label
used for jitter and offset parameters.

### AstrometryData

```python
p.AstrometryData(t, x, y, x_err, y_err,
                 plxf_x=None, plxf_y=None, ref_epoch=None,
                 units={"t": "yr", "x": "mas", "y": "mas", "x_err": "mas", "y_err": "mas"},
                 system=1, instrument=None, band=None)
```

Positions `x` (Right Ascension offset, \\(\\Delta\\alpha^\*\\)) and `y` (Declination offset, \\(\\Delta\\delta\\)) at each time. Provide both `plxf_x` and
`plxf_y` (the parallax factors) if you want to fit for parallax. `band`
names the filter and enables flux-ratio fitting.

### GaiaData

```python
p.GaiaData(spsi, cpsi, t, plx_fac, x, err,
           units={"t": "yr", "x": "mas", "err": "mas"}, system=1, band=None)
```

Gaia measures position along a single scan direction, not full 2D
positions. Supply the sine and cosine of the scan angle for each
observation (`spsi`, `cpsi`), the along-scan parallax factor (`plx_fac`)
and the along-scan measurement (`x`) with its error (`err`). To fit a flux ratio for Gaia G-band observations, set `band="G"`, and include a sampled prior for `f_G`. The flux ratio then affects the orbital astrometric signal.  

### JointData

```python
p.JointData([astrometry, rv_harps, rv_uves],
            instrument_offsets=True,
            ref_rv_instrument="HARPS",
            ref_astrometry_instrument="HST")
```

Combines any number of data sets into a single likelihood. Units for time, position and radial velocities must be matching across measurements. Setting
`instrument_offsets=True` allows fitting a constant offset between instruments
(see [Jitter, offsets & trends](fitting.md#nuisance)). Instrument labels must be specified to fit instrument offsets and instrument specific jitter. If both bodies are
observed, include one data set for each (`system=1` and `system=2`).
You can set separate reference instruments for radial-velocity and
astrometry offsets. Each data set must be labeled with its instrument;
for example, `instrument="HST"` on astrometry and `instrument="HARPS"`
on radial-velocity data.
