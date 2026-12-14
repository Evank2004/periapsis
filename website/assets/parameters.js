/*
 * Parameter reference data. Edit this file to change the interactive Parameters page.
 *
 * Each entry:
 *   code      name used in code, e.g. "P" (also the id of the card: #param-P)
 *   variants  other code names covered by the same card (body 1 / body 2 versions, etc.)
 *   symbol    how it is written in equations (plain text / unicode)
 *   name      human-friendly name
 *   group     one of the keys in PARAM_GROUPS
 *   unit      what units a prior on this parameter is written in
 *   summary   one sentence, plain English
 *   does      what changing it does to the orbit / the data
 *   prior     practical advice for choosing a prior (optional)
 *   example   a code snippet (optional)
 *   related   codes of related parameters (optional)
 */

const UNIT = {
  time: "time unit of your data (t)",
  pos: "position unit of your data (x), e.g. mas",
  length: "length units of the orbit",
  vel: "velocity unit of your data (rv), e.g. km/s",
  rad: "radians",
  none: "dimensionless",
  msun: "solar masses",
  pc: "parsecs",
  pm: "position unit of x per time unit of t",
  acc: "velocity unit of rv per time unit of t",
};

const PARAM_GROUPS = {
  shape: {
    title: "Orbit size & shape",
    blurb: "How big the orbit is, how long it takes, and how stretched the ellipse is.",
  },
  orient: {
    title: "Orbit orientation",
    blurb: "How the orbit is tilted and rotated relative to our line of sight.",
  },
  timing: {
    title: "Where in the orbit, and when",
    blurb: "Pin down where the star is along its orbit at a particular moment.",
  },
  velocity: {
    title: "Radial velocity",
    blurb: "Parameters that describe the line-of-sight velocity curve.",
  },
  mass: {
    title: "Masses",
    blurb: "Mass of each body and quantities derived from them.",
  },
  sky: {
    title: "Sky position & distance",
    blurb: "Where the system is on the sky, how it moves, and how far away it is.",
  },
  ti: {
    title: "Thiele-Innes constants",
    blurb: "A compact way of packaging orbit orientation and size. Mostly useful behind the scenes.",
  },
  nuisance: {
    title: "Nuisance terms",
    blurb: "Parameters that describe imperfections in the data rather than the orbit itself.",
  },
  scaled: {
    title: "Scaled variants",
    blurb: "Modifiers that change how a parameter is sampled.",
  },
};

const PARAMETERS = [
  /* ---------- SHAPE ---------- */
  {
    code: "P",
    symbol: "P",
    name: "Orbital period",
    group: "shape",
    unit: UNIT.time,
    summary: "The time the system takes to complete one full orbit.",
    does:
      "Sets how fast everything repeats. A short period gives many cycles across your data; a period longer than your data span means you only see a piece of the orbit. " +
      "periapsis also uses the range of your period prior to decide which periods to search when it builds its starting guess, so this prior matters more than most.",
    prior:
      "If you have no idea, span a wide range with a LogUniformPrior so short and long periods get equal attention. Keep the lower bound above your data's sampling limit, and the upper bound in a physically sensible range.",
    example: "P=p.LogUniformPrior(10, 20000)  # days, if your t is in days",
    related: ["Tp", "t0", "n"],
  },
  {
    code: "e",
    symbol: "e",
    name: "Eccentricity",
    group: "shape",
    unit: UNIT.none,
    summary: "How stretched the orbit is: 0 is a perfect circle, values near 1 are very elongated.",
    does:
      "Controls how uneven the motion is. In a circular orbit the star moves at a steady speed. In an eccentric orbit it whips through the closest point (periapsis) and lingers at the farthest point (apoapsis). " +
      "On the radial velocity curve, higher eccentricity makes the curve more lopsided.",
    prior:
      "Uniform(0, 1) is the standard starting point. Stopping just short of 1 (for example 0.99) avoids near-degenerate orbits that look like a straight line.",
    example: "e=p.UniformPrior(0, 0.99)",
    related: ["omega", "r_p"],
  },
  {
    code: "a",
    variants: ["a1", "a2"],
    symbol: "a, a₁, a₂",
    name: "Semi-major axis",
    group: "shape",
    unit: UNIT.pos + " (or a length if your data is in length units)",
    summary:
      "Half of the long axis of the orbit ellipse. a is the relative orbit, a1 is body 1's orbit around the center of mass, a2 is body 2's.",
    does:
      "Sets the physical size of the orbit. Bigger a means a bigger path on the sky. The two bodies orbit their shared center of mass, so the lighter body traces the larger ellipse: a1 / a2 = M2 / M1. " +
      "Together with the period, a fixes the total mass through Kepler's third law.",
    prior:
      "The prior is written in the same unit as your astrometry x. If your data is in milliarcseconds, a1 is in milliarcseconds. A LogUniformPrior is a good choice when the scale is unknown.",
    example: "a1=p.LogUniformPrior(0.01, 1000)",
    related: ["P", "M1", "parallax", "distance"],
  },
  {
    code: "b",
    variants: ["b1", "b2"],
    symbol: "b",
    name: "Semi-minor axis",
    group: "shape",
    unit: UNIT.pos,
    summary: "Half of the short axis of the ellipse.",
    does: "Derived from the semi-major axis and eccentricity. Useful as an output or for placing a bound on the orbit's width.",
    related: ["a", "e"],
  },
  {
    code: "p",
    variants: ["p1", "p2"],
    symbol: "p",
    name: "Semi-latus rectum",
    group: "shape",
    unit: UNIT.pos,
    summary: "The width of the ellipse measured at the focus (where the other body sits).",
    does: "Another way to describe the size of the ellipse. Rarely sampled directly; mostly useful when comparing to papers that quote it.",
    related: ["a", "e"],
  },
  {
    code: "r_p",
    variants: ["r_p1", "r_p2"],
    symbol: "rₚ",
    name: "Periapsis distance",
    group: "shape",
    unit: UNIT.pos,
    summary: "The closest the bodies get to each other.",
    does:
      "Handy as a physical sanity check: a prior bound on periapsis distance can rule out orbits that would put the two stars inside each other.",
    example: "r_p=p.Bounds(lower=0.1)",
    related: ["r_a", "e", "a"],
  },
  {
    code: "r_a",
    variants: ["r_a1", "r_a2"],
    symbol: "rₐ",
    name: "Apoapsis distance",
    group: "shape",
    unit: UNIT.pos,
    summary: "The farthest the bodies get from each other.",
    does: "The mirror of periapsis distance. Useful for bounding how wide a system can be, for example to keep it dynamically stable.",
    related: ["r_p", "e", "a"],
  },
  {
    code: "n",
    symbol: "n",
    name: "Mean motion",
    group: "shape",
    unit: "radians per time unit of t",
    summary: "The average angular speed of the orbit, n = 2π / P.",
    does: "Another way to specify the period. Fast orbits have large n.",
    related: ["P"],
  },
  {
    code: "a1sini",
    variants: ["a2sini"],
    symbol: "a₁ sin i, a₂ sin i",
    name: "Projected semimajor axes",
    group: "shape",
    unit: UNIT.length,
    summary: "The component-orbit semimajor axes multiplied by sin i.",
    does:
      "Radial velocities constrain these projected sizes without determining the inclination. The numbered forms refer to the corresponding component orbits.",
    related: ["a1", "a2", "sini", "K1", "K2"],
  },

  /* ---------- ORIENTATION ---------- */
  {
    code: "i",
    symbol: "i",
    name: "Inclination",
    group: "orient",
    unit: UNIT.rad,
    summary: "The tilt of the orbit relative to the plane of the sky. 0 is face-on, π/2 is edge-on.",
    does:
      "A face-on orbit shows its full circle or ellipse on the sky but produces almost no radial velocity signal. An edge-on orbit looks like a line on the sky but produces the strongest radial velocity signal. " +
      "Radial velocities alone can't tell you the inclination, which is why they only give minimum masses. Astrometry measures it.",
    prior: "If orientations are random, it is better to put the prior on cos(i) (see below) than on i directly.",
    related: ["cosi", "sini", "minM2"],
  },
  {
    code: "cosi",
    symbol: "cos i",
    name: "Cosine of inclination",
    group: "orient",
    unit: UNIT.none,
    summary: "The same information as inclination, in a form that is friendlier to sample.",
    does:
      "If you have no reason to think any orientation is special, orbits are equally likely to point in any direction, and that corresponds to a flat (uniform) distribution in cos i. " +
      "Putting a uniform prior on i instead would unfairly favour face-on orbits. For astrometric orbit solutions, cos i is what is constrained directly.",
    prior: "Uniform(-1, 1) covers every possible orientation.",
    example: "cosi=p.UniformPrior(-1, 1)",
    related: ["i", "sini"],
  },
  {
    code: "sini",
    symbol: "sin i",
    name: "Sine of inclination",
    group: "orient",
    unit: UNIT.none,
    summary: "How much of the orbit is seen from the side. It scales the radial velocity signal.",
    does: "Appears in the mass function and in M sin i. A value of 1 means edge-on.",
    related: ["i", "Msini", "f1"],
  },
  {
    code: "omega",
    variants: ["omega1", "omega2"],
    symbol: "ω, ω₁, ω₂",
    name: "Argument of periapsis",
    group: "orient",
    unit: UNIT.rad,
    summary: "The angle, measured inside the orbit, from the point where the orbit crosses the sky plane to the point of closest approach.",
    does:
      "Rotates the ellipse within its own plane, which decides where in the orbit the closest approach happens relative to our line of sight. " +
      "This shapes the radial velocity curve: for an eccentric orbit, ω determines whether the curve rises quickly then falls slowly, or the reverse. " +
      "ω is defined for body 2; body 1 is always on the opposite side, so ω₁ = ω + π.",
    prior: "Uniform(0, 2π) because every angle is equally likely. The package treats angles as wrapping around, so 0 and 2π are the same.",
    example: "omega1=p.UniformPrior(0, 2*np.pi)",
    related: ["Omega", "piomega", "e", "K"],
  },
  {
    code: "Omega",
    variants: ["Omega1", "Omega2"],
    symbol: "Ω, Ω₁, Ω₂",
    name: "Longitude of nodes (modulo π)",
    group: "orient",
    unit: UNIT.rad,
    summary: "The direction of the orbital node in the reference plane, defined modulo π.",
    does:
      "Rotates the orbit around the reference-plane normal. For a sky-plane reference, it changes the orientation on the sky but not the radial-velocity curve, so radial velocities alone cannot constrain it. " +
      "Omega is the node angle in [0, π]; use Omega_asc when you need to identify the ascending node over [0, 2π].",
    prior: "Uniform(0, π).",
    example: "Omega1=p.UniformPrior(0, np.pi)",
    related: ["Omega_asc", "omega", "i"],
  },
  {
    code: "Omega_asc",
    symbol: "Ω_asc",
    name: "Longitude of ascending node",
    group: "orient",
    unit: UNIT.rad,
    summary: "The angle from the reference direction to the ascending node, in the reference plane.",
    does:
      "Unlike Omega, this parameter specifies which node is ascending and spans [0, 2π]. For a sky-plane reference, the reference direction is North. Omega is equivalent to Omega_asc modulo π.",
    prior: "Uniform(0, 2π).",
    example: "Omega_asc=p.UniformPrior(0, 2*np.pi)",
    related: ["Omega", "omega", "i"],
  },
  {
    code: "piomega",
    variants: ["piomega1", "piomega2"],
    symbol: "ϖ (varpi)",
    name: "Longitude of periapsis",
    group: "orient",
    unit: UNIT.rad,
    summary: "The combined angle ω + Ω.",
    does: "A single number that locates the periapsis direction when the inclination is close to zero, where ω and Ω can't be separated cleanly.",
    related: ["omega", "Omega"],
  },

  /* ---------- TIMING ---------- */
  {
    code: "Tp",
    symbol: "Tₚ",
    name: "Time of periapsis passage",
    group: "timing",
    unit: UNIT.time,
    summary: "A moment when the two bodies were at their closest.",
    does:
      "Slides the whole orbit forward or backward in time without changing its shape. Because the orbit repeats every P, Tp is only meaningful modulo P: a Tp one period later describes exactly the same orbit. " +
      "If your Tp prior is much wider than P, the sampler wastes effort on identical copies of the same answer.",
    prior: "Make the range about one period wide. If you don't know P in advance, use t0 (below), which is already scaled to a period.",
    related: ["t0", "Tepoch", "M0", "P"],
  },
  {
    code: "t0",
    symbol: "t₀",
    name: "Scaled time of periapsis",
    group: "timing",
    unit: UNIT.none,
    summary: "Tp measured in units of the period: t₀ = (Tp − Tepoch) / P.",
    does:
      "The same information as Tp, but because it is a fraction of an orbit, its prior does not depend on P. This is convenient when the period itself is unknown and spans a wide range.",
    prior: "Uniform(-0.5, 0.5) covers exactly one full orbit.",
    example: "t0=p.UniformPrior(-0.5, 0.5)",
    related: ["Tp", "Tepoch", "P"],
  },
  {
    code: "Tepoch",
    symbol: "t_epoch",
    name: "Reference epoch",
    group: "timing",
    unit: UNIT.time,
    summary: "The date that 'time zero' refers to for epoch-based quantities like position offsets and proper motion.",
    does:
      "Not something you normally fit. By default it is set automatically from your data (the mean observation time for astrometry), or you can set it with ref_epoch=… on the fitter or data. " +
      "Choosing a point in the middle of your data keeps the position offset and proper motion from being strongly correlated.",
    example: "p.MCMCFitter(..., ref_epoch=2016.0, ...)",
    related: ["Tp", "t0", "dalpha", "mu_alpha"],
  },
  {
    code: "M0",
    symbol: "M₀",
    name: "Mean anomaly at the reference epoch",
    group: "timing",
    unit: UNIT.rad,
    summary: "How far through its orbit the body is at the reference epoch, as an angle, if it moved at a perfectly steady pace.",
    does:
      "An alternative to Tp for placing the orbit in time. 0 means at periapsis at the reference epoch; π means at apoapsis. " +
      "It wraps around every 2π, so a uniform prior from 0 to 2π covers every possibility without any dependence on P.",
    prior: "Uniform(0, 2π).",
    example: "M0=p.UniformPrior(0, 2*np.pi)",
    related: ["Tp", "E0", "nu0"],
  },
  {
    code: "E0",
    symbol: "E₀",
    name: "Eccentric anomaly at the reference epoch",
    group: "timing",
    unit: UNIT.rad,
    summary: "A geometric angle that describes the body's position on the orbit, measured on a circle drawn around the ellipse.",
    does: "An intermediate quantity used when solving Kepler's equation. It is connected to M₀ through the eccentricity.",
    related: ["M0", "nu0", "e"],
  },
  {
    code: "nu0",
    symbol: "ν₀",
    name: "True anomaly at the reference epoch",
    group: "timing",
    unit: UNIT.rad,
    summary: "The actual angle between periapsis and the body, as seen from the focus of the ellipse.",
    does: "This is the 'real' angular position of the body in its orbit at the reference epoch, as opposed to M₀, which assumes a steady pace.",
    related: ["M0", "E0"],
  },
  {
    code: "L0",
    variants: ["l0", "l01", "l02"],
    symbol: "L₀, l₀, l₀₁, l₀₂",
    name: "Longitudes at the reference epoch",
    group: "timing",
    unit: UNIT.rad,
    summary: "Alternative ways of saying where the body is, measured from the sky-plane reference direction instead of from periapsis.",
    does:
      "These are alternative phase parameters measured from the reference direction rather than periapsis. They can be useful for nearly circular or face-on orbits, where periapsis is hard to pin down. The numbered lowercase forms refer to the component orbits.",
    related: ["M0", "nu0", "omega", "Omega"],
  },

  /* ---------- VELOCITY ---------- */
  {
    code: "K",
    variants: ["K1", "K2"],
    symbol: "K, K₁, K₂",
    name: "Radial velocity semi-amplitude",
    group: "velocity",
    unit: UNIT.vel,
    summary: "Half of the peak-to-peak swing of the radial velocity curve, caused by the orbit.",
    does:
      "Sets how tall the radial velocity curve is. A heavier companion or a tighter orbit produces a larger K. " +
      "K1 is for the body you measured velocities of; K2 is for the other body when you can see both (double-lined spectroscopy). The unqualified K is the relative one and is not directly observable, so you most likely want K1 or K2.",
    prior: "A LogUniformPrior or a Uniform from 0 to a generous upper bound is typical.",
    example: "K1=p.UniformPrior(0, 50)  # km/s",
    related: ["gamma", "omega", "e", "f1"],
  },
  {
    code: "gamma",
    symbol: "γ",
    name: "Systemic velocity",
    group: "velocity",
    unit: UNIT.vel,
    summary: "The average line-of-sight velocity of the whole system, that is, the level the radial velocity curve oscillates around.",
    does: "Shifts the whole radial velocity curve up or down. In linear fitters it is solved for automatically and never needs a prior.",
    related: ["K", "dgamma"],
  },
  {
    code: "dgamma",
    symbol: "γ̇",
    name: "Linear radial velocity trend",
    group: "velocity",
    unit: UNIT.acc,
    summary: "A slow, steady drift in the systemic velocity.",
    does:
      "Soaks up the pull of a distant, long-period companion that you only see as a slope in the data. Include it when your velocities seem to drift over time. In linear fitters, switch it on with linear_params=['dgamma'].",
    example: "p.UltranestLinearFitter(..., linear_params=['dgamma'], ...)",
    related: ["gamma"],
  },
  {
    code: "h",
    variants: ["c", "h1", "h2", "c1", "c2"],
    symbol: "h, c",
    name: "Velocity constants",
    group: "velocity",
    unit: UNIT.vel,
    summary: "K and ω rewritten as two independent numbers: h = K cos ω and c = −K sin ω.",
    does:
      "They are a trick that makes the radial velocity model linear in the unknowns, which lets the linear fitters solve for them instantly instead of sampling them. " +
      "When you use a linear fitter, results show up as h and c rather than K and ω. Convert back with K = √(h² + c²) and ω = arctan2(−c, h).",
    related: ["K", "omega"],
  },

  /* ---------- MASS ---------- */
  {
    code: "M1",
    variants: ["M2"],
    symbol: "M₁, M₂",
    name: "Component masses",
    group: "mass",
    unit: UNIT.msun,
    summary: "The mass of body 1 (usually the visible star) and body 2 (usually the unseen companion).",
    does:
      "Combined with the period and the physical orbit size, masses are tied together by Kepler's third law. If you know the visible star's mass from other work, give it a prior and periapsis will solve for the companion's mass from your orbit fit.",
    prior: "A FixedPrior on M1 is the simplest way to get a companion mass from an astrometric fit. Use Bounds on M2 to reject masses you have ruled out.",
    example: "M1=p.FixedPrior(0.78)  # solar masses",
    related: ["Mtot", "q", "minM2"],
  },
  {
    code: "Mtot",
    symbol: "M_tot",
    name: "Total mass",
    group: "mass",
    unit: UNIT.msun,
    summary: "M₁ + M₂.",
    does: "What the orbit directly measures, through the period and size of the orbit. Splitting it into the two masses requires extra information, like the mass of the visible star.",
    related: ["M1", "q", "P"],
  },
  {
    code: "q",
    symbol: "q",
    name: "Mass ratio",
    group: "mass",
    unit: UNIT.none,
    summary: "q = M₂ / M₁.",
    does:
      "Tells you how lopsided the system is. It also controls how the two stars' orbits compare: the lighter one traces the bigger orbit. In the flux ratio model, q is needed to work out where the photocenter sits between the two stars.",
    related: ["M1", "a", "f_band"],
  },
  {
    code: "f1",
    variants: ["f2"],
    symbol: "f₁, f₂",
    name: "Mass function",
    group: "mass",
    unit: UNIT.msun,
    summary: "A combination of masses that can be measured from radial velocities alone.",
    does:
      "f₁ is built from K₁, P and e. It puts a hard floor on how heavy the companion must be, because the unknown inclination can only make the real mass larger. " +
      "f₂ is the same idea using K₂, which sets a floor on the other body's mass.",
    related: ["K", "minM2", "sini"],
  },
  {
    code: "minM1",
    variants: ["minM2"],
    symbol: "min M₁, min M₂",
    name: "Minimum masses",
    group: "mass",
    unit: UNIT.msun,
    summary: "The smallest mass the body could have, assuming the orbit is edge-on (sin i = 1).",
    does:
      "With radial velocities only, the true mass is unknown because the inclination is unknown. Any real inclination makes the true mass larger, so this value is a lower bound. " +
      "periapsis reports it when you fit radial velocities alone.",
    related: ["f1", "sini", "M2"],
  },
  {
    code: "Msini",
    variants: ["M1sini", "M2sini"],
    symbol: "M_tot sin i, M₁ sin i, M₂ sin i",
    name: "Projected masses",
    group: "mass",
    unit: UNIT.msun,
    summary: "The total or component mass multiplied by sin i.",
    does:
      "Radial velocities constrain these projected masses when the inclination is unknown. The component forms are M1sini and M2sini; minM1 and minM2 are related minimum-mass outputs.",
    related: ["Mtot", "M1", "M2", "sini", "minM1", "minM2"],
  },
  {
    code: "mu",
    symbol: "μ",
    name: "Gravitational parameter",
    group: "mass",
    unit: "canonical units (G = 4π²)",
    summary: "Total mass times the gravitational constant.",
    does: "An internal quantity that links period and size of the orbit. You rarely set it directly.",
    related: ["Mtot", "P"],
  },

  /* ---------- SKY ---------- */
  {
    code: "dalpha",
    variants: ["ddelta"],
    symbol: "Δα*, Δδ",
    name: "Position offset",
    group: "sky",
    unit: UNIT.pos,
    summary: "Where the center of mass of the system is on the sky at the reference epoch, relative to the position you chose as the origin of your data.",
    does:
      "Slides the whole orbit left/right (dalpha) or up/down (ddelta) on the sky. These are 'linear' parameters, so the linear fitters solve for them automatically. In the full fitters you'll usually set a generous prior or fix them.",
    related: ["mu_alpha", "Tepoch"],
  },
  {
    code: "mu_alpha",
    variants: ["mu_delta"],
    symbol: "μ_α*, μ_δ",
    name: "Proper motion",
    group: "sky",
    unit: UNIT.pm,
    summary: "How fast the center of mass of the system drifts across the sky, in right ascension and declination.",
    does:
      "Stars move. This term lets the orbit ride along on a straight-line drift so that the orbit isn't confused with the drift itself. Missing it can make a long-period orbit look wrong.",
    related: ["dalpha", "dmu_alpha"],
  },
  {
    code: "dmu_alpha",
    variants: ["dmu_delta"],
    symbol: "μ̇_α*, μ̇_δ",
    name: "Proper motion acceleration",
    group: "sky",
    unit: "position unit of x per (time unit of t)²",
    summary: "A slow change in the proper motion, usually caused by a distant companion.",
    does: "Soaks up curvature in the path of the system that comes from a long-period orbit you can't fully see. Enable it in linear fitters with linear_params=['dmu_alpha', 'dmu_delta'].",
    related: ["mu_alpha", "dgamma"],
  },
  {
    code: "parallax",
    symbol: "ϖ",
    name: "Parallax",
    group: "sky",
    unit: UNIT.pos + " (an angle)",
    summary: "The small yearly wobble in a star's position caused by Earth's own orbit. It's also a distance measurement.",
    does:
      "Nearer stars wobble more. periapsis uses parallax to convert an angular orbit on the sky (like milliarcseconds) into a physical size (astronomical units): a[AU] = a[mas] / parallax[mas]. " +
      "That physical size is what makes it possible to compute masses.",
    related: ["distance", "a"],
  },
  {
    code: "distance",
    symbol: "d",
    name: "Distance",
    group: "sky",
    unit: UNIT.pc,
    summary: "How far away the system is.",
    does: "Another way to supply the conversion from angles on the sky to physical distances. Use either distance or parallax, not both.",
    example: "distance=p.NormalPrior(5100, 100)  # pc",
    related: ["parallax", "a"],
  },

  /* ---------- THIELE-INNES ---------- */
  {
    code: "A",
    variants: ["B", "F", "G", "C", "H", "A1", "B1", "F1", "G1", "C1", "H1", "A2", "B2", "F2", "G2", "C2", "H2"],
    symbol: "A, B, F, G, C, H",
    name: "Thiele-Innes elements",
    group: "ti",
    unit: "length units; angular A, B, F, G variants use position units",
    summary: "Six constants that package the size, tilt and orientation of the orbit.",
    does:
      "A, B, F and G describe the orbit projected onto the sky; C and H describe its line-of-sight projection. The linear fitters can solve for these constants directly. Numbered forms (for example A1 or C2) refer to a component orbit. Only A, B, F and G have angular variants.",
    related: ["a", "i", "omega", "Omega", "Omega_asc", "sini"],
  },

  /* ---------- NUISANCE ---------- */
  {
    code: "jitter",
    variants: ["astro_jitter", "rv_jitter", "astro_<instrument>_jitter", "rv_<instrument>_jitter"],
    symbol: "σ_jit",
    name: "Jitter",
    group: "nuisance",
    unit: "same unit as the data it applies to (x for astrometry, rv for velocities)",
    summary: "Extra scatter in the data beyond what the quoted uncertainties explain.",
    does:
      "Stars have spots, flares and pulsations, and instruments have quirks, so real scatter is often larger than the error bars. The jitter parameter adds a constant in quadrature to each error bar: σ_total² = σ² + σ_jit². " +
      "If your fit has a reduced χ² well above 1, jitter is the first thing to try. Name it by data type, and by instrument if you labeled your data with instrument=….",
    prior: "LogUniform spanning from a small fraction of your typical error bar up to a few times it.",
    example: "rv_HARPS_jitter=p.LogUniformPrior(0.01, 5)",
    related: ["gamma"],
  },
  {
    code: "offset",
    variants: ["astro_<instrument>_offset", "rv_<instrument>_offset", "astro_<instrument>_x_offset", "astro_<instrument>_y_offset"],
    symbol: "offset",
    name: "Instrument offsets",
    group: "nuisance",
    unit: "same unit as the data it applies to",
    summary: "A constant shift between different instruments measuring the same quantity.",
    does:
      "Different spectrographs or telescopes rarely agree on exactly zero. When you combine them, periapsis can fit a constant offset for each one relative to a reference instrument. " +
      "Turn it on with JointData(..., instrument_offsets=True) and label each dataset with instrument=…. By default the instrument with the most points is the reference; override with ref_rv_instrument or ref_astrometry_instrument. " +
      "These are solved automatically and don't need priors.",
    example: "p.JointData([...], instrument_offsets=True, ref_rv_instrument='HARPS')",
    related: ["jitter", "gamma"],
  },
  {
    code: "f_band",
    variants: ["f_<band>"],
    symbol: "f",
    name: "Flux ratio",
    group: "nuisance",
    unit: UNIT.none,
    summary: "The brightness of the secondary relative to the primary, in a given filter: f = F₂ / F₁.",
    does:
      "When both stars shine, the point you measure on the sky is the center of brightness, not the primary star itself, and it sits somewhere between the two. Fitting f corrects for that. " +
      "If f comes out consistent with zero, the companion is dark, which is the signature of a black hole or other compact object. " +
      "Give the filter name with band=… on the data, and the parameter is named f_<band>. The mass ratio must also be derivable, for example from priors on M1 and M2.",
    prior: "Uniform from 0 to 1 is typical.",
    example: "f_F814W=p.UniformPrior(0, 1)",
    related: ["q", "M1", "a"],
  },

  /* ---------- SCALED ---------- */
  {
    code: "log",
    symbol: "log₁₀(x)",
    name: "Log-scaled parameters",
    group: "scaled",
    unit: "dimensionless",
    summary: "Sample the base-10 logarithm of a parameter instead of the parameter itself.",
    does:
      "Helpful for quantities that can vary by orders of magnitude, like periods, masses and distances. A step in log space is a fixed percentage change, so the sampler treats 10 and 100 as equally far apart as 1000 and 10000. " +
      "Use p.log(p.P) to get the name 'logP'; in general, the generated name is log followed by the parameter name.",
    example: "sample_params=[p.log(p.P), p.e, ...]",
    related: ["P", "a"],
  },
  {
    code: "ang",
    variants: [
      "a_ang", "b_ang", "p_ang", "r_a_ang", "r_p_ang", "A_ang", "B_ang", "F_ang", "G_ang",
      "a1_ang", "b1_ang", "p1_ang", "r_a1_ang", "r_p1_ang", "A1_ang", "B1_ang", "F1_ang", "G1_ang",
      "a2_ang", "b2_ang", "p2_ang", "r_a2_ang", "r_p2_ang", "A2_ang", "B2_ang", "F2_ang", "G2_ang",
      "dalpha_ang", "ddelta_ang", "mu_alpha_ang", "mu_delta_ang", "dmu_alpha_ang", "dmu_delta_ang",
    ],
    symbol: "x_ang",
    name: "Angular-unit variants",
    group: "scaled",
    unit: "angle, angle/time, or angle/time² units, as appropriate",
    summary: "The `_ang` form uses angular rather than physical units for supported orbital and astrometric quantities.",
    does:
      "Useful when you don't know the distance, or when parallax is itself a free parameter. The fit then works directly in angles on the sky. " +
      "Use p.ang(p.a1) to get the name 'a1_ang'. Angular versions exist for a, b, p, r_a, r_p, A, B, F, G and their numbered forms, plus dalpha, ddelta, mu_alpha, mu_delta, dmu_alpha and dmu_delta. C and H do not have angular variants.",
    example: "p.ang(p.a1)  # 'a1_ang'",
    related: ["parallax", "distance", "a", "A", "dalpha", "mu_alpha"],
  },
];
