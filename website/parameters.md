# Parameters


## Choosing parameters

Parameters are the quantities you fit or fix to describe an orbit and its
data. periapsis supports many ways to describe the same orbit, so you can
sample whichever set is most natural for your problem and still read out
any of the others. Common parameter names are available as constants on
the package (`p.P`, `p.e`, `p.omega1`), and recognized parameter names can
also be supplied as strings (`"P"`, `"e"`, `"omega1"`). Dynamically named
parameters, such as `f_<band>` and instrument-specific jitter or offsets,
are supplied as strings.

### What do I need to provide?

The answer depends on which fitter you use.

<div class="table-wrap" markdown="1">

<table>
<thead>
<tr class="header">
<th>Fitter</th>
<th>You provide priors for</th>
<th>Solved for you</th>
</tr>
</thead>
<tbody>
<tr class="odd">
<td><strong>Linear</strong> fitters<br />
RV, astrometry or both</td>
<td><code>P</code>, <code>e</code>, <code>Tp</code> (or <code>t0</code> together with <code>P</code>). For astrometric fits, add <code>distance</code> or <code>parallax</code> to convert angular orbit sizes to physical units. Inferring masses also requires the relevant physical orbit size; individual masses may need an additional constraint, such as a prior on <code>M1</code> </td>
<td>Velocity constants (<code>h</code>, <code>c</code>) and <code>gamma</code>; Thiele-Innes <code>A, B, F, G</code>, position offsets, proper motion and parallax.</td>
</tr>
<tr class="even">
<td><strong>Full</strong> fitters,<br />
radial velocity</td>
<td><code>P</code>, <code>e</code>, <code>M0</code> (or <code>Tp</code>), <code>omega</code>, <code>K1</code>, and <code>gamma</code>.</td>
<td>Nothing: everything is sampled or fixed.</td>
</tr>
<tr class="odd">
<td><strong>Full</strong> fitters,<br />
astrometry</td>
<td><code>P</code>, <code>a1</code>, <code>e</code>, <code>M0</code> (or <code>Tp</code>), <code>omega</code>, <code>cosi</code>, <code>Omega</code>, plus the position offsets, proper motion and distance/parallax (fixed or with priors).</td>
<td>Nothing: everything is sampled or fixed.</td>
</tr>
</tbody>
</table>

</div>

<div class="callout tip" markdown="1">

<span class="t">Which "time" parameter should I use?</span> `Tp` is
intuitive but only meaningful modulo the period. `M0` (an angle from 0
to 2π) and `t0` (a fraction of an orbit from −0.5 to 0.5) have priors
that don't depend on the period, which usually makes sampling easier.

</div>

### Parameter reference

Use the filter box or group buttons to find parameters. Click a related
parameter to jump to it. Where a card lists variants, the numbered
versions (`1` and `2`) refer to body 1 and body 2.

<div id="param-reference">

</div>
