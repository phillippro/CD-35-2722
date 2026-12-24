# How much does Gaia change the mass bound?

**Gaia does not independently confirm the 171-day signal.** Under isotropic orientations the median mass moves only from 1.14 Jupiter masses with RVs alone to 1.16 with Gaia. The upper tail depends on the treatment of a few visits. Allowing nearby transits to have correlated errors gives a median of 1.15 and a 95% upper bound of 3.68 Jupiter masses.

These estimates condition on the original local one-companion RV mode, a dark companion and a 37 Jupiter-mass host. They do not establish that the RV signal is orbital. The astrometric fit uses all 16 accepted transits unless a visit is explicitly omitted.

## Observed data

| Gaia model | 95% mass bound, seed 42 | Repeat, seed 2718 | Inclination lower bound, seed 42 | Mean likelihood ratio at 3–5°, seed 42 |
|---|---:|---:|---:|---:|
| RV alone | 3.24 | 3.25 | 18.2° | 1.00 |
| Independent transits | 4.28 | 4.30 | 13.9° | 3.21 |
| Uniform prior on pair correlation | 3.68 | 3.69 | 16.1° | 1.84 |
| Pair correlation 0.5 | 3.39 | 3.41 | 17.3° | 1.19 |
| Pair correlation 0.9 | 3.13 | 3.14 | 18.8° | 0.69 |
| Quadratic sky motion | 3.80 | 3.82 | 15.6° | 2.27 |
| Second scan harmonic | 3.77 | 3.79 | 15.8° | 1.84 |
| Third scan harmonic | 3.81 | 3.83 | 15.6° | 2.22 |
| Third harmonic aligned with A | 3.89 | 3.90 | 15.3° | 2.23 |
| Third harmonic and pair correlation 0.5 | 3.30 | 3.31 | 17.9° | 1.02 |

Masses are in Jupiter masses. Bounds are marginal, one-sided posterior quantiles. The last column averages the likelihood relative to zero reflex over the original uniform-angle draws in the 3–5° bin, separately within each model. A value near one means little preference for that bin over zero reflex. This comparison does not select among noise models. With a uniform prior on folded inclination instead of isotropic orientations, the mass bound is 16.83 for independent transits and 13.05 with uncertain pair correlation.

![Mass bounds under alternative models and visit omissions](results/robustness/sensitivity_42.png)

### Why the two visits matter

We sort the transits by time and group consecutive transits less than a day apart. This gives eight singletons and four pairs separated internally by about 1.78 hours. Row numbers refer to the original VOTable, starting at zero. We omit each of the 12 visits in turn and refit the six astrometric nuisance coefficients using independent transit errors.

- Omitting rows **12 and 17** raises the 95% bound to 29.02 and 30.06 in the two runs. About 9.1% of the posterior mass then lies above 13 Jupiter masses, compared with 0.9% for all transits. No single draw carries more than 0.2% of the weight in either omission run.
- With that same pair omitted, fixing the transit noise at 2.59 mas gives bounds of **4.39 and 4.41**. Integrating over a log-flat scale strongly rewards small residuals with only eight residual degrees of freedom. The extreme upper tail also reaches masses where a dark companion may be implausible.
- Omitting rows **13 and 14** moves the bound in the opposite direction, to 2.90 and 2.93. The other ten omissions give 3.38–4.33 for seed 42.

The fixed scale comes from the full-data fit, so this is a sensitivity check. Neither omission supplies grounds to reject a visit. We retain both pairs.

## Noise-only calibration

How often could Gaia noise alone broaden the RV mass bound this much? We hold the observed RV draws, sampling times, scan geometry and length of the fitted Gaia residual vector fixed. Under the independent Gaussian no-reflex model, its direction is uniform in the ten-dimensional residual space. Each simulation draws a new direction and reweights all 400,000 orbits. The statistic is the isotropic 95% mass bound.

| Orbit seed | Observed bound | Simulated bounds at least as large | Monte Carlo rank probability |
|---|---:|---:|---:|
| 42 | 4.281 | 234 / 1,999 | 0.1175 |
| 2718 | 4.297 | 213 / 1,999 | 0.1070 |

The two runs reuse the observations. The Monte Carlo standard error is about 0.007 per run. These exploratory probabilities measure how unusual the broadening is under one noise model. They do not give the probability of a companion or calibrate a blind period search.

Each [seed 42](results/robustness/null_42.csv) or [seed 2718](results/robustness/null_2718.csv) entry is the simulated posterior fraction above that run's observed mass bound. A fraction of at least 0.05 counts as a hit, using the same interpolated weighted CDF as the original quantile calculation. Rank probabilities use (hits + 1) / (trials + 1). The simulation seeds equal the orbit seeds plus 10,000.

## Model details and limits

**Common draws.** [inference.py](inference.py) preserves the RV proposal, transit weighting, barycentric time conversion, parallax scale, orbital geometry and mass calculation described in [NOTES.txt](NOTES.txt). We use 120,000 RV proposals and 400,000 resampled orbits per seed. Within each run all models share the same draws. The two RV importance samples have effective sizes of about 9,264 and 2,483. In the [table](results/robustness/sensitivity.csv), `weight_ess` and `max_weight` measure concentration of the final isotropic weights. Resampling can repeat an RV draw, so the former overstates the number of independent RV draws.

**Correlated errors.** The transit covariance is σ²[(1 − ρ)I + ρG], with G equal to one within visits and zero between visits. We test fixed correlations as stress tests and integrate a common ρ with a uniform prior on [0, 1). Only four pairs inform this choice. Correlations between different visits remain unmodeled.

For a fixed covariance shape we whiten, project out the astrometric design and integrate σ with a log-flat prior. The likelihood ratio is the residual sum-of-squares ratio to the power −ν/2, where ν is the number of residual degrees of freedom. For varying ρ we use fixed orthonormal contrasts P that annihilate the design. With projected covariance C = P[(1 − ρ)I + ρG]Pᵀ and projected residual r, the integrand is

```math
|C|^{-1/2}\,(r^\mathsf{T} C^{-1} r)^{-\nu/2}.
```

We integrate the orbital and zero-reflex likelihoods separately using 48-point Gauss–Legendre quadrature. Doubling the nodes changed both runs' mass bounds by less than 0.00001 Jupiter masses. For the optional fixed scale, the power law becomes a Gaussian exponential and the determinant remains.

**Scan direction and the primary star.** We add sine and cosine terms in twice or three times the scan angle. The former repeat under a 180° reversal and the latter change sign. A first harmonic would duplicate the position columns. To check sensitivity along the direction of A, we also fit a single cosine of three times the difference between the scan angle and the position angle of A. This captures the part of a cubic projected displacement left after fitting position.

The archived Gaia DR4 cone search gives A (2885863400349980288) and B (2885863400350524160) a reference separation of 2.944 arcsec and G magnitude difference of 8.98. The small-angle offsets from B to A are 2.582824 arcsec east and 1.413072 arcsec north, giving 61.31678° east of north. We hold that direction fixed. The template cannot establish contamination or exclude it. That would require a calibrated image or window model. Gaia flags B's astrometry as unreliable.

## Reproduction

Follow the [README](README.md#reproduce-the-analysis). The archived run used Python 3.9.0, NumPy 1.24.4, SciPy 1.8.0, Astropy 6.0.1 and Matplotlib 3.5.1. The original seed-42 fit, recovery output and power table matched the archives byte for byte in that environment. Other library versions may give small numerical differences.

The input files came from the cached original analysis and passed `fetch.py`. Their SHA-256 checksums refer to the exact file encodings used here. Downloads with different text formatting can differ.

```text
6bf20d4084fbe66c2b2aa96d726132ae692e874b520c892fe698ce70c9584984  B_epoch.xml
dac59a462f9651286a16688c84bdd6ef5e0b14dfe333175f9ad94d43b95a2753  rv.dat
```

The [data sources and Gaia acknowledgements](README.md#data-and-attribution) apply to this analysis.
