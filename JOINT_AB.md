# Does fitting A and B together help find a moon around CD−35 2722 B?

**Yes, modestly for the 171-day signal. The joint Gaia fit gives no significant detection and cannot distinguish the two proposed systems.** Adding A increases the expected edge-on signal-to-noise ratio (S/N) from 0.146 to 0.165 at a fixed noise level. For the suggested inner moon it changes from 0.02120 to 0.02123. Only B's 16 transits directly measure the putative reflex motion.

## What Gaia measures

I used both [Gaia DR4 epoch tables](README.md#data-and-attribution). Only Gaia astrometry enters the likelihood. The blind search uses no preferred period. The targeted comparisons use [Hoy et al.](https://doi.org/10.1038/s41586-026-10751-w) to specify the periods or the orbital predictions, without fitting any RV measurements.

| Source | Gaia DR4 ID | Accepted / delivered transits | Accepted CCD samples | Estimated scatter per transit |
|---|---|---:|---:|---:|
| A | 2885863400349980288 | 84 / 96 | 735 | 0.0388 mas |
| B | 2885863400350524160 | 16 / 18 | 143 | 2.593 mas |

All 16 B scans have distinct [A counterparts](results/ab/matches.csv) within 3.52 seconds and 0.00057° in scan angle. The residual correlation of these pairs is −0.050, poorly determined from so few pairs. Assuming an equal additive angular error in both scans with variance as large as A's entire noise variance barely changes the result. The dominant scatter is specific to B under that assumption.

## Expected sensitivity

![Expected sensitivity with B alone, both stars and perfectly known background motion](results/ab/sensitivity.png)

| Edge-on prediction | B alone | A + B | Known background motion |
|---|---:|---:|---:|
| One eccentric 171.112-day orbit | 0.1461 | 0.1648 | 0.2107 |
| Both orbits, 171.454 and 87.349 days | 0.1564 | 0.1732 | 0.2014 |
| 87.349-day component alone | 0.0212 | 0.0212 | 0.0291 |
| Difference between the complete predictions | 0.0477 | 0.0476 | 0.0977 |

These are predicted S/N values, calculated by projecting the [published templates](HOY_COMPARISON.md) through the scan geometry and refitting nuisance parameters. Each entry is the median norm over 1,024 sky nodes divided by the same 2.593 mas noise scale. The last column assumes perfect knowledge of every nuisance parameter. The difference uses the same sky orientation for both predictions and includes the change in the outer orbit.

The 12.8% gain for the one-signal model becomes 10.5% if the joint fit's 2.648 mas residual scale is used for A + B. Nearly all the gain comes from sharing parallax. Using the linear wide-orbit model alone gives S/N 0.16477. A and B can share a barycentric velocity while having different apparent proper motions. Once the relative velocity is free, shared barycentric velocity by itself imposes no restriction on those two proper motions.

For the joint fit the [predicted separation](results/ab/geometry.csv) is only 0.048 standard deviations. With two perfectly specified edge-on predictions, equal prior odds and independent Gaussian errors, the mean probability of choosing correctly is 50.9%, from averaging Φ(S/N of the difference divided by two) over nodes. Even perfect background subtraction gives 51.9%. These are prospective calculations. Smaller inclinations allow larger amplitudes for fixed RV elements.

## Results from the actual data

- **Blind Gaia search.** The strongest circular fit occurs at 0.38677 days. Across [220,065 frequencies from six hours to 1,719 days](results/ab/search.csv), 2,555 of 9,999 Gaussian noise trials produce a maximum at least as high. The global false-alarm probability with the plus-one correction is 25.56% (Monte Carlo standard error 0.44 percentage points). The [B-only search](GAIA_ONLY.md) gave 49.05%. Neither peak is significant.
- **Specified periods, free amplitudes and phases.** A circular orbit adds four projected sine and cosine coefficients. At 171.112 days the local partial F-test p-value changes from 0.143 for B alone to 0.111 jointly. At 87.349 days alone the joint p-value is 0.311. Adding 87.349 days after fitting 171.454 days gives F(4, 3) = 0.593 and p = 0.694. The two-orbit fit has just three residual degrees of freedom. [All local tests](results/ab/periods.csv)
- **Complete Hoy predictions.** The [joint likelihood integrated over both noise scales](results/ab/scales.csv) gives likelihood ratios of 1.129 for one signal versus zero and 1.104 for two versus zero. **Two versus one is 0.978**, compared with [0.976 for B alone](HOY_COMPARISON.md). Each prediction is averaged separately over isotropic orientations, with coplanar, co-rotating orbits in the two-signal solution. The RV elements and phases are fixed. These ratios measure Gaia's contribution conditional on the templates. They do not include RV model evidence, orbital-element uncertainties or a stability prior.

## Joint astrometric model

I reduce each transit to one along-scan observation, weighting accepted CCD centroids by inverse variance within the transit. Both stars have their own scan times, directions, parallax factors and colour terms. Position corrections refer to the VOTable tangent points. I treat the local east and north axes as parallel at the 2.94 arcsec separation.

With relative motion **r** defined as B minus A and common motion **c**, the sky positions have the following form before projection onto the scan and addition of the colour terms.

- A follows **c** − M_B **r** / (M_A + M_B).
- B follows **c** + M_A **r** / (M_A + M_B) + **s**, where **s** is the candidate photocentre reflex of B.

The 12 parameters are four barycentre position and proper motion parameters, four relative position and proper motion parameters, one parallax, two colour coefficients and a signed acceleration along the separation vector. Acceleration is opposite and inversely proportional to mass. I use [0.40 solar masses for A](https://iopscience.iop.org/article/10.3847/1538-3881/aa6930/pdf#page=11) and the [project assumption of 37 Jupiter masses for B](README.md#what-changes-when-gaia-is-included). Only the mass ratio matters in this free-acceleration fit. The shared [parallax is 44.6531 ± 0.0072 mas](results/ab/parameters.csv), with formal errors only. The template conversion keeps 44.654 mas for comparability with the earlier calculation.

**Noise and projection.** I estimate the initial scales from separate transit fits, with a radial acceleration for A and linear motion for B. The main template likelihood integrates out all 12 linear parameters under identical flat priors and the common noise scale under a log-flat prior. I integrate the log ratio of the two noise scales over ±3 around its empirical value, retaining the covariance and design determinants. Increasing the quadrature order from 96 to 144 changed the two-to-one ratio by less than 10⁻¹⁰.

For the search and [sensitivity checks](results/ab/sensitivity.csv), I fix the relative noise weights, whiten the 100 rows and remove the fitted columns by QR. Of 88 residual directions, 11 can respond to a B-only signal, compared with 10 when fitting B alone. An SVD isolates those 11 directions. The discarded directions contain no B information at fixed weights. The blind simulations repeat the complete grid search in that space. The p-values condition on the estimated noise ratio and Gaussian independent transit errors. The reduced likelihood integrates its overall scale and gives 0.97804 for two versus one. Varying the mass ratio, acceleration model, shared scan errors, a third harmonic of scan angle or correlation between nearby B transits gives 0.965–0.995.

## Can a bound wide orbit change the conclusion?

The free fit gives a projected relative speed of 35.19 ± 2.20 mas/yr. At a projected separation of 65.93 AU the nominal masses imply a maximum bound speed of 32.24 mas/yr. The difference is about 1.3 formal standard deviations. This mild tension motivates a separate physical check. The free fit alone cannot establish whether the binary is bound.

I impose a negative orbital energy, uniform line-of-sight separation between plus and minus the projected separation, and uniform velocity within the local three-dimensional escape sphere. I hold the reference separation and distance fixed when computing the wide-orbit derivatives, retain a fitted common parallax in the scan model, and fix both noise scales. The [two-body calculation](bound_ab.py) expands the short arc through fourth order over 5.19 years. Two test states agree with numerical integrations within 0.00002 mas at both ends of the arc. The short arc leaves the wide orbit uncertain, so this calculation tests sensitivity to a specific physical prior.

[Two independent scrambled Sobol integrations](results/ab/bound.csv) of 524,288 samples each give two-to-one ratios of 1.045 and 1.041. Taking 0.45 solar masses for A gives 1.019 and 1.018. The free fit with the same fixed noise scales gives 0.985. The small change of preference reinforces the lack of discrimination.

## Using the portable skill

The [portable fit](.agents/skills/gaia-joint-astrometry/SKILL.md) independently recovers the model comparison by carrying the full covariance of A’s shared parameters into B’s fit. Its time origin for position and velocity is J2017.5 (JD 2457936.875 TCB). The original analysis uses a convenient pivot at JD 2457937.375 TCB, half a day later. The choice shifts each projected relative proper-motion component by less than 0.0003 mas/yr in the accelerated model. Refitting the linear terms leaves the free-acceleration template comparisons invariant.

For the [same predictions](.agents/skills/gaia-joint-astrometry/references/templates.md#regression-example), the portable two-to-one likelihood ratio is 0.978008. Adding `--bound-total-msun 0.435327254499451 --draw-power 19 --seed 42` to the example gives 1.045 and 1.041 with Kepler propagation and seeds 42 and 43. These are independent checks of the short-arc calculation. The portable blind search uses a uniform frequency grid with the requested endpoints and no additional band edges. Different orthonormal residual coordinates also change individual Gaussian noise draws. Compare peak locations and false-alarm probabilities within Monte Carlo uncertainty.

## Reproduce

Run from the repository root. The fetcher validates existing A_epoch.xml and B_epoch.xml files or requests missing ones from ESA. The analysis requires no RV file.

```sh
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python3 fetch.py --gaia-only --both
python3 joint_ab.py
python3 plot_joint_ab.py
python3 -m unittest discover -s tests -v
```

The [analysis](joint_ab.py) and [plot](plot_joint_ab.py) write to ab_fit/. Use `--skip-search` to skip the blind scan. The [tests](tests/test_joint_ab.py) compare the reduced likelihood against explicit 100-row least-squares refits and check injected signals, correlated errors, scan matching and the short-arc approximation. The archived [summary tables and figure](results/ab/) omit the raw Gaia files and the large periodogram. [Gaia data credits](README.md#data-and-attribution)
