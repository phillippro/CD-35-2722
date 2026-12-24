# Can Gaia distinguish the two solutions of Hoy et al.?

**The 16 Gaia transits give essentially equal support to both predictions.** The orientation-averaged likelihood ratio for two signals versus one is **0.976**. Allowing uncertain correlation within close pairs of transits gives **0.988**. The Gaia data add little information about which architecture is correct.

This is a targeted comparison. [Hoy et al. (2026)](https://doi.org/10.1038/s41586-026-10751-w) supply the radial-velocity (RV) orbits. Only the Gaia measurements contribute to the likelihood evaluated here. The [blind Gaia search](GAIA_ONLY.md) addresses the separate question of finding a period without the RV solutions.

## The two predictions

| Updated fit | Period (days) | RV semiamplitude (m/s) | Eccentricity | Edge-on reflex semimajor axis (mas) |
|---|---:|---:|---:|---:|
| [One signal](https://github.com/kevinmhoy/Nature_Hoy-2026/blob/fd648c9d06069b0d3f45415f27a15a39435c8e8c/Keplerian_Fitting/datalogs/CD352722/Updated_Open_K2_Priors/k1/tables/param_minimal.dat) | 171.112 | 318.48 | 0.2685 | 0.2155 |
| [Two signals, outer](https://github.com/kevinmhoy/Nature_Hoy-2026/blob/fd648c9d06069b0d3f45415f27a15a39435c8e8c/Keplerian_Fitting/datalogs/CD352722/Updated_88_day_K2/k2/tables/param_minimal.dat) | 171.454 | 305.96 | 0.0015 | 0.2153 |
| Two signals, inner | 87.349 | 94.97 | 0.0079 | 0.0340 |

The longer-period orbit changes between models. A single eccentric orbit can produce an RV harmonic near half its period. The alternative replaces that orbit with two nearly circular orbits. We propagate both complete solutions back to the Gaia epochs. For a dark satellite the angular scale times sin(i) is the parallax times K P √(1 − e²) / (2π AU), using consistent units. We use 44.654 mas from Gaia A for that conversion and fit B's astrometric parallax freely. Using 46.215 mas from B's own no-orbit transit fit gives a ratio of 0.974.

## How much signal separates the models?

Assume a common orbital pole across the two predictions and project their difference through the actual Gaia scan geometry. After refitting position, proper motion, parallax and colour, the estimated noise scale is **2.59 mas per transit**. The table uses medians over the unknown node angle. The separation in noise units is the norm of the difference across all 16 transits divided by 2.59 mas.

| Inclination | RMS difference per transit (mas) | Combined separation | Ideal correct-choice rate |
|---|---:|---:|---:|
| 90° | 0.031 | 0.048 σ | 50.9% |
| 60° | 0.036 | 0.056 σ | 51.1% |
| 30° | 0.068 | 0.104 σ | 52.0% |
| 10° | 0.201 | 0.310 σ | 56.0% |

The last column is an optimistic calculation for two **known** predictions with equal prior odds and independent Gaussian errors. It averages Φ(separation / 2) over nodes. It is not a probability assigned to either model from the observed data. For this cadence, a median 3 σ separation at 90° would require about 0.041 mas per transit with the geometry and ephemerides known. More face-on orbits enlarge the reflex motions, but also raise the implied masses and can invalidate the dark-satellite approximation.

Even allowing arbitrary phases, an edge-on separation cannot exceed 0.72 σ at these amplitudes and noise scale. After the constant focus offset is absorbed by position, each orbit contributes at most its semimajor axis per scan. The triangle inequality bounds the combined norm by √16 times the sum of all three semimajor axes. Removing nuisance terms cannot increase that norm.

## How the Gaia comparison works

We take the archived maximum-posterior parameter vectors from the updated one-signal and roughly 88-day two-signal fits. We follow the [authors' model](https://github.com/kevinmhoy/Nature_Hoy-2026/blob/fd648c9d06069b0d3f45415f27a15a39435c8e8c/Keplerian_Fitting/datalogs/CD352722/Updated_88_day_K2/k2/temp/temp_model_0.py). Phase is the mean anomaly at the [first BJD](https://github.com/kevinmhoy/Nature_Hoy-2026/blob/fd648c9d06069b0d3f45415f27a15a39435c8e8c/Keplerian_Fitting/datafiles/CD352722/RV/DDT_from_scratch_3.vels_combined.vels), 2460230.86896421. The archived sine and cosine components encode √e and the argument of periastron. As a convention check, the reconstructed RV residuals matched all 23 archived values for each fit to within 10⁻⁷ m/s. The Gaia comparison runs separately without an RV data file.

At each orientation we project the predicted motion of B along Gaia's scan directions. We use the same nuisance projection and log-flat noise scale integration as [the robustness study](ROBUSTNESS.md). For each template, support relative to zero reflex equals the orientation average of (residual sum of squares / zero-reflex sum of squares) raised to −ν/2, with ν = 10 for the baseline. We divide the two separately averaged likelihoods. Under an isotropic common plane, uniform node and shared orbital sense, the individual ratios to zero reflex are 1.074 and 1.048. Neither prediction is strongly supported over zero reflex. Doubling the orientation grid from 96 to 192 inclination nodes per sense and 192 to 384 sky nodes changed the two-to-one ratio by less than 10⁻⁷.

| Change to comparison | Two / one |
|---|---:|
| Main templates, common plane | 0.976 |
| Uniform pair correlation prior | 0.988 |
| Quadratic sky motion | 0.984 |
| Counter-rotating coplanar pair | 0.990 |
| Independent isotropic orbital poles | 0.988–0.989 |
| Edge-on, uniform node | 0.995 |
| Uniform folded angle | 0.920 |
| Omit one visit at a time | 0.918–1.003 |
| Authors' maximum-likelihood parameter vectors | 0.992 |
| Authors' unrestricted two-signal fit | 0.979 |
| Independently randomized phases | 1.002–1.003 |

The independent-pole and randomized-phase checks use two scrambled Sobol runs of 131,072 points. Random phases test loss of coherence across the gap between Gaia and the RV data. The two additional alias fits near 70 and 115 days also give ratios close to unity. All templates come from the same [archived fit directories](https://github.com/kevinmhoy/Nature_Hoy-2026/tree/fd648c9d06069b0d3f45415f27a15a39435c8e8c/Keplerian_Fitting/datalogs/CD352722).

**Limits.** The calculation fixes the published RV elements, assumes Keplerian motion across the epoch gap and does not weight by dynamical stability. The ratio measures Gaia's contribution conditional on the chosen templates. A joint model comparison would need RV evidence, the full correlated orbital posteriors and explicit priors on the two architectures. The phase tests do not replace those posteriors.

## Reproduce

With the repository dependencies installed, run

```sh
export OPENBLAS_NUM_THREADS=1
python fetch.py --gaia-only
python compare_hoy.py
python -m unittest discover -s tests -p 'test_compare_hoy.py' -v
```

[Input parameters](hoy_orbits.csv) · [Code](compare_hoy.py) · [Likelihood ratios](results/hoy/support.csv) · [Angular amplitudes](results/hoy/amplitude.csv) · [Separation by inclination](results/hoy/separation.csv) · [Gaia data credits](README.md#data-and-attribution)
