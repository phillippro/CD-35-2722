# CD−35 2722 B · Gaia DR4 and radial velocities

Can Gaia independently confirm the 171-day RV signal around the brown dwarf CD−35 2722 B? This exploratory analysis finds insufficient sensitivity at the predicted edge-on amplitude. It combines the 23 published velocities with 143 accepted Gaia CCD measurements grouped into 16 transits.

## Does a joint fit of A and B help?

[The joint Gaia DR4 analysis](JOINT_AB.md) uses 84 transits of A and 16 of B. Sharing parallax and fitting the wide binary motion increases the expected edge-on S/N of the 171-day signal by **13%**, from 0.146 to 0.165. The two-signal versus one-signal likelihood ratio is **0.978**. The blind search has a global false-alarm probability of 25.6%. Neither test identifies an exomoon.

[Expected sensitivity](results/ab/sensitivity.png) · [Joint model checks](results/ab/sensitivity.csv) · [Bound wide orbit](results/ab/bound.csv)

## Does Gaia alone show an exomoon in B's transits?

[The Gaia-only search](GAIA_ONLY.md) found no significant circular orbit between six hours and 1,719 days. Noise produced a peak at least as strong in 49% of full searches. With only 16 transits the data cannot rule out small orbits. This test uses no radial velocities or externally chosen period.

[Periodogram and noise calibration](results/gaia_only/search.png) · [Peak statistics](results/gaia_only/peaks.csv) · [Injection tests](results/gaia_only/injections.csv)

## Can B alone distinguish the published one- and two-satellite fits?

[Comparing the two complete Hoy et al. predictions](HOY_COMPARISON.md) gives a Gaia likelihood ratio of **0.976 for two signals versus one** after averaging over a shared isotropic orbital plane. The two fits are effectively tied. This comparison conditions on the published RV parameters and uses only Gaia to score the predictions.

## What changes when Gaia is included?

For a dark companion and a fixed host mass of 37 Jupiter masses, the marginal one-sided 95% credible bounds are

| Model | Mass upper bound (Jupiter masses) | Folded inclination lower bound |
|---|---:|---:|
| RV, isotropic orientations | 3.24 | 18.2° |
| RV and Gaia, isotropic | 4.28 | 13.9° |
| RV and Gaia, isotropic with uncertain within-visit correlation | 3.68 | 16.1° |
| RV and Gaia, isotropic with quadratic sky motion | 3.80 | 15.6° |
| RV and Gaia, uniform folded angle | 16.83 | 4.1° |

The low-inclination preference weakens when we allow errors in nearby transits to be correlated. The orientation prior still has a larger effect. Gaia flags the catalogue astrometry as unreliable.

## How sensitive is the result to Gaia errors?

Four visits each included two transits about 1.8 hours apart. Giving their common correlation a uniform prior between zero and one changes the isotropic mass upper bound from **4.28 to 3.68 Jupiter masses**. With one pair omitted the upper tail becomes especially sensitive to how we estimate the noise. We retain all 16 transits in the main fit.

In two sets of 1,999 simulations with no astrometric reflex, 11–12% of trials produced an upper bound at least as high as the observed independent-transit result. The simulations condition on the measured residual length and the RV fit.

[Methods and interpretation](ROBUSTNESS.md) · [Sensitivity table](results/robustness/sensitivity.csv)

![Mass upper bounds for alternative Gaia error models and each omitted visit](results/robustness/sensitivity_42.png)

[Posterior tails](results/limits.pdf) · [Fit output](results/fit.txt) · [Model assumptions](NOTES.txt) · [Earlier student report on sensitivity](results/CD35_2722_DR4_Epoch_Report.pdf)

## Reuse the joint fit on another binary

The [gaia-joint-astrometry skill](.agents/skills/gaia-joint-astrometry/SKILL.md) includes a standalone Python tool. Give it the reference star first and the star being searched second. It can test specific periods, run a blind search or compare orbital predictions with an optional bound binary model. It requires NumPy, SciPy and Astropy. The [worked example](.agents/skills/gaia-joint-astrometry/references/templates.md#regression-example) uses this project's data.

In this repository, ask Codex to “Use `$gaia-joint-astrometry` to compare a joint fit of both Gaia epoch tables with a search of the secondary alone.” For another project, copy the [complete skill directory](.agents/skills/gaia-joint-astrometry/) into its [repository skills directory](https://developers.openai.com/codex/skills/) or run the Python script directly with paths to the new inputs.

## Reproduce the analysis

Use Python 3.11 or newer in the repository root. To reproduce the A+B results, follow the [joint Gaia instructions](JOINT_AB.md#reproduce). The commands below reproduce the original RV and B-only astrometric analysis. The public archives must be reachable the first time the files are downloaded. If downloading manually, save the Gaia VOTable as B_epoch.xml and the first three numeric columns of RV_data as whitespace-separated rv.dat without a header (BJD, m/s, m/s). Run fetch.py to validate cached files.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
python fetch.py
python joint.py > joint-output.txt
python recovery.py > recovery-output.txt
python robustness.py
python plot_robustness.py
python -m unittest discover -s tests -v
```

The joint fit writes limits.pdf and prints posterior quantiles. The second run imports epoch_fit.py (called test.py in earlier materials) and produces accepted.csv, power.csv and power.png. Compare with the archived outputs in results/. The student report predates the joint fit and uses a free-phase sensitivity test. The 170.05-day period is a historical comparison only.

The sensitivity runs write to `robustness/`. Use `python robustness.py --null 0` to skip the longer noise simulations. Archived results for seeds 42 and 2718 are in [results/robustness/](results/robustness/).

## Injection and recovery

![Detection rate versus angular amplitude for four simulated geometries](results/power.png)

At 0.224 mas the fixed-period recovery rate is close to the nominal 1% false-alarm rate. Each grid point uses 20,000 simulations with Gaussian transit errors. Face-on injections illustrate geometry at fixed amplitude. The curves do not give RV-conditioned mass limits.

## Data and attribution

- [Hoy et al. (2026), Nature](https://doi.org/10.1038/s41586-026-10751-w), Figure 1 source data, RV_data sheet. [Authors' repository](https://github.com/kevinmhoy/Nature_Hoy-2026).
- [ESA Gaia Archive](https://gea.esac.esa.int/archive/), DR4 epoch astrometry for sources 2885863400349980288 (A) and 2885863400350524160 (B). This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC). [Gaia credits and funding acknowledgements](https://www.cosmos.esa.int/web/gaia-users/credits).

The download script retrieves observations from the original providers. Their respective terms apply.
