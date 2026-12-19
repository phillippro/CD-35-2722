# CD−35 2722 B · Gaia DR4 and radial velocities

Can Gaia independently confirm the 171-day RV signal around the brown dwarf CD−35 2722 B? This exploratory analysis finds insufficient sensitivity at the predicted edge-on amplitude. It combines the 23 published velocities with 143 accepted Gaia CCD measurements grouped into 16 transits.

## What changes when Gaia is included?

For a dark companion and a fixed host mass of 37 Jupiter masses, the marginal one-sided 95% credible bounds are

| Model | Mass upper bound (Jupiter masses) | Folded inclination lower bound |
|---|---:|---:|
| RV, isotropic orientations | 3.24 | 18.2° |
| RV and Gaia, isotropic | 4.28 | 13.9° |
| RV and Gaia, isotropic with quadratic sky motion | 3.80 | 15.6° |
| RV and Gaia, uniform folded angle | 16.84 | 4.1° |

Gaia broadens the isotropic mass bound. The orientation prior dominates the inference. The modest likelihood preference at low inclinations needs tests for scan-dependent errors, contamination by A and correlated noise. Gaia flags the catalogue astrometry as unreliable.

[Posterior tails](results/limits.pdf) · [Fit output](results/fit.txt) · [Model assumptions](NOTES.txt) · [Earlier student report on sensitivity](results/CD35_2722_DR4_Epoch_Report.pdf)

## Reproduce the analysis

Use Python 3.11 or newer in the repository root. The public archives must be reachable on the first run. If downloading manually, save the Gaia VOTable as B_epoch.xml and the first three numeric columns of RV_data as whitespace-separated rv.dat without a header (BJD, m/s, m/s). Run fetch.py to validate cached files.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1
python fetch.py
python joint.py > joint-output.txt
python recovery.py > recovery-output.txt
```

The joint fit writes limits.pdf and prints posterior quantiles. The second run imports epoch_fit.py (called test.py in earlier materials) and produces accepted.csv, power.csv and power.png. Compare with the archived outputs in results/. The student report predates the joint fit and uses a free-phase sensitivity test. The 170.05-day period is a historical comparison only.

## Injection and recovery

![Detection rate versus angular amplitude for four simulated geometries](results/power.png)

At 0.224 mas the fixed-period recovery rate is close to the nominal 1% false-alarm rate. Each grid point uses 20,000 simulations with Gaussian transit errors. Face-on injections illustrate geometry at fixed amplitude. The curves do not give RV-conditioned mass limits.

## Data and attribution

- [Hoy et al. (2026), Nature](https://doi.org/10.1038/s41586-026-10751-w), Figure 1 source data, RV_data sheet. [Authors' repository](https://github.com/kevinmhoy/Nature_Hoy-2026).
- [ESA Gaia Archive](https://gea.esac.esa.int/archive/), DR4 epoch astrometry for source 2885863400350524160. This work uses data from the European Space Agency mission Gaia, processed by the Gaia Data Processing and Analysis Consortium (DPAC). [Gaia credits and funding acknowledgements](https://www.cosmos.esa.int/web/gaia-users/credits).

The download script retrieves observations from the original providers. Their respective terms apply.
