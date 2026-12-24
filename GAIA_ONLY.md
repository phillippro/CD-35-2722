# Can Gaia alone detect a moon around CD−35 2722 B?

**No credible orbital signal emerges from these data.** We searched periods from six hours to 1,719.47 days using only B's Gaia DR4 epoch astrometry. In 4,904 of 9,999 noise-only simulations the strongest peak was at least as strong as the observed one. The search has little sensitivity to small motions, so a moon could still be present.

![Gaia-only period search and noise simulations](results/gaia_only/search.png)

## Observations and search

The sole observational input was the [Gaia epoch VOTable for source 2885863400350524160](https://gea.esac.esa.int/data-server/data?ID=2885863400350524160&RELEASE=Gaia%20DR4&RETRIEVAL_TYPE=EPOCH_ASTROMETRY&FORMAT=votable). The run used a directory containing no RV data. It imposed no external period, phase, distance, host mass or orbital orientation. The parallax was fitted freely.

We averaged 143 accepted along-scan CCD measurements into **16 transits** using inverse variance within each transit. Four pairs were only 1.78 hours apart. The first transit preceded the next by about 1,041 days. This leaves sparse sampling even over a 4.7-year span.

The baseline assigns equal weight to each transit and fits two positions, two proper motions, parallax and a colour correction. At each trial frequency we jointly fit four additional coefficients for sine and cosine displacements in the two sky directions, projected along each scan. This represents one circular orbit of arbitrary orientation and phase. The fit has six residual degrees of freedom at a fixed frequency. We use Gaia's barycentric time correction and convert TCB to TDB.

The 220,065 trial frequencies run from 1/T to 4 cycles per day, with spacing 1/(32 T) and explicit band edges, where T is the barycentric span in days. The best peak was unchanged when the observed frequency grid was doubled in density. Trial frequencies are correlated. The false-alarm calibration repeats the full grid for each simulated data set.

## Which peaks appear?

| Period range (days) | Strongest period (days) | False-alarm probability within range |
|---|---:|---:|
| 0.25–1 | 0.38515 | 44.0% |
| 1–10 | 1.28544 | 28.7% |
| 10–100 | 39.08 | 65.8% |
| 100–1,719.47 | 300.67 | 50.9% |

Band edges at 1, 10 and 100 days belong to the longer-period band. These are descriptive checks. **The full-search false-alarm probability is 49.05%** (Monte Carlo standard error about 0.5 percentage points). This is the probability of obtaining a peak at least this strong under the stated noise model. It does not measure the probability that a moon exists.

The strongest peak at 0.38515 days illustrates two problems.

- **Searching many periods.** Its fixed-frequency p-value is 0.0000217. That number would apply if the period had been selected independently. Across the full grid the peak is typical of noise.
- **Implausible orbital size.** The free fit gives a 5.87 milliarcsecond (mas) photocentre semimajor axis and a simultaneous parallax of 42.03 mas. Taken literally, that is a 0.14 AU photocentre orbit in 9.24 hours. For constant component fluxes, the relative orbit must be at least as large. Kepler's law would require at least (5.87/42.03)³ / (0.38515/365.25)² ≈ 2,450 solar masses. This inconsistency illustrates how a sparse fit can mimic an orbit. It is not a mass estimate or confidence bound.

Changing the model shifts the highest peak. All variants give large search-wide false-alarm probabilities, each calibrated with 2,999 noise trials.

| Alternative assumption | Peak period (days) | Full-search false-alarm probability |
|---|---:|---:|
| Correlation 0.5 within the four close pairs | 0.26449 | 36.6% |
| Two quadratic sky-motion terms | 0.42476 | 82.6% |
| Sine and cosine of three times scan angle | 0.28302 | 73.2% |

## What could have been missed?

For the baseline we injected circular orbits into Gaussian noise at the actual times and scan angles. We used a transit noise scale of 2.59 mas estimated from the no-orbit residuals. The simulated periods are log-uniform over the full range, phases uniform and orbital poles isotropic. We reused the same 2,000 geometries and noise realizations at each amplitude. An orbit counts as recovered only if the highest peak exceeds the full-search 1% threshold and falls within 1/T of the injected frequency.

| Injected semimajor axis (mas) | Any peak above threshold | Correct frequency recovered |
|---:|---:|---:|
| 0.3 | 24 / 2,000 | 0 / 2,000 |
| 1 | 23 / 2,000 | 0 / 2,000 |
| 3 | 34 / 2,000 | 0 / 2,000 |
| 10 | 92 / 2,000 | 4 / 2,000 |
| 30 | 470 / 2,000 | 121 / 2,000 |

These are angular sensitivity tests, with amplitudes chosen independently of period. They do not represent a physical moon population or give mass limits. Zero recoveries in a finite simulation do not imply zero detection probability. The blind search is much harder than testing a previously known period. Even before fitting nuisance terms, a circular 0.3 mas orbit has a signal-to-noise ratio of at most √16 × 0.3 / 2.59 ≈ 0.46 under the baseline noise model.

The calculation tests one circular orbit at a time. Two unrestricted circular signals would use all 16 measurements once their periods and the six astrometric terms are counted. Eccentric and multiple-moon systems, periods outside the grid and unmodeled scan systematics remain unresolved. Gaia flags B's catalogue astrometry as unreliable.

## Reproduction and statistics

From the project root with the dependencies installed, run

```sh
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python fetch.py --gaia-only
python gaia_search.py
python plot_gaia_search.py
python -m unittest discover -s tests -p 'test_gaia_search.py' -v
```

The [search](gaia_search.py) reads only `B_epoch.xml` (SHA-256 `6bf20d4084fbe66c2b2aa96d726132ae692e874b520c892fe698ce70c9584984`). It reuses the transit reader and linear projection code from the joint project. The orbital and RV sampling routines are never invoked.

Let z be the fractional reduction in residual sum of squares. At a fixed frequency the statistic νz / [4(1 − z)] follows an F distribution with 4 and ν degrees of freedom under the Gaussian null. Here ν is six for the baseline and paired model, four for the two expanded designs. After whitening and removing the nuisance fit, independent unit Gaussian vectors in the residual space simulate the null exactly for each assumed covariance shape. The noise scale cancels. We compute rank probabilities as (1 + exceedances) / (1 + trials). Simulations use seed 352722 for noise and 288586 for injections. Observed fits use double precision. The batched simulated projections use single precision.

The scripts write full periodograms, simulated maxima, summary tables and the plot to `gaia_only/`. Archived [peak statistics](results/gaia_only/peaks.csv) and [injection counts](results/gaia_only/injections.csv) report the results above. The [Gaia acknowledgement](README.md#data-and-attribution) applies.
