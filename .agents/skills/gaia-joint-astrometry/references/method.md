# Model, diagnostics and reuse

## Scope of the helper

The input format is the Gaia DR4 archive epoch astrometry VOTable for each resolved source. Request each ID separately from the [Gaia Archive](https://gea.esac.esa.int/archive/) using the epoch astrometry product. Check the Gaia release notes and [data credits](https://www.cosmos.esa.int/web/gaia-users/credits) before publishing. For a different release, first verify its fields, reference epoch, time origin, scan convention and units.

The helper averages accepted `used_by_agis_al` CCDs within each transit using inverse squared centroid errors. The scan angle uses a circular mean east of north. Astrometric proper motions use TCB years relative to J2017.5. The orbital phases use the supplied barycentric correction and TCB to TDB conversion. Transit scatter comes from separate residual fits. Every accepted transit counts once. The matched-scan diagnostic uses only unique pairs within 10 seconds and 0.01° in scan direction. The fit retains unpaired scans. A small matched sample gives an uncertain residual correlation.

Use a common tangent plane only when transport of the axes and perspective terms are negligible at the precision of interest. Confirm the two single-source parallaxes, positions and motions are compatible with the same system after accounting for orbital motion, catalogue flags, blending and systematics. If the target is bright enough to perturb the reference centroid or both are unresolved, model the measured photocentre and flux ratio explicitly.

## Shared motion

Let **r** be the target minus reference separation, **c** the barycentre and q the reference mass divided by target mass. Reference and target follow **c** − **r**/(1+q) and **c** + q **r**/(1+q), respectively. Add the inner reflex only to the searched component. With unrestricted relative velocity the four independent sky motions are equivalent to barycentric and relative proper motions. Each star has two position corrections, two proper motions and one colour term. Both see the same parallax through their own scan factors. With a mass ratio, fit an additional signed reference acceleration toward the target and a target acceleration −q times this value. The fitted curvature can be unphysical.

Under independent Gaussian errors, profiling the reference gives its estimate of the shared parameters and their full covariance. Whiten that estimate into extra constraints on the target, scaled to target noise units. The resulting residual coordinates retain all changes in weighted residual sum of squares due to a target signal. The full likelihood over variable noise scales also retains the reference-only residuals and normalization determinants.

## Reuse the scan geometry

`projections.npz` stores zero-based target table rows, barycentric TDB Julian dates, scan angles in radians, and projected data and maps. For target-only or joint fits, predict east and north offsets in mas at those dates and in the stored order. The maps already account for refitting the nuisance columns.

```python
import numpy as np
d = np.load("fit_radial/projections.npz")
theta = d["angle_rad"]
s = east_mas * np.sin(theta) + north_mas * np.cos(theta)
for name in ("target", "joint"):
    y, P = d["y_" + name], d["P_" + name]
    u = P @ s
    snr = np.linalg.norm(u) / target_noise_mas
    delta_rss = y @ y - (y-u) @ (y-u)
    print(name, snr, delta_rss)
```

Take `target_noise_mas` from `summary.json` under `target.noise_mas`. Use the same orientations and noise for both geometries. For a discrimination test replace the signal by the difference between complete predictions with consistent orientation. A matched-filter S/N describes prospective sensitivity. For measured evidence use the likelihood or calibrated period search.

## Stress tests

- The blind search fits four linear sky coefficients per circular frequency with spacing 1/(32 times the time span), including both bounds. The global false-alarm probability is (noise maxima at least as high + 1)/(trials + 1). These simulations condition on the estimated noise ratio. Check grid refinement, aliases and a physically feasible photocentre orbit before interpreting a peak. A local test after choosing a period from these data cannot establish global significance.
- To quantify recovery, inject orbits into Gaussian or empirically calibrated noise at the observed cadence. Repeat the whole search with the same grid and nuisance model. Define the threshold, frequency tolerance and whether aliases count beforehand. Count strong peaks separately from correct orbital recoveries.
- Inspect neighbouring visits, scan angle harmonics, large residuals and leave-one-visit-out results. For common-mode errors, match only unambiguous scans by time and direction. A one-to-one match for every transit is specific to some binaries. If adopting cross-source covariance, whiten the full stacked design, observations and injected signals together. The independent-source compression in the helper then needs replacement.
- Check the relative sky speed against the projected escape ceiling. With parallax in mas, projected separation in AU and total mass in solar units, the ceiling in mas/yr is parallax times √(8π² total mass / projected separation). Propagate mass, distance and measurement uncertainties before interpreting tension. For a bound fit, use an explicit line-of-sight depth and velocity prior, negative orbital energy and mass-weighted opposite accelerations. Verify a Taylor expansion against Keplerian integration across the actual baseline, or propagate the full orbit.
- The [worked study](https://github.com/phillippro/CD-35-2722/blob/main/JOINT_AB.md) includes scan-error, mass-ratio and [bound-orbit](https://github.com/phillippro/CD-35-2722/blob/main/bound_ab.py) checks. The portable [bound check](templates.md#bound-wide-orbit) generalizes the physical test. Reassess the priors and covariances for a different pair.
