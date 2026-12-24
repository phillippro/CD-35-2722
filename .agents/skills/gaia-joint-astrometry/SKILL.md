---
name: gaia-joint-astrometry
description: Fit Gaia epoch astrometry of both stars in a resolved binary to search either component for reflex motion. Use for joint versus single-source sensitivity, Gaia-only period searches, or Gaia tests of rival RV planet or exomoon predictions. Requires epoch data for both components for the joint fit.
---

# Joint Gaia astrometry

Identify the **target** whose photocentre may wobble and the other resolved source as the **reference**. The helper calls the reference A and the target B regardless of brightness. Reverse the inputs and invert the mass ratio to search the other star.

## Set up the observations

- Verify both Gaia source IDs, the release, and the physical association. Use separate along-scan epoch VOTables. If only catalogue summaries are available, identify the missing observations. A catalogue prior cannot supply another time series. Avoid using a catalogue constraint twice if it was derived from the same transits.
- For DR4, use [scripts/fit_pair.py](scripts/fit_pair.py) with Python, NumPy, SciPy and Astropy. Keep [signals.py](scripts/signals.py) and [wide_orbit.py](scripts/wide_orbit.py) beside it. Resolve the script relative to this skill and use absolute paths for data when working elsewhere. No project checkout, RV data file or network is needed once the two tables are available.
- Check the tangent plane approximation, differential parallax, perspective motion, and whether the wide orbit is a short arc. See [model and checks](references/method.md) for the assumptions, diagnostics and physical orbit extension.

## Start with two fits

From this skill directory, substitute the actual paths and IDs.

```sh
python3 scripts/fit_pair.py reference.xml target.xml --ids "$REF_ID" "$TARGET_ID" --out fit_linear
python3 scripts/fit_pair.py reference.xml target.xml --ids "$REF_ID" "$TARGET_ID" --mass-ratio "$M_REF_OVER_M_TARGET" --out fit_radial
```

Use a fresh output directory for each run. Each run fits the target alone and both sources together. Omit the radial case if the mass ratio is unknown, or vary it over justified values. Sharing a barycentre still permits relative orbital velocity. Forcing identical apparent proper motions can create a false signal.

## Select the question

- **Blind Gaia search.** Add `--scan MIN_DAYS MAX_DAYS --trials 9999 --seed 42` with bounds chosen for this target. Calibrate the largest peak over the entire grid. Keep external periods and RV predictions out of a blind test.
- **Independent candidate periods.** Add `--periods P1 P2` in days for free circular fits to each period and a test of P2 after P1. These p-values are local. Inspect residual degrees of freedom and report any unavailable test.
- **Compare two specific architectures.** Follow [template conventions](references/templates.md). Use the full predictions including changes in the outer orbit. Prefer the integrated joint noise-scale result and check sensitivity to quadrature order and phase assumptions. Keep the Gaia likelihood distinct from any RV evidence. When total mass and mass ratio are available, use the optional bound wide-orbit comparison in the same reference.

## Deliver the analysis

Read `summary.json` and preserve `projections.npz` for custom predictions and injections. Compare target-only and joint results under the same reference noise. Give accepted CCD and transit counts, time span, shared parallax with formal uncertainty, motion model, noise assumptions, and the statistic appropriate to the question. Separate expected S/N from observed evidence. State which data, templates and priors entered each test. A weak result cannot exclude a signal below the measured sensitivity.
