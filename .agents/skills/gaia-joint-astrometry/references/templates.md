# Comparing published orbital predictions

Supply a CSV with one row per component. The same model label on several rows means their reflex motions add. The required header is

```csv
model,P_days,K_ms,M0_rad,sqrt_e_sin_w,sqrt_e_cos_w
```

Extra columns such as a component identifier are ignored. Use the period in days, the positive host RV semiamplitude in m/s, mean anomaly in radians at the specified BJD TDB and the two components of √e. The argument of periastron is that of the host reflex. For a circular orbit with both components zero the helper sets ω to zero, so supply mean longitude in the phase column. Convert other conventions and reproduce the published RV curve before projecting to the sky.

```sh
python3 scripts/fit_pair.py reference.xml target.xml --out predictions \
  --mass-ratio "$M_REF_OVER_M_TARGET" --templates orbits.csv \
  --models "$FIRST_MODEL" "$SECOND_MODEL" --epoch-bjd-tdb "$EPOCH"
```

The helper scales the angular semimajor axis times sin(i) as parallax × K × P × √(1−e²) / (2π AU), converting days to seconds and AU to metres. Both comparisons use the joint parallax by default. Supply `--parallax-mas` to hold another positive conversion scale fixed. The target-only template result then uses the same scale. No parallax prior is added to the scan fit.

## Interpret the outputs

- `templates.target` and `templates.joint` average each model over an isotropic common plane, both orbital senses and uniform node. At fixed relative noise, each likelihood ratio to zero reflex is the orientation average of (RSS with signal / RSS without signal) raised to −ν/2 in the ν projected dimensions. This integrates a log-flat overall scale. Expected S/N values use edge-on orbits and the median over 1,024 nodes.
- `templates.joint_integrated_scales.second_over_first` divides the two separately integrated joint likelihoods. The full fit uses the same flat linear priors in both models and integrates the log noise ratio over ±3 about its empirical log value. The common scale is integrated analytically. Log outputs use natural logarithms. Repeat with a higher `--order` than the default 96 to check convergence of both orientation and noise integrals.
- Fixed phases and amplitudes constrain a conditional Gaia test. For uncertain ephemerides, propagate correlated orbital draws to the Gaia epochs and average model likelihoods before forming their ratio. Include alternative poles, orbital stability and a luminous companion if relevant. An overall model preference also requires RV evidence and model prior odds.

## Bound wide orbit

Add `--bound-total-msun TOTAL --draw-power 17 --seed 42` with `--mass-ratio` and both template labels to test a physically bound outer binary. TOTAL is the total wide-binary mass in solar units. Use masses that include any dynamically important inner systems. The selected angular scale also sets the fixed distance for the outer dynamics. Check its uncertainty separately.

The helper holds the reference separation and transit scatter fixed, still fits the parallax in the scan equations and assumes uniform depth within ±1 projected separation. The velocity prior is uniform in the three-dimensional local escape sphere. It uses the [universal-variable form of Kepler's equation](https://orbital-mechanics.space/time-since-periapsis-and-keplers-equation/universal-variables/) to propagate each proposed state. The acceleration-based proposal and fixed reference vector suit short arcs. A well-resolved large orbital arc or significant separation uncertainty calls for a full orbit posterior.

Inspect both entries of `templates.bound_fixed_scales`. Each uses 2 to the specified power scrambled Sobol points. Compare the two seeds, inspect the effective sample counts for all three models, increase the draw count and vary the dynamical prior before interpreting small differences. If the proposal misses most support, change the proposal or use a joint sampler. This check fixes the noise scales, so any change from the primary result can reflect both the physical prior and the treatment of noise.

## Regression example

For [CD−35 2722](https://github.com/phillippro/CD-35-2722), run this from the project root after validating the two epoch tables with `python3 fetch.py --gaia-only --both`.

```sh
python3 .agents/skills/gaia-joint-astrometry/scripts/fit_pair.py A_epoch.xml B_epoch.xml \
  --ids 2885863400349980288 2885863400350524160 --mass-ratio 11.322702702702703 \
  --templates hoy_orbits.csv --models one two --epoch-bjd-tdb 2460230.86896421 \
  --parallax-mas 44.654 --periods 171.45416305934725 87.34942493876355 --out pair_example
```

Check 84 and 16 transits, a shared parallax near 44.65315 mas and a second-to-first ratio near 0.97801. These values and options apply only to this benchmark. See the [published elements and phase validation](https://github.com/phillippro/CD-35-2722/blob/main/HOY_COMPARISON.md).
