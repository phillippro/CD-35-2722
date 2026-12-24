"""Blind circular-orbit search using only the Gaia epoch table for CD-35 2722 B."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import f

from inference import read_transits
from robustness import residual_map, visit_ids


def grid(span, oversample=32):
    """Uniform frequency spacing with explicit endpoints and sub-band edges."""
    step = 1 / (span * oversample)
    return np.unique(np.r_[np.arange(oversample, 4 / step) * step, 0.01, 0.1, 1.0, 4.0])


def orbit_columns(times, angle, freq):
    """Free sky-plane coefficients on cosine and sine, projected along scan."""
    phase = 2 * np.pi * freq[:, None] * times
    scan = np.column_stack([np.sin(angle), np.cos(angle)])
    return np.concatenate(
        [trig(phase)[:, :, None] * scan for trig in (np.cos, np.sin)], axis=2
    )


def inject(rng, times, angle, P, noise, count):
    """Unknown phase, isotropic orbital poles and log-uniform periods."""
    freq = np.exp(rng.uniform(-np.log(times.max()), np.log(4.0), count))
    node, phase = rng.uniform(0, 2 * np.pi, (2, count, 1))
    ci = rng.uniform(-1.0, 1.0, (count, 1))
    longitude = phase + 2 * np.pi * freq[:, None] * times
    unit = (
        np.cos(longitude) * np.cos(angle - node)
        + ci * np.sin(longitude) * np.sin(angle - node)
    ) @ P.T
    eps = rng.normal(size=unit.shape) * noise
    amplitudes = np.array([0.3, 1.0, 3.0, 10.0, 30.0])
    return freq, amplitudes, np.vstack([eps + a * unit for a in amplitudes])


def scores(q, vectors):
    """Fractional drop in RSS for each frequency and unit residual vector."""
    n, dim, _ = q.shape
    dots = (q.transpose(0, 2, 1).reshape(-1, dim) @ vectors.T).reshape(n, 4, -1)
    return np.einsum("ijk,ijk->ik", dots, dots)


def scan(times, angle, project, freq, observed, trials):
    """Use identical frequency grids for observations, nulls and injections."""
    # Split by frequency so no large period-by-trial matrix is retained.
    power = np.empty(len(freq))
    edges = np.searchsorted(freq, [0.01, 0.1, 1.0], side="right")
    bands = np.split(np.arange(len(freq)), edges)
    peaks = np.full((len(bands), len(trials)), -np.inf)
    which = np.empty_like(peaks, dtype=int)
    unit = observed / np.linalg.norm(observed)
    trials = (trials / np.linalg.norm(trials, axis=1)[:, None]).astype(np.float32)
    for band, indexes in enumerate(bands):
        for i in range(0, len(indexes), 1024):
            ix = indexes[i : i + 1024]
            design = project @ orbit_columns(times, angle, freq[ix])
            q, r = np.linalg.qr(design)
            if np.any(np.abs(np.diagonal(r, axis1=1, axis2=2)) < 1e-10):
                raise ValueError("Rank deficient orbital design")
            power[ix] = scores(q, unit[None, :])[:, 0]
            # Only the Monte Carlo projections use single precision.
            q32 = q.astype(np.float32)
            for start in range(0, len(trials), 1024):
                sl = slice(start, start + 1024)
                z = scores(q32, trials[sl])
                # Keep period index for injection recovery as well as peak height.
                k = np.argmax(z.T.copy(), axis=1)
                best = z[k, np.arange(len(k))]
                replace = best > peaks[band, sl]
                peaks[band, sl][replace] = best[replace]
                which[band, sl][replace] = ix[k[replace]]
    ibest = np.argmax(peaks, axis=0)
    return power, bands, peaks, freq[which[ibest, np.arange(len(trials))]]


def fit_peak(times, angle, project, y, frequency):
    design = project @ orbit_columns(times, angle, np.array([frequency]))[0]
    coeff = np.linalg.lstsq(design, y, rcond=None)[0]
    return np.linalg.svd(coeff.reshape(2, 2), compute_uv=False)[0]


def save_csv(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(data, folder):
    t = data.jd - data.jd.min()
    freq = grid(t.max())
    groups = visit_ids(data.days)
    H = data.design
    models = [
        ("baseline", H, 0.0),
        ("paired", H, 0.5),
        ("curvature", data.quadratic(), 0.0),
        (
            "scan3",
            np.column_stack([H, np.cos(3 * data.angle), np.sin(3 * data.angle)]),
            0.0,
        ),
    ]
    print(f"{len(freq)} frequencies over {t.max():.5f} days", flush=True)
    summary = []
    for label, design, rho in models:
        project = residual_map(design, groups, rho)
        y = project @ data.al
        sigma = np.linalg.norm(y) / np.sqrt(len(y))
        n = 9999 if label == "baseline" else 2999
        trials = np.random.default_rng(352722).normal(size=(n, len(y)))
        if label == "baseline":
            true_freq, amplitudes, signals = inject(
                np.random.default_rng(288586), t, data.angle, project, sigma, 2000
            )
            trials = np.vstack([trials, signals])
        power, bands, peaks, best_freq = scan(t, data.angle, project, freq, y, trials)
        np.savez_compressed(
            folder / f"{label}.npz", freq=freq, power=power, null_maxima=peaks[:, :n]
        )
        maxima = peaks.max(axis=0)
        for name, ix, sims in [
            ("full", np.arange(len(freq)), maxima[:n]),
            *zip(["100-span", "10-100", "1-10", "0.25-1"], bands, peaks[:, :n]),
        ]:
            k = ix[np.argmax(power[ix])]
            hits = np.count_nonzero(sims >= power[k])
            df = len(y) - 4
            statistic = df / 4 * power[k] / (1 - power[k])
            row = dict(
                model=label,
                band_days=name,
                n_freq=len(ix),
                peak_days=1 / freq[k],
                semimajor_mas=fit_peak(t, data.angle, project, y, freq[k]),
                rss_fraction=power[k],
                df=df,
                local_p=f.sf(statistic, 4, df),
                null_hits=hits,
                null_trials=n,
                band_fap=(1 + hits) / (n + 1),
                global_fap=(1 + np.count_nonzero(maxima[:n] >= power[k])) / (n + 1),
                threshold_1pct=np.sort(sims)[-((n + 1) // 100)],
                sigma_mas=sigma,
            )
            summary.append(row)
            print(
                label,
                name,
                round(row["peak_days"], 7),
                row["band_fap"],
                row["global_fap"],
                flush=True,
            )
        save_csv(folder / "peaks.csv", summary)
        if label == "baseline":
            cutoff = summary[0]["threshold_1pct"]
            detected = maxima[n:].reshape(len(amplitudes), -1) > cutoff
            correct = (
                np.abs(best_freq[n:].reshape(detected.shape) - true_freq) <= 1 / t.max()
            )
            recovery = []
            for a, ok, match in zip(amplitudes, detected, correct):
                recovery.append(
                    dict(
                        mas=a,
                        trials=len(ok),
                        any_peak=int(ok.sum()),
                        correct_peak=int((ok & match).sum()),
                        recovery=(ok & match).mean(),
                    )
                )
            save_csv(folder / "injections.csv", recovery)
            print(recovery, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("gaia_only"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(read_transits(), args.output)
