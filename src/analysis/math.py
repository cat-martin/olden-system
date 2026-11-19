import numpy as np
from scipy.signal import periodogram
from scipy.spatial.distance import jensenshannon


def jensen_shannon_spectral_distance(t, baseline, perturbed, transient_frac=0.2):
    """Compare normalized post-transient spectra; return NaN if either trace is flat.

    Uses a full-window Hann periodogram, positive frequencies, and base-2
    Jensen–Shannon distance (0 to 1). Both traces must share the same time grid.
    """
    t = np.asarray(t, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    perturbed = np.asarray(perturbed, dtype=float)
    if t.ndim != 1 or baseline.shape != t.shape or perturbed.shape != t.shape:
        raise ValueError("Time and both traces must be one-dimensional and the same length.")
    if len(t) < 4 or not 0 <= transient_frac < 1:
        raise ValueError("Need at least four samples and a transient fraction in [0, 1).")
    if not all(np.isfinite(values).all() for values in (t, baseline, perturbed)):
        raise ValueError("Time and traces must contain only finite values.")
    steps = np.diff(t)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
        raise ValueError("Time samples must be increasing and evenly spaced.")

    mask = cut_transient(t, transient_frac)
    if mask.sum() < 4:
        raise ValueError("Need at least four samples after transient removal.")

    spectra = []
    for trace in (baseline, perturbed):
        centered = trace[mask] - np.mean(trace[mask])
        if np.allclose(centered, 0, rtol=0, atol=1e-12):
            return np.nan
        _, power = periodogram(
            centered, fs=1.0 / steps[0], window="hann",
            detrend=False, scaling="density",
        )
        # exclude DC: this feature measures spectral shape, not the mean level.
        power = power[1:]
        total_power = power.sum()
        if not np.isfinite(total_power) or total_power <= 0:
            return np.nan
        spectra.append(power / total_power)

    # avoid roundoff problems for numerically identical normalized spectra
    if np.allclose(spectra[0], spectra[1], rtol=0, atol=1e-14):
        return 0.0
    return float(jensenshannon(spectra[0], spectra[1], base=2))


def baseline_normalized_rmse(t, baseline, perturbed, transient_frac=0.2):
    """Pointwise post-transient RMSE divided by homogeneous temporal std.

    No mean subtraction or phase alignment. A flat baseline returns NaN.
    """
    t = np.asarray(t, dtype=float)
    baseline = np.asarray(baseline, dtype=float)
    perturbed = np.asarray(perturbed, dtype=float)
    if t.ndim != 1 or baseline.shape != t.shape or perturbed.shape != t.shape:
        raise ValueError("Time and both traces must be one-dimensional and the same length.")
    if len(t) < 2 or not 0 <= transient_frac < 1:
        raise ValueError("Need at least two samples and a transient fraction in [0, 1).")
    if not all(np.isfinite(values).all() for values in (t, baseline, perturbed)):
        raise ValueError("Time and traces must contain only finite values.")
    steps = np.diff(t)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-6, atol=0):
        raise ValueError("Time samples must be increasing and evenly spaced.")

    mask = cut_transient(t, transient_frac)
    if mask.sum() < 2:
        raise ValueError("Need at least two samples after transient removal.")
    baseline_cut = baseline[mask]
    perturbed_cut = perturbed[mask]
    baseline_std = np.std(baseline_cut)
    if baseline_std <= 1e-12:
        return np.nan

    rmse = np.sqrt(np.mean((perturbed_cut - baseline_cut) ** 2))
    return float(rmse / baseline_std)


def cut_transient(t, transient_frac=0.2):
    """Return a Boolean mask excluding the initial transient fraction of t"""
    end = t[0] + transient_frac * (t[-1] - t[0])
    return t >= end


def rescale_domain(dataframes, max_h=0.5):
    """Takes a percent of the heterogeneity levels domain, keeps only the data that falls within that range, and rescales the new h range to 0-1. Retains original h values just in case"""
    # so we don't alter the input data
    restricted = {}

    for test_key, df_original in dataframes.items():

        # also so we don't alter the input data
        df = df_original.copy()
        # keep only rows where h is <= max_h
        # .loc keeps only the true rows in the mask
        # and we copy to make sure we don't mess with the original
        df = df.loc[df["h"] <= max_h].copy()

        # puts original h values in a special new column
        df["original_h"] = df["h"]
        # rescales working h from 0-0.5 to 0-1
        # prevents the inner-domain raw area under curve from being smaller just because its horizontal axis ends at 0.5
        df["h"] = df["h"] / max_h

        restricted[test_key] = df

    return restricted


