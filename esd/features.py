"""Per-window features. Input signals are in microvolts."""
import numpy as np
from scipy.signal import welch

from .constants import BANDS, POWER_FLOOR_UV2


def log_power(p_uv2):
    return np.log10(np.asarray(p_uv2, dtype=np.float64) + POWER_FLOOR_UV2)


def band_power(windows, fs):
    """Mean Welch PSD per band. windows: (..., samples) in uV -> (..., 5) in uV^2/Hz."""
    freqs, psd = welch(windows, fs=fs, nperseg=min(windows.shape[-1], int(2 * fs)), axis=-1)
    return np.stack(
        [psd[..., (freqs >= lo) & (freqs <= hi)].mean(axis=-1) for lo, hi in BANDS.values()], axis=-1
    )


def window_features(windows, fs):
    """windows: (n, channels, samples) in uV -> (n, channels, 9), ordered as FEATURE_NAMES."""
    d1 = np.diff(windows, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = (np.var(a, axis=-1) for a in (windows, d1, d2))
    tiny = 1e-12
    mobility = np.sqrt(v1 / (v0 + tiny))
    complexity = np.sqrt(v2 / (v1 + tiny)) / (mobility + tiny)
    flat = v0 < 1e-6
    mobility[flat] = 0.0
    complexity[flat] = 0.0
    extra = np.stack(
        [log_power(np.abs(d1).mean(axis=-1)), log_power(v0), mobility, np.minimum(complexity, 50.0)], axis=-1
    )
    return np.concatenate([log_power(band_power(windows, fs)), extra], axis=-1).astype(np.float32)
