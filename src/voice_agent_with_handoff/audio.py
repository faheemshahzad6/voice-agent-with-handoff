"""Audio helpers: resampling and a telephone-like version of a clean recording."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return audio.astype(np.float32)
    g = np.gcd(sr, 16000)
    return resample_poly(audio, 16000 // g, sr // g).astype(np.float32)


def telephone(audio: np.ndarray, sr: int, snr_db: float, seed: int) -> np.ndarray:
    """Narrowband 8 kHz, 300 to 3400 Hz, with white noise at the given signal-to-noise ratio; returned at 16 kHz."""
    g = np.gcd(sr, 8000)
    nb = resample_poly(audio, 8000 // g, sr // g)
    sos = butter(4, [300, 3400], btype="bandpass", fs=8000, output="sos")
    nb = sosfilt(sos, nb)
    rng = np.random.default_rng(seed)
    p_sig = np.mean(nb**2)
    noise = rng.normal(0, np.sqrt(p_sig / 10 ** (snr_db / 10)), nb.shape)
    out = resample_poly(nb + noise, 2, 1)
    return (out / max(1.0, np.abs(out).max())).astype(np.float32)
