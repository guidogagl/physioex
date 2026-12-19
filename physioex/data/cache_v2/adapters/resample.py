"""Whole-night resampling of a cache v2 channel.

Channels are stored at their native rate (§5.4). A model that needs another rate resamples
at load time, **always over the whole night** (one polyphase filter over the concatenated
epochs). Resampling epoch by epoch is forbidden: every 30-s epoch would get its own filter
edge transients at both ends, a periodic artefact the models learn.
"""

from __future__ import annotations

import numpy as np

from physioex.data.cleaning.night import resample


def resample_night(x: np.ndarray, fs_in: float, fs_out: float, epoch_sec: float = 30.0) -> np.ndarray:
    """Resample a whole night from ``fs_in`` to ``fs_out`` (wraps ``cleaning.night.resample``).

    Args:
        x: 1-D night, or ``(n_epochs, fs_in * epoch_sec)`` as returned by the v2 reader
            (float16 memmap allowed; it is read once as float64).
        fs_in, fs_out: sampling rates in Hz.
        epoch_sec: epoch length, used only for 2-D input.

    Returns:
        float32; 1-D for 1-D input, else ``(n_epochs, round(fs_out * epoch_sec))`` (the tail is
        cut or zero-padded to whole epochs).
    """
    a = np.asarray(x)
    if a.ndim == 1:
        return resample(a.astype(np.float64), fs_in, fs_out).astype(np.float32)
    if a.ndim != 2:
        raise ValueError(f"expected a 1-D night or (n_epochs, samples); got shape {a.shape}")
    n_ep = a.shape[0]
    per = int(round(fs_out * epoch_sec))
    y = resample(a.reshape(-1).astype(np.float64), fs_in, fs_out)
    out = np.zeros(n_ep * per, dtype=np.float32)
    k = min(len(y), len(out))
    out[:k] = y[:k]
    return out.reshape(n_ep, per)
