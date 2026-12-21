"""wav2sleep input from cache v2 clean channels (runtime, no filter).

Mirrors the last three steps of ``presets._wav2sleep_pipeline`` with the same step classes:
``InterpResample`` (linear interpolation to 1024 samples per 30-s epoch for ECG / PPG, 256 for
THX / ABD) -> ``FixedLength(36000 s, fill 0)`` (10 h, 1200 epochs) -> ``ZScore(ddof=1,
eps=1e-6)`` over the full grid **including the padding**. ``PhysicalScale`` is not needed: the
clean channels are RobustScaled and the z-score is scale-invariant.

Difference from the v1 wav2sleep cache: the v2 night starts at the night window
(``rec_first_epoch``), not at sample 0 of the recording, so epoch ``k`` of the output is
recording epoch ``rec_first_epoch + k``.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from physioex.data.steps.interp import FixedLength, InterpResample
from physioex.data.steps.normalize import ZScore

WAV2SLEEP_SAMPLES_PER_EPOCH: Dict[str, int] = {
    "ECG": 1024,
    "PPG": 1024,
    "THX": 256,
    "ABD": 256,
    "RESP": 256,
}
WAV2SLEEP_SECONDS = 36000.0
EPOCH_SEC = 30.0


def wav2sleep_input(
    x: np.ndarray,
    fs: float,
    channel: str,
    seconds: float = WAV2SLEEP_SECONDS,
    epoch_sec: float = EPOCH_SEC,
) -> np.ndarray:
    """``(seconds / epoch_sec, spe)`` float32 wav2sleep input of one night.

    Args:
        x: night-window channel, 1-D or ``(n_epochs, fs * epoch_sec)`` (float16 memmap allowed).
        fs: its stored (native) sampling rate.
        channel: ``ECG``, ``PPG``, ``THX`` or ``ABD`` (sets 1024 or 256 samples per epoch).
    """
    if channel not in WAV2SLEEP_SAMPLES_PER_EPOCH:
        raise ValueError(f"no wav2sleep grid for channel {channel!r}")
    spe = WAV2SLEEP_SAMPLES_PER_EPOCH[channel]
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    interp = InterpResample(samples_per_epoch=spe, epoch_sec=epoch_sec).compile(fs)
    fixed = FixedLength(seconds=seconds, fill=0.0).compile(interp.fs_out)
    z = ZScore(ddof=1, eps=1e-6).compile(fixed.fs_out)
    y = z.apply(fixed.apply(interp.apply(v)))
    return np.asarray(y, dtype=np.float32).reshape(-1, spe)
