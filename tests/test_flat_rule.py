"""Flat rule of the v2 writer measured in recorder steps (quantum) instead of an absolute std."""

import numpy as np

from physioex.data.cache_v2.writer import flat_check
from physioex.data.cleaning.cardioresp import signal_quantum

FS = 32.0
N_EP = 40


def _grid(x, step):
    return np.round(np.asarray(x) / step) * step


def _belt(amplitude, step, seed=0):
    t = np.arange(int(N_EP * 30 * FS)) / FS
    rng = np.random.default_rng(seed)
    x = amplitude * np.sin(
        2 * np.pi * 0.25 * t
    ) + 0.1 * amplitude * rng.standard_normal(t.size)
    return _grid(x, step)


def test_quantum_is_the_recorder_step():
    step = 2.0 / 65535
    assert np.isclose(signal_quantum(_belt(20 * step, step)), step, rtol=1e-6)
    assert signal_quantum(np.full(100, 3.0)) is None


def test_small_live_belt_on_a_wide_range_is_not_flat():
    # 20 steps of a +-1 range: std ~ 4e-4, below the absolute 1e-3 but far above one step
    step = 2.0 / 65535
    x = _belt(20 * step, step)
    assert flat_check(x, FS, 0, N_EP) is not None
    assert flat_check(x, FS, 0, N_EP, quantum=signal_quantum(x)) is None


def test_constant_or_rare_one_step_toggling_stays_flat():
    step = 2.0 / 65535
    assert (
        flat_check(np.zeros(int(N_EP * 30 * FS)), FS, 0, N_EP, quantum=step)
        == "flat_night"
    )
    rng = np.random.default_rng(1)
    toggling = step * (rng.random(int(N_EP * 30 * FS)) < 0.2).astype(float)
    assert flat_check(toggling, FS, 0, N_EP, quantum=step) is not None


def test_without_quantum_the_absolute_rule_is_unchanged():
    x = np.zeros(int(N_EP * 30 * FS))
    x[: int(N_EP * 30 * FS * 0.5)] = np.sin(np.arange(int(N_EP * 30 * FS * 0.5)))
    assert flat_check(x, FS, 0, N_EP) == "flat_frac=0.50"
