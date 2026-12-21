"""Clean cardiorespiratory channels (cache v2, spec §5.4/§5.5) and the wav2sleep runtime adapter."""

import numpy as np
import pytest

from physioex.data.cleaning.cardioresp import (
    CARDIORESP_CLIP,
    cardioresp_clean_outputs,
    clean_cardioresp,
    filter_channel,
    is_absent,
    robust_scale,
    window_bounds,
)
from physioex.data.cache_v2.adapters import resample_night, wav2sleep_input
from physioex.data.presets import _wav2sleep_pipeline

FS = 128.0
RNG = np.random.default_rng(0)


def _ecg_like(n_s: float, fs: float = FS) -> np.ndarray:
    """Upright spikes (R peaks) at 1 Hz + baseline wander + noise."""
    t = np.arange(int(n_s * fs)) / fs
    x = 0.02 * RNG.standard_normal(len(t)) + 0.5 * np.sin(2 * np.pi * 0.1 * t)
    x[(np.arange(len(t)) % int(fs)) == 0] += 3.0
    return x


@pytest.mark.parametrize("ch", ["ECG", "PPG", "THX", "ABD"])
def test_filters_keep_polarity(ch):
    x = _ecg_like(600)
    y = filter_channel(x, FS, ch, mains=50.0)
    peaks = (np.arange(len(x)) % int(FS)) == 0
    # the upright spikes stay upright and the output correlates positively with the input
    assert np.median(y[peaks]) > 1.0
    assert np.corrcoef(x - x.mean(), y)[0, 1] > 0


def test_ecg_highpass_removes_wander_and_nan():
    t = np.arange(int(600 * FS)) / FS
    x = 2.0 + np.sin(2 * np.pi * 0.05 * t)
    x[100:200] = np.nan
    y = filter_channel(x, FS, "ECG", mains=50.0)
    assert np.isfinite(y).all()
    assert np.abs(y[int(60 * FS) : -int(60 * FS)]).max() < 0.1  # 0.05 Hz wander is gone, no DC


def test_zero_outside_window_before_scaling():
    x = _ecg_like(900) + 5.0
    w = (120.0, 780.0)
    y = clean_cardioresp(x, FS, "PPG", w, scale=False)
    a, b = window_bounds(len(x), FS, w)
    assert a == int(120 * FS) and b == int(780 * FS)
    assert np.all(y[:a] == 0) and np.all(y[b:] == 0)
    assert np.count_nonzero(y[a:b]) == b - a
    # scaled output: the zeros are skipped by the statistics; the outside becomes one constant
    z = clean_cardioresp(x, FS, "PPG", w)
    assert z.dtype == np.float32
    ref = robust_scale(y, CARDIORESP_CLIP["PPG"])
    np.testing.assert_array_equal(z, ref)
    # statistics come from the window only: scaling the inside alone gives the same values there
    np.testing.assert_allclose(z[a:b], robust_scale(y[a:b], CARDIORESP_CLIP["PPG"]), atol=1e-6)


def test_absent_rule():
    n = int(3600 * FS)
    w = (0.0, 3600.0)
    ok, why = is_absent(RNG.standard_normal(n), FS, w)
    assert (ok, why) == (False, "")
    ok, why = is_absent(np.full(n, 3.0), FS, w)
    assert ok and why.startswith("flat_std")
    x = RNG.standard_normal(n)
    x[: int(0.3 * n)] = 0.0  # 30 % of the epochs flat
    ok, why = is_absent(x, FS, w)
    assert ok and why == "flat_frac=0.30"
    x = RNG.standard_normal(n)
    x[: int(0.1 * n)] = 0.0  # 10 %: kept
    assert is_absent(x, FS, w) == (False, "")
    # flat stretch outside the window does not count
    x = RNG.standard_normal(n)
    x[: int(0.5 * n)] = 0.0
    assert is_absent(x, FS, (1800.0, 3600.0)) == (False, "")


@pytest.mark.parametrize("ch,spe", [("ECG", 1024), ("PPG", 1024), ("THX", 256), ("ABD", 256)])
@pytest.mark.parametrize("fs", [100.0, 128.0, 256.0])
def test_wav2sleep_adapter_matches_preset(ch, spe, fs):
    n_ep = 800  # shorter than 10 h: padding enters the z-score
    x = RNG.standard_normal(int(n_ep * 30 * fs)).astype(np.float32)
    y = wav2sleep_input(x, fs, ch)
    assert y.shape == (1200, spe) and y.dtype == np.float32
    # preset pipeline with an empty header: PhysicalScale passes through (clean step = identity)
    ref = _wav2sleep_pipeline("RESP" if ch in ("THX", "ABD") else ch).compile(fs, {})(x)
    np.testing.assert_array_equal(y, np.asarray(ref, np.float32).reshape(1200, spe))
    # 2-D float16 input as the v2 reader serves it
    y16 = wav2sleep_input(x.astype(np.float16).reshape(n_ep, -1), fs, ch)
    np.testing.assert_allclose(y16, y, atol=5e-3)


def test_wav2sleep_adapter_truncates_long_night():
    fs = 100.0
    x = RNG.standard_normal(int(1300 * 30 * fs))
    assert wav2sleep_input(x, fs, "THX").shape == (1200, 256)


def test_resample_night_shapes_and_whole_night():
    fs_in, fs_out = 200.0, 100.0
    t = np.arange(int(40 * 30 * fs_in)) / fs_in
    x = np.sin(2 * np.pi * 3.0 * t)
    y1 = resample_night(x, fs_in, fs_out)
    assert y1.shape == (40 * 30 * 100,)
    y2 = resample_night(x.astype(np.float16).reshape(40, -1), fs_in, fs_out)
    assert y2.shape == (40, 3000)
    np.testing.assert_allclose(y2.reshape(-1), y1, atol=2e-3)
    # no epoch-edge transient: the sample at each epoch boundary matches the sine
    ref = np.sin(2 * np.pi * 3.0 * np.arange(len(y1)) / fs_out)
    assert np.abs(y1[3000:-3000] - ref[3000:-3000]).max() < 1e-2


class _FakeHeader:
    def __init__(self, chans, fs):
        self.available_channels = list(chans)
        self.channel_fs = {c: fs for c in chans}


class _FakeDataset:
    """Minimal stand-in for BasePhysioDataset: EKG + Pleth present, belts absent / flat."""

    CHANNEL_PREFERENCES = None

    def __init__(self):
        self.sig = {"EKG": _ecg_like(3600), "Pleth": RNG.standard_normal(int(3600 * FS)), "Thor": np.zeros(int(3600 * FS))}

    def _night_window(self, spec):
        return (300.0, 3300.0)

    def _header_for(self, spec):
        return _FakeHeader(self.sig, FS)

    def _channel_preferences_for(self, spec):
        return {"ECG": ["EKG"], "PPG": ["Pleth"], "THX": ["Thor"], "ABD": ["Abdo"]}

    def _read_subject_channel(self, spec, rc):
        return self.sig[rc.physical], FS

    def _channel_header(self, spec, rc):
        return {}


def test_clean_outputs_hook():
    from physioex.data.cache_v2.writer import ChannelSignal, flat_check
    from physioex.data.cleaning.cardioresp import cardioresp_channel_fs

    ds = _FakeDataset()
    req = ["ECG_clean", "PPG_clean", "THX_clean", "ABD_clean"]
    assert cardioresp_channel_fs(ds, None, req) == {"ECG": FS, "PPG": FS, "THX": FS}
    out = cardioresp_clean_outputs(ds, None, req)
    assert set(out) == {"ECG", "PPG", "THX"}  # ABD not resolvable: left out
    s = out["ECG"]
    assert isinstance(s, ChannelSignal) and s.fs == FS and s.absent is None
    assert len(s.data) == int(3600 * FS) and s.data.dtype == np.float32
    # exactly 0 outside before scaling -> one constant after RobustScale (sliced away by the writer)
    a, b = int(300 * FS), int(3300 * FS)
    assert np.unique(np.r_[s.data[:a], s.data[b:]]).size == 1
    assert np.all(s.unscaled[:a] == 0) and np.all(s.unscaled[b:] == 0)
    np.testing.assert_allclose(s.data, robust_scale(s.unscaled, CARDIORESP_CLIP["ECG"]), atol=1e-4)
    # the writer's flat rule drops the flat belt and keeps the others
    rf, n = int(300 // 30), int(3000 // 30)
    assert flat_check(out["THX"].unscaled, FS, rf, n) is not None
    assert flat_check(out["ECG"].unscaled, FS, rf, n) is None
    assert set(cardioresp_clean_outputs(ds, None, ["PPG_clean"])) == {"PPG"}


def test_physical_scale_undoes_uv_reading():
    from physioex.data.cleaning.cardioresp import _physical_scale

    x_uv = np.array([-1e5, 0.0, 1e5])  # read_channel returns µV: header says V, range +-0.2 V
    np.testing.assert_allclose(_physical_scale(x_uv, "PPG", {"physical_dimension": "V", "physical_min": -0.2, "physical_max": 0.2}), [-0.5, 0, 0.5])
    np.testing.assert_allclose(_physical_scale(np.array([1000.0]), "ECG", {"physical_dimension": "mV"}), [1.0])
