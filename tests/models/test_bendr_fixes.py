"""BENDR: braindecode signature compatibility and checked weight loading.

Offline: random weights or tiny fakes; skips when braindecode is not importable.
"""
import pytest
import torch
import torch.nn as nn


def _braindecode():
    try:
        import braindecode  # noqa: F401
        from braindecode import models  # noqa: F401
    except Exception as exc:  # missing or broken (e.g. torchaudio) install
        pytest.skip(f"braindecode not importable: {exc}")


def test_bendr_builds_across_braindecode_signatures():
    import physioex.models.bendr as bendr

    class NewBENDR(nn.Module):  # no n_chans_pretrained (braindecode >= 1.5)
        def __init__(self, n_chans=None, n_times=None, sfreq=None, encoder_only=False):
            super().__init__()
            self.got = (n_chans, n_times, sfreq, encoder_only)

    class OldBENDR(nn.Module):  # accepts n_chans_pretrained
        def __init__(self, n_chans=None, n_chans_pretrained=None, n_times=None, **kw):
            super().__init__()
            self.got = (n_chans, n_chans_pretrained, kw)

    new = bendr._construct_bendr(NewBENDR)
    assert new.got == (20, 7680, 256.0, True)
    old = bendr._construct_bendr(OldBENDR)
    assert old.got[:2] == (20, 20) and old.got[2]["encoder_only"] is True


def test_bendr_real_class_builds():
    _braindecode()
    from braindecode.models import BENDR
    import physioex.models.bendr as bendr

    model = bendr._construct_bendr(BENDR)
    assert model.encoder_only


def test_bendr_load_checks_missing_keys():
    _braindecode()
    from braindecode.models import BENDR
    import physioex.models.bendr as bendr

    model = bendr._construct_bendr(BENDR)
    good = {k: v.clone() for k, v in model.state_dict().items()}
    good["final_layer.weight"] = torch.zeros(1)  # unused head: allowed
    bendr._load_bendr_state(model, good)
    with pytest.raises(RuntimeError):
        bendr._load_bendr_state(model, {})
    partial = {k: v for k, v in good.items() if not k.startswith("contextualizer.")}
    with pytest.raises(RuntimeError):
        bendr._load_bendr_state(model, partial)
    with pytest.raises(RuntimeError):
        bendr._load_bendr_state(model, {"nonsense": torch.zeros(1)})


def test_bendr_pretrained_failure_raises(monkeypatch):
    _braindecode()
    import physioex.models.bendr as bendr

    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setattr(bendr, "_fetch_hub_state", boom)
    with pytest.raises(RuntimeError, match="BENDR"):
        bendr.BENDREncoder(in_chan=1, channel_names=["C3"])

