"""BIOT: checkpoint `index` key and dropping of missing channels.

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


def _make_biot(tmp_path, with_index=True, **kw):
    _braindecode()
    from braindecode.models import BIOT
    from physioex.models.biot import BIOTEncoder

    core = BIOT(n_chans=16, n_times=6000, sfreq=200, n_outputs=5, return_feature=True)
    state = {k: v.clone() for k, v in core.encoder.state_dict().items()}
    if with_index:
        state["index"] = torch.arange(16)  # original code: Parameter in state dict
    path = tmp_path / "biot.ckpt"
    torch.save(state, path)
    enc = BIOTEncoder(in_chan=1, checkpoint_path=str(path), channel_names=["C3"], **kw)
    return enc, state


def test_biot_loads_checkpoint_with_index_key(tmp_path):
    enc, state = _make_biot(tmp_path)
    got = enc.encoder.encoder.state_dict()
    for k, v in state.items():
        if k != "index":
            assert torch.equal(got[k], v), k


def test_biot_rejects_non_arange_index(tmp_path):
    _braindecode()
    from braindecode.models import BIOT
    from physioex.models.biot import _drop_index_key

    core = BIOT(n_chans=16, n_times=6000, sfreq=200, n_outputs=5).encoder
    with pytest.raises(ValueError):
        _drop_index_key({"index": torch.arange(16).flip(0)}, core)


def test_biot_all_slots_equals_braindecode_forward(tmp_path):
    from physioex.models.biot import _encode_active_slots

    enc, _ = _make_biot(tmp_path)
    core = enc.encoder.encoder
    x = torch.randn(2, 16, 6000)
    with torch.no_grad():
        # reference = the full braindecode model's pooled embedding: _BIOTEncoder.forward returns the
        # pooled tensor in braindecode 2.0 but (tokens, token_mask) in 2.1, BIOT.forward pools in both
        _, ref = enc.encoder(x)
        mine = _encode_active_slots(core, x, list(range(16)))
    assert torch.allclose(ref, mine, atol=1e-5)


def test_biot_drops_missing_channels_by_default(tmp_path):
    enc, _ = _make_biot(tmp_path)
    enc_legacy, _ = _make_biot(tmp_path, drop_missing_channels=False)
    enc_legacy.encoder.load_state_dict(enc.encoder.state_dict())
    x = torch.randn(1, 2, 1, 6000)  # (B, L, C=1 -> C3, T)
    with torch.no_grad():
        out = enc(x)
        legacy = enc_legacy(x)
    assert enc._active_slots == [9, 10]  # F3-C3, C3-P3
    assert out.shape == (1, 2, 256)
    # padded slots enter attention in the legacy path: embeddings differ
    assert not torch.allclose(out, legacy, atol=1e-4)
    # and dropping equals running the core on the two active slots only
    from physioex.models.biot import _encode_active_slots

    pre = enc._preprocess(x.reshape(2, 1, 6000))
    with torch.no_grad():
        ref = _encode_active_slots(enc.encoder.encoder, pre, [9, 10])
    assert torch.allclose(out.reshape(2, -1), ref, atol=1e-5)
