"""LaBraM: original checkpoint, 16 s warning, patch-token mean output.

Offline: random weights or tiny fakes; skips when braindecode is not importable.
"""
import warnings

import pytest
import torch
import torch.nn as nn


def _braindecode():
    try:
        import braindecode  # noqa: F401
        from braindecode import models  # noqa: F401
    except Exception as exc:  # missing or broken (e.g. torchaudio) install
        pytest.skip(f"braindecode not importable: {exc}")


def _fake_labram_ckpt(tmp_path, original=True):
    """Checkpoint with the original-format keys built from a random braindecode model."""
    _braindecode()
    from braindecode.models import Labram

    m = Labram(n_times=6000, n_chans=2, sfreq=200, n_outputs=0)
    sd = {k: v.clone() for k, v in m.state_dict().items()}
    sd.pop("fc_norm.weight", None)
    sd.pop("fc_norm.bias", None)
    if original:
        # original pretraining file: has a trained final norm, 16 time rows
        sd["norm.weight"] = torch.full((200,), 2.0)
        sd["norm.bias"] = torch.full((200,), 0.5)
        sd["temporal_embedding"] = torch.randn(1, 16, 200)
    else:
        # braindecode HF fine-tuned style: no final norm, trained fc_norm, 9 rows
        sd.pop("norm.weight", None)
        sd.pop("norm.bias", None)
        sd["fc_norm.weight"] = torch.full((200,), 3.0)
        sd["fc_norm.bias"] = torch.full((200,), 1.0)
        sd["temporal_embedding"] = torch.randn(1, 9, 200)
    path = tmp_path / ("orig.pth" if original else "hf.pt")
    torch.save(sd, path)
    return str(path)


def test_labram_default_checkpoint_is_original():
    from physioex.models.foundation_checkpoints import CHECKPOINT_REGISTRY

    src = CHECKPOINT_REGISTRY["labram"]
    assert "935963004/LaBraM" in " ".join(src.raw_urls + [src.repo_id])
    assert "braindecode" not in " ".join(src.raw_urls + [src.repo_id]).lower()
    # new cache name: stale braindecode files cached as labram-base.pth are not reused
    assert (src.local_filename or src.filenames[0]) != "labram-base.pth"


def test_labram_warns_when_window_exceeds_pretrained_range(tmp_path):
    from physioex.models.labram import LaBraMEncoder

    path = _fake_labram_ckpt(tmp_path)
    with pytest.warns(UserWarning, match="16"):
        LaBraMEncoder(in_chan=1, checkpoint_path=path, channel_names=["C3"])


def test_labram_returns_patch_token_mean(tmp_path):
    from physioex.models.labram import LaBraMEncoder

    path = _fake_labram_ckpt(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        enc = LaBraMEncoder(in_chan=1, checkpoint_path=path, channel_names=["C3"])
        x = torch.randn(2, 1, 1, 6000)
        with torch.no_grad():
            out = enc(x).reshape(2, -1)
            pre = enc._preprocess(x.reshape(2, 1, 6000))
            toks = enc.encoder.forward_features(
                pre, input_chans=enc._input_chans, return_all_tokens=True
            )
    assert out.shape == (2, 200)
    assert torch.allclose(out, toks[:, 1:].mean(1), atol=1e-5)
    assert not torch.allclose(out, toks[:, 0], atol=1e-3)  # not the CLS row
    # the trained final norm of the original checkpoint is loaded
    assert torch.all(enc.encoder.norm.weight == 2.0)


def test_labram_hf_style_checkpoint_uses_trained_fc_norm(tmp_path):
    from physioex.models.labram import LaBraMEncoder

    path = _fake_labram_ckpt(tmp_path, original=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        enc = LaBraMEncoder(in_chan=1, checkpoint_path=path, channel_names=["C3"])
        x = torch.randn(1, 1, 1, 6000)
        with torch.no_grad():
            out = enc(x).reshape(1, -1)
            pre = enc._preprocess(x.reshape(1, 1, 6000))
            toks = enc.encoder.forward_features(
                pre, input_chans=enc._input_chans, return_all_tokens=True
            )
    mean = toks[:, 1:].mean(1)
    ln = nn.LayerNorm(200, eps=1e-6)
    ln.weight.data.fill_(3.0)
    ln.bias.data.fill_(1.0)
    assert torch.allclose(out, ln(mean), atol=1e-4)
