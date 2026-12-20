"""C2/C3: model plugins found through entry points, with a fake package built in the test.

The fake package is a folder with a module and a ``*.dist-info`` holding ``entry_points.txt``,
prepended to ``sys.path``: ``importlib.metadata`` sees it as an installed distribution.
"""

import importlib
import sys
import textwrap
import warnings

import pytest
import torch

from physioex.explain.lrp import model as lrp_model
from physioex.models import registry
from physioex.models.protocol import InputSpec, SleepStager

FAKE_MODULE = """
import torch
from torch import nn
from physioex.models.protocol import InputSpec
from physioex.models.registry import ModelEntry


class Stager(nn.Module):
    input_spec = InputSpec(channels=("EEG",), fs={"EEG": 100.0}, seq_len=3)
    n_classes = 5

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3000, 5)

    def forward(self, x):
        return self.lin(x)

    def stage(self, batch):
        return self(batch["signals"]["EEG"])


def _load(model):
    with torch.no_grad():
        model.lin.weight.fill_(0.5)
    return model


def entries():
    return {
        "tiny": ModelEntry(
            name="tiny", build=Stager, load_weights=_load, input_spec=Stager.input_spec,
            license="MIT", source="test", card_url="https://example.org/tiny", n_classes=5,
        ),
        "tiny-pre": ModelEntry(
            name="tiny-pre", from_pretrained=lambda device="cpu": Stager(), license="CC-BY-NC-4.0",
        ),
    }


class Block(nn.Module):
    def forward(self, x):
        return x


def _factory(module, epsilon):
    return module


def lrp_adapters():
    return {Block: _factory}
"""


def _dist(site, name, module_src, entry_points):
    (site / f"{name}.py").write_text(module_src)
    info = site / f"{name}-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n"
    )
    (info / "entry_points.txt").write_text(textwrap.dedent(entry_points))


def _reset():
    registry.refresh()
    lrp_model._PLUGIN_ADAPTERS_LOADED = False
    for k in [
        k for k in lrp_model._ADAPTERS_BY_CLASS if k.__module__.startswith("fakezoo")
    ]:
        del lrp_model._ADAPTERS_BY_CLASS[k]
    for m in [m for m in sys.modules if m.startswith(("fakezoo", "brokenzoo"))]:
        del sys.modules[m]
    importlib.invalidate_caches()


@pytest.fixture
def fake_plugin(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    _dist(
        site,
        "fakezoo",
        FAKE_MODULE,
        """
        [physioex.models]
        fake = fakezoo:entries

        [physioex.lrp_adapters]
        fake = fakezoo:lrp_adapters
        """,
    )
    monkeypatch.syspath_prepend(str(site))
    _reset()
    yield site
    monkeypatch.undo()
    _reset()


def test_no_plugin_installed_means_no_plugin_entries(monkeypatch):
    _reset()
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    assert registry.plugins() == {}
    assert registry.resolve("seqsleepnet-huy") is None
    names = {
        e["name"]
        for e in __import__("physioex.models", fromlist=["x"]).list_pretrained()
    }
    assert "seqsleepnet-huy" in names and not any("/" in n for n in names)
    registry.refresh()


def test_discovery_and_resolve(fake_plugin):
    found = registry.plugins()
    assert set(found) == {"fake"}
    assert set(found["fake"]) == {"tiny", "tiny-pre"}
    plugin, entry = registry.resolve("fake/tiny")
    assert plugin == "fake" and entry.name == "tiny"
    assert registry.resolve("tiny")[1] is entry
    with pytest.raises(registry.PluginNotFoundError, match="'other'"):
        registry.resolve("other/tiny")
    with pytest.raises(KeyError, match="no model 'nope'"):
        registry.resolve("fake/nope")


def test_load_from_pretrained_plugin(fake_plugin):
    from physioex.models import load_from_pretrained

    m = load_from_pretrained("fake/tiny")
    assert isinstance(m, SleepStager) and not m.training
    assert torch.all(m.lin.weight == 0.5)
    m2 = load_from_pretrained("tiny-pre")  # bare name, one plugin has it
    assert type(m2).__name__ == "Stager"
    out = m.stage({"signals": {"EEG": torch.zeros(2, 3, 3000)}})
    assert out.shape == (2, 3, m.n_classes)


def test_unknown_name_still_goes_to_hf(fake_plugin, monkeypatch):
    import huggingface_hub

    from physioex.models import load_from_pretrained

    calls = []

    def fake_download(repo_id, filename):
        calls.append((repo_id, filename))
        raise RuntimeError("hf reached")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    with pytest.raises(RuntimeError, match="hf reached"):
        load_from_pretrained("seqsleepnet-huy")
    assert calls == [("4rooms/physioex", "seqsleepnet-huy/config.json")]
    # repo_id override bypasses the plugins even for a plugin name
    with pytest.raises(RuntimeError, match="hf reached"):
        load_from_pretrained("tiny", repo_id="someone/else")


def test_list_pretrained_has_plugin_entries(fake_plugin):
    from physioex.models import list_pretrained

    by_name = {e["name"]: e for e in list_pretrained()}
    assert by_name["fake/tiny"]["license"] == "MIT"
    assert by_name["fake/tiny"]["card_url"] == "https://example.org/tiny"
    assert by_name["fake/tiny"]["n_classes"] == 5
    assert "seqsleepnet-huy" in by_name


def test_ambiguous_bare_name(fake_plugin):
    _dist(
        fake_plugin,
        "fakezoo2",
        "from fakezoo import entries\n",
        "[physioex.models]\nfake2 = fakezoo2:entries\n",
    )
    _reset()
    with pytest.raises(registry.PluginAmbiguityError):
        registry.resolve("tiny")
    assert registry.resolve("fake2/tiny")[0] == "fake2"


def test_broken_plugin_is_skipped(fake_plugin):
    _dist(
        fake_plugin,
        "brokenzoo",
        "raise ImportError('boom')\n",
        "[physioex.models]\nbroken = brokenzoo:entries\n",
    )
    _reset()
    with pytest.warns(RuntimeWarning, match="broken"):
        found = registry.plugins()
    assert set(found) == {"fake"}


def test_lrp_adapters_loaded_lazily(fake_plugin):
    import fakezoo

    assert not lrp_model._PLUGIN_ADAPTERS_LOADED
    assert lrp_model._adapter_for(fakezoo.Block()) is fakezoo._factory
    assert lrp_model._PLUGIN_ADAPTERS_LOADED
    # built-in qualname table still works
    from physioex.models.seqsleepnet import AttentionLayer

    assert lrp_model._adapter_for(AttentionLayer(8, 4)) is lrp_model.LRPAttentionLayer


def test_input_spec_roundtrip_and_validation():
    s = InputSpec(
        channels=("EEG", "EMG"),
        fs={"EEG": 100, "EMG": None},
        seq_len=21,
        needs_offset_db=True,
    )
    assert s.fs == {"EEG": 100.0, "EMG": None}
    assert InputSpec.from_dict(s.to_dict()) == s
    with pytest.raises(ValueError):
        InputSpec(channels=())
    with pytest.raises(ValueError):
        InputSpec(channels=("EEG",), fs={"EOG": 100})
    with pytest.raises(ValueError):
        InputSpec.from_dict({**s.to_dict(), "bogus": 1})


def test_removed_third_party_names_raise(monkeypatch):
    from physioex.models import ModelRemovedError, load_from_pretrained

    _reset()
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    for name in ("wav2sleep", "sleepppgnet-replica", "jones-ecg-primary"):
        with pytest.raises(ModelRemovedError, match="2.1.0") as e:
            load_from_pretrained(name)
        assert "bring_your_own_model" in str(e.value)
    registry.refresh()


def test_plugin_can_provide_a_removed_name(fake_plugin):
    src = FAKE_MODULE.replace(
        '"tiny": ModelEntry(\n            name="tiny"',
        '"wav2sleep": ModelEntry(\n            name="wav2sleep"',
    )
    assert src != FAKE_MODULE
    _dist(fake_plugin, "fakezoo3", src, "[physioex.models]\nw2s = fakezoo3:entries\n")
    _reset()
    from physioex.models import load_from_pretrained

    m = load_from_pretrained("wav2sleep")
    assert type(m).__name__ == "Stager"
