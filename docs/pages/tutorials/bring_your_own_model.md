# Bring your own model

This tutorial packages a published whole-night model as a small Python package
that physioex finds through an entry point. The example is a
**wav2sleep-like** model: a cardiorespiratory stager that reads ECG, PPG and the
two respiratory belts for a whole night. Up to physioex 2.1.0 physioex shipped
wav2sleep, SleepPPG-Net and the Jones ECG network itself; from 2.2.0 such
models live in their own packages, and this is how one is written. The code
below is a sketch of the structure, not a port of any published model.

## 1. The package

```
mystager/
  pyproject.toml
  mystager/
    __init__.py
    model.py        # the network and its stage() adapter
    registry.py     # what physioex sees
```

```toml
# pyproject.toml
[project]
name = "mystager"
version = "0.1.0"
dependencies = ["physioex>=2.2,<3", "huggingface_hub"]

[project.entry-points."physioex.models"]
mystager = "mystager.registry:entries"
```

The entry point name (`mystager`) is the *plugin name*: models are addressed as
`"mystager/<model>"`.

## 2. The model and its input spec

```python
# mystager/model.py
import torch
from torch import nn
from physioex.models import InputSpec

CHANNELS = ("ECG", "PPG", "THX", "ABD")


class CardioRespStager(nn.Module):
    # Whole nights (seq_len=None) of four cache v2 channels at their native rate:
    # the model resamples every channel to its own grid.
    input_spec = InputSpec(
        channels=CHANNELS,
        fs={c: None for c in CHANNELS},
        seq_len=None,
        needs_lengths=True,
    )
    n_classes = 4  # W, Light, Deep, REM

    def __init__(self, samples=(1024, 1024, 256, 256), width=128):
        super().__init__()
        self.encoders = nn.ModuleDict(
            {c: nn.Sequential(nn.Linear(n, width), nn.GELU()) for c, n in zip(CHANNELS, samples)}
        )
        self.mixer = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * width, self.n_classes)

    def forward(self, signals, lengths):
        # signals: {channel: (B, L, samples_c)}; absent channels are simply missing
        z = sum(self.encoders[c](x) for c, x in signals.items())
        h, _ = self.mixer(z)
        return self.head(h)

    def stage(self, batch):
        """The physioex contract: logits (B, L, n_classes)."""
        return self(batch["signals"], batch["lengths"])
```

The input preparation belongs to the package too (resampling to the model's
grid, padding, normalisation). physioex gives the cleaned, scaled channels of
the cache:

```python
from physioex.data.cache_v2 import open_cache, resample_night

cache = open_cache("mesa")                 # profile "clean"
subject = cache.subjects[0]
ecg, fs = cache.signal(subject, "ECG")     # (n_epochs, fs*30) float16, read-only
ecg_1024 = resample_night(ecg, fs, 1024 / 30)
labels = cache.labels(subject)             # int8, -1 = unscored
```

## 3. The registry

```python
# mystager/registry.py
import torch
from physioex.models import ModelEntry

from mystager.model import CardioRespStager

REPO, REVISION = "myorg/mystager-weights", "<commit sha>"


def _from_pretrained(device="cpu"):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, "model.pt", revision=REVISION)
    model = CardioRespStager()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def entries():
    return {
        "cardioresp": ModelEntry(
            name="cardioresp",
            build=CardioRespStager,
            from_pretrained=_from_pretrained,
            input_spec=CardioRespStager.input_spec,
            n_classes=4,
            license="MIT",
            source=f"hf: {REPO}@{REVISION}",
            reference="Your paper or the paper of the authors whose weights you load",
        )
    }
```

Pin the weights revision: a model card and a result should name the exact
weights they come from. If the weights are the authors', load them from the
authors' repository and state their licence; do not re-host them.

To keep old scripts that call `load_from_pretrained("wav2sleep")` working,
register the entry under that name: a plugin that provides a removed name takes
precedence over the removal error.

## 4. Use it

```bash
pip install -e ./mystager
```

```python
from physioex.models import list_pretrained, load_from_pretrained

model = load_from_pretrained("mystager/cardioresp", verbose=True)
[e["name"] for e in list_pretrained() if e.get("plugin") == "mystager"]
```

## 5. Ship a config and check the cache

Next to the weights, store a `config.json` written from `ModelConfig`. Its
`cache_spec` holds the recipe hash of each input channel of the cache the model
was trained on (`open_cache(...).channel_spec`). Users then check that their
cache was produced by the same recipe:

```python
from physioex.data.cache_v2 import open_cache
from physioex.models import ModelConfig, check_cache_compat

train_cache = open_cache("mesa")
cfg = ModelConfig(
    model_class="mystager.model:CardioRespStager",
    input_spec=CardioRespStager.input_spec,
    cache_spec={c: train_cache.channel_spec[c] for c in CardioRespStager.input_spec.channels},
    physioex_min="2.2.0",
    hf_revision=REVISION,
)
cfg.save("config.json")

check_cache_compat(ModelConfig.load("config.json"), open_cache("shhs_visit1"))
```

## 6. Train it with the physioex engine

The model-specific part of training is a recipe (see [Models](../models.md),
C5). For this model: whole nights with `lengths`, labels padded with `-1`, a
budget counted in labelled epochs:

```python
import math

import torch
from physioex.train.trainer import Trainer


class WholeNightRecipe:
    def __init__(self):
        self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1)

    def param_groups(self, model):
        return None                                  # all parameters, one group

    def on_batch(self, batch, step):
        return batch

    def forward(self, model, batch, variant=None):
        return model.stage(batch)

    def loss(self, outputs, batch):
        return self.loss_fn(outputs.reshape(-1, outputs.shape[-1]), batch["labels"].reshape(-1))

    def predictions(self, outputs, batch, variant=None):
        return outputs, batch["labels"]

    def eval_variants(self):
        return {}

    def progress(self, batch):                       # budget unit: labelled epochs seen
        return int((batch["labels"] >= 0).sum())


result = Trainer.fit(
    model=CardioRespStager(),
    dataset=(train_nights, valid_nights),            # iterables of padded whole-night batches
    recipe=WholeNightRecipe(),
    checkpoint_path="runs/cardioresp",
    budget=30 * n_train_epochs,
    val_every=[int(30 * n_train_epochs * (i + 1) / 30) for i in range(30)],
    lr_schedule=lambda seen, budget: 0.5 * (1 + math.cos(math.pi * seen / budget)),
)
```

## 7. Explanations (optional)

If the model has custom blocks whose forward pass contains softmax pooling or
attention, register LRP adapters for them so that `physioex.explain.lrp` treats
them correctly:

```toml
[project.entry-points."physioex.lrp_adapters"]
mystager = "mystager.registry:lrp_adapters"
```

```python
def lrp_adapters():
    from physioex.explain.lrp import LRPAttentionPooling
    from mystager.model import MyAttentionPooling

    return {MyAttentionPooling: LRPAttentionPooling}
```
