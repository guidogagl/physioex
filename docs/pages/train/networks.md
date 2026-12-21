# Model architectures

```{note}
Since physioex 2.2 models live in model packages (for example the
[physioex model zoo](https://xmai-lab.github.io/physioex-model-zoo)); see
[Models](../models.md). The classic architectures below are **deprecated**: they
stay frozen in physioex 2.x for the `4rooms/physioex` pretrained entries and
existing code, and emit a `DeprecationWarning` when created.
```

Models in PhysioEx are plain `torch.nn.Module` architectures. There is no
Lightning `SleepModule` base class. `physioex.models` keeps the classic
sleep-staging architectures: self-contained networks for supervised sleep
staging. The foundation encoders live in
[physioex-zoo](https://xmai-lab.github.io/physioex-model-zoo/foundation.html)
since 2.2.0.

All architectures take epoch sequences of 30-second sleep epochs as input. The
preprocessing they expect is expressed through a matching pipeline preset (see
the [Preprocessing](../preprocess.md) page).

For the full class diagram and per-model contract see the
[models architecture](../architecture/library/models.md) page.

## Classic architectures

Each is a `torch.nn.Module` following the common contract
`__init__(n_classes, in_chan, ...)`, `forward(x) -> (B, L, n_classes)` logits,
and (for most) `encode(x)` returning per-epoch features. They are imported from
their own modules and referenced by dotted `module:Class` spec in the CLIs:

| Model | Class spec |
|---|---|
| Chambon 2018 | `physioex.models.chambon2018:Chambon2018Net` |
| TinySleepNet | `physioex.models.tinysleepnet:TinySleepNet` |
| SeqSleepNet | `physioex.models.seqsleepnet:SeqSleepNet` |
| L-SeqSleepNet | `physioex.models.lseqsleepnet:LSeqSleepNet` |
| SleepTransformer | `physioex.models.sleeptransformer:SleepTransformer` |
| Tsinalis CNN | `physioex.models.tsinalis:TsinalisCNN` |
| CoRe-Sleep | `physioex.models.coresleep:CoReSleep` |
| ProtoSleepNet | `physioex.models.protosleepnet:ProtoSleepNet` |

`ProtoSleepNet` additionally provides prototype quantization and factory
constructors from a `SleepTransformer`/`SeqSleepNet` epoch encoder. Two pretrained
multi-dataset checkpoints (`protosleepnet-gagliardi`, `protosleeptransformer-gagliardi`) are
described, with their performance on every training site, in
[ProtoSleepNet and ProtoSleepTransformer](networks/protosleepnet.md).

## Cardiorespiratory sleep staging

wav2sleep, SleepPPG-Net and the Jones et al. 2024 ECG network were served by
physioex up to 2.1.0 and removed in 2.2.0. Their preprocessing presets
(`wav2sleep`, `sleepppgnet`) and the published splits stay in physioex; the
models are packaged as shown in the
[Bring your own model](../tutorials/bring_your_own_model.md) tutorial.

## Foundation encoders

CBraMod, BENDR, LaBraM, BIOT, SleepFM, TF-C, REVE, S-JEPA and NeuroLM were
served by `physioex.models` up to 2.1.0. In 2.2.0 they moved to
[physioex-zoo](https://xmai-lab.github.io/physioex-model-zoo/foundation.html)
(`physioex_zoo.foundation`, same class names); the old names raise
`ModelRemovedError`, and the `physioex[foundation]` extra is gone. Their input
is the cache v2 profile `eeg_multi`.

## Loading a model

`physioex.train.models.load.load_model` reconstructs a model from a class (or
`"module:Class"` string) plus constructor kwargs, and loads weights from a
checkpoint. It supports Lightning `.ckpt`, the new `.pt` format, and raw
state-dicts, and can look a model up in the built-in registry.

```{eval-rst}
.. autofunction:: physioex.train.models.load.load_model
   :no-index:
```

Pretrained models published on the Hugging Face Hub can be reconstructed with
`physioex.models.load_from_pretrained` (see the
[models architecture](../architecture/library/models.md) page and the
[API Reference](../../api/index.md)).

## Adding your own model

Any `torch.nn.Module` that follows the common contract
(`__init__(n_classes, in_chan, ...)` and `forward(x) -> (B, L, n_classes)`) is
compatible with `Trainer` and the CLIs. Pass it as a `module:Class` spec to
`--model`. No base class or module wrapper is required. To make a model
available to `load_from_pretrained`, `embed` and `explain`, package it as a
plugin: see [Models](../models.md) and the
[Bring your own model](../tutorials/bring_your_own_model.md) tutorial.

```{toctree}
:hidden:

networks/chambon2018
networks/protosleepnet
```
