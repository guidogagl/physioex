---
orphan: true
---

# `physioex.models` — class diagram

Classic sleep-staging architectures, plus embedding extraction, pretrained loading,
the external-model contracts and the VQ sleep tokenizer. Source: `physioex/models/`.

The foundation encoders (CBraMod, BENDR, LaBraM, BIOT, SleepFM, TF-C, REVE, S-JEPA,
NeuroLM) and their `foundation_*` support modules left physioex in 2.2.0 for
[physioex-zoo](https://xmai-lab.github.io/physioex-model-zoo/foundation.html).
`_removed.py` keeps their old names as `ModelRemovedError` pointers (a module
`__getattr__` and a meta-path finder); the per-dataset EEG derivation table moved
to `physioex.data.cache_v2.profiles.eeg_multi_channels`.

## Classic architectures

```mermaid
classDiagram
    class Module {
        <<torch.nn>>
    }
    class SeqSleepNet {
        +__init__(n_classes, in_chan, F, D, nfft, sf, ...)
        +encode(x)
        +forward(x)
    }
    class TinySleepNet {
        +__init__(n_classes, in_chan, ...)
        +encode(x)
        +forward(x)
    }
    class SleepTransformer {
        +__init__(n_classes, in_chan, d_model, ...)
        +encode(x)
        +forward(x)
    }
    class LSeqSleepNet {
        +encode(x)
        +forward(x)
    }
    class Chambon2018Net {
        +encode(x)
        +forward(x)
    }
    class TsinalisCNN {
        +forward(x)
    }
    class CoReSleep {
        +encode(x)
        +forward(x)
    }
    class ProtoSleepNet {
        +encode(x, quantize)
        +forward(x, quantize)
        +from_sleep_transformer(...)$
        +from_seq_sleep_net(...)$
    }
    Module <|-- SeqSleepNet
    Module <|-- TinySleepNet
    Module <|-- SleepTransformer
    Module <|-- LSeqSleepNet
    Module <|-- Chambon2018Net
    Module <|-- TsinalisCNN
    Module <|-- CoReSleep
    Module <|-- ProtoSleepNet
```

Common contract: `__init__(n_classes, in_chan, ...)`, `forward(x)` and (most)
`encode(x)`. `ProtoSleepNet` adds prototype quantization and factory
constructors from `SleepTransformer`/`SeqSleepNet` epoch encoders; its training
uses `ProtoSleepNetTrainer(Trainer)`. The two released multi-dataset checkpoints are documented in
[ProtoSleepNet and ProtoSleepTransformer](../../train/networks/protosleepnet.md).

## Sleep tokenizer & helpers

```mermaid
classDiagram
    class Module { <<torch.nn>> }
    class ChannelUNet
    class SAB
    class PMA
    class PrototypicalClassifier {
        +update_centroids(embeddings, labels)
        +forward(embeddings)
    }
    class SleepTokenizer {
        +__init__(n_classes, d_model, T, sf, ...)
        +forward(x, modality_ids)
        +encode(x, modality_ids)
        +fit_prototypes(embeddings, K)
        +tokenize(x, modality_ids)
        +get_prototypes()
    }
    Module <|-- ChannelUNet
    Module <|-- SAB
    Module <|-- PMA
    Module <|-- PrototypicalClassifier
    Module <|-- SleepTokenizer
    SleepTokenizer *-- ChannelUNet
    SleepTokenizer *-- SAB
    SleepTokenizer *-- PMA
    SleepTokenizer *-- PrototypicalClassifier
```

## Embedding & pretrained API (module-level)

- `embed.py`: `extract_embeddings(model, dataset, ...)`, `load_embeddings(model_name, dataset_name, ...)`, `linear_probe(model_name, dataset_name, n_folds, ...)` (HF-backed embedding cache).
- `pretrained.py`: `load_from_pretrained(name, device, repo_id)` reconstructs any model from a HF `config.json` (`model_class` + `model_kwargs`) in `4rooms/physioex`.
- `models/__init__.py` re-exports `load_from_pretrained`, the embed helpers and the external-model contracts. Classic architectures are imported from their own modules.

## Class reference (responsibilities)

- **Classic architectures**: self-contained `nn.Module`s for sleep staging; `encode` returns per-epoch features, `forward` returns `(B, L, n_classes)` logits.
- **`SleepTokenizer`**: VQ tokenizer: `ChannelUNet` feature extractor + set-transformer blocks (`SAB`/`PMA`) + `PrototypicalClassifier`; `fit_prototypes`/`tokenize` produce discrete codes. Helpers `infer_modality`, `build_modality_ids`, `modality_dropout`.
- **Support modules**: checkpoint/dataset/channel/preproc utilities that keep encoders declarative.