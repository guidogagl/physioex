# Models

physioex owns the signal; model packages own the models. physioex reads,
cleans and caches the recordings, and trains, evaluates and explains models
through a small set of stable contracts. Its own model zoo is not part of the
library: trained architectures and their weights live in packages that depend
on physioex, never the other way round. The reference package is the
**physioex model zoo**: <https://xmai-lab.github.io/physioex-model-zoo>.

physioex never imports a model package. It finds installed packages at run
time through Python entry points, so it installs, tests and documents itself
alone, and any package (yours included) plugs in the same way.

What is still in `physioex.models`:

- the generic tools: `load_from_pretrained`, `list_pretrained`, the embedding
  helpers (`extract_embeddings`, `linear_probe`) and the contracts below;
- the eight historical staging classes behind the `4rooms/physioex` pretrained
  entries (TinySleepNet, Tsinalis CNN, SeqSleepNet, SleepTransformer,
  ProtoSleepNet, Chambon 2018, CoRe-Sleep, L-SeqSleepNet). They are **deprecated**
  and frozen for the whole 2.x line: same module paths, same weights; creating
  one emits a `DeprecationWarning`.

The foundation encoders (CBraMod, BENDR, LaBraM, BIOT, SleepFM, TF-C, REVE,
S-JEPA, NeuroLM) moved to the zoo in 2.2.0:
[physioex-zoo foundation encoders](https://xmai-lab.github.io/physioex-model-zoo/foundation.html)
(`physioex_zoo.foundation`, same class names, weights loaded from their original
sources). Their old names, `from physioex.models import CBraModEncoder` or
`import physioex.models.cbramod`, raise `ModelRemovedError` with that pointer.
physioex keeps their input: the cache v2 profile `eeg_multi` (every EEG
derivation of a night, see `physioex.data.cache_v2.profiles.eeg_multi_channels`).

The third-party cardiorespiratory models served up to physioex 2.1.0
(wav2sleep, SleepPPG-Net, Jones ECG) and the research modules (MSAE, MSVQ, VQ
lexicons, Q-Former stager) were removed in 2.2.0; see the
[changelog](https://github.com/guidogagl/physioex/blob/main/CHANGELOG.md) and
the [Bring your own model](tutorials/bring_your_own_model.md) tutorial.

## C2: the model contract

A model is usable by physioex when it satisfies `SleepStager`, a structural
`typing.Protocol`: no base class to inherit.

```python
import torch
from torch import nn
from physioex.models import InputSpec, SleepStager


class TinyStager(nn.Module):
    # which cache channels, at which rates; None = the cache's native rate
    input_spec = InputSpec(channels=("EEG", "EOG"), fs={"EEG": 100.0, "EOG": 100.0}, seq_len=21)
    n_classes = 5

    def __init__(self):
        super().__init__()
        self.head = nn.Linear(2 * 3000, self.n_classes)

    def forward(self, eeg, eog):  # free signature
        return self.head(torch.cat([eeg, eog], dim=-1))

    def stage(self, batch):  # the only method physioex calls: logits (B, L, n_classes)
        s = batch["signals"]
        return self(s["EEG"], s["EOG"])


assert isinstance(TinyStager(), SleepStager)
```

`InputSpec` also says whether the model needs the per-night `offset_db` or the
sequence `lengths` (variable-length whole nights), the cache profile and the
dtype. It serialises with `to_dict()` / `InputSpec.from_dict()`.

## C3: plugins

A package registers its models under the entry point group `physioex.models`.
The entry point resolves to a callable returning `{name: ModelEntry}`:

```toml
# pyproject.toml of the package
[project.entry-points."physioex.models"]
mypkg = "mypkg.registry:entries"

[project.entry-points."physioex.lrp_adapters"]   # optional
mypkg = "mypkg.registry:lrp_adapters"
```

```python
# mypkg/registry.py
from physioex.models import ModelEntry


def entries():
    return {
        "tiny": ModelEntry(
            name="tiny",
            build=TinyStager,                      # untrained model
            load_weights=load_tiny_weights,        # (model) -> model, or give from_pretrained(device=...)
            input_spec=TinyStager.input_spec,
            license="CC-BY-4.0",
            source="hf: myorg/mypkg@<revision>",
            card_url="https://myorg.github.io/mypkg/tiny",
        )
    }


def lrp_adapters():                                # custom blocks for physioex.explain.lrp
    return {MyAttentionBlock: my_lrp_adapter}
```

Then, with the package installed:

```python
from physioex.models import list_pretrained, load_from_pretrained

model = load_from_pretrained("mypkg/tiny")  # or "tiny" when only one plugin offers it
[e["name"] for e in list_pretrained()]      # plugin models appear as "<plugin>/<model>"
```

`load_from_pretrained` asks the plugins first and then falls through to the
`4rooms/physioex` Hugging Face entries, unchanged. A plugin that fails to load
is skipped with a warning. LRP adapters are registered lazily, the first time
`physioex.explain.lrp` looks one up.

## C4: checkpoints and cache compatibility

A trained model ships a `config.json` written from `ModelConfig`: the model
class, its constructor kwargs, the input spec, the recipe hashes of the cache it
was trained on (`cache_spec`), the minimum physioex version and the pinned
weights revision.

```python
from physioex.data.cache_v2 import open_cache
from physioex.models import ModelConfig, check_cache_compat

cfg = ModelConfig.load("config.json")
model = cfg.build()                       # model_class(**model_kwargs), no weights
check_cache_compat(cfg, open_cache("hmc"))
```

Every cache v2 profile stores, per channel, a hash of the recipe that produced
it (`provenance.channel_spec`, see `docs/CACHE_V2_SPEC.md` §4.1). The check
compares **only the channels of the model's input spec**, so a change to a
channel the model does not read never invalidates it. A mismatch raises
`CacheCompatError` naming the channel. A cache written before physioex 2.2 has
no hashes; the error gives the command that adds them without touching the
data:

```bash
python -m physioex.data.cache_v2.reindex --root $PHYSIOEX_CACHE_DIR/v2/hmc/clean
```

## C5: training recipes

physioex has one training engine, `Trainer`. What differs between models lives
in a *recipe*: how a batch reaches the model, which outputs enter the loss, which
parameters train at which learning rate, what to evaluate.

```python
import torch
from physioex.train.trainer import Trainer


class FusionRecipe:
    """Dict inputs, tuple outputs, an auxiliary loss, a frozen branch."""

    def __init__(self, aux=0.3):
        self.aux, self.ce = aux, torch.nn.CrossEntropyLoss(ignore_index=-1)

    def param_groups(self, model):
        for p in model.eeg_branch.parameters():
            p.requires_grad_(False)
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 1e-3}]

    def on_batch(self, batch, step):              # e.g. random modality occlusion
        return batch

    def forward(self, model, batch, variant=None):
        return model(batch["signals"], batch.get("lengths"))   # -> (logits, aux_logits)

    def loss(self, outputs, batch):
        logits, aux = outputs
        y = batch["labels"].reshape(-1)
        main = self.ce(logits.reshape(-1, logits.shape[-1]), y)
        extra = self.ce(aux.reshape(-1, aux.shape[-1]), y)
        return main + self.aux * extra, {"aux_loss": float(extra)}

    def predictions(self, outputs, batch, variant=None):   # primary logits + labels
        return outputs[0], batch["labels"]

    def eval_variants(self):                     # extra evaluations, passed back as `variant`
        return {"aux_head": {"head": "aux"}}


result = Trainer.fit(
    model=model,
    dataset=(train_loader, valid_loader),
    recipe=FusionRecipe(),
    checkpoint_path="runs/fusion",
    max_steps=20_000,
    val_every=500,                 # steps (or a list of thresholds)
    patience=20, min_vals=10,      # validations without improvement / before stopping
    select="kappa",                # or "loss", or a callable on the metrics
    lr_schedule=lambda done, budget: min(1.0, (done + 1) / 1000),   # per-step factor
    suspend_minutes=230,           # save last.pt and return status "suspended"
    resume=True,                   # continue from last.pt: same batches, same random draws
)
result.status, result.best_path
```

`Trainer.train(..., recipe=...)` runs the same engine and returns the model, as
before. Without a recipe and without the new arguments, `Trainer.train` is the
epoch loop of physioex 2.1, unchanged. Optional recipe hooks: `regularizer(model)`
(for example L2-SP), `progress(batch)` (count the budget in labelled epochs
rather than steps), `window(...)` (custom voting windows), `on_validation(...)`,
`state_dict()` / `load_state_dict()`. `physioex.train.evaluate_recipe` evaluates
the default and every variant, with voting over sliding windows for whole-night
batches.

The engine runs on one device; `physioex.train.multidevicetrainer.Trainer`
delegates a recipe run to it when one GPU is given.
