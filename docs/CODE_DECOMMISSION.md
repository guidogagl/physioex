# physioex code decommission analysis (cache v2 + model zoo)

Status: analysis only, branch `cache-v2-t4` (base `cache-v2` @ 38fe4f5, 19.12.2026). **Nothing is removed by this
document.** It decides, for every module under `physioex/`, what happens when physioex 2.2 ships:

- (a) cache v2 is the single default cache (`docs/CACHE_V2_SPEC.md`);
- (b) staging models leave physioex for `xmai-lab/physioex-model-zoo`; third-party models (wav2sleep,
  SleepPPG-Net, Jones ECG) are supported only through a documentation tutorial;
- (c) PyTorch integration for third parties stays;
- (d) flexible custom preprocessing stays.

Old implementations stay reachable through the git tags / PyPI releases (`v2.1.0` and earlier). Phases P0–P4 (§7)
land together in 2.2, after the zoo is integrated (no intermediate release). P5 (the v1 write path) needs one
release with v2 as default and therefore lands in a later 2.x.

## 1. Method and evidence

| source | how | result |
|---|---|---|
| import graph | AST pass over all 176 modules, including lazy imports inside functions | importers count per module (column `importers`, own package excluded) |
| import cycles | Tarjan SCC on the AST graph + graphify MCP `import_cycles` | **no cycles** (both) |
| core abstractions | graphify `god_nodes` | `SubjectSpec` 165 edges, `BasePhysioDataset` 155, `get_dataset` 117, `Trainer` 91, `load_from_pretrained` 82, `PreprocessingPipeline` 81 |
| tests | AST imports of `tests/` (column `covering tests`), plus a regex pass for `physioex.models.<mod>` strings (LRP real-model tests load classes by string) | `examples/` and `scripts/` counted separately (column `ex/scripts`); base.py symbol tests checked per symbol with `grep -rlw` |
| string-resolved classes | `huggingface_hub` listing of `4rooms/physioex`: 9 `config.json` | 8 modules are resolved **by string** at load time (table §4.1) |
| cross-repo use | `git grep` of `from physioex…` in every repo under `~/Code`, deduplicated by remote (`protosleepnet-v3` is a symlink to `sleep-lens`; `sleep-lens-17` is a second checkout of `xmai-lab/sleep-lens`) | see the `risk` column; pins in §4.2 |
| dead symbols | top-level defs/classes whose name occurs only once in `physioex/ tests/ examples/ scripts/ docs/` | 11 symbols, 155 LOC (§6) |
| zoo contract | physioex imports of the six zoo files on branch `39-zoo` of `~/Code/physioex-channelnet` | §4.3 |

Packages that the task names but **do not exist on this branch**: `physioex.preprocess`, `physioex.cli`,
`physioex.utils` (the CLI lives in `physioex/train/bin`). Some external repos import modules that are also absent
here (`physioex.preprocess.*` in EEGBenchmarks = 1.x API; `train.bin.concept_scan`, `train.bin.patch_codec`,
`models.patch_codec`, `data.merged` in sleep-lens = unmerged branches). Those repos already run on pinned or
unmerged physioex code and are not affected by this plan.

Size today: `physioex/` 50,915 LOC (data 16,504, models 14,008, train 9,515, explain 6,450, viz 4,230,
metrics 207); `tests/` 22,466; `examples/` 8,638.

## 2. Summary

| verdict | modules | LOC in `physioex/` | meaning |
|---|---:|---:|---|
| keep | 104 | 24,197 | unchanged by this plan |
| simplify | 17 | 8,600 | stays; legacy branches/registries inside are cut (≈1,350 LOC removed) |
| remove | 31 | 9,852 | 8,768 research code (to sleep-lens, D2) + 1,084 legacy/broken/dead |
| move-to-zoo | 12 | 2,846 | 2,714 foundation encoders (D1), 132 `data/splits.py` |
| move-to-zoo (D6) | 8 | 2,652 | the 8 legacy staging modules behind the 4rooms HF entries: port to the zoo **or** remove (D6) |
| tutorial | 4 | 2,768 | wav2sleep, SleepPPG-Net, Jones ECG (model + Jones preprocessing step) |

**Estimated LOC leaving `physioex/`: ≈19,500 of 50,915 (≈38 %)** = 9,852 + 2,846 + 2,652 + 2,768 + ≈1,350 from simplify.
Also relocated: ≈3,650 test LOC (1,189 research, 687 foundation, ≈250 staging, 1,322 third-party, 207 legacy;
plus ≈650 LOC of tests to rewrite with stub models: `test_e2e_smoke.py`, `explain/lrp/test_real_models.py`,
`test_pretrained_embed_helpers.py`, part of `train/test_replication.py`) and ≈7,340 example LOC (4,326
`examples/pretrained/<staging>` to the zoo, 675 third-party to the tutorial, 2,337 `examples/foundation` +
`examples/analyze_csd_concepts` with the foundation encoders).

## 3. Decisions for the planner

> **Status (planner, 19.12.2026): D1–D6 are OPEN — nothing here is decided or scheduled.** The user's
> stated positions so far: physioex stops shipping models internally and supports them only through the
> external `xmai-lab/physioex-model-zoo` (sequential models; sequential-prototypical PSN/PST retrained in the
> zoo style; whole-night family), keeping PyTorch integration for third parties; old models stay available
> only in the version history (tags / previous releases); third-party models (wav2sleep, SleepPPG-Net, Jones
> ECG) only via a documentation tutorial; **no release (2.2) until the zoo is integrated** (next plan). The
> release phasing below ("P0–P4 land together in 2.2") is the analyst's suggestion, not a plan. The main
> open conflict: `spectralgradients` (pins `physioex>=2.0.1,<3`, imports `models.tinysleepnet`,
> `models.tsinalis`) and `protosleepnet` (pins `==2.0.2`, HF configs resolved by class path without
> revision) break if model modules disappear in a 2.x release — needs shims, a major version, or accepting
> the break (user's call).


- **D1 — foundation encoders** (CBraMod, BENDR, LaBraM, BIOT, SleepFM, TF-C, REVE, S-JEPA, NeuroLM; 2,714 LOC
  + 9 presets + `foundation` extra). Point (b) covers staging models only. Recommendation: move them to the zoo under
  `physioex_model_zoo.foundation`, since physioex stops shipping models. With them go braindecode, einops,
  safetensors and transformers as core/extra dependencies. Alternative: keep them in physioex until a separate
  benchmark repo exists. Verdicts below assume the zoo.
- **D2 — research code** (MSAE/MSAE-VQ/MSVQ, reconstruction audits, Q-Former stager, VQ lexicon, sleep tokenizer,
  12 `train/bin` research CLIs: 8,768 LOC, 1,189 test LOC). This is not a model-zoo concern. The rule
  of 07.12 ("research code lives in sleep-lens") says it goes to `xmai-lab/sleep-lens`. sleep-lens imports
  `models.vq_lexicon`, `models.seqsleepnet`, `models.sleeptransformer`, `models.foundation_datasets` from physioex
  and must vendor or pin before removal.
- **D6 — legacy staging classes** (`Chambon2018Net`, `CoReSleep`, `LSeqSleepNet`, `ProtoSleepNet`, `SeqSleepNet`,
  `SleepTransformer`, `TinySleepNet`, `TsinalisCNN`; 2,652 LOC). The zoo files read on `39-zoo` are new
  architectures (ChannelNet, zoo blocks, whole-night family). Nothing read so far shows the zoo will host these old
  classes, and the task says old implementations stay in the version history. Two options:
  - **(a) port to the zoo** (`physioex_model_zoo.legacy.*`): D3 remap + D4 shims keep the 9 HF entries and
    spectralgradients working on 2.2;
  - **(b) remove**: the 9 HF entries then load only with `physioex<=2.1.x`; `load_from_pretrained` on 2.2 must raise
    an error naming the last working version; spectralgradients and agentic-aasm-staging must pin `<2.2`.
  D3/D4 below and the `move-to-zoo (D6)` rows assume (a). Recommendation: (a) for the 3 classes the zoo needs anyway
  (`seqsleepnet`, `sleeptransformer`, `protosleepnet`: zoo imports and the PSN/PST retraining) and for
  `tinysleepnet`/`tsinalis` (spectralgradients); (b) is acceptable for `chambon2018`, `coresleep`, `lseqsleepnet`.
- **D3 — `load_from_pretrained` stays in physioex** as a delegator. The 4rooms path remaps a `model_class` string
  `physioex.models.<m>:<C>` to `physioex_model_zoo.<m>:<C>` and imports the zoo lazily (extra `physioex[zoo]`),
  with a DeprecationWarning. **The existing HF `config.json` files are never edited**: protosleepnet pins
  `physioex==2.0.2`, and the 2.0.2 `load_from_pretrained` calls `hf_hub_download` with no `revision` (checked on tag
  `v2.0.2`). It reads the HF main revision at run time, so a changed class string would break it. New zoo checkpoints get new names.
- **D4 — module shims during 2.2.x** for `physioex.models.{tinysleepnet,tsinalis,seqsleepnet,sleeptransformer,
  protosleepnet,chambon2018,coresleep,lseqsleepnet}` (≈10 LOC each: re-export from the zoo, DeprecationWarning).
  Reason: spectralgradients pins `physioex>=2.0.1,<3` and imports `models.tinysleepnet`/`models.tsinalis`. The user
  keeps the 2.x line (no "physioex 3"), so 2.2 must not break `<3` consumers. A shim that needs the optional
  `physioex[zoo]` extra still breaks a plain `pip install "physioex<3"`. So either the zoo becomes a hard dependency
  of physioex 2.2.x, or the shims vendor the 8 classes. Remove the shims only when those repos pin `<2.2` or move
  to the zoo.
- **D5 — the generic `Trainer` stays** (c). The six `39-zoo` files do not import it (their CLI has its own loop), but
  protosleepnet, protosleepnet-train, sleep-monosemanticity and musica-hpc do.

## 4. Coupling facts that fix the order

### 4.1 Classes resolved by string (silent breaks)

| entry | string | consumer |
|---|---|---|
| HF `chambon2018` | `physioex.models.chambon2018:Chambon2018Net` | `load_from_pretrained` (all 9 entries are 4rooms releases) |
| HF `coresleep-kontras` | `physioex.models.coresleep:CoReSleep` | idem |
| HF `lseqsleepnet-phan` | `physioex.models.lseqsleepnet:LSeqSleepNet` | idem |
| HF `protosleepnet-gagliardi` | `physioex.models.protosleepnet:ProtoSleepNet` + factory `from_seq_sleep_net` | idem; ProtoSleepNet npj |
| HF `protosleeptransformer-gagliardi` | idem + factory `from_sleep_transformer` | idem; ProtoSleepNet npj |
| HF `seqsleepnet-phan` | `physioex.models.seqsleepnet:SeqSleepNet` | idem |
| HF `sleeptransformer-phan` | `physioex.models.sleeptransformer:SleepTransformer` | idem; agentic-aasm-staging |
| HF `tinysleepnet-supratak` | `physioex.models.tinysleepnet:TinySleepNet` | idem |
| HF `tsinalis-2016` | `physioex.models.tsinalis:TsinalisCNN` | idem |
| LRP `_BUILTIN_BY_QUALNAME` (`explain/lrp/model.py:75`) | `physioex.models.sleeptransformer.AttentionPooling`, `…seqsleepnet.AttentionLayer`, `…seqsleepnet.LearnableFilterbank`, `…protosleepnet.ChannelMixer` | after a move these classes **silently** fall back to plain autograd rules; the zoo must call `register_lrp_adapter` at import |
| CLI docstrings / docs | `--model physioex.models.tinysleepnet:TinySleepNet` (`train/bin/train.py`), `docs/pages/train/networks/*.md`, `docs/api/index.md` lines 68–136 | Sphinx strict build (`-W`) fails on removed autosummary targets |
| `train/models/check_table.csv` | `physioex.models.prosleepnet:ProtoSleepTransformer` (module does not exist) | legacy `load_model`, already broken |

### 4.2 External pins

| repo | pin | physioex symbols it uses | consequence |
|---|---|---|---|
| guidogagl/protosleepnet (public) | `physioex==2.0.2` (2.0.2 reads HF main, no `revision`) | `load_from_pretrained("protosleepnet-gagliardi" / "protosleeptransformer-gagliardi")`, `models.protosleepnet`, `explain.prototypes.posthoc.vq`, `train.trainer` | safe while HF configs are not edited (D3) |
| guidogagl/spectralgradients-dev (paper repo) | `physioex>=2.0.1,<3` | `models.tinysleepnet`, `models.tsinalis`, `explain.posthoc.{filters,gradients,metrics,spectralgradients,vistdft}` | **breaks on 2.2** without the D4 shims; `explain.posthoc` must stay byte-stable |
| xmai-lab/cardioresp-experts | `physioex>=2.0.6` | `train.replication`, `physioex.models`, `data.datasets` | needs the tutorial code or a pin `<2.2` before P3 |
| agentic-aasm-staging | none | `load_from_pretrained("sleeptransformer-phan")`, `models.embed` | works through D3 + `embed` kept |
| musica-hpc | none | `train.multidevicetrainer`, `train.bin._common` | both kept |
| sleep-lens (2 checkouts) | none (unmerged branches) | `models.{seqsleepnet,sleeptransformer,vq_lexicon,foundation_datasets}` | D2: vendor before P1 |

### 4.3 What the zoo needs from physioex (keep contract)

The six zoo files on `39-zoo` (`zoo_channel.py`, `zoo_blocks.py`, `clean_cache.py`, `seqsleepnet_clean.py`,
`channelnet_mm.py`, `train_channelnet_mm.py`) import from physioex only `models.seqsleepnet.AttentionLayer` and
`models.sleeptransformer.PositionalEncoding` (both move with the zoo, D6), plus two fork modules outside the six
files that must travel with them: `train.bin.train_channelnet` (`_metrics`, `git_sha`) and
`models.sleeptransformer_clean`. Everything else is internal to the zoo.
`data/clean_cache.py` (the zoo's own reader of the v1 clean cache) is replaced by `physioex.data.cache_v2`. So the
contract is `physioex.data.cache_v2` (`open_cache`, `load_night`, `resample_night`), `BasePhysioDataset` +
`MultiDataset` + `dict_collate_fn`/`stack_channels` for torch use, `data.labels`, `train.metrics`, and optionally `Trainer`.

## 5. Per-package verdicts (generated)

Columns: `LOC` of the module(s); `importers` = internal modules importing it, excluding its own sub-modules and its
parent package `__init__`. Modules reached only through a re-export (e.g. the foundation encoders through
`physioex.models.__init__`) therefore show 0; `covering
tests` from `tests/` (AST + string refs); `ex/scripts` = number of `examples/`/`scripts/` files importing it;
`phase` = removal step of §7. Wildcard rows group modules with the same verdict.

### `physioex (root)`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `physioex/__init__` | 1 | **keep** | version only (2.1.0 -> 2.2.0 when zoo lands) | 0 | - | none | 0 | - |

### `physioex.data`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `data` | 112 | **simplify** | public re-export hub; drop legacy-layer docstring, add cache_v2 exports | 0 | med: public API (`__all__`) | `test_api_surface.py` | 0 | P1 |
| `data.base` | 1849 | **simplify** | god node (155 graph edges); keep build path, bypass raw in cache-only (symbol rows below) | 27 | high: every dataset + trainer | `data/test_cardioresp_datasets.py`, `data/test_cardioresp_steps.py`, `factories/edf.py` +9 | 0 | P1/P5 |
| `data.cache` | 355 | **simplify** | v1 ChannelCache stays readable (spec §1,§7); per-channel write path + `recommended_dtype` retire after v2 rebuild | 5 | high: v1 caches on Sofia, anesthesia-eeg-outcomes imports it | `test_cache.py`, `test_events.py` | 0 | P5 |
| `data.collate` | 112 | **keep** | torch integration (c); 8 importers, 9 test/example users | 8 | - | `test_cache.py`, `test_data_layer_hardening.py`, `test_e2e_smoke.py` +2 | 4 | - |
| `data.datareader` | 252 | **remove** | legacy 1.x array reader, DeprecationWarning since 2.0; only importer is data.dataset | 1 | low: nobody outside dataset.py | none | 0 | P1 |
| `data.dataset` | 330 | **remove** | legacy `PhysioExDataset`; used only by trainer type branches + 3 model `__main__` demos; `get_dataloaders` unreferenced | 5 | med: trainer accepts it (public signature) | `test_dataset_config.py` | 0 | P1 |
| `data.events` | 77 | **keep** | SleepEvent; v2 events.jsonl uses it | 9 | - | `data/test_readers_annotations.py`, `test_events.py` | 0 | - |
| `data.labels` | 66 | **keep** | label schemes (aasm4) apply at read time on v2 too | 2 | - | `data/test_cardioresp_steps.py` | 0 | - |
| `data.modality` | 208 | **keep** | modality enum used by collate and channel mapping | 3 | - | `data/test_cardioresp_steps.py`, `data/test_modality.py`, `models/test_sleep_tokenizer.py` | 0 | - |
| `data.multi` | 236 | **simplify** | MultiDataset stays (torch integration); drop `_distribute_memmap_cache`/`memmap_cache_stats` once v2 opens 1 memmap per shard | 3 | low | `data/test_multi.py` | 2 | P5 |
| `data.pipeline` | 105 | **keep** | custom preprocessing (d); v2 `p-<hash12>` profiles hash `pipeline.spec()` | 15 | - | `data/test_cardioresp_steps.py`, `data/test_clean_channels.py`, `models/test_foundation_encoders.py` +2 | 0 | - |
| `data.presets` | 490 | **simplify** | 23 presets; third-party and foundation ones leave with their models (preset rows §6.3) | 2 | med: `get_preset`/`PRESETS` public | `data/test_cardioresp_steps.py`, `data/test_jones_ecg_prep.py`, `test_e2e_smoke.py` +1 | 2 | P0/P3/P4 |
| `data.sampling` | 91 | **keep** | site-balanced sampler, generic training utility | 0 | - | `test_sampling.py` | 0 | - |
| `data.splits` | 132 | **move-to-zoo** | PSN multi-site 80/10/10 split; only importer is research CLI `train.bin.msvq`; v2 index stores per-dataset splits | 1 | low: protosleepnet release split reproducibility, keep in zoo | `data/test_splits.py` | 0 | P2 |

### `physioex.data.datasets`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `data.datasets` | 88 | **keep** | dataset registry `get_dataset` (117 edges); the v2 builder iterates it | 15 | - | `data/test_cardioresp_datasets.py`, `data/test_dreams_dataset.py`, `test_abc_cfs.py` +10 | 38 | - |
| `data.datasets.* (24 modules)` | 7593 | **keep** | 21 dataset readers + NSRR/HSP bases; `_list_subjects` stays as builder hook (d) | 13 | - | `data/test_cardioresp_datasets.py`, `data/test_clean_montage.py`, `data/test_dreams_dataset.py` +15 | 1 | - |

### `physioex.data.readers`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `data.readers` | 38 | **keep** | EDF/annotation readers, needed by the v2 builder | 0 | - | none | 0 | - |
| `data.readers.* (2 modules)` | 1215 | **keep** | EDF/annotation readers, needed by the v2 builder | 10 | - | `data/test_cardioresp_datasets.py`, `data/test_dreams_dataset.py`, `data/test_readers_annotations.py` +11 | 0 | - |

### `physioex.data.cleaning`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `data.cleaning` | 39 | **keep** | NightCleaner v3 = source of the v2 `clean` profile | 0 | - | `data/test_clean_channels.py`, `data/test_clean_montage.py`, `data/test_clean_night.py` +1 | 0 | - |
| `data.cleaning.* (7 modules)` | 1459 | **keep** | cleaner internals (montage has 22 importers incl. all datasets) | 25 | - | `data/test_clean_night.py` | 0 | - |

### `physioex.data.steps`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `data.steps` | 33 | **simplify** | step registry; drop the `JonesECGPreprocess` export | 5 | low: `physioex.data.steps` export | `data/test_cardioresp_steps.py`, `data/test_clean_channels.py`, `test_presets.py` | 0 | P3 |
| `data.steps.bandpass` | 68 | **keep** | generic step (d) | 0 | - | `test_pipeline.py` | 0 | - |
| `data.steps.filtering` | 76 | **keep** | ChebyshevLowpass, generic (d); no test: add one | 0 | - | none | 0 | - |
| `data.steps.highpass` | 60 | **keep** | generic (d); cardioresp cleaning may reuse; no test: add one | 0 | - | none | 0 | - |
| `data.steps.identity` | 13 | **keep** | generic | 0 | - | `test_pipeline.py` | 0 | - |
| `data.steps.interp` | 126 | **keep** | InterpResample/FixedLength; T3 runtime wav2sleep adapter needs it; no test: add one | 0 | - | none | 0 | - |
| `data.steps.jones_ecg` | 762 | **tutorial** | JonesECGPreprocess (762 LOC) only for third-party Jones net; lazy import of models.foundation_checkpoints; sole h5py user | 0 | med: Jones replication (examples/pretrained/jones-ecg) | `data/test_jones_ecg_prep.py` | 0 | P3 |
| `data.steps.normalize` | 181 | **keep** | NanToZero/RobustScale + `clean_pipelines()` = pipe 702cb90947921189 | 2 | - | `test_pipeline.py` | 0 | - |
| `data.steps.notch` | 50 | **keep** | generic (d) | 0 | - | `test_pipeline.py` | 0 | - |
| `data.steps.resample` | 65 | **keep** | generic (d) | 1 | - | `test_pipeline.py` | 0 | - |
| `data.steps.scale` | 115 | **keep** | PhysicalScale used by pipeline/base; no test: add one | 0 | - | none | 0 | - |
| `data.steps.spectrogram` | 108 | **keep** | XSleepNetSpectrogram backs the `seqsleepnet`/`time_frequency` presets, used by 5 external repos (custom preprocessing, d) | 0 | - | `test_pipeline.py` | 0 | - |

### `physioex.models`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `models` | 41 | **simplify** | after moves: only `load_from_pretrained` (delegating to zoo) + embedding helpers remain | 6 | high: `physioex.models` `__all__`, test_api_surface, docs/api | `models/test_foundation_encoders.py`, `models/test_foundation_preproc.py`, `models/test_msae_vq.py` +3 | 41 | P2-P4 |
| `models.bendr` | 306 | **move-to-zoo** | FM encoder (D1); pulls braindecode, safetensors | 0 | med | `models/test_bendr_fixes.py` | 0 | P4 |
| `models.biot` | 283 | **move-to-zoo** | FM encoder (D1); braindecode | 0 | med | `models/test_biot_fixes.py` | 0 | P4 |
| `models.cbramod` | 94 | **move-to-zoo** | FM encoder (D1); braindecode | 0 | med | `models/test_foundation_encoders.py` | 0 | P4 |
| `models.chambon2018` | 302 | **move-to-zoo (D6)** | HF `chambon2018`; imports train.trainer + legacy PhysioExDataset in `__main__` | 0 | high: HF config resolves `physioex.models.chambon2018:Chambon2018Net` (4rooms release) | `models/test_architectures.py`, `models/test_pretrained_embed_helpers.py` | 2 | P2 |
| `models.coresleep` | 391 | **move-to-zoo (D6)** | HF `coresleep-kontras` | 0 | high: HF class string | `explain/lrp/test_real_models.py (string)` | 1 | P2 |
| `models.embed` | 757 | **simplify** | model-agnostic embedding extraction (any `encode()`); keep, decouple from v1 ChannelCache | 2 | med: agentic-aasm-staging imports it | `models/test_pretrained_embed_helpers.py` | 4 | P2 |
| `models.foundation_base` | 254 | **move-to-zoo** | FM wrapper base (decision D1: zoo `foundation/` vs tutorial) | 9 | med: FM comparisons (EEGBenchmarks-style probes) | `models/test_foundation_base.py` | 0 | P4 |
| `models.foundation_channel_mapping` | 144 | **remove** | 0 importers, 0 tests: dead module | 0 | low | none | 0 | P0 |
| `models.foundation_checkpoints` | 506 | **simplify** | keep generic download cache `ensure_checkpoint` (pretrained + Jones step use it); drop FM registry and 4 unreferenced helpers | 11 | med: Jones step lazy-imports it | `models/test_labram_fixes.py`, `models/test_third_party_pretrained.py` | 0 | P4 |
| `models.foundation_datasets` | 485 | **simplify** | not a model: per-dataset channel registry; relocate to `physioex.data` with shim | 1 | med: 5 dataset tests + protosleepnet-train, sleep-lens import it | `test_abc_cfs.py`, `test_ccshs.py`, `test_chat.py` +2 | 1 | P2 |
| `models.foundation_preproc` | 233 | **move-to-zoo** | FM-only preprocessing (D1) | 8 | low | `models/test_foundation_preproc.py` | 0 | P4 |
| `models.jones_ecg` | 640 | **tutorial** | third-party (Jones ECG) port; physioex stops shipping it | 1 | med: examples/pretrained/jones-ecg, cardioresp-experts | `models/test_jones_ecg.py`, `train/test_replication.py` | 0 | P3 |
| `models.labram` | 350 | **move-to-zoo** | FM encoder (D1); braindecode | 0 | med | `models/test_labram_fixes.py` | 0 | P4 |
| `models.latent_probe` | 214 | **remove** | research -> sleep-lens (D2) | 1 | low | `models/test_msae.py` | 0 | P1 |
| `models.lseqsleepnet` | 319 | **move-to-zoo (D6)** | HF `lseqsleepnet-phan` | 0 | high: HF class string | `explain/lrp/test_real_models.py (string)`, `models/test_architectures.py` | 1 | P2 |
| `models.msae` | 592 | **remove** | research (MSAE campaign, rule 07.12: research code lives in sleep-lens) -> sleep-lens (D2) | 3 | med: sleep-lens branches import it | `models/test_msae.py`, `models/test_msae_modality.py`, `models/test_msae_vq.py` | 0 | P1 |
| `models.msae_vq` | 325 | **remove** | research -> sleep-lens (D2); 15 importers, all research CLIs | 15 | med: sleep-lens | `models/test_msae_modality.py`, `models/test_msae_vq.py` | 0 | P1 |
| `models.msvq` | 498 | **remove** | research -> sleep-lens (D2) | 5 | med | `models/test_msvq.py` | 0 | P1 |
| `models.neurolm` | 378 | **move-to-zoo** | FM encoder (D1); einops; no test | 0 | low | none | 0 | P4 |
| `models.noninferiority` | 133 | **remove** | research stats helper -> sleep-lens (D2); 0 importers | 0 | low | `models/test_msae.py`, `models/test_msae_vq.py` | 0 | P1 |
| `models.pretrained` | 491 | **simplify** | keep `load_from_pretrained` as delegator: remap `physioex.models.X` -> zoo, drop `THIRD_PARTY_PRETRAINED` to tutorial | 0 | high: published papers + tutorials call it; 82 graph edges | `models/test_pretrained_embed_helpers.py`, `models/test_third_party_pretrained.py` | 0 | P2/P3 |
| `models.protosleepnet` | 616 | **move-to-zoo (D6)** | HF `protosleepnet-gagliardi`/`protosleeptransformer-gagliardi`; LRP adapter keyed on `ChannelMixer` qualname | 0 | high: ProtoSleepNet npj (protosleepnet pins physioex==2.0.2 but reads HF configs live); aarhus-psn, protosleepnet-train import it | `models/test_pretrained_embed_helpers.py`, `test_channel_acc_tracking.py`, `test_modality_dropout.py` | 1 | P2 |
| `models.qformer_stager` | 664 | **remove** | research -> sleep-lens (D2) | 4 | low | `models/test_qformer_stager.py`, `models/test_stager_explain.py` | 0 | P1 |
| `models.recon_eval` | 387 | **remove** | research -> sleep-lens (D2); 15 research importers | 15 | med | `models/test_msae.py` | 0 | P1 |
| `models.recon_eval_modality` | 150 | **remove** | research -> sleep-lens (D2) | 1 | low | `models/test_msae_modality.py` | 0 | P1 |
| `models.reve` | 176 | **move-to-zoo** | FM encoder (D1); only `transformers` user (`foundation` extra) | 0 | low | `models/test_reve_fixes.py` | 0 | P4 |
| `models.seqsleepnet` | 207 | **move-to-zoo (D6)** | HF `seqsleepnet-phan`; the six `39-zoo` files import `AttentionLayer`; LRP adapters keyed on its qualnames | 2 | high: HF class string; weight-reading, sleep-lens import it | `explain/lrp/test_real_models.py (string)`, `test_e2e_smoke.py` | 2 | P2 |
| `models.sjepa` | 180 | **move-to-zoo** | FM encoder (D1); braindecode; no test | 0 | low | none | 0 | P4 |
| `models.sleep_tokenizer` | 701 | **remove** | research prototype tokenizer, 0 importers -> sleep-lens (D2) | 0 | low | `models/test_sleep_tokenizer.py` | 0 | P1 |
| `models.sleepfm` | 292 | **move-to-zoo** | FM encoder (D1); einops; no test | 0 | low | none | 0 | P4 |
| `models.sleepppgnet` | 483 | **tutorial** | third-party SleepPPG-Net port | 1 | med: cardioresp-experts baseline | `models/test_sleepppgnet.py`, `train/test_replication.py` | 0 | P3 |
| `models.sleeptransformer` | 298 | **move-to-zoo (D6)** | HF `sleeptransformer-phan`; the six `39-zoo` files import `PositionalEncoding` | 1 | high: HF class string; agentic-aasm-staging loads it | `explain/lrp/test_real_models.py (string)`, `models/test_architectures.py` | 1 | P2 |
| `models.stager_explain` | 166 | **remove** | research -> sleep-lens (D2) | 1 | low | `models/test_stager_explain.py` | 0 | P1 |
| `models.tfc` | 168 | **move-to-zoo** | FM encoder (D1); no test | 0 | low | none | 0 | P4 |
| `models.tinysleepnet` | 182 | **move-to-zoo (D6)** | HF `tinysleepnet-supratak` | 0 | high: spectralgradients imports it and pins `physioex>=2.0.1,<3` | `explain/lrp/test_real_models.py (string)`, `test_e2e_smoke.py` | 1 | P2 |
| `models.tsinalis` | 337 | **move-to-zoo (D6)** | HF `tsinalis-2016` | 0 | high: spectralgradients imports it (pin `<3`) | `models/test_architectures.py` | 2 | P2 |
| `models.vq_explain` | 242 | **remove** | research -> sleep-lens (D2) | 4 | low | `models/test_msae_vq.py` | 0 | P1 |
| `models.vq_lexicon` | 140 | **remove** | research -> sleep-lens (D2); 0 tests | 2 | med: sleep-lens imports it | none | 0 | P1 |
| `models.wav2sleep` | 883 | **tutorial** | third-party wav2sleep port; spec §10.5 compares against its cache | 1 | high until §10.5 acceptance passes | `models/test_wav2sleep.py`, `train/test_replication.py` | 0 | P3 |

### `physioex.train`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `train` | 0 | **keep** | package marker | 0 | - | `train/test_stats.py` | 0 | - |
| `train.logger` | 427 | **keep** | generic | 5 | - | `train/test_logger.py` | 0 | - |
| `train.metrics` | 517 | **keep** | generic metrics; protosleepnet imports it | 5 | - | `test_metrics_and_packaging.py`, `train/test_record_kappa.py`, `train/test_replication.py` | 3 | - |
| `train.models` | 0 | **remove** | package holding only legacy `load.py` | 0 | low | none | 0 | P0 |
| `train.models.load` | 121 | **remove** | 1.x `check_table.csv` registry (points at non-existent `physioex.models.prosleepnet`); 0 importers | 0 | low: test_load_model.py only | `test_load_model.py` | 0 | P0 |
| `train.multidevicetrainer` | 810 | **simplify** | DDP subclass; same legacy branches + duplicated YAML loader | 0 | med: musica-hpc imports it | `test_trainer_enhancements.py` | 0 | P1 |
| `train.progress` | 257 | **keep** | generic | 2 | - | `train/test_progress.py` | 0 | - |
| `train.replication` | 430 | **simplify** | keep pooled/per-night kappa helpers (cardioresp-experts imports it); model-specific verify scripts go to the tutorial | 0 | med: cardioresp-experts | `train/test_replication.py` | 3 | P3 |
| `train.stats` | 271 | **keep** | generic | 3 | - | `train/test_stats.py` | 0 | - |
| `train.trainer` | 1506 | **simplify** | generic Trainer kept for third parties (c); drop PhysioExDataset branches, `_get_parameters_from_config` YAML, `DummyModel`/`__main__` | 10 | med: protosleepnet, protosleepnet-train, sleep-monosemanticity import it | `models/test_msae.py`, `test_e2e_smoke.py`, `test_trainer_enhancements.py` +2 | 17 | P1 |

### `physioex.train.bin`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `train.bin` | 0 | **keep** | package marker | 0 | - | none | 0 | - |
| `train.bin._common` | 146 | **keep** | shared CLI helpers (musica-hpc imports it) | 3 | - | none | 0 | - |
| `train.bin.build_clean_cache` | 72 | **simplify** | v1 clean-cache builder; superseded by the v2 builder CLI | 0 | low | none | 0 | P5 |
| `train.bin.domain_shift_report` | 426 | **remove** | research CLI -> sleep-lens (D2) | 7 | low | none | 0 | P1 |
| `train.bin.finetune` | 102 | **keep** | console script `finetune` | 0 | low | none | 0 | P2 |
| `train.bin.msvq` | 306 | **remove** | research CLI -> sleep-lens (D2) | 0 | low | none | 0 | P1 |
| `train.bin.test` | 172 | **keep** | console script `test_model` | 0 | low | none | 0 | P2 |
| `train.bin.train` | 128 | **keep** | console script `train` (generic `--model module:Class`); docstrings must point to zoo classes | 0 | low | none | 0 | P2 |
| `train.bin.vq_* (10 modules)` | 3824 | **remove** | 10 research CLIs of the VQ lexicon campaign, 0 tests -> sleep-lens (D2) | 9 | low | none | 0 | P1 |

### `physioex.explain`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `explain` | 34 | **keep** | lazy LRP re-exports | 0 | - | none | 0 | - |

### `physioex.explain.lrp`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `explain.lrp` | 89 | **keep** | LRP (2.0.1 release) | 0 | - | `explain/lrp/test_lrp.py`, `explain/lrp/test_model.py`, `explain/lrp/test_real_models.py` | 1 | - |
| `explain.lrp.* (9 modules)` | 1176 | **keep** | LRP internals, model-agnostic | 6 | - | `explain/lrp/test_functional.py`, `explain/lrp/test_recurrent.py`, `explain/lrp/test_transformer.py` | 1 | - |
| `explain.lrp.model` | 412 | **simplify** | `_BUILTIN_BY_QUALNAME` keyed on 4 `physioex.models.*` classes; zoo must call `register_lrp_adapter` or adapters silently vanish | 0 | high (silent): LRP on PSN/SeqSleepNet | `explain/lrp/test_model.py` | 1 | P2 |

### `physioex.explain.posthoc`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `explain.posthoc` | 35 | **keep** | spectralgradients paper code | 1 | high if touched: spectralgradients (Pattern Recognition submission) | none | 1 | - |
| `explain.posthoc.* (7 modules)` | 2520 | **keep** | spectralgradients imports filters/gradients/metrics/spectralgradients/vistdft | 5 | high if touched: spectralgradients | `explain/posthoc/test_dft_stft_adjoint.py`, `explain/posthoc/test_gradients.py`, `explain/posthoc/test_metrics.py` +4 | 1 | - |

### `physioex.explain.foundational`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `explain.foundational` | 35 | **keep** | CSD / specificity, model-agnostic | 0 | - | none | 3 | - |
| `explain.foundational.* (5 modules)` | 1263 | **keep** | model-agnostic; `csd` docstring cites non-existent `models.embed.load_probe` (fix doc); `report`, `csd`, `multichannel_sg` lack direct tests | 2 | low | `explain/foundational/test_sleep_bands.py`, `explain/foundational/test_specificity.py` | 1 | - |

### `physioex.explain.prototypes`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `explain.prototypes` | 15 | **simplify** | drop `local`/`reconstruct` from the docstring | 0 | low | none | 0 | P0 |
| `explain.prototypes.local` | 81 | **remove** | imports non-existent `physioex.models.prosleepnet` -> ImportError; 0 tests | 1 | low: already broken | none | 0 | P0 |
| `explain.prototypes.posthoc` | 25 | **keep** | NMF/VQ prototype discovery; protosleepnet, aarhus-psn import it | 0 | - | `explain/prototypes/posthoc/test_nmf_vq.py` | 0 | - |
| `explain.prototypes.posthoc.* (3 modules)` | 609 | **keep** | idem | 1 | - | none | 0 | - |
| `explain.prototypes.reconstruct` | 156 | **remove** | same broken import; 0 tests | 0 | low: already broken | none | 0 | P0 |

### `physioex.viz`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `viz` | 68 | **keep** | no model dependency | 0 | - | `viz/test_viz.py`, `viz/test_viz_data.py`, `viz/test_viz_interactive.py` +1 | 0 | - |
| `viz.* (9 modules)` | 4162 | **keep** | no model dependency; `night`, `mne_bridge` lack tests | 8 | - | `viz/test_viz.py`, `viz/test_viz_data.py`, `viz/test_viz_interactive.py` +1 | 0 | - |

### `physioex.metrics`

| module | LOC | verdict | reason (evidence) | importers | risk | covering tests (`tests/`) | ex/scripts | phase |
|---|---:|---|---|---:|---|---|---:|---|
| `metrics` | 5 | **keep** | sleep statistics | 0 | - | `viz/test_viz_data.py` | 0 | - |
| `metrics.sleep_stats` | 202 | **keep** | sleep statistics | 0 | - | `viz/test_viz_data.py` | 0 | - |

## 6. Symbol-level verdicts

### 6.1 `physioex/data/base.py` (`BasePhysioDataset`)

| symbol (line) | verdict | reason | risk | covering tests | phase |
|---|---|---|---|---|---|
| `_list_subjects` (293, abstract; 8 dataset overrides) | simplify | raw scan stays as the **builder** hook (d); in cache-only mode the subject list comes from `index.json` (`subjects`, canonical order, spec §4) and the scan is skipped | low | `test_trainer_integration.py`, `test_events.py`, `test_e2e_smoke.py`, `test_wake_trimming.py`, `test_label_hardening.py` (+ others) | P1 (T-reader) |
| `_init_headers_and_resolution` (1085) / `_load_or_probe_header` (1036) | simplify | probes every EDF header at init; in cache-only read `header` from the index | low | indirect only (every dataset construction) | P1 |
| `_trim_excess_wake` (606) + `trim_excess_wake=True` | simplify | a no-op on v2 data (spec §5.1: labels already sliced to the night window); keep for raw/custom-profile reads, skip it when the source is v2 | med: `metrics/sleep_stats`, `viz/_common`, `dreams.py` read the flag | `test_wake_trimming.py`, `test_hsp_datasets.py`, `viz/test_viz_data.py` | P1 |
| `_main_sleep_period` (658) + `trim_mode="main_period"` | keep | DCSM naps / 18–20 h wake fall inside a first-to-last-sleep window, so this is still needed on v2 | - | `models/test_msvq.py` only (research test, leaves in P1): add a data-layer test | - |
| `_night_window` (995), `_lights_off_on` (986), `_clean_night` (924), `_resolve_clean` (859), `_read_clean_inputs` (901), `_clean_memo` | keep | define the v2 window and produce the clean channels (spec §5.1, §8) | high if changed: v1/v2 bit-identity | `_night_window`: `data/test_clean_channels.py`; `_clean_night`, `_clean_memo`: indirect only | - |
| `_memmap_cache` LRU, `memmap_cache_size`, `memmap_cache_stats` (1394), `close` | remove later | v2 opens one memmap per shard per process (spec §7: "no LRU needed"); the LRU exists for ~30 files/night (GPFS stall at ~800 open memmaps) | low | `data/test_multi.py` (size arg); `_memmap_cache`, `memmap_cache_stats`: none | P5 |
| `_load_or_compute_channel` (1281), `_epoch_and_run_pipeline` (1419), `_pipeline_output_shape` (1235), `_save_labels_cache` (1268) | simplify | v1 per-channel write path stays frozen (spec §1) until v1 writing is retired; v2 writer reuses the whole-night pipeline run | high: v1 caches in use (MASS clean, wav2sleep caches) | `_epoch_and_run_pipeline`: `data/test_cardioresp_steps.py`; others indirect only (`test_cache.py`, `test_cache_enabled.py` exercise the path) | P5 |
| `_build_index` (1484) | simplify | per-subject epoch counts come from the index offsets in cache-only mode | low | indirect only | P1 |
| docstring of `split` (391) citing `dataset.py:PhysioExDataset.split` | simplify | stale reference once `dataset.py` is gone | low | - | P1 |

### 6.2 `physioex/data/cache.py`

| symbol | verdict | reason | risk | phase |
|---|---|---|---|---|
| `ChannelCache` per-night/per-channel layout (`signals/<subj>/<physical>/<hash>/signal.npy` + meta), `headers/`, `labels/`, `events/` per subject | keep (frozen), remove write path later | v1 must stay readable (spec §7) and the v1→v2 converter reads it (`NIGHT_<tag>` meta → `diagnostics.window_s`) | high: converter, 16,967 clean nights on Sofia | P5 (after the full v2 rebuild and one release with v2 default) |
| `NIGHT_<tag>` clean-night files | keep until conversion done | converter source of `window_s` (spec §5.6) | high | P5 |
| `recommended_dtype()` (341), `cast_to_cache_dtype` (346) | remove later | v2 is float16 always (spec §5.4, §8); importers today: `base.py` + `models.embed`, `chambon2018`, `tsinalis`; after P2 only `base.py` (v1 path) | low | P5 |
| bfloat16 via `ml_dtypes` | remove later | only `cache.py` + legacy `datareader.py` import `ml_dtypes`; drop the dependency with `recommended_dtype` | low | P5 |

### 6.3 Presets (`physioex/data/presets.py`, 23 names: 14 non-foundation + 9 foundation)

External use by name (`pipelines="…"` / `get_preset(…)` across `~/Code`): `raw` (6 repos), `seqsleepnet`
(agentic-aasm-staging, cardioresp-experts, protosleepnet, protosleepnet-train, EEGBenchmarks), `time_domain`
(EEGBenchmarks, spectralgradients), `time_frequency` (EEGBenchmarks). No external use of the others.


| preset(s) | verdict | reason | risk | phase |
|---|---|---|---|---|
| `raw` | keep | `BasePhysioDataset(pipelines="raw")` default; 170+ test references | - | - |
| `identity` | keep | trivial building block for custom pipelines (d) | - | - |
| `eeg`, `eog`, `emg`, `ecg` | keep | per-modality filter builders reused by `time_domain`; custom-preprocessing examples | - | - |
| `time_domain` | keep | documented custom-preprocessing bundle (3 example/doc files) | - | - |
| `seqsleepnet`, `time_frequency` | keep | generic STFT preprocessing used by 5 external repos (see above); keeps `XSleepNetSpectrogram` | high if removed | - |
| `xsleepnet_mouse` | remove | mouse variant, no doc/example use, 3 test refs | low | P0 |
| `coresleep` | move-to-zoo | CoRe-Sleep only, 0 references outside presets | low | P2 |
| `wav2sleep` | tutorial (after §10.5) | spec §5.4 cites it; the T3 runtime adapter must reproduce it and cardioresp-experts compares against the wav2sleep cache | high until §10.5 passes | P3 |
| `sleepppgnet`, `jones_ecg` | tutorial | third-party replication only | med: cardioresp-experts, examples/pretrained | P3 |
| `biot`, `bendr`, `cbramod`, `labram`, `sleepfm`, `tfc`, `reve`, `sjepa`, `neurolm` (+ `_foundation_pipeline`) | move-to-zoo (D1) | resolved by `FoundationEncoder` through `get_preset(self.preset)` | med | P4 |

### 6.4 `physioex/models/pretrained.py`

| symbol | verdict | reason | phase |
|---|---|---|---|
| `load_from_pretrained` (4rooms path) | simplify | D3: delegate to the zoo, remap the class path, warn | P2 |
| `_resolve_class` | simplify | add the `physioex.models.*` → `physioex_model_zoo.*` remap here (one place) | P2 |
| `THIRD_PARTY_PRETRAINED`, `_third_party_registry`, `_load_wav2sleep*`, `_load_sleepppgnet`, `_load_jones_ecg`, `_JONES_*`, `list_pretrained` (third-party part) | tutorial | third-party loaders become tutorial code; `list_pretrained` keeps listing the 4rooms/zoo entries | P3 |
| `_third_party_names` | remove | unreferenced | P0 |

### 6.5 `physioex/train/trainer.py`, `multidevicetrainer.py`

| symbol | verdict | reason | phase |
|---|---|---|---|
| `PhysioExDataset` type branches (`trainer.py` 13, 303–329, 486–512, 782–808, 1379; `multidevicetrainer.py` 108) | remove | legacy layer goes in P1 | P1 |
| `_get_parameters_from_config` + `PHYSIOEX_CONFIG.yaml` (duplicated in both files) | remove | legacy 1.x YAML side channel, no test | P1 |
| `DummyModel` + `__main__` demo (`trainer.py` 1471–1506, `multidevicetrainer.py` 784–810) | remove | demo uses `PhysioExDataset(datasets=["hmc"])` | P1 |
| `_BasePhysioEvalDataset`, voting evaluation, `seed_everything` | keep | generic | - |

## 7. Suggested order of removal

P0–P4 land on a 2.2 integration branch; nothing is released until the zoo is integrated. P5 lands in a later 2.x
(its gate needs one release with v2 as default).

| phase | gate (do not start before) | content | LOC out of `physioex/` |
|---|---|---|---:|
| **P0** | none (independent of cache v2) | broken/dead: `explain/prototypes/{local,reconstruct}.py`, `train/models/` (`load.py` + `check_table.csv`) + `tests/test_load_model.py`, `models/foundation_channel_mapping.py`, the dead symbols of §8, preset `xsleepnet_mouse`; drop unused deps `captum`, `loguru` and the `legacy` extra (lightning/torchmetrics: 0 imports) | ≈600 |
| **P1** | cache v2 merged into `cache-v2` + v2 reader with cache-only mode accepted (spec §10.1–10.3); sleep-lens has vendored or pinned the research modules (D2) | legacy layer: `data/datareader.py`, `data/dataset.py`, trainer legacy branches, YAML loader, model `__main__` demos, `tests/test_dataset_config.py`; research code → sleep-lens: 12 model modules + 12 `train/bin` CLIs + 7 test files + `docs/pages/train/networks/{msae,msvq}.md` (strict Sphinx build); base.py cache-only simplifications (§6.1) | ≈9,600 |
| **P2** | D6 decided; `xmai-lab/physioex-model-zoo` exists with its own tests green; zoo registers its LRP adapters via `register_lrp_adapter`; `_resolve_class` remap + D4 shims in place; HF loads of all 9 entries verified through the remap (option a) | the 8 staging modules (port or remove, D6) + `coresleep` preset + `data/splits.py` → zoo; `models.foundation_datasets` → `physioex.data`; `models.embed` decoupled from `ChannelCache`; CLI docstrings, `docs/pages/train/networks`, `docs/api` updated; LRP `_BUILTIN_BY_QUALNAME` emptied | ≈2,850 |
| **P3** | spec §10.5 passes (runtime wav2sleep adapter within 0.01 κ); tutorial page written and its code tested; cardioresp-experts pins `<2.2` or uses the tutorial code | wav2sleep, SleepPPG-Net, Jones (models, presets, `JonesECGPreprocess`, `THIRD_PARTY_PRETRAINED`, model-specific parts of `train/replication.py`); drop `h5py` | ≈3,100 |
| **P4** | D1 decided | foundation encoders + presets + `foundation_preproc`; FM registry of `foundation_checkpoints`; drop `braindecode`, `einops`, `safetensors`, `torchinfo` from core deps and the `foundation` extra | ≈3,000 |
| **P5** | full v2 rebuild done ("sbatching della ricostruzione completa") + one release with v2 as default + no v1 consumer left (MASS clean project, wav2sleep caches `6284c7ed`/`2b0cddc7`/`ef3d307e`) | v1 write path (`_load_or_compute_channel` per-channel saves, `recommended_dtype`, `ml_dtypes`), memmap LRU in `base.py`/`multi.py`, `train/bin/build_clean_cache.py` (replaced by the v2 builder CLI) | ≈400 |

## 8. Dead code, cycles, dependencies

- **Import cycles**: none (AST SCC and graphify agree). Layering violation instead: `models.{chambon2018,seqsleepnet,
  tinysleepnet,protosleepnet}` import `train.trainer` at module top (only for `__main__` demos and
  `ProtoSleepNetTrainer`), and `data.steps.jones_ecg` lazily imports `models.foundation_checkpoints` (data → models).
  Both disappear with P2/P3. `import physioex.data` does not import `physioex.models` at top level.
- **Broken modules**: `explain/prototypes/local.py`, `explain/prototypes/reconstruct.py` import
  `physioex.models.prosleepnet` (absent, no alias anywhere). `check_table.csv` names the same absent module.
- **Unreferenced symbols** (name occurs once in `physioex/ tests/ examples/ scripts/ docs/`; 155 LOC):
  `data/dataset.py:get_dataloaders` (56), `explain/posthoc/filters.py:_butter_ba` (30; keep, spectralgradients
  imports `filters`), `explain/posthoc/spectralgradients.py:random_pass` (8; keep, paper code),
  `models/foundation_checkpoints.py:{get_embeddings_dir,get_probes_dir,get_repo_id,list_cached_models}` (37),
  `models/pretrained.py:_third_party_names` (8), `models/vq_explain.py:model_bands` (7). The PEP 562 hooks in
  `explain/__init__.py` are false positives.
- **Stale docstring**: `explain/foundational/csd.py` usage block imports `physioex.models.embed.load_probe`, which
  exists only in `examples/explain/conceptualspectraldecomposition/utils.py`.
- **Dependencies**: unused today: `captum`, `loguru`, extra `legacy` (lightning, torchmetrics). Model-only: `braindecode` (6 model files),
  `torchinfo` (6 staging models), `einops` (sleepfm, neurolm), `safetensors` (bendr), `transformers` (reve, extra
  `foundation`), `h5py` (Jones step). `huggingface_hub` stays (`load_from_pretrained`, download cache).
- **Modules without any `tests/` coverage that stay**: `data.steps.{filtering,highpass,interp,scale}`,
  `explain.foundational.{csd,multichannel_sg,report}`, `explain.posthoc.filters`, `viz.{night,mne_bridge}`. Add tests
  when touched; `interp` first (the T3 wav2sleep adapter depends on it).

## 9. Branches of `~/Code/physioex` (44 local, 47 remote)

Inventory only. **Do not delete any branch** without the user's confirmation.

- **Merged into `cache-v2`** (22 local): `docs/abc-dataset-count`, `docs/humanizer-pass`, `docs/viz-demo-gif`,
  `feat/clean-all`, `feat/clean-channels`, `feat/nsrr-abc-cfs`, `feat/nsrr-chat`, `feat/nsrr-mnc`, `feat/nsrr-pats`,
  `feat/viz-core`, `feat/viz-data`, `feat/viz-interactive`, `feat/viz-review-fixes`, `fix/cbramod-proj-out`,
  `fix/foundation-wrappers`, `main`, `physioex-dev`, `release/2.1.0` (+ `cache-v2`, `cache-v2-t2/t3/t4` themselves).
  The same 18 non-cache branches exist merged on `origin`.
- **Not merged, but every patch already upstream** (`git cherry` = 0 unique): `chore/release-2.0.6`,
  `chore/release-2.0.7`, `docs/readme-style`, `docs/wav2sleep-checkpoint-readme`.
- **Not merged, unique work** (unique patches): `33-wholenight` (20; whole-night family → zoo), `39-zoo` (39; zoo
  source), `feat/cardioresp-staging` (31), `feat/channelnet-{clean,mm,reg}` (4/6/10; zoo history),
  `feat/eeg-patch-tokenizer` (129), `feat/hsp-adapters` (9), `feat/lexicon-v2` (76), `feat/manual-rules` (100),
  `feat/merged-pretrain` (25), `feat/msae-factor` (80), `feat/psg-gen` (94), `feat/psn-multidataset` (2),
  `feat/st-framework` (13), `feat/xlstm-sequence-encoder` (16), `feat/lsec-dataset` (1; merged into cache-v2 by T1,
  spec §8), `cache-v2-t1` (1, in progress). The research branches (`eeg-patch-tokenizer`, `lexicon-v2`,
  `manual-rules`, `merged-pretrain`, `msae-factor`, `psg-gen`) carry research modules that D2 sends to sleep-lens;
  rebasing them on the 2.2 tree will conflict. Archive them as tags or bundles before P1.

## 10. Public API changes needing a deprecation note (2.2 changelog)

| symbol | change | replacement |
|---|---|---|
| `physioex.data.dataset.PhysioExDataset`, `physioex.data.datareader.DataReader`, `get_dataloaders` | removed (deprecated since 2.0) | `physioex.data.datasets.get_dataset` / `physioex.data.cache_v2.open_cache` |
| `Trainer.train/evaluate/test(dataset=PhysioExDataset)` | argument type removed | `BasePhysioDataset`, `MultiDataset` or DataLoaders |
| `PHYSIOEX_CONFIG.yaml` side configuration | ignored | explicit arguments |
| `physioex.models.{SeqSleepNet,TinySleepNet,…}` modules (8 staging) | moved; shim with DeprecationWarning for 2.2.x (D4) | `physioex_model_zoo.*` |
| `physioex.models.{Wav2Sleep,SleepPPGNet,JonesECGNet}`, `THIRD_PARTY_PRETRAINED`, `load_from_pretrained("wav2sleep"/"sleepppgnet-replica"/"jones-ecg*")` | removed | tutorial page (code + weights links) |
| `physioex.models.{FoundationEncoder,CBraModEncoder,BENDREncoder,LaBraMEncoder,BIOTEncoder,SleepFMEncoder,TFCEncoder,REVEEncoder,SJEEncoder,NeuroLMEncoder}` (D1) | moved | `physioex_model_zoo.foundation.*` |
| `physioex.models.load_from_pretrained` | kept; needs `physioex[zoo]` for 4rooms entries; warns on remapped class paths | unchanged call |
| `physioex.models.foundation_datasets.DATASET_CONFIGS` | relocated to `physioex.data` (old path re-exports for 2.2.x) | `physioex.data.<registry>` |
| presets `coresleep`, `xsleepnet_mouse`, `wav2sleep`, `sleepppgnet`, `jones_ecg`, 9 foundation presets | removed from `PRESETS` | zoo / tutorial; `get_preset` raises a `KeyError` naming the new home |
| `physioex.data.steps.JonesECGPreprocess` | removed | tutorial |
| `physioex.train.models.load.load_model` | removed (1.x checkpoint table) | `load_from_pretrained` |
| `physioex.explain.prototypes.local`, `.reconstruct` | removed (already un-importable) | none |
| research modules (`models.msae*`, `msvq`, `recon_eval*`, `latent_probe`, `qformer_stager`, `stager_explain`, `vq_explain`, `vq_lexicon`, `noninferiority`, `sleep_tokenizer`, `train.bin.vq_*`, `msvq`, `domain_shift_report`) | removed | xmai-lab/sleep-lens |
| `BasePhysioDataset(memmap_cache_size=…)`, `memmap_cache_stats()` (P5) | no-op then removed | none needed |
| `physioex.data.cache.recommended_dtype` (P5) | removed with the v1 write path | v2 is float16 |
| `test_api_surface.py` (`test_models_encoders_present`) and `docs/api/index.md` §`physioex.models` | must change in the same commit as each move | - |

## 11. Do not touch until …

- **`explain/posthoc/*`**: never in this plan. spectralgradients (paper under review, Zenodo release) imports five
  of its modules with pin `<3`.
- **HF `4rooms/physioex` `config.json` files**: never edit. Pinned 2.0.2 installs read them live (D3).
- **`data/cache.py` v1 layout, `NIGHT_<tag>` files, `recommended_dtype()`, base.py per-channel write path**: until
  the v1→v2 converter has run on every dataset, the full v2 rebuild is done, and one release has shipped v2 as default
  (spec §1: "deleting v1" out of scope; MASS clean and the wav2sleep caches are in use).
- **`_night_window`, `_clean_night`, `steps/normalize.py` (`RobustScale` stride, zero-skipping)**: until spec §10.1
  bit-identity and §10.6 mixed-rate checks pass; changing them breaks v1/v2 identity (spec §5.2 keeps the quirk on
  purpose).
- **`wav2sleep` preset, `steps/interp.py`, `models/wav2sleep.py`**: until spec §10.5 (runtime adapter within 0.01 κ
  of the wav2sleep cache) passes and cardioresp-experts is migrated.
- **The 8 staging model modules, `pretrained.py`, LRP `_BUILTIN_BY_QUALNAME`**: until the zoo repo exists, registers its
  LRP adapters and the 9 HF entries load through the remap; then leave D4 shims for the whole 2.2.x line.
- **`models/{seqsleepnet,sleeptransformer,vq_lexicon,foundation_datasets}`**: until sleep-lens vendors or pins them (D2).
- **`base.py` `_clean_night` NIGHT meta key and empty-events caching**: T1 is editing them on `cache-v2-t1`.
- **`train/multidevicetrainer.py`, `train/bin/_common.py`**: keep the signatures; musica-hpc imports them.
