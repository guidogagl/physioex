---
orphan: true
---

# physioex cache v2 — specification

Status: frozen for implementation (branch `cache-v2`, 19.12.2026). Every task of the cache-v2 plan codes
against this document. Changes need a new revision of this file.

## 1. Purpose

One default on-disk cache for physioex 2.x that

1. is read **without the raw data** (cache-only mode);
2. offers the **clean channels** of every supported sensor: EEG, EOG, EMG, EMG_ENV, LEG_L, LEG_R (NightCleaner
   v3, existing) and ECG, PPG, THX, ABD (new, minimal cleaning);
3. stores each dataset in **a few packed `.npy` memmaps** instead of ~30 files per night;
4. is **bit-identical** to the v1 clean cache (`702cb90947921189`) inside the night window, so the current
   model-zoo inputs do not change;
5. stores **only the night window**: from 30 min before the first sleep epoch to 30 min after the last one.

Out of scope: SpO2, POS, SOUND, HR, ACCEL, TEMP, airflow (can be added later as optional channels); model-
specific transforms (STFT, dB, asinh, wav2sleep resampling: runtime, in the consumer); deleting v1.

The v1 code path is not modified: v2 lives in `physioex/data/cache_v2/`, plus targeted fixes in `base.py`
and `cache.py` listed in §8.

## 2. Measured facts this spec relies on (Sofia, 19.12.2026)

| fact | evidence |
|---|---|
| v1 clean window = `NightCleaner` diagnostics `window_s`, computed by `BaseDataset._night_window` (`base.py` on `feat/clean-all`): lights-off/on (else first/last scored epoch) intersected with [first sleep epoch − 1800 s, last sleep epoch end + 1800 s] | code |
| `window_s` equals the label-derived window in 48/54 nights (9 datasets, 6 each); the 6 differences are all HMC, which has lights markers in seconds (not epoch-aligned, e.g. `[41.81, 22324.59]`) | `outputs/lab-infra/2026-12-19_cleanup/t0_window.py` |
| `window_s` is stored in `signals/<subj>/NIGHT_<tag>/night/signal.meta.json` → `diagnostics.window_s` | read |
| outside the window the clean channel is **not zero** in v1: the cleaner writes zeros, then RobustScale maps them to the constant `-median/scale` | t0_window.py (`nz` = whole night) |
| RobustScale statistics skip exact zeros, and subsample with stride `max(1, len // 2_000_000)` of the **whole-night** array | `steps/normalize.py:135` |
| signal epoch count and label count can differ by one (WSC, MASS: signal = labels + 1) | t0_window.py |
| EEG/EOG clean are written at 100 Hz (cleaner works at `fs=100`, band 0.3–35 Hz); EMG/EMG_ENV/LEG clean at the native rate, which varies inside a dataset (WSC_visit1 EMG over all 1121 metas: 1011 at 100 Hz, 106 at 200 Hz, 4 at 128 Hz → groups `EMG@100`, `EMG@200`, `EMG@128`) | meta files |
| clean-channel coverage per dataset: see §9 | P0 manifests |

## 3. Directory layout

```
$PHYSIOEX_CACHE_DIR/v2/<DATASET_NAME>/<profile>/
  index.json
  labels.i8.npy                 # int8, all kept nights concatenated, -1 = unscored
  events.jsonl                  # one JSON object per kept subject, also when empty; `events_line` in the index is the pointer (after a filling append, lines follow write order)
  <CHANNEL>@<fs>.f16.npy        # float16, shape (n_epochs_total, fs*30); e.g. EEG@100, EMG@125, EMG@200
  <CHANNEL>@<fs>.f16.<NNN>.npy  # append shards (NNN = 001, 002, ...) for subjects added later
  MANIFEST.sha256               # sha256 of every file above except itself
```

- `<profile>` = `clean` for the default profile. A user-defined preprocessing writes under `p-<hash12>`,
  where `hash12` is the first 12 hex chars of sha256 over the profile spec (§5.3).
- `<CHANNEL>` names: `EEG`, `EOG`, `EMG`, `EMG_ENV`, `LEG_L`, `LEG_R`, `ECG`, `PPG`, `THX`, `ABD`.
- `<fs>` is written without decimals when integral (`100`, `256`); otherwise with `p` for the point
  (`128p5`).
- Every array file is a genuine `.npy` (numpy header), opened with `np.load(path, mmap_mode="r")`.
  Files are written once (temporary name, `fsync`, atomic rename) and never modified in place; appends go
  to a new shard.
- A dataset therefore has `3 + n_channel_fs_groups × n_shards + 1` files (target < 50).

## 4. `index.json`

```text
{
  "schema": "physioex-cache-v2",
  "schema_version": 1,
  "dataset": "wsc_visit1",
  "profile": "clean",
  "created_utc": "...",
  "provenance": {
    "physioex_version": "2.1.0", "physioex_sha": "<git sha or null>",
    "cleaner_spec": "NightCleaner:<tag>", "pipe_hash": "702cb90947921189",
    "pipe_spec": ["NanToZero()", "RobustScale(clip=20,eps=1e-06,k=1.349)"],
    "dtype": "float16", "labels_revision": 3, "epoch_sec": 30.0,
    "night_margin_sec": 1800.0, "source": "built" | "converted-v1"
  },
  "raw_fingerprint": {"<relative raw path>": <size in bytes>, "...": 0},
  "subjects": [
    {
      "id": "wsc-visit1-57122",
      "excluded": null,
      "external_meta": {"age": 51, "sex": "M"},
      "header": {"duration_sec": 30930.0, "available_channels": ["..."], "channel_fs": {}, "patient_meta": {}},
      "window": {"rec_first_epoch": 78, "n_epochs": 951, "window_s": [2340.0, 30840.0]},
      "labels": {"offset": 0, "n": 951},
      "channels": {
        "EEG": {"file": "EEG@100.f16.npy", "offset": 0, "n": 951, "fs": 100.0},
        "EMG": {"file": "EMG@200.f16.npy", "offset": 0, "n": 951, "fs": 200.0}
      },
      "clean_level": "poor",
      "events_line": 0,
      "events_source": true
    }
  ],
  "splits": {"0": {"train": ["..."], "valid": ["..."], "test": ["..."]}, "1": {}, "2": {}, "3": {}, "4": {}},
  "n_folds": 5
}
```

Rules:
- `subjects` is in the **canonical order** = the order of `BaseDataset._subjects` at build time. A cache-only
  dataset iterates subjects in this order.
- `splits` stores the **result** of `get_splits(fold)` for every fold the dataset supports (default 0..4;
  datasets with fixed benchmark folds store theirs). Cache-only `get_splits` returns these lists unchanged,
  restricted to non-excluded subjects. This reproduces every dataset-specific split override exactly.
- `external_meta` = `SubjectSpec.external_meta` (only the CSV fields physioex already attaches; audit Q8).
- `header` = the cached EDF header fields `probe()` returns, so `probe()` and channel resolution work
  without raw.
- `raw_fingerprint` = size in bytes of every raw file the subject was built from (audit Q2: size only, no
  hashing). Used only to report staleness when the raw is present; ignored in cache-only mode.
- `row_sec` and `row_origin_sec` (T7 amendment) are written only when they differ from the plain case
  (`row_sec = epoch_sec`, `row_origin_sec = 0`), so existing indexes are unchanged. Padded-row datasets
  (MASS SS2/SS4/SS5: 20-s scoring epochs, 30-s rows) store `epoch_sec: 20.0` (the stride),
  `row_sec: 30.0` (samples per row = `row_sec * fs`) and `row_origin_sec: 20.0` (start of the scoring
  epoch of row 0, seconds from recording start). Both keys are part of the append-provenance check.
- `labels_revision` is part of the provenance of **signals and labels**: the window depends on the labels.
  If the dataset class has a higher `LABELS_REVISION` than the index, the whole profile is stale.
- `events_source` = whether the event annotation source (file) existed at build time; `false` with an
  empty list means "unknown, rebuild when the file arrives", not "no events".
- Excluded subjects keep their entry with `"excluded": "<reason>"` (`no_sleep`, `no_labels`, `failed:<msg>`)
  and no `window`/`labels`/`channels`.
- A channel absent for a subject has no key in `channels` (never a zero array).

### 4.1 `provenance.channel_spec` (per-channel recipe, physioex >= 2.2)

`cleaner_spec` hashes the whole NightCleaner, montage included, so a change for one channel (for
example adding the leg derivations) changes it for every channel. A trained model reads only some
channels; its compatibility with a cache is therefore checked **per channel**
(`physioex.models.checkpoint.check_cache_compat`) against an additive provenance field:

```json
"channel_spec": {"EEG": "cs1:<16 hex>", "EOG": "cs1:<16 hex>", "EMG": "cs1:<16 hex>", "labels": "cs1:<16 hex>"}
```

Each value is `cs1:` + the first 16 hex chars of sha256 over the canonical JSON (sorted keys, no
spaces) of the channel recipe (`physioex/data/cache_v2/channel_spec.py`):

| part | EEG, EOG, EMG, EMG_ENV | LEG_L, LEG_R | ECG, PPG, THX, ABD |
|---|---|---|---|
| producer | every NightCleaner parameter **except the montage** | NightCleaner `version` only (`clean_emg` has no cleaner parameter) | the entries of `cardioresp_spec` for that channel (its high-pass, its clip, the ECG notch, order, scaling, outside-window rule) |
| stored rate rule | `cleaner.fs` (EEG, EOG), envelope rate (EMG_ENV), `native` (EMG) | `native` | `native` |
| scaling | `pipe_spec` of the channel | idem | none (the scale is in the recipe) |
| common | `dtype`, `night_margin_sec` | idem | idem |

`labels` hashes `labels_revision`, `epoch_sec`, `row_sec`, `row_origin_sec` and the dataset key (a
revision number is meaningful only within its dataset). The row layout is part of the labels hash
only: it says how a dataset is scored (MASS SS2/SS4/SS5 store 30-s rows at a 20-s stride), not how
a channel is processed, and a model states its own `epoch_sec` in its input spec.

The montage is left out on purpose: it says which electrodes a dataset has, not how they are
processed, so the same model is compatible with every dataset cleaned by the same recipe, and a
montage change for one channel does not touch the hash of the others. Montage changes still make a
profile stale through `cleaner_spec`.

- The writer stores `channel_spec` for every channel requested at build time.
- An index written before 2.2 has no field. `python -m physioex.data.cache_v2.reindex --root
  <profile>` adds it without touching shards, labels or events: it rewrites `index.json`
  atomically and updates its line in `MANIFEST.sha256`. The NightCleaner parameters are not stored
  in the index, so the command rebuilds the cleaner of the dataset class (found by v2 key, or
  `--dataset-class module:Class`) and refuses unless its `spec()` equals the stored `cleaner_spec`.
  Only `clean` profiles can be reindexed; a user profile (`p-<hash12>`) is rebuilt.
- `check_cache_compat` with an index that has no `channel_spec` raises `CacheNotIndexedError`,
  whose message gives the reindex command.

### 4.2 Profile `eeg_multi` (every EEG derivation, physioex >= 2.2)

The input of the foundation models (in physioex-zoo since physioex 2.2): all EEG derivations of the recording, under 10-20 names, at
native rate. Built on demand, one dataset at a time, never for the whole corpus:

```bash
python -m physioex.data.cache_v2.build --dataset dcsm --profile eeg_multi --dry-run
python -m physioex.data.cache_v2.build --dataset dcsm --profile eeg_multi --workers 8 --max-gb 45
```

- **Folder**: `v2/<key>/eeg_multi/`, a stable profile name next to `clean/`. The `clean` profile
  of the same key must exist.
- **Channels**: the derivations listed for the dataset in
  `physioex/data/cache_v2/profiles/eeg_multi_channels.py` (the table that was
  `physioex.models.foundation_datasets` up to physioex 2.1), resolved per recording through the dataset class. Each
  is stored as `<electrode>-<reference>` (`C4-M1`, `Fpz-Cz`, `C3-CLE`; the electrode alone when the
  label declares no reference). The names match `^[A-Z][A-Za-z0-9]*(-[A-Z][A-Za-z0-9]*)?$` and are
  valid only in this profile; the `clean` channels of §3 are refused here, and derivation names are
  refused in every other profile. Two requests resolving to the same derivation keep one copy.
- **Signal**: the raw derivation in µV as `BasePhysioDataset._read_subject_channel` returns it: no
  filter, no scaling, no source separation, no cleaner. A derivation above 256 Hz is resampled to
  256 Hz with `resample_night` (`resample_poly`, ratio `limit_denominator(4096)`, float32); at or
  below 256 Hz the native rate is kept. Non-finite samples become 0 and magnitudes above 65504 are
  clipped to the float16 range; both counts are in the entry.
- **Rows**: subjects, exclusions, `window` (`rec_first_epoch`, `n_epochs`, `window_s`), labels,
  `nonwake_span` and splits are copied from the `clean` index, so a night joins across the two
  profiles by subject id and row. A subject with no resolved derivation is excluded `no_signal:...`.
  Events stay in `clean` (`events.jsonl` holds empty lists).
- **Entry**: `eeg_multi: {<name>: {label, electrode, reference, fs_native, n_nonfinite,
  n_clipped}}` per kept subject.
- **Provenance**: `profile_spec` (`em1:<16 hex>` of the recipe), `eeg_multi` (the recipe: units,
  `fs_cap`, resampler, dtype, `epoch_sec`, `night_margin_sec`), `clean_ref` (the `cleaner_spec`,
  `created_utc` and labels hash of the `clean` index the rows came from), `cleaner_spec: null`, and
  `channel_spec` with one `cs1:` hash per derivation (dataset key, name, electrode, reference,
  recipe) plus `labels`, equal to the `clean` labels hash. `check_cache_compat` works per channel
  as in §4.1.
- **Size**: nights x derivations x fs x 30 s x 2 bytes; `--dry-run` prints it. About 100 MB per
  night for 6 derivations at 256 Hz (DCSM: 255 nights, 6 x 256 Hz, about 38 GB).

## 5. Contents

### 5.1 The night window (physical trim)

- `window_s = BaseDataset._night_window(spec)` (unchanged v1 definition, including lights markers).
- Epoch range kept: `rec_first_epoch = floor(window_s[0] / 30)`,
  `rec_end_epoch = ceil(window_s[1] / 30)` (general form below), then clipped to `[0, min(n_signal_epochs, n_label_epochs))`
  of **that** subject (signal and labels share the same range; the extra signal epoch of WSC/MASS is
  dropped). `n_epochs = rec_end_epoch - rec_first_epoch`.
- General form (T7 amendment, `layout.window_rows`): with stride `ep = epoch_sec`, origin
  `o = row_origin_sec` and pad `p = (row_sec - ep) / 2`, row `r` holds scoring epoch
  `[o + r*ep, o + (r+1)*ep)` and spans `[o + r*ep - p, o + (r+1)*ep + p]`. Kept rows are those whose
  span overlaps the window: `rec_first_epoch = floor((w0 - o - ep - p) / ep) + 1`,
  `rec_end_epoch = ceil((w1 - o + p) / ep)`. With `o = p = 0` this is the floor/ceil rule above.
  MASS 20-s cohorts (`o = 20, ep = 20, p = 5`; windows `range(1, n-1)`, labels `labels[1:-1]`, so row
  `r` = scoring epoch `r+1`): the kept rows are exactly the v1 rows that are not entirely the outside
  constant (measured on all 85 v1 nights of SS2/SS4/SS5), i.e. the rows the zoo loader keeps after
  trimming fully flat rows; the one or two rows that straddle each window edge stay partly flat.
- If `_night_window` is None or the subject has no sleep epoch (`labels > 0`): `excluded = "no_sleep"`.
- Labels stored = `_load_or_compute_labels(spec)` (the on-disk labels at the current `LABELS_REVISION`,
  no runtime transform) sliced to the same range. The runtime label options `trim_mode`
  (`excess_wake` / `main_period`) and `trim_excess_wake` stay runtime: the reader applies them after
  loading, exactly as `_get_labels` does today; they are not part of the profile hash.
  T7 amendment: each subject entry stores `nonwake_span = [first, last]`, the recording epochs of the
  first / last label > 0 of the whole night. `trim_excess_wake` is anchored on them in cache-only mode,
  because they can lie outside the window (Sleep-EDF: sleep before lights-off, 7/153 nights); without
  the key the window alone is trimmed. `trim_mode="main_period"` is still computed on the window only.
- Events keep their **original times** (seconds from recording start); the reader converts with
  `rec_first_epoch * epoch_sec` (`rec_first_epoch * 30` for plain rows), as v1 does. `row_origin_sec`
  is not added: v1 maps events to rows from t=0 on the stride, so on padded-row datasets an event
  lands one row before the row of its scoring epoch; v2 reproduces this v1 behaviour (open point). Events entirely outside the window are kept in `events.jsonl` (they are few and
  needed for whole-record statistics).

### 5.2 Scale: compute on the whole night, then slice

To stay bit-identical with v1 (and between converted and newly built datasets), the per-night pipeline
(`NanToZero` + `RobustScale(clip=20)`) runs **on the full-length night** exactly as v1 does (cleaner output
zero outside the window, statistics over the whole array with v1's zero-skipping and stride), then the
result is cast to float16 and sliced to the window. This is a known quirk (the stride depends on recording
length) kept on purpose for compatibility; changing it is deferred to the model-zoo plan.

### 5.3 Profiles

- `clean` (default): channels of §5.4 with the pipe `702cb90947921189` (`clean_pipelines()` in
  `steps/normalize.py`) for the NightCleaner channels and the pipes of §5.4 for the new ones.
- `p-<hash12>`: any `{channel: PreprocessingPipeline}` mapping the user passes; hash over the sorted
  `(channel, source channel request, pipeline.spec())` list plus `epoch_sec` and `night_margin_sec`.
  The same writer/reader is used.
- `eeg_multi`: every EEG derivation at native rate for the foundation models (§4.2).

### 5.4 Channel contract (profile `clean`)

| channel | source | cleaning | fs stored | scale | absent if |
|---|---|---|---|---|---|
| EEG, EOG | NightCleaner v3 outputs `EEG_clean`, `EOG_clean` | as v1 | 100 | RobustScale clip 20 | not produced by the cleaner |
| EMG, LEG_L, LEG_R | NightCleaner v3 | as v1 | native (as v1 `fs_out`) | RobustScale clip 20 | idem |
| EMG_ENV | NightCleaner v3 (RMS envelope) | as v1 | as v1 `fs_out` (cleaner `env_fs`, 10 Hz, or native when the EMG is already an envelope) | RobustScale clip 20 | idem |
| ECG | raw ECG lead resolved by the dataset (`ECG` modality) | `cleaning/cardioresp.py`: NaN→0, mains notch (`notch_mains`), high-pass 0.5 Hz zero phase (baseline wander); no low-pass; polarity unchanged | native | RobustScale, clip chosen by T3 so that the saturated fraction is ≤ 1e-4 | flat (§5.5) |
| PPG | raw pleth (`PPG` modality) | NaN→0, high-pass 0.05 Hz zero phase (drift only), no low-pass | native | idem | flat |
| THX, ABD | respiratory belts (`RESP` modality, thoracic / abdominal) | NaN→0, high-pass 0.05 Hz zero phase (drift only), no low-pass | native | idem | flat |

The wav2sleep preset (`presets.py:355`) has **no filter**: physical scale → linear interpolation to
1024/256 samples per epoch → 10 h pad → z-score including the padding. The new channels therefore get
no low-pass and only drift-removing high-passes; the runtime wav2sleep adapter (T3) does the
interpolation, padding and z-score. `PhysicalScale` is not needed because RobustScale is scale-invariant.
All cleaning of the new channels is label-free and runs on the whole night; then the samples **outside
`window_s` are set to exactly 0** (as the NightCleaner does), so RobustScale's zero-skipping gives the same
statistics basis as the brain channels; then scale, cast, slice (§5.2). dtype float16 always (no
`recommended_dtype()`).

**T3 calibration** (Sofia job 1777811, 60 random nights per cohort, MESA / SHHS-1 / CCSHS / WSC visit 1;
PPG only in MESA and CCSHS). Saturated fraction = share of the inside-window samples with
`|RobustScale(clip=inf)| >= clip`, pooled over the kept nights. Defaults in `CARDIORESP_CLIP`: the
smallest clip with a pooled fraction <= 1e-4.

| channel | kept / nights | 20 | 50 | 100 | 200 | 500 | clip |
|---|---|---|---|---|---|---|---|
| ECG | 240 / 240 | 7.3e-3 | 1.1e-3 | 3.0e-4 | 9.6e-5 | 3.3e-5 | **200** |
| PPG | 120 / 240 (SHHS, WSC: no pleth) | 4.1e-4 | 8.5e-5 | 5.1e-6 | 0 | 0 | **50** |
| THX | 234 / 240 | 3.6e-3 | 5.7e-4 | 7.2e-5 | 1.0e-5 | 1.7e-8 | **100** |
| ABD | 234 / 240 | 2.4e-3 | 7.2e-4 | 2.2e-4 | 8.9e-7 | 0 | **200** |

ECG R peaks reach 100-200 robust sd (MESA alone is 2.7e-4 at 200). The flat rule (§5.5) is applied in
the wav2sleep physical scale (ECG mV, PPG / belts divided by the header half range; `read_channel`
returns voltages in µV). With the rule on the raw signal in that scale (`cardioresp.is_absent`), 6 THX and 6
ABD nights of 240 are absent (`flat_frac`), no ECG; the writer applies the same thresholds to the
filtered `unscaled` night (`writer.flat_check`).

### 5.5 Flat / absent rule

A channel is absent for a subject (no entry, no data) when the whole-night signal before scaling has
`std < 1e-3` (PPGSleep rule) or more than 20 % of its epochs inside the window have `std < 1e-3`
(clinical `flat_epoch_frac`). The decision and the fraction are written in the subject entry as
`"absent": {"ECG": "flat_frac=0.63"}`.

Since 2.2.3 the plan makes two more cases explicit. A night with no channel resolved from the recording
is excluded `no_signal: no channel resolved from the recording` (before, it was kept with an empty
`channels`). A night where EEG/EOG/EMG were requested but none resolved, while other channels were, stays
kept with `"brain_absent": "no_montage_match"`: the recording has brain electrodes under labels the
dataset's `CLEAN_MONTAGE` does not list. Caches built before 2.2.3 carry neither marker; known cases:
21 nights in hpap (6) and wsc_visit1-4 (15) are cardio-only for this reason (old hpap labels
`A1 A2 C3 C4 LOC ROC Chin`; wsc EEG re-referenced to the average `*_AVG` or to `M1`).


### 5.6 Mapping from `BaseDataset` and from v1

- Channel requests: `EEG_clean→EEG`, `EOG_clean→EOG`, `EMG_clean→EMG`, `EMG_ENV_clean→EMG_ENV`,
  `LEG_L_clean→LEG_L`, `LEG_R_clean→LEG_R`; new channels are requested as `ECG_clean`, `PPG_clean`,
  `THX_clean`, `ABD_clean` and stored as `ECG`, `PPG`, `THX`, `ABD`.
- **v2 folder key** = `v2_dataset_key(dataset)` = `dataset.labels_cache_name` (= `LABELS_CACHE_NAME or
  CACHE_NAME or DATASET_NAME`): one folder per label source, because the folder holds the labels and the
  label-derived trim. Variants that share labels and signals but differ in their subject subset (HSP
  site/group and cohort variants: instance `DATASET_NAME` differs, `CACHE_NAME` shared) share one folder;
  `index.json` then carries `"variants": {<DATASET_NAME>: {"subjects": [...], "splits": {...}}}` and the
  reader selects the instance's variant (default variant = the folder key itself). Annotation variants
  (`LABELS_CACHE_NAME`, e.g. `hsp_challenge_caisr`) get their own folder.
- v1 NIGHT key (T1, `BaseDataset.clean_night_cache_name` = `CACHE_NAME or DATASET_NAME`) is only for the
  v1 clean-night cache.
- Alias datasets of downstream projects that only override the `cache_name` property (cardioresp
  `*_wear`): same label source → same v2 folder. **`*_wearwin` is excluded**: it shifts the time origin of
  signal and labels (reported by T1, unverified), so it is not an alias of the base dataset for v2.
- Only the pipe `702cb90947921189` is converted from v1. `edaae228bc3dfefb` (DCSM EMG resampled to 200 Hz)
  and `096054b7d626624c` (DCSM/DREAMS experiment, 88 nights) are experiments and are not converted.
- **Converter window**: the v1→v2 converter slices with the stored `diagnostics.window_s` of the v1
  `NIGHT_<tag>` meta, never a recomputed window (labels were revised after some caches were built:
  `labels.old` holds 2,848 old label files). It also recomputes `_night_window` when the raw is present; if
  the two differ by more than one epoch at either end the subject gets `"window_stale": true` and is
  listed in the conversion report (rebuilt in the final phase). Labels are stored at the current revision
  sliced to the stored window.
- **Splits on append**: appending subjects recomputes `splits` from the dataset class over the full new
  listing and writes them; the conversion report lists subjects that changed split. Comparisons v1/v2
  are made after removing excluded subjects from both sides.

## 6. Writer

1. Plan pass (cheap): per subject, window, `n_epochs` and the fs of each channel (from the v1 meta or the
   header), so every offset is known up front.
2. Preallocate each shard with `np.lib.format.open_memmap` (temporary name) and let workers (one per
   subject, parallel) write their disjoint slices directly; no per-subject temporaries, no 2x transient
   disk, no file-count spike. A subject that fails is marked `excluded: failed:<msg>`; its slice stays
   zero and is never referenced.
3. Finalize (single process): flush, atomic rename of the shards, write `index.json` and
   `MANIFEST.sha256` atomically.
4. Append: plan and write new `.<NNN>` shards for the new subjects only, rewrite `index.json`
   (subjects appended in canonical order of the new listing; existing offsets unchanged).
5. Before writing, check free space and files against the caller's limits; refuse when the estimate
   (`n_epochs × fs × 30 × 2 bytes` summed) exceeds them.
6. Events are written for every subject, also when the list is empty (audit Q7).

## 7. Reader and public API

```python
from physioex.data.cache_v2 import open_cache, load_night, CacheOnlyError
c = open_cache(dataset="wsc_visit1", profile="clean", root=None)  # root default $PHYSIOEX_CACHE_DIR
c.subjects            # kept subject ids, canonical order
c.splits(fold)        # (train, valid, test) from index
x, fs = c.signal(subject, "EEG")       # memmap (n_epochs, fs*30) float16, read-only, zero-copy
y = c.labels(subject)                   # int8 (n_epochs,)
ev = c.events(subject)                  # list of dicts, times relative to the window start
load_night(dataset, subject, channel, profile="clean")  # convenience
resample_night(x, fs_in, fs_out)        # whole-night or overlapping windows; wraps cleaning.night.resample
```

- Cache-only mode: `BaseDataset(..., cache_only=True)` or `PHYSIOEX_CACHE_ONLY=1` or CLI `--cache_only`.
  The dataset reads subjects, splits, headers, labels, events and signals only from `index.json` and the
  shards; any access to the raw raises `CacheOnlyError` naming the dataset, subject and missing item
  (header, labels at the current revision, channel, profile).
- Handles: one memmap per shard file per process, opened lazily, reopened after fork (no LRU needed).
- v1 stays readable; when both exist, v1 stays the default unless cache_only is set.

## 8. Fixes outside `cache_v2/`

- NIGHT meta key: `DATASET_NAME` vs `cache_name` mismatch in `_clean_night` (`base.py`), so that `_wear`
  and other aliases find their clean night.
- dtype in the pipeline: v2 writes float16 always; v1 keeps `recommended_dtype()` (unchanged behaviour).
- `base.py:658`: empty events are cached (also in v1).
- Datasets missing from `feat/clean-all`: LeuvenSleepEpilepsyChildren reader (`feat/lsec-dataset`
  `c5c250a`) is merged into `cache-v2`.

## 9. Clean-channel coverage in v1 (nights with the channel; P0 manifests, 19.12.2026)

| dataset | EEG | EOG | EMG | EMG_ENV | LEG_L | LEG_R |
|---|---|---|---|---|---|---|
| abc baseline / m09 / m18 | 49 / 43 / 40 | same | same | same | – | – |
| alzheimers ad / hc | 37 / 32 | same | same | same | – | 27 / 9 |
| ccshs | 504 | 504 | 504 | 504 | 481 | 481 |
| cfs | 722 | 722 | 722 | 722 | – | – |
| chat baseline / followup / nonrandomized | 453 / 406 / 776 | same | 452 / 406 / 776 | same as EMG | – | – |
| dcsm | 255 | 255 | 255 | 255 | 255 | 255 |
| dreams | 18 | 18 | 18 | – | – | – |
| hmc | 151 | 151 | 151 | 151 | – | – |
| hpap | 241 | 241 | 233 | 233 | 227 | 227 |
| hsp_challenge / hsp_i0003 | 6453 / 8464 | same | 6405 / 8464 | same as EMG | – | – |
| lsec | 175 | 175 | 175 | 175 | 175 | 175 |
| mass_ss01 … ss05 | 53 / 19 / 62 / 40 / 26 | same | same | same | ss01: 53 | ss01: 53 |
| mesa | 2056 | 2056 | 2056 | 2056 | 2056 | – |
| mnc cnc / dhc / ssc | 78 / 83 / 768 | same | 78 / 82 / 768 | same as EMG | – | – |
| mros | 2895 | 2895 | 2895 | 2895 | 2895 | 2895 |
| parkinsons nap hoa / pd, night hoa / pd | 34 / 37 / 40 / 46 | same | same | same | – | – |
| pats baseline / followup | 497 / 232 | same | same | same | – | – |
| shhs_visit1 / visit2 | 5793 / 2651 | same | same | same | – | – |
| sleepedf | 153 | 153 | – | 153 | – | – |
| wsc_visit1 / visit2 | 1122 / 757 | same | 1121 / 756 | same as EMG | 1122 / 757 | – |

Missing clean caches (built in the final rebuild phase, not in this plan): STAGES, RASP, the remaining
PATS/CHAT parts, MNC DHC mains check, 12 failed nights (8 PATS, 4 HSP). Cardiorespiratory coverage is
produced by T3/T7 on the validation datasets and by the final rebuild elsewhere.

## 10. Acceptance (validation datasets: HMC, DCSM, WSC subset with both EMG rates, MASS read-only)

1. v1 vs v2 with and without raw: same subjects and order, same `get_splits` folds 0–4, labels equal inside
   the window, 200 random samples bit-identical inside the window, events realigned, metadata equal.
2. Trim: first and last sleep epoch lie 60 epochs from the stored bounds (or at the recording edge, or at
   the lights markers); no stored epoch lies outside `window_s` by more than one epoch.
3. Cache-only negatives: missing header, stale labels revision, missing channel, missing profile →
   `CacheOnlyError` naming the item.
4. Zoo: `lstm-gru` and `tf-tf` (MASS, branch `39-zoo` code through a temporary adapter outside physioex)
   give the same test κ on v1 and v2.
5. Cardioresp: an ECG and a PPG sleep-staging checkpoint (wav2sleep-style U-Net experts) on MESA test, fed through a runtime
   wav2sleep adapter from the v2 clean channels, within 0.01 κ of the same checkpoint on the wav2sleep cache.
6. Mixed EMG rate (WSC): same samples and same zoo `offset_db` as v1 for 100 Hz and 200 Hz nights.
7. < 50 files per dataset; DataLoader throughput ≥ v1.
8. Saturated fraction ≤ 1e-4 per new modality with the chosen clip.

## 11. Accepted implementation notes (T2, 19.12.2026)

- Entry point: `python -m physioex.data.cache_v2.build` (physioex has no console script).
- Append rewrites `labels.i8.npy` and `events.jsonl` atomically with the old content as prefix (no shards
  for them); `events.jsonl` lines are `{"id": ..., "events": [...]}` with original times.
- `header` stores the full `EDFHeader.to_dict()` (superset of §4).
- Extra `absent` reasons: `not_produced`, `flat_night`. A subject whose signal is shorter than its
  planned window becomes `excluded: failed:<msg>`, never padded. Subjects dropped by the dataset
  constructor do not appear.
- Window rule: when arrays come from the v1 NIGHT cache the index window is the stored
  `diagnostics.window_s`; `window_stale` is only a flag. From raw, the current `_night_window`.
- `events_source`: `null` = class has no event reader, `true` = source existed, `false` = missing.
  The existence test uses `label_path` and is wrong for WSC `.sco` and MASS extra event files: a
  per-dataset hook is needed before the final rebuild.
- Variant builds into an existing folder need `append=True`; `*_wearwin` is refused.
- Workers use `forkserver` by default (`--start-method`). Validation: HMC 151 nights from v1 nights
  bit-equal (604 channel-nights); DCSM 10 nights with 1499-1645 epochs trimmed, from raw, bit-equal for all
  6 brain channels.

- Absent cardiorespiratory channels may leave unused zero rows in a shard (preallocation); they are never referenced by the index.
