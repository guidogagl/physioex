# Changelog

All notable changes to PhysioEx are documented here. Versions follow the
`physioex.__version__` string (read dynamically by the build) and the `v*` git tags
that publish to PyPI.

## [2.2.3] - 2026-12-23

### Added

- `LeuvenSleepEpilepsyChildrenDataset.CLEAN_MONTAGE` (C4-A1, LOC-ROC, EMG Chin, legs EMG Li/Re or
  TIB. L/R, 50 Hz) and `STAGESDataset.CLEAN_MONTAGE` (every site's label family, 60 Hz). Without a
  recipe both datasets built ECG-only cache v2 keys. Coverage on the real headers: LSEC 175/175 nights,
  STAGES 1738/1743 (the rest have no central EEG or a bipolar-only montage).
- STAGES `CHANNEL_PREFERENCES` for PPG (`Pleth`), THX (`Effort_THO`, `Chest`) and ABD (`Effort_ABD`,
  `Abd`, `Abdomen`), read by the cardiorespiratory clean channels.

### Fixed

- `cache_v2` plan: a night with no resolved channel is excluded `no_signal` instead of being kept with
  no channels; a kept night with no EEG/EOG/EMG although they were requested records
  `brain_absent: "no_montage_match"` (spec §5.5).

## [2.2.2] - 2026-12-21

### Fixed

- `cache_v2` conversion from v1 (`python -m physioex.data.cache_v2.convert`) now writes the same
  contract-C4 provenance as a build: `flat_rule` and `channel_spec`. Before, a converted index had
  neither, so `check_cache_compat` refused it as a pre-2.2 cache. The channel spec is computed by
  the reindex path at report time, for both the single-process and the staged write; a failure is
  logged and recorded as `channel_spec_error` in the conversion report.
- `channel_spec`: an opaque cardio recipe (a converter's custom cardio hook, recorded as
  `"custom-hook"`) is hashed as-is instead of raising.

## [2.2.1] - 2026-12-21

### Fixed

- `physioex.explain` LRP failed on any model with BatchNorm under torch >= 2.11
  (`ValueError: batch_norm eps must be positive, but got 0.0`). zennit's `SequentialMergeBatchNorm`
  zeroes the merged BatchNorm's `eps`; physioex now merges with a subclass that leaves `eps = 1e-30`,
  so the merged layer is still an exact identity (`physioex.explain.lrp.canonizers.merge_batchnorm_canonizer`).

## [2.2.0] - 2026-12-21

physioex owns the signal, model packages own the models: physioex 2.2 defines the contracts through
which packages such as the physioex model zoo (`physioex_zoo`) plug in, and stops shipping models of
its own. physioex never imports a model package.

### Added
- C2 `physioex.models.protocol`: `InputSpec` (channels, rate per channel, epoch length, sequence length,
  `offset_db` / `lengths` needs, cache profile, dtype) and the `SleepStager` protocol
  (`input_spec`, `n_classes`, `stage(batch) -> (B, L, n_classes)`).
- C3 plugins: entry point group `physioex.models` (`physioex.models.registry`, `ModelEntry`);
  `load_from_pretrained("<plugin>/<model>")` or a bare name offered by one plugin goes to the plugin,
  anything else to the `4rooms/physioex` path, unchanged; `list_pretrained()` lists plugin models.
  Entry point group `physioex.lrp_adapters`, loaded lazily by `physioex.explain.lrp`.
- C4 `physioex.models.checkpoint`: `ModelConfig` (JSON), `check_cache_compat` (per input channel),
  `CacheCompatError`, `CacheNotIndexedError`. Cache v2 `provenance.channel_spec`: per-channel recipe
  hash (`docs/CACHE_V2_SPEC.md` §4.1) written by the writer; `python -m physioex.data.cache_v2.reindex
  --root <profile>` adds it to existing indexes without touching the shards.
- C5 `physioex.train.recipe` (`Recipe` protocol, `DefaultRecipe`) and `physioex.train.engine`
  (`fit`, `TrainResult`, `evaluate_recipe`); `Trainer.fit`. Step validation with `patience` /
  `min_vals`, selection by loss, kappa or a callable, per-step LR schedule, non-finite gradient skip,
  wall-clock budget, suspend to `last.pt` and exact resume (RNG state and data position), budget in
  recipe units (for example labelled epochs), voting evaluation of recipe variants.
  `Trainer.train(..., recipe=...)` uses the engine; without a recipe or engine arguments it is the 2.1
  loop, unchanged. `multidevicetrainer.Trainer` runs recipes on one device.
- Documentation: Models page, "Bring your own model" tutorial.

- Cache v2 profile `eeg_multi` (`v2/<key>/eeg_multi/`, `docs/CACHE_V2_SPEC.md` §4.2): every EEG
  derivation of the recording under its 10-20 name (`C4-M1`), raw µV at native rate capped at 256 Hz
  (`resample_night` above it), with the subjects, windows, labels and splits of the `clean` profile of
  the same key. Built per dataset with `python -m physioex.data.cache_v2.build --profile eeg_multi`;
  `--dry-run` prints the size estimate. Provenance has a profile spec hash and a `channel_spec` hash
  per derivation. The derivation table moved from `physioex.models.foundation_datasets` to
  `physioex.data.cache_v2.profiles.eeg_multi_channels` (same names: `DATASET_CONFIGS`,
  `DatasetConfig`, `get_dataset_config`, `available_dataset_configs`).

### Changed
- `physioex.data.cache_v2.resample_night` is the canonical model-input resampler and now matches the
  v1 resampler the model zoo was trained with bit for bit: `resample_poly` in float32 with ratio
  `Fraction(fs_out / fs_in).limit_denominator(4096)` (was `limit_denominator(1000)` in float64, which
  differed on non-integer rates such as 1023.5 or 256.016 Hz). The cleaner's own resampler is unchanged.
- Cache v2 flat-channel rule for cardiorespiratory channels (ECG, PPG, THX, ABD) no longer depends on the
  header's physical range. A channel is flat when its per-epoch std is below 0.5 recorder steps (step from
  the EDF header, physical/digital range; median gap as fallback), and a content gate marks belts with a
  breathing-band share below 0.2 and PPG with a pulse prominence below 2 as flat. Before, belts recorded
  with a ±32768 µV header range (WSC) were dropped as flat while breathing. The rule is recorded in
  `provenance.flat_rule` (`lsb-0.5-header+content-resp0.2-pulse2`); an index without the field was built
  with the old absolute threshold (`FLAT_STD = 1e-3`). It is not part of any spec hash, so appends are not
  refused. The rebuilt WSC visits 1-4 recover 1071 belt nights and drop 20 dead ones; their EEG, EOG and
  EMG are byte-identical to the previous build.

### Deprecated
- The eight staging classes behind the `4rooms/physioex` entries (`TinySleepNet`, `TsinalisCNN`,
  `SeqSleepNet`, `SleepTransformer`, `ProtoSleepNet`, `Chambon2018Net`, `CoReSleep`, `LSeqSleepNet`):
  unchanged and frozen for 2.x, `DeprecationWarning` on instantiation (not on import).

### Removed (third-party models; last in 2.1.0)
- `physioex.models.wav2sleep` (`Wav2Sleep`), `physioex.models.sleepppgnet` (`SleepPPGNet`),
  `physioex.models.jones_ecg` (`JonesECGNet`), `THIRD_PARTY_PRETRAINED` and its loaders,
  `physioex.data.steps.JonesECGPreprocess` and the `jones_ecg` preset, `examples/pretrained/*`.
  `load_from_pretrained` of their names raises `ModelRemovedError` naming 2.1.0 and the tutorial (unless
  a plugin provides the name). The `wav2sleep` and `sleepppgnet` presets and the published splits stay.

### Removed (moved to research repos; last in 2.1.0)
- `physioex.models.{msae, msae_vq, msvq, qformer_stager, vq_lexicon, vq_explain, recon_eval,
  recon_eval_modality, latent_probe, noninferiority, stager_explain, sleep_tokenizer}`,
  `physioex.train.bin.{msvq, domain_shift_report, vq_arousal_lexicon, vq_event_codes,
  vq_event_fidelity, vq_event_finalize, vq_event_lexicon, vq_event_lexicon2, vq_event_nonlinear,
  vq_event_readout, vq_explain_n2, vq_explain_run}` and their tests.

### Removed (foundation encoders, moved to physioex-zoo; last in 2.1.0)
- `physioex.models.{cbramod, bendr, labram, biot, sleepfm, tfc, reve, sjepa, neurolm}`
  (`CBraModEncoder`, `BENDREncoder`, `LaBraMEncoder`, `BIOTEncoder`, `SleepFMEncoder`, `TFCEncoder`,
  `REVEEncoder`, `SJEEncoder`, `NeuroLMEncoder`), `physioex.models.foundation_{base, channel_mapping,
  checkpoints, preproc}` (`FoundationEncoder` and helpers), their tests and `examples/foundation/*`.
  They live in physioex-zoo as `physioex_zoo.foundation` (same class names; weights loaded from their
  original sources): <https://xmai-lab.github.io/physioex-model-zoo/foundation.html>. The old names,
  as `from physioex.models import CBraModEncoder` or `import physioex.models.cbramod`, raise
  `ModelRemovedError` with that pointer. Their input stays in physioex: the cache v2 profile
  `eeg_multi`.
- `physioex.models.foundation_datasets`: importing it raises `ModelRemovedError` pointing to
  `physioex.data.cache_v2.profiles.eeg_multi_channels`.
- The `foundation` extra (`transformers`), which only the REVE encoder needed, and the core
  dependency `einops`, which no physioex module imports any more. The foundation-model presets
  (`biot`, `bendr`, `cbramod`, ...) stay: they are signal-level pipelines.
- `examples/analyze_csd_concepts/` and `examples/explain/conceptualspectraldecomposition/`: both ran CSD
  on `CBraModEncoder`, and physioex does not import the zoo, not even in examples. They will be
  re-hosted in the physioex-zoo documentation. `physioex.explain.foundational` (CSD, specificity
  strategies, sleep bands) stays: it works on any encoder and imports no foundation model.

### Cache v2, datasets and fixes

#### Added
- `RASPDataset(site=...)` (`rasp`): NSRR Retrospective Analysis of Sleep in Pediatric populations, the three
  sites with a hypnogram as separate units (`site="nih" | "bch" | "nyu"` -> `rasp_nih`, `rasp_bch`,
  `rasp_nyu`). Metadata from the dataset CSV (rows joined on the EDF stem with the known spelling
  differences removed); NIH splits keep all nights of a child together. Stage rows from the Luna `.annot`
  files in elapsed seconds (`NR`, `?`, `N_A` unscored, off-grid rows dropped); the stage grid phase is
  measured per night so the signal is not shifted. The 90 NIH EEG-only recordings are listed only with
  `eeg_only=True` (C4 or C3 as recorded, F7-F8 as horizontal EOG stand-in, clean level `poor`). Two
  recordings excluded by default (a 0.9 h recording, a night scored Wake / N3 only). Channels that are flat
  or pinned at the digital rails all night are dead, so the first live candidate wins (BCH PPG: `PWAVE`).
  Foundation-model configs `rasp_<site>`.
- `physioex.data.readers.edf.GapAwareEdfReader` / `open_edf` / `edf_is_discontinuous`: EDF+D files read with
  every data record at its own onset (gaps as zeros, `gaps_sec`), a pyedflib-compatible reader; equal to
  pyedflib on contiguous files. `flat_channel_labels`: signals flat (or at the digital rails) in most of 12
  one-minute windows. `probe_edf_header(opener=...)` and `NightCleaner.read/clean_edf(opener=...)` take the
  dataset's reader.
- `BasePhysioDataset._open_edf(spec)`: one hook for every EDF read of a dataset (header, raw channels,
  clean inputs, cardiorespiratory channels); default unchanged (`pyedflib` on `edf_open_path`).
- `physioex.data.readers.annotations.parse_luna_annot_seconds` / `luna_annot_stage_phase` /
  `LUNA_ANNOT_SECONDS_STAGE_MAP`: Luna `.annot` stage rows with onsets in seconds from the recording start,
  placed on a 30 s grid with a measured phase.
- `CHATDataset(visit=...)`: NSRR Childhood Adenotonsillectomy Trial, one unit per session group
  (`visit="baseline" | "followup" | "nonrandomized"` -> `chat_baseline`, `chat_followup`,
  `chat_nonrandomized`; `visit=None` reads all three). Reads the per-group `edfs/<group>/` layout of the
  NSRR distribution (a flat `edfs/` still works). Metadata keyed by session: harmonized CSV row of the visit
  (`vnum` 3 / 10), arm, cluster and PSG quality grades from the visit's dataset CSV, `age_nr` and AHI for the
  non-randomized group. AASM derivations (EEG C3-M2, EOG E1-M2, chin Lchin-Rchin) plus ECG1 (with it the
  pretrained wav2sleep reproduces its paper kappa; ECG1-ECG2 on request), pleth, ABD and chest belts; strict stage parser (`LABELS_REVISION = 1`); four recordings excluded by default
  (two scored wake/N2 only, two flat for most of the night). Foundation-model configs `chat_<visit>`.
- `physioex.data.readers.edf.edf_open_path`: also repairs signals whose physical minimum equals the
  maximum (dead channels in about 340 CHAT EDFs, which pyedflib refuses): the copy sets them to -1/1, the
  other signals are untouched. `probe_edf_header` lists them in the new `EDFHeader.dead_channels` and
  leaves them out of `available_channels`, so channel resolution skips them; cached headers without the
  field are probed again.
- `PATSDataset` (`pats`): NSRR Pediatric Adenotonsillectomy Trial for Snoring, one unit per visit
  (`visit="baseline" | "followup"` -> `pats_baseline`, `pats_followup`); metadata from the harmonized CSV
  row of the visit's PSG timepoint plus site and randomized arm; foundation-model configs `pats_<visit>`.
  Baseline age comes from timepoint 1 (`age_timepoint`, the screening row has none); reading-centre quality
  grades and scoring-reliability flags of each PSG are in the subject metadata. Stages only: the `.annot`
  events are not read yet. Paediatric EEG is about 2x adult amplitude: adult-trained spectrogram models
  without per-night normalisation score low zero-shot (SeqSleepNet kappa 0.23/0.32).
- `physioex.data.readers.annotations.parse_luna_annot` / `LUNA_ANNOT_STAGE_MAP`: Luna `.annot` stage rows
  with clock-time onsets (midnight wrap), unknown classes raise.
- `MNCDataset` (`mnc`): NSRR Mignot narcolepsy collection, the three cohorts with a hypnogram, one unit per
  cohort (`cohort="ssc" | "cnc" | "dhc"` -> `mnc_ssc`, `mnc_cnc`, `mnc_dhc`); metadata from
  `cohorts_deid.xlsx` (diagnosis, CSF hypocretin-1, DQB1*06:02, Stephansen 2018 flags) and the named split
  `stephansen2018`; foundation-model configs `mnc_<cohort>`.
- `physioex.data.readers.edf.edf_open_path`: EDFs whose header start time pyedflib rejects (e.g. `NA`) are
  read through a repaired copy under `$PHYSIOEX_CACHE_DIR/edf_repaired/`; the raw file is not modified.
- `MNCDataset(ssc_label_shift="auto")`: SSC hypnograms are one epoch early when the EDF duration is not a
  whole number of 30 s epochs (651 of 772 nights); their labels move one epoch later. `"none"` keeps the
  published labels (unit `mnc_ssc_unshifted`).
- `physioex.data.readers.annotations.parse_luna_xml` / `LUNA_STAGE_MAP`: strict Luna hypnogram XML parser.
- `ABCDataset` (`abc`): NSRR Apnea, Bariatric surgery, and CPAP study, one unit per visit
  (`visit="baseline" | "month09" | "month18"` -> `abc_baseline`, `abc_month09`, `abc_month18`), AASM
  derivations (EEG C3-M2, EOG E1-M2, chin EMG pair), ECG/PPG/ABD/THX preferences; foundation-model configs
  `abc_<visit>` and `cfs`.
- `CFSDataset(eeg_selection="quality")`: per recording, the central EEG electrode with the better NSRR
  technician grade (`queeg1`/`queeg2`) first. Default `"fixed"` (C3-M2).
- `BasePhysioDataset._channel_preferences_for(spec)`: per-recording channel preferences hook (default: the
  class `CHANNEL_PREFERENCES`).
- `physioex.data.datasets._nsrr.parse_nsrr_stages_strict`: the strict NSRR stage parser (unknown stage
  concepts raise, length from the recording duration), shared by CCSHS, CFS and ABC.
- `scripts/validate_dataset_port.py`: zero-shot `seqsleepnet-phan` check of a ported dataset.

#### Changed
- NSRR readers open the EDF header through `edf_open_path` when reading the recording start and duration;
  `_read_csv_rows` and `_int_key` moved from `pats.py` to `_nsrr.py`.
- `CFSDataset` default EOG and EMG are the AASM derivations LOC-M2 and EMG1-EMG2 (they were the single
  electrodes LOC and EMG1, still available by name).

#### Fixed
- `CFSDataset` on the NSRR 0.7.0 distribution: the metadata CSV is now found
  (`cfs-visit5-harmonized-dataset-*.csv`; the old name still matches), EEG resolves to C3-M2 / C4-M1
  (it raised `ChannelNotAvailableError`: the EDFs have no `EEG` channel), labels use the strict parser
  (`LABELS_REVISION = 2`), and the 8 recordings scored sleep/wake only are excluded by default.

## 2.1.0 — 2026-12-06

### Added
- `physioex.viz.night_browser`: a whole night as one offline interactive HTML file (plotly, embedded, no CDN):
  signals as min/max envelope pyramids swapped on zoom, hypnograms, hypnodensity, events and own-epoch relevance
  on one time axis, size-budgeted (about 10 MB for 8 h x 6 channels at 256 Hz), with click-through to per-epoch
  PNG pages (`interactive.export_epoch_pages`). `physioex.viz.night_app`: the same view served live at full
  resolution with plotly-resampler and Dash on 127.0.0.1.
- New optional extras `physioex[viz-interactive]` (plotly) and `physioex[viz-live]` (plus plotly-resampler).
- `BasePhysioDataset.read_raw(subject, channels=None)`: one subject's channels as stored (native rate, physical unit,
  no pipeline or cache), as `RawChannel` objects keyed by physical name.
- `physioex.metrics.sleep_stats`: TIB, TST, SPT, WASO, final wake, SOL, REM latency, SE, SME and stage minutes and
  percentages, with lights-off/on windows and written definitions (equal to YASA's except REM latency, counted from
  sleep onset as in the AASM manual).
- `physioex.viz`: `raw_night` (a night from the raw recording), `to_mne` (MNE `RawArray` with stages and events as
  annotations), `plot_bland_altman` (Menghini et al. 2021: bootstrap CIs, proportional bias, heteroscedasticity),
  `plot_transitions`, `plot_psd_by_stage`. Hypnograms are read as AASM 5-class unless `n_classes=4` is given.
- New optional extra `physioex[mne]`; `physioex[datasets]` now points to it.
- `physioex.viz` (provisional API): headless matplotlib plots of signals, predictions and attributions.
  `plot_signals` / `plot_epoch` (clinical page: modality row order, negative-up EEG/EOG, adult and pediatric
  sensitivities, display filters, event spans, missing-channel rows), `plot_spectrogram` (multitaper),
  `plot_hypnogram` (W, REM, N1, N2, N3; unscored as gaps; disagreement with a reference shaded), `plot_hypnodensity`,
  `plot_night` (all of them on one time axis), `plot_attribution_epoch` (target epoch framed, context faded, signed
  relevance centred at 0), `plot_attribution_night` (own-epoch Σ|R| per channel or band under the hypnogram),
  band, time-frequency and method-comparison views. `night_from_item` turns a whole-night item into the input.
- `HSPChallengeDataset` (`"hsp_challenge"`): the HSP nights of the PhysioNet/Moody Challenge 2026 Kaggle release
  (S0001 MGH, I0002, I0006; 6,600 EDF nights). Health groups as in the Alzheimer/Parkinson adapters: `group="CI"` /
  `"NCI"` from `Cognitive_Impairment`, plus `site`, `annotations="expert"|"caisr"` and `min_duration_hours`. Stages,
  arousals, respiratory and limb events are read from the annotation EDFs with the codes of the Challenge page.
- `HSPPediatricDataset` (`"hsp_i0003"`): HSP site I0003 (pediatric clinical PSG), read in place from per-night zips
  holding the BIDS session and a Zarr v3 store (new optional extra `physioex[hsp]` = `zarr>=3`). Labels and events
  are placed on the acquisition-clock stamps of `sleepstage.csv` / `eventannotations.csv`. Filters: `min_duration_hours`,
  `min_scored_fraction` (default 0.5: drops nights whose stage file stops early or is mostly unscored) and `age_range`
  (the site also holds adult visits). `cohort="pediatric"|"adult"` (AgeAtVisit < / >= 18) selects one age cohort
  (`hsp_i0003_pediatric` / `hsp_i0003_adult`); every night carries `external_meta["cohort"]`.
- `HSPChallengeDataset(min_followup_years=...)`: keeps NCI nights only with enough follow-up after the PSG (off by
  default). Both HSP adapters record the zero-filled channels of each night in `external_meta["missing_channels"]`.
- Both HSP adapters split 70/15/15 by patient over the whole cohort, so a patient never spans two splits and keeps
  its split under any filter.

### Changed (review of the unreleased `physioex.viz`, 11 hands-on critics)
- `read_raw` reports the unit it returns (µV after scaling), not the header unit; `channel_info["unit"]` likewise.
- `sleep_stats`: with `persistent_min`, TST and SME count sleep from the persistent onset (SME could exceed 100 %);
  NaN epochs are unscored; SE is NaN when nothing is scored; warnings for lights times off the epoch grid and for a
  missing persistent onset.
- `to_mne`: non-finite samples become 0 with `BAD_nonfinite` annotations (inf corrupted the FIF), non-voltage
  channels are `misc`, `meas_date` comes from the start time, annotations past the end are dropped with a warning.
- `bland_altman_stats` / `plot_bland_altman`: t-based CIs by default (`ci="boot"` keeps the bootstrap, which covered
  77 % at n=10), regression-based limits of agreement under proportional bias, warnings for dropped pairs and n < 20.
- Labels are validated everywhere (codes outside `[-1, n_classes)`, length against the reference, `(N, C)` arrays
  passed as a hypnogram); NaN probabilities no longer break `plot_night`.
- Colour-blind-safe stage palette (W yellow, REM vermilion, N1/N2/N3 blues, distinct grey levels); events coloured by
  concept and drawn with their true duration on every row of their modality.
- `plot_signals`: SpO2 range 50–100 % with a clip marker, per-night gain for autoscaled channels (an apnea stays
  flat), calibration bars on their row, `xaxis=`, `figsize=`, `stage_labels=`.
- Spectrograms: windows with missing data are blank (not −300 dB), the image covers the whole recording, `clim=`;
  `plot_psd_by_stage` skips missing epochs and gains `band="iqr"|"ci"` and `log_f`.
- Attributions: night view `norm="share"` with an epoch-total ribbon and hatched missing rows; epoch view averages
  signed relevance over 0.5-s blocks; method comparison by rank (NaN-safe) with block-mean Spearman ρ; time-frequency
  pixels centred on their bins; colour bars marked "clipped at p99".
- `night_browser`: real samples for views of about 30 s (`raw_mb`), y range re-fitted on zoom ("y: fixed" button),
  last epoch drawn to the end, keyboard paging, a cursor across all rows, `xaxis="clock"`, budget warnings.
- `night_app` draws the same rows as `night_browser` (hypnodensity, events, relevance, filters, negative-up) and shows
  raw samples up to `n_shown` points per view (default 8000).
- New `viz.paper(width_mm, font_pt)` for journal-size figures, `viz.show()` for notebooks, `plot_transitions(exclude_self=)`.

### Documentation
- wav2sleep: the public Hugging Face checkpoint is a later version than the paper's model (receptive field of about 2 h
  instead of 10 h, about 1 % lower on the original test sets; confirmed by the authors in joncarter1/wav2sleep#2), and
  Table 6 is a mean over three seeds. Noted in the model page, the example README and `paper_metrics.json`.
- README: table of the cardiorespiratory models (inputs, `load_from_pretrained` names, weight sources, licenses) and a
  whole-night quick start.
- README rewritten in one style (overview, installation, quickstart, model and dataset tables, citation, license); the
  dataset descriptions moved to the Data page of the documentation.

## 2.0.7 — 2026-11-27

### Fixed
- `explain.posthoc`: `IDFTLayer` and `ISTFTLayer` now differentiate through native `torch.fft.irfft`/`ifft` and
  `torch.istft` autograd. The previous custom backward (`_IDFTObserveFn`, `_ISTFTObserveFn`) returned the plain
  `rfft`/`fft`/`stft` of the gradient, which is not the adjoint of the inverse transform: it omitted the `1/n`
  normalisation, the 2x weight of the interior onesided bins and the overlap-add window envelope. Gradients are now
  exact (`torch.autograd.gradcheck`), and Integrated Gradients in the DFT/STFT domain satisfies completeness, as in
  the virtual inspection layers of Vielhaben et al. (2024). Contributed by Chen-Yang Su (#28).

### Changed
- **Behaviour change.** Attributions of all DFT/STFT gradient explainers (`DFTSaliency`, `DFTInputXGradient`,
  `DFTIntegratedGradients`, `STFTSaliency`, `STFTInputXGradient`, `STFTIntegratedGradients` and the expected-gradients
  variants) differ from versions <= 2.0.6: by a global scale, by the relative weight of the DC/Nyquist bins against the
  interior bins and, for the STFT, at the signal edges where the window envelope is not constant. Results computed
  with <= 2.0.6 are not comparable with 2.0.7.

## 2.0.6 — 2026-11-22

### Added
- **Cardiorespiratory sleep staging.** Three published whole-night models, re-implemented in `physioex.models` with their
  weights downloaded from the original sources by `load_from_pretrained`: `Wav2Sleep` (Carter & Tarassenko, 2024;
  `wav2sleep`, `wav2sleep-eog`, MIT), `JonesECGNet` (Jones, Itti & Sheth, 2024; `jones-ecg` and six variants, AGPL-3.0) and
  `SleepPPGNet` (Kotzen et al., 2023; `sleepppgnet-replica`, third-party replica weights, non-commercial). Each exposes
  `predict_night(signals, metadata)`. Documentation pages under User Guide → Model architectures.
- Preprocessing presets `wav2sleep`, `sleepppgnet` and `jones_ecg`, with the new steps `InterpResample`, `FixedLength`,
  `PhysicalScale`, `ChebyshevLowpass`, `FFTResample`, `Clip`, `ZScore` and `JonesECGPreprocess` (port of the authors'
  MATLAB ECG pipeline).
- Datasets `cfs` and `chat` (NSRR); `PPG` as its own modality; ECG/PPG/ABD/THX channel preferences for the NSRR datasets;
  a `visit` argument for `mros`; `subject_metadata()` (age, sex, recording start) for NSRR datasets and WSC.
- `label_transform="aasm4"` (W, Light, Deep, REM) and the published splits `get_splits(split="wav2sleep" |
  "wav2sleep-census" | "sleepppgnet-replica")`.
- `physioex.train.replication` (`iter_nights`, `align`, `evaluate`, `check`, `has_scoring_issues`, paper-metric files) and
  per-recording / pooled kappa in `physioex.train.metrics`; `examples/pretrained/{wav2sleep,jones-ecg,sleepppgnet}/verify.py`
  compare each model with its paper.

## 2.0.5 — 2026-10-28

### Added
- **Pretrained ProtoSleepNet and ProtoSleepTransformer** (multi-dataset, 28 training sites) on the Hub as `protosleepnet-gagliardi` and
  `protosleeptransformer-gagliardi` in `4rooms/physioex`. A documentation page lists their training data, recipe and per-site test
  performance (User Guide → Model architectures), and `examples/pretrained/protosleepnet/export_release.py` builds the Hub folder from a
  training checkpoint and its per-site evaluation without recomputing any metric.

### Changed
- `load_from_pretrained(..., verbose=True)` prints only the metric columns that `metrics.json` provides (and `n_subjects`) instead of
  `0.0000` for missing ones, and widens the first column for long site names.

### Fixed
- The ProtoSleepNet example and the README pointed to a model name and a private repository that external users cannot load.
- **MSVQ** (`physioex.models.msvq`): self-supervised encoder of clean EEG with three residual VQ dictionaries
  (context N, epoch E, 1 s patch P), trained together with a decoder that redraws the epoch spectrum (N, N+E) and
  each 1 s waveform (N+E+P). Training script `python -m physioex.train.bin.msvq` (`--no-vq`: continuous upper bound).
- **MSAE** (`physioex.models.msae`): continuous hierarchical autoencoder of clean EEG. N comes from the 40 neighbours,
  E is coded given N and P (1 s or 0.5 s tokens) given N and E. E and P pass an 8-bit channel. One SEANet decoder is
  called on the three prefixes, with one loss each. `tokens(x)` gives a `(B, 2 + T_p, 128)` sequence for downstream
  readers. Trained with `python -m physioex.train.bin.msvq --model msae`.
  - Losses: `--loss mse` (default, MSE + 0.1 x multi-resolution STFT) and `--loss band` (phase-exact MSE up to
    `--low-hz`, log band power per 1 s segment above `--pow-hz`, on a 1 s grid moved at random every step).
  - `--texture`: noise texture head. Band-passed white noise times an amplitude per token and band above `--pow-hz`,
    trained only by the band power loss. The deterministic wave keeps the MSE alone; `forward` returns `wave_det`,
    `texture` and `wave = wave_det + texture`.
  - Recommended on DCSM (30 epochs, 39 test nights): `--token-sec 0.5 --d-p 16 --texture --pow-hz 4.5 --band-weight 3
    --grad-clip 1`, i.e. 1088 numbers per epoch (8 bit: 5.5x). It gets wave R² 0.963 against 0.945 for a PCA with the
    same numbers, and band power over 5 s of 0.96-0.98 on 5-30 Hz (MSE alone: 0.62 on 17-30 Hz).
- **`physioex.models.latent_probe`**: downstream checks of MSAE latents. A linear staging probe gives Cohen's kappa
  per test night on [N; E], with log-PSD and PCA as references. A label-free spindle proxy (sigma bursts per second)
  is predicted from E, from E + P (linear and MLP) and from the reconstruction. Writes `probe.json`.
- `Trainer.train(..., grad_clip=...)`: clips the gradient norm before every optimiser step.
- **`physioex.models.recon_eval`**: reconstruction audit with R² per band (with phase and amplitude only), gain per
  prefix, latent bit rounding, and PCA / k-means baselines at equal budget. It writes `recon_eval.json` at the end of
  every MSVQ/MSAE run. The log band power is reported per 1 s segment, on the grid shifted by 0.5 s (`logpow_shift`)
  and per 5 s (`logpow5`). Per 1 s, even a random-phase signal with the true power per second reaches only
  R² 0.28-0.71. `--weights best|final` chooses the checkpoint.
- **`trim_mode="main_period"`** on every dataset: keeps the main sleep period (`_main_sleep_period`) and drops windows
  centred outside it. Meant for recordings with naps or long wake (DCSM).
- **`NanToZero`, `RobustScale`, `clean_pipelines()`** in `physioex.data.steps`. The specs match those of protosleepnet-v3,
  so the clean-channel caches written there are reused (same pipeline hash).

### Fixed
- The cache reads `float16` signals (clean-channel caches v2/v3).
- `physioex.train.bin.msvq` evaluates the best validation checkpoint, not the final weights. A run that diverged late
  had been scored on the diverged weights.

## 2.0.4 — 2026-10-16

Data-layer fixes found by an audit of what physioex reads against the raw files of every dataset. Label caches of
Sleep-EDF, WSC and Alzheimers are recomputed on first use (`LABELS_REVISION` 2, 2 and 3). Cached WSC events are not
versioned: delete `events/<subject>.json` of the 26 allscore nights whose events changed.

### Fixed
- **WSC `.allscore.txt`:** labels and events are anchored at `START RECORDING`. A `STAGE - NO STAGE` line timed before it
  moved the time origin back by hours and shifted every later label (45 of 743 files). Midnight is a backward jump of
  the clock, `PAUSED` to `RECORDING RESUMED` stretches are removed (the EDF has no samples there), and labels or events
  past the end of the EDF are dropped. A file without `START RECORDING` yields no labels, as before.
- **Sleep-EDF:** the hypnogram always runs to 24 h; its tail is cut at the end of the PSG instead of being paired with
  zero padding (in one night 614 epochs of `Wake`).
- **Alzheimers:** labels past the end of a truncated EDF are dropped.
- **MESA:** `*_Off` electrode-status flags (1 Hz) are classified `OTHER`, not EEG/EOG/EMG.

### Added
- **WSC events from `.sco.txt`** (the 1827 Gamma-system nights; only the 743 Twin-system `.allscore.txt` nights had
  events). Same event types as the allscore parser. `Scan # x2` counts samples at twice the EDF rate; a few files write
  the scan with two extra digits (the clock column is used) and 548 write the length ×100 with a negative sign.

## 2.0.3 — 2026-10-15

CCSHS dataset, opt-in utilities for multi-dataset training, and three data-layer fixes. STAGES and Alzheimers label
caches are recomputed on first use, and event counts per type change (see "`artifact` event type").

### Added — CCSHS dataset (`physioex.data.datasets.ccshs`)

`get_dataset("ccshs")`: Cleveland Children's Sleep and Health Study (NSRR `ccshs-trec`, 515 recordings). EEG
`(C3, A2)` / `(C4, A1)` and EOG `(LOC, ROC)` at 128 Hz, chin EMG at 256 Hz; stage 3 and 4 merged to N3,
Movement/unscored to -1, labels indexed by event onset, unknown stage vocabulary raises. Eleven recordings are
excluded by default (`CCSHSDataset.EXCLUDED_SUBJECTS`, `exclude_subjects=[]` keeps them): nine whose stage minutes
disagree with the NSRR summary table and two without a row in it. Metadata is read from
`datasets/ccshs-trec-dataset-*.csv` whatever its version. Tests in `tests/test_ccshs.py`.

### Added — site-balanced sampling (`physioex.data.sampling`)

`site_balanced_weights` / `make_site_sampler` (also exported from `physioex.data`): sampling weights that give every
site the same mass and, inside a site, every subject the same mass, for training on collections of datasets of very
different sizes with `MultiDataset`. Tests in `tests/test_sampling.py`.

### Added — opt-in channel-accuracy tracking during training (`ChannelMixer`)

`ChannelMixer.track_train_acc` and `acc_momentum` update the per-channel accuracy that drives the accuracy-weighted
modality dropout from the training step too (EMA of the clean per-channel logits). Off by default, so the released
models and existing training runs behave exactly as before. Tests in `tests/test_channel_acc_tracking.py`.

### Fixed — subjects without any requested channel (`BasePhysioDataset`)

A subject for which none of the requested channels can be resolved was returned as a block of zeros with the wrong
shape (`(L,)` instead of `(L, F, T)`), which made `dict_collate_fn` fail on any batch containing it. Its zeros now have
the per-epoch shape of the pipeline output, like the zero-filled channels of subjects that miss only some channels, and
a warning names the subject. Subjects are still never dropped.

### Fixed — stale cached labels (`BasePhysioDataset.LABELS_REVISION`)

Cached labels had no version, so after a fix of a label reader the old caches kept serving the wrong labels without any
warning. Datasets now declare `LABELS_REVISION` (default 1); the revision is stored with the cached labels and a cache
with a lower revision is recomputed (with a warning), or used with a warning when the source files are not available.
Caches without the key count as revision 1, so existing caches of unchanged readers stay valid. `STAGESDataset` and
`AlzheimersDataset` are at revision 2 (timestamp-based alignment of STAGES labels, onset-indexed Alzheimer labels):
caches written before those fixes are recomputed on first use. Cached EDF headers that predate the `start_sec` field
(STAGES labels are aligned to the EDF start time with it) are probed again, or used with a warning when the EDF is not
available.

### Changed — `artifact` event type

"SpO2 artifact" intervals (an unreliable oximeter signal, not a physiological event) were counted as `respiratory` by
the NSRR parser and as `desaturation` by the STAGES parser. They now have their own type `artifact`; the concept text is
unchanged. Event counts per type change accordingly, for example in CCSHS `respiratory` drops from 51 915 to 15 040
and `artifact` has 36 875.

## 2.0.2 — 2026-10-10

### Fixed — accuracy-weighted modality dropout (`physioex.models.protosleepnet`)

`ZeroEmbeddingDropout` now samples the channels to occlude with probability
proportional to their accuracy, `p_c = a_c / sum_j a_j`, so the channels the
model relies on most are dropped most often. This is the rule the released
ProtoSleepNet and ProtoSleepTransformer models were trained with; a later
refactoring had inverted the sampling weights to `1 - a_c`. When no accuracy
estimate is available yet the sampling is uniform. Unit tests in
`tests/test_modality_dropout.py`.

## 2.0.1 — 2026-09-13

### Added — Layer-wise Relevance Propagation (`physioex.explain.lrp`)

A conservation-based attribution family (Bach et al. 2015) covering the whole
model zoo. Install with the new optional extra `pip install "physioex[explain]"`
(Zennit only; no LXT dependency).

- **Two entry points**, both seeding the target neuron with its logit so that
  `Σ R ≈ f_c(x)`, both returning a per-sample `ConservationReport` with
  `return_report=True`:
  - `LRP` — Zennit composites for feed-forward / CNN models (Tsinalis,
    Chambon2018): ε on dense, γ on convolutions, **w²** on the first layer
    (unbounded EEG, not the pixel z-box), BatchNorm canonized; αβ / flat / z-box
    configurable via `physioex_composite`.
  - `ModelLRP` — whole-model LRP for recurrent, attention and transformer
    architectures (TinySleepNet, SeqSleepNet, L-SeqSleepNet, SleepTransformer,
    CoReSleep, ProtoSleepNet): **Arras signal-take** rule for LSTM/GRU at cell
    level (`LRPLSTM`/`LRPGRU`, drop-in subclasses with a bit-identical forward,
    `gate_rule="signal_take" | "uniform"`), **CP-LRP** for attention (value
    path, exact conservation; Ali et al. 2022), identity rule for
    LayerNorm/activations, proportional rule for residual sums, ε for linear
    leaves and PhysioEx's learnable filterbank, CP-LRP adapters for the softmax
    poolings (`AttentionPooling`, `AttentionLayer`, `ChannelMixer`).
- `prepare_model_for_lrp` rewrites a deep copy of the model; plain `+` residuals
  written in a model's own `forward` are redirected to the proportional rule at
  runtime (`patch_residuals`); `audit_lrp_coverage` / `strict=True` report any
  parametric leaf left on plain autograd; `register_lrp_adapter` adds custom
  blocks. Signed, dtype-safe stabiliser `z + ε·sign z` everywhere (fp16-safe).
- Docs: entry-point/rule matrix, how to read conservation and choose ε (ε must be
  scaled to the activations: measured on the pretrained SeqSleepNet, 1e-6 inflates
  relevance 2–3×, 1e-2 conserves), unsupported cases, and a literature note on
  LRP vs path-based attribution (Deep Taylor, Integrated Gradients,
  DeepLIFT/DeepSHAP). `physioex.explain.lrp` is in the API reference.
- Example: `examples/explain/lrp_seqsleepnet_n3.py` explains the N3 logit of the
  pretrained `seqsleepnet-phan` on MASS training sequences with Saliency,
  Input×Gradient, Integrated Gradients and LRP under different rule assignments.
- Tests: 91 new tests (`tests/explain/lrp/`), including forward-equivalence to
  the fused modules, exact conservation on bias-free blocks and models, and all
  six real architectures end-to-end with full rule coverage.

### Known limitations

CP-LRP assigns zero relevance to the attention query/key path by design (full
AttnLRP is not implemented); bias relevance is absorbed (LRP-ε convention);
attention masks, `batch_first=False` transformers, explicit RNN initial states
and `proj_size` raise; ProtoSleepNet's VQ path runs under `no_grad`. Foundation
encoders and frequency-domain (DFT/STFT) LRP are planned follow-ups.

## 2.0.0 — 2026-07-15

Ground-up release: raw-EDF lazy data layer with 12 dataset loaders, 9 pretrained
foundation encoders behind a uniform `encode()` interface, hand-written `Trainer`,
pytest suite and Sphinx documentation. Full notes in the
[v2.0.0 GitHub Release](https://github.com/guidogagl/physioex/releases/tag/v2.0.0).
