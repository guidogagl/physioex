# Data

The `physioex.data` module turns raw EDF recordings into model-ready tensors
through a lazy, content-addressed pipeline. There is no more preprocessed
"array" layer and no Lightning data-module: datasets read raw EDF on demand,
preprocess per channel on the fly, and cache the result to disk.

The public entry points are:

- `physioex.data.BasePhysioDataset`: the abstract `torch.utils.data.Dataset`
  base that all concrete datasets inherit from.
- `physioex.data.MultiDataset`: concatenates several datasets into one.
- `physioex.data.dict_collate_fn`: the collate function that batches the
  dict samples for a `DataLoader`.

Concrete datasets are resolved by name from a string registry rather than
imported directly. For the full class diagram and how the pieces fit together,
see the [data-layer architecture](architecture/library/data.md) page.

## Supported datasets

PhysioEx reads the original recordings; obtain them from the source of each
dataset and point `PHYSIOEX_DATA` at the directory that holds them.

### Public datasets

- **Sleep-EDF Expanded** (`sleepedf`, [PhysioNet](https://physionet.org/content/sleep-edfx/1.0.0/)).
  197 whole-night polysomnographic recordings with EEG, EOG, chin EMG and event markers.
- **HMC, Haaglanden Medisch Centrum** (`hmc`, [PhysioNet](https://physionet.org/content/hmc-sleep-staging/1.1/)).
  151 whole-night recordings from 85 men and 66 women: four EEG channels (F4/M1, C4/M1, O2/M1, C3/M2),
  two EOG channels (E1/M2, E2/M2) and one bipolar chin EMG, all at 256 Hz.
- **DCSM, Danish Center for Sleep Medicine** (`dcsm`, [ERDA](https://erda.ku.dk/public/archives/db553715ecbe1f3ac66c1dc569826eef/published-archive.html)).
  255 randomly selected, fully anonymized overnight lab recordings of patients referred for non-specific
  sleep disorders; EEG, EOG and EMG at 256 Hz.

### NSRR datasets

Available from the [National Sleep Research Resource](https://sleepdata.org) after a data access request.

- **SHHS, Sleep Heart Health Study** (`shhs`). A multi-center cohort on the cardiovascular consequences of
  sleep-disordered breathing: 5,793 participants aged 40 or older at visit 1, recorded at home. C3/A2 and
  C4/A1 EEG at 125 Hz, left and right EOG at 50 Hz, bipolar submental EMG at 125 Hz.
- **MESA, Multi-Ethnic Study of Atherosclerosis** (`mesa`). 2,237 ethnically diverse men and women aged
  45 to 84 from six US communities, recorded at home: central C4-M1 EEG, bilateral EOG and chin EMG at
  256 Hz, scored by certified polysomnologists.
- **MrOS, Osteoporotic Fractures in Men Study** (`mros`). 2,911 home recordings of men aged 65 or older
  from six clinical centers: C3/A2 and C4/A1 EEG, chin EMG and left and right EOG at 256 Hz. The `visit`
  argument selects the visit.
- **WSC, Wisconsin Sleep Cohort** (`wsc`). A longitudinal study of sleep disorders with in-lab recordings
  every four years from a baseline sample of 1,500 participants: C3/M2 EEG, EMG and left and right EOG
  at 200 Hz. The `visit` argument selects the visit.
- **STAGES, Stanford Technology Analytics and Genomics in Sleep** (`stages`). 1,914 recordings from 13
  clinical sites with a bipolar EEG montage (C4-M1 / C3-M2 equivalent), EOG and chin EMG, plus respiratory,
  arousal and limb-movement events. Selectable by site and by recording (`first`, `second`, `all`).
- **CCSHS, Cleveland Children's Sleep and Health Study** (`ccshs`). 515 children and adolescents with one
  home recording each (NSRR `ccshs-trec`): C3/A2 and C4/A1 EEG and LOC/ROC EOG at 128 Hz, chin EMG at
  256 Hz; stages scored with Rechtschaffen & Kales and merged to N3. Eleven recordings whose hypnogram
  does not match the NSRR summary table are excluded by default (`exclude_subjects=[]` keeps them).
- **CFS, Cleveland Family Study** (`cfs`). The 730 visit-5 in-lab recordings of a family-based study of
  sleep apnea. Default derivations follow the AASM: EEG C3-M2 (then C4-M1), EOG LOC-M2 (then ROC-M1), chin
  EMG EMG1-EMG2; EEG/EOG at 128 Hz, EMG and ECG at 256 Hz. `eeg_selection="quality"` puts first, per
  recording, the central electrode with the better NSRR technician grade (`queeg1`/`queeg2`). Only 324
  recordings have a plethysmogram (`PlethWV`); the rest carry the 1 Hz pulse rate only. Eight recordings
  scored sleep/wake only are excluded by default.
- **ABC, Apnea, Bariatric surgery, and CPAP study** (`abc`). Adults with severe obesity and obstructive
  sleep apnea, in-lab recordings at three visits, one unit per visit selected with `visit`
  (`abc_baseline` 49, `abc_month09` 43, `abc_month18` 40 recordings; the same people appear in several
  visits). EEG C3-M2 (then C4-M1), EOG E1-M2 (then E2-M1), chin EMG Chin1-Chin2, ECG and Pleth at 256 Hz.
- **MNC, Mignot Nature Communications narcolepsy collection** (`mnc`). The narcolepsy studies of
  Stephansen et al. (2018); only the three cohorts with a hypnogram are read, one unit per cohort selected
  with `cohort` (`mnc_ssc` 768 Stanford Sleep Cohort, `mnc_cnc` 78 Chinese narcolepsy cohort, `mnc_dhc` 83
  Danish hypersomnia cohort recordings). Labels from the Luna XML hypnograms (`parse_luna_xml`). EEG C3
  (then C4), EOG E1, chin EMG, ECG. Subject metadata from `cohorts_deid.xlsx` where listed: diagnosis
  (T1 narcolepsy, other hypersomnia, control), CSF hypocretin-1, DQB1*06:02 and the Stephansen split flags;
  `get_splits(split="stephansen2018")` returns the 251 SSC sleep-scoring test nights. SSC hypnograms are
  one epoch early when the EDF duration is not a whole number of epochs; `ssc_label_shift="auto"`
  (default) corrects them, `"none"` keeps the published labels.
- **PATS, Pediatric Adenotonsillectomy Trial for Snoring** (`pats`). Children aged 3-12 with mild
  sleep-disordered breathing, randomized to adenotonsillectomy or watchful waiting; one unit per visit
  selected with `visit` (`pats_baseline` 499 screening, `pats_followup` 232 month-12 recordings; the same
  children appear in both). Labels from the Luna `.annot` files (`parse_luna_annot`, clock-time epochs read
  against the EDF start time). EEG already referenced (C3_M2, then C4_M1, F, O), EOG LOC/ROC, chin EMG, ECG,
  pleth; 200-512 Hz depending on the site. Subject metadata: the harmonized CSV row of the visit (age, sex,
  AHI, ...) with site, randomized arm, PSG quality grades and scoring-reliability flags from the dataset CSV;
  the screening PSG has no age, so `nsrr_age` comes from the baseline visit (`age_timepoint`). The EEG is about
  twice adult amplitude, so adult-trained models without per-night normalisation transfer poorly.
- **CHAT, Childhood Adenotonsillectomy Trial** (`chat`). Children aged 5-9 with obstructive sleep apnea,
  randomized to early adenotonsillectomy or watchful waiting; one unit per session group selected with
  `visit` (`chat_baseline` 453 randomized baseline, `chat_followup` 406 month-7 recordings of the same
  children, `chat_nonrandomized` 776 screened children who were not randomized). Labels from the NSRR XML
  (strict parser). EEG C3-M2 (then C4-M1, F, O; the few recordings stored as `C3-A2` are read too), EOG
  E1-M2, chin EMG Lchin-Rchin, ECG1 (with it the pretrained wav2sleep reproduces its paper kappa; the
  ECG1-ECG2 pair, requested by name, gives the cleaner heart rate on some nights), pleth, ABD and chest belts; 200-512 Hz depending on the site.
  Subject metadata: the harmonized CSV row of the visit (`vnum` 3 baseline, 10 follow-up) with arm, AHI and
  PSG quality grades from the visit's dataset CSV; non-randomized children have only age (`age_nr`) and AHI,
  no sex. About 340 EDFs mark dead channels (ECG, chin) with physical minimum equal to maximum, which
  pyedflib refuses; the file is opened through a repaired copy (`edf_open_path`), and the dead channels
  are left out of the available channels (the next preference is used, e.g. Lchin-Cchin). No pleth channel is found
  in 216 of the 1635 nights (a PPG request is zero-filled there and logged at
  INFO level, not warned). In 32 recordings every channel is 8-15 times too large or too small (a
  calibration fault in the source files, kept as is). Four recordings are excluded by default: two scored
  wake/N2 only and two flat for most of the night (`exclude_subjects=[]` keeps them).
- **RASP, Retrospective Analysis of Sleep in Pediatric populations** (`rasp`). Clinical paediatric PSGs; the
  three sites with a hypnogram are separate units selected with `site` (`rasp_nih` 320 recordings of 156
  children, several nights per child; `rasp_bch` 150; `rasp_nyu` 49). NIH splits keep all nights of a child
  together. Labels from the Luna `.annot` files in elapsed seconds (`parse_luna_annot_seconds`): `NR` (NREM
  without substage, infants), `?` and `N_A` are unscored; rows more than 1 s off the 30 s grid are dropped; the
  grid phase is measured per night, so the signal is not shifted. Most NYU files are EDF+D (recording paused):
  they are read with `GapAwareEdfReader`, gaps as zeros and their epochs unscored. EEG C4-M1 / C3-M2 (NIH:
  `C4_A1` / `C3_A2`, pre-referenced), EOG LOC/ROC, chin, ECG, legs, belts and pleth (BCH `PWAVE`: its `Pleth`
  sits at the digital rails all night and is treated as dead). 90 NIH recordings are EEG-only; they are listed
  only with `eeg_only=True`, with F7-F8 standing in for the horizontal EOG at the `poor` clean level. Two
  recordings are excluded by default (a 0.9 h recording, a night scored Wake / N3 only; `exclude_subjects=[]`
  keeps them). Stage alignment is checked by the N3-vs-N2 delta-power AUC, which peaks at lag 0 at every site
  (0.96 / 0.90 / 0.91). Adult-trained models transfer poorly here: zero-shot SeqSleepNet kappa 0.27 / 0.07 /
  0.06, falling with EEG amplitude; with each night rescaled to a robust standard deviation of 16 uV it scores 0.50 /
  0.43 / 0.48, so the cause is amplitude, not the labels.
- **HomePAP** (`hpap`). A positive-airway-pressure study with three subsets, `lab-full`, `lab-split` and
  `home`, selected with the `subset` argument.

Single electrodes are requested by name (`"LOC"`), any other pair with `{"name": ("LOC", "ROC")}`, and a
custom order with `{"modality": "EOG", "preference": [("LOC", "ROC")]}`.

### Other datasets

- **MASS, Montreal Archive of Sleep Studies** (`mass`, [CEAMS](http://ceams-carsm.ca/mass/)). 200 complete
  lab nights from 97 men and 103 women aged 18 to 76, at 256 Hz, with 4 to 20 EEG channels, EOG and EMG.
- **Alzheimer's disease dataset** (`alzheimers`, UZ Leuven). 69 participants (37 with Alzheimer's disease,
  32 healthy controls), one night each: average-reference EEG, differential EOG, chin EMG and ECG at 200 Hz.
  The `subset` argument selects patients or controls.
- **Parkinson's disease dataset** (`parkinsons`, UZ Leuven). 87 participants (48 with Parkinson's disease,
  40 healthy older adults) with up to 157 recordings (night and nap): bipolar EEG, EOG, chin EMG and ECG
  at 500 Hz.

### Human Sleep Project (HSP)

Clinical polysomnography from the [Human Sleep Project](https://bdsp.io/content/hsp/), distributed by
the Brain Data Science Platform under a credentialed data use agreement. Both readers group the splits by
patient (70/15/15, seed `42 + fold`), so repeat nights of one patient never cross splits, and record the
requested channels absent from a night in `subject["missing_channels"]` (those channels are zero-filled).

- **HSP, Moody Challenge 2026 release** (`hsp_challenge`). 6,600 EDF nights from three sites (S0001,
  I0002, I0006) with expert and CAISR automatic annotations. `group` selects cognitively impaired (`"CI"`)
  or not impaired (`"NCI"`) patients, `site` one site, `annotations` the label source (`"expert"` or
  `"caisr"`). `min_followup_years` keeps only NCI patients followed at least that long (off by default).
  Respiratory, arousal and limb-movement events are read from the annotation EDF.
- **HSP, site I0003** (`hsp_i0003`). 8,533 nights, mostly pediatric, stored as one zipped Zarr v3 store
  per night and read in place (install the `hsp` extra: `pip install "physioex[hsp]"`). `cohort` selects
  `"pediatric"` (under 18) or `"adult"` nights; `min_scored_fraction` (default 0.5) drops nights whose
  hypnogram covers less than that share of the signal. Respiratory, arousal and limb-movement events are
  read from the event annotations. Cohort variants share one cache.

## Resolving a dataset by name

`physioex.data.datasets` exposes a registry of the 20 concrete datasets:

```python
from physioex.data.datasets import get_dataset, available_datasets

available_datasets()
# ['abc', 'alzheimers', 'ccshs', 'cfs', 'chat', 'dcsm', 'hmc', 'hpap', 'hsp_challenge',
#  'hsp_i0003', 'mass', 'mesa', 'mnc', 'mros', 'parkinsons', 'pats', 'rasp', 'shhs', 'sleepedf', 'stages',
#  'wsc']

HMCDataset = get_dataset("hmc")   # the class, not an instance
```

## Instantiating a dataset

Every concrete dataset shares the `BasePhysioDataset` constructor. The most
common arguments are the data `root` (falls back to the `PHYSIOEX_DATA`
environment variable when omitted), the `channels` to load, a preprocessing
`pipelines` preset, and the `sequence_length`:

```python
from physioex.data.datasets import get_dataset

data = get_dataset("hmc")(
    root=None,                     # None -> uses $PHYSIOEX_DATA
    channels=["EEG", "EOG", "EMG"],
    pipelines="time_domain",       # a preset name (see the Preprocessing page)
    sequence_length=21,
)

len(data)              # number of indexable epoch-sequences
data.get_n_subjects()  # number of subjects discovered
data.available_channels()
```

Each item is a dict (not a `(signal, label)` tuple). The keys are:

| Key | Meaning |
|---|---|
| `signals` | stacked channel tensor for the sequence |
| `channel_order` | ordered list of channel names |
| `channel_info` | per-channel resolution metadata |
| `labels` | per-epoch AASM labels (`-1` = unscored) |
| `subject` | subject metadata dict (incl. `dataset_idx` for `MultiDataset`) |
| `epoch_indices` | indices of the epochs in the recording |
| `recording_length` | number of epochs in the full recording |
| `events` | sleep events overlapping the sequence |

```python
item = data[0]
item["signals"].shape   # (sequence_length, n_channels, ...)
item["labels"].shape    # (sequence_length,)
```

The trailing dimensions of `signals` depend on the preprocessing preset:
time-domain presets yield `(L, C, T)` samples, while spectrogram presets
(`seqsleepnet`, `time_frequency`) yield `(L, C, T, F)`.

## Splitting

`BasePhysioDataset.split(fold)` and `get_splits(fold)` produce reproducible
train/validation/test subject splits (70/15/15, seeded by `42 + fold`). See the
API reference for the exact return types.

## Reading the raw recording

`read_raw(subject, channels=None)` returns the channels of one subject as
stored, at their native rate and in their physical unit, with no pipeline,
epoching or cache: a dict `{physical name: RawChannel}` with `data`, `fs`,
`unit`, `modality` and the `request` it resolved. Sample 0 is the origin of
epoch 0 of the labels. It is meant for display (`physioex.viz.raw_night`) and
export (`physioex.viz.to_mne`), not for training.

```python
raw = ds.read_raw(0)                          # the dataset's own channel requests
eeg = ds.read_raw(0, channels=["EEG"])         # or any request, resolved for this subject
```

## Whole nights and cardiorespiratory signals

With `sequence_length=0` (or any value `<= 0`) an item is one whole night, and
item `i` is subject `i`. Channels a subject lacks are zero-filled and flagged
with `channel_info[key]["available"] = False`. This mode is used by
whole-night cardiorespiratory models (such as wav2sleep, Jones et al. 2024 or
SleepPPG-Net, provided by model packages since physioex 2.2), which stage the
full night at once.

- **Channels.** Besides EEG/EOG/EMG, the NSRR datasets resolve `ECG`, `PPG`
  (its own modality, no longer grouped with SpO2) and the respiratory
  effort belts `ABD` and `THX`.
- **Labels.** `label_transform="aasm4"` maps the AASM labels to four classes
  (W, Light = N1+N2, Deep = N3, REM); `-1` stays unscored. The default keeps
  the five AASM classes.
- **Visits.** `shhs`, `mros` and `wsc` take a `visit` argument; each visit is
  a separate dataset instance with its own cache.
- **Subject metadata.** NSRR datasets return
  `{"age", "sex", "recording_start"}` from `subject_metadata(subject_id)`.
- **Published splits.** Besides the 70/15/15 folds, `get_splits(split=...)`
  returns the lists used by published work: `"wav2sleep"` (the per-dataset
  train/validation/test sessions of Carter & Tarassenko, 2024),
  `"wav2sleep-census"` (the census-balanced held-out set of Jones et al., 2024)
  and `"sleepppgnet-replica"` (the 204 MESA test nights of the SleepPPG-Net
  replica).

```python
from physioex.data.datasets import get_dataset
from physioex.train.replication import iter_nights

data = get_dataset("shhs")(
    channels=["ECG", "THX", "ABD"],
    pipelines="wav2sleep",
    sequence_length=0,
    label_transform="aasm4",
    trim_excess_wake=False,
    visit=2,
)
test = data.get_splits(split="wav2sleep")[2]
for subject, signals, labels, metadata in iter_nights(data, test):
    signals["ECG"].shape   # (n_epochs, 1024)
```

## Merging datasets

`MultiDataset` concatenates several `BasePhysioDataset` instances into a single
flat index with coordinated splitting. All constituent datasets must share the
same `sequence_length`.

```python
from physioex.data.datasets import get_dataset
from physioex.data import MultiDataset

hmc = get_dataset("hmc")(channels=["EEG"], pipelines="raw", sequence_length=21)
dcsm = get_dataset("dcsm")(channels=["EEG"], pipelines="raw", sequence_length=21)

merged = MultiDataset([hmc, dcsm])
```

### Balancing sites with very different sizes

When the merged datasets differ a lot in size, uniform sampling lets the largest one dominate. `make_site_sampler`
gives every *site* the same total probability mass and, inside a site, every *subject* the same mass:
`p(window) ∝ 1 / (N_s · W_u)` with `N_s` the number of training subjects of the site and `W_u` the number of windows of
the subject. Several wrapped datasets can form one site (for example the visits of one cohort): give them the same
name in `site_of_dataset`.

```python
from torch.utils.data import DataLoader, Subset
from physioex.data import dict_collate_fn, make_site_sampler

train_idx = ...                                    # flat MultiDataset indices of the training windows
sampler, report = make_site_sampler(
    merged, train_idx, site_of_dataset=["hmc", "dcsm"], num_samples=100_000, seed=0
)
loader = DataLoader(Subset(merged, train_idx), batch_size=32, sampler=sampler, collate_fn=dict_collate_fn)
report["hmc"]   # {'subjects': ..., 'windows': ..., 'mass': 0.5}
```

`site_balanced_weights(merged, train_idx, site_of_dataset)` returns the weights (summing to 1) if you want to build
your own sampler.

## Building a DataLoader

Because items are dicts, use `dict_collate_fn` as the loader's `collate_fn`:

```python
from torch.utils.data import DataLoader
from physioex.data import dict_collate_fn

loader = DataLoader(data, batch_size=32, shuffle=True, collate_fn=dict_collate_fn)
batch = next(iter(loader))
batch["signals"].shape   # (32, sequence_length, n_channels, ...)
```

:::{admonition} Training
:class: tip
For actual training and evaluation you rarely wire the `DataLoader` yourself:
`physioex.train.trainer.Trainer.build_dataloaders` detects a
`BasePhysioDataset`/`MultiDataset` and attaches `dict_collate_fn` automatically.
See the [Training](train/train.md) page and the
[train CLIs](train/cli.md).
:::

## API

```{eval-rst}
.. autoclass:: physioex.data.BasePhysioDataset
   :no-index:
   :members: __getitem__, __len__, split, get_splits, probe, read_raw,
             available_channels, get_n_subjects, get_subjects,
             get_subject_events, close
   :show-inheritance:

.. autoclass:: physioex.data.MultiDataset
   :no-index:
   :members: split, available_channels, get_n_subjects, close
   :show-inheritance:

.. autofunction:: physioex.data.dict_collate_fn
   :no-index:
```

See the full auto-generated [API Reference](../api/index.md) for the complete
`physioex.data` surface (readers, cache, events, modality helpers).
