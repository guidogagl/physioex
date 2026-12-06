# Visualization

`physioex.viz` draws PSG signals, model predictions and attributions with
matplotlib. It is headless-safe: no function calls `plt.show()` or changes the
backend, and when no target is given the figure is a pyplot-free
`matplotlib.figure.Figure`, saved with `fig.savefig(...)`. The API is
provisional until physioex 2.1.0.

```{figure} ../_static/viz_demo.gif
:alt: The night browser on one HMC night, zooming from the whole night to one 30-s epoch, then three static figures.
:width: 100%

One HMC night (PhysioNet) in `night_browser`, with the predictions and
own-epoch LRP relevance of the pretrained ProtoSleepNet: the whole night,
a zoom to the real samples of one epoch, paging with the arrow keys, then
static figures from `plot_night`, `plot_epoch` and `plot_tf_attribution`.
```

## Which function do I use?

| I want to see | Function | Input |
|---|---|---|
| a 30-s page, or a few minutes, of the signals | `plot_signals`, `plot_epoch` | `Night` |
| a whole-night spectrogram | `plot_spectrogram` | 1-D signal + `fs` |
| stages over the night | `plot_hypnogram` | stages `(N,)`, optional `ref` |
| model probabilities over the night | `plot_hypnodensity` | probabilities `(N, C)` |
| everything for one night on one time axis | `plot_night` | `Night` + `probs` / `hyp` |
| why the model scored one epoch | `plot_attribution_epoch` | input and relevance `(L, C, T)` |
| which channels matter, epoch by epoch | `plot_attribution_night` | own-epoch relevance `(N, R)` |
| relevance per frequency band | `viz.attribution.plot_band_attribution` | SpectralGradients `(n_bands, n)` |
| time-frequency relevance | `viz.attribution.plot_tf_attribution` | STFT relevance `(F, T)` |
| several methods side by side | `viz.attribution.plot_attribution_compare` | `{name: relevance}` |
| the raw recording instead of the pipeline output | `raw_night` | dataset + subject |
| the night in the MNE browser, or as a FIF file | `to_mne` | `Night` |
| a whole night to zoom and pan, as one offline HTML file | `night_browser` | `Night` + `probs` / `hyp` / relevance |
| the same at full resolution, served live | `night_app` | `Night` + `probs` / `hyp` |
| how far predicted sleep statistics are from the reference | `plot_bland_altman` | per-night values or `SleepStats` |
| stage transitions | `viz.agreement.plot_transitions` | stages `(N,)` |
| the spectrum of each stage | `viz.agreement.plot_psd_by_stage` | 1-D signal + stages |

Panel functions (`plot_hypnogram`, `plot_hypnodensity`, `plot_spectrogram`) take
`ax=` and return the Axes. Composites take `fig=` (a `Figure` or a `SubFigure`,
for multi-panel paper figures) and return `(fig, axes_dict)`.

## From a dataset item

Night views need a whole night: build the dataset with `sequence_length=0` and
turn an item into a `Night`:

```python
from physioex.data.datasets import get_dataset
from physioex.viz import night_from_item, plot_night, plot_epoch

ds = get_dataset("hmc")(sequence_length=0, channels=["EEG", "EOG", "EMG"])
night = night_from_item(ds[0], dataset=ds)   # dataset= lets viz read the pipeline
fig, axes = plot_night(night, probs=probs)   # probs: (n_epochs, 5) softmax output
fig.savefig("night.png", dpi=150)
fig, _ = plot_epoch(night, epoch=412, context=1)
```

Amplitudes are labelled in µV only when the pipeline kept physical units. With
a normalising pipeline (`ZScore`, spectrogram presets), or without `dataset=`,
they are shown as "a.u.". Spectrogram-pipeline channels `(L, T, F)` are kept as
images and drawn by `plot_night` as the pipeline output.

viz never runs a model. Whole-night models expose `predict_night`
(wav2sleep, SleepPPG-Net, Jones ECG); for a sequence model, run it over the
item and apply `softmax` to the logits before calling `plot_hypnodensity`
(logits are refused).

### From the raw recording

`raw_night(ds, subject)` builds the same `Night` from `ds.read_raw`: native
sampling rates, physical units, no pipeline. Use it when the pipeline output
is normalised or a spectrogram and you want to see the recording itself.
Datasets built with `trim_excess_wake=True` (the default) mark long wake before
and after sleep as unscored; build them with `trim_excess_wake=False` for whole-
night displays and statistics.

### In MNE

`to_mne(night)` returns an `mne.io.RawArray`: voltages in volts, channels at
different rates resampled to the highest one, stages and events as
annotations. The MNE browser (`raw.plot()`) needs a display, so it is for a
desktop session; on a server, save the file with `raw.save("night_raw.fif")`
and open it elsewhere. Needs `mne` (`pip install "physioex[mne]"`).

### Interactive browser

`night_browser(night, "night.html", probs=..., rel_night=...)` writes one
HTML file that opens offline: plotly.js is embedded, so it works from a
cluster output folder, in a browser pane or on a laptop. Signals, the
reference and predicted hypnograms, the hypnodensity, event lanes and an
own-epoch relevance heatmap share one time axis. Each channel is stored as a
min/max envelope at several bin widths (one epoch down to 1/64 s, as far as
`budget_mb`, default 20 MB, allows), and the file swaps the envelope on every
zoom. Views of about 30 s or less show the real samples of the EEG, EOG,
EMG, ECG and leg channels, stored at 8 bit per epoch within `raw_mb`
(default 40 MB, about four 8-hour channels at 256 Hz; `raw_mb=0` turns it
off). Respiration and SpO2 are already smooth at the envelope levels. An
8-hour night of 6 channels at 256 Hz takes about 10 MB without the samples
and opens in about 1.5 s; with four channels of samples it is about 45 MB and
opens in about 4 s. A warning says which channels did not fit. Display filters and
negative-up EEG/EOG follow the static plots (`filters=`, `negative_up=`).

Each signal row re-fits its y range to the visible data on every zoom; the
"y: fixed" button keeps it still. Keys: ←/→ page by the visible span,
Shift+←/→ by one epoch, `e` jumps to the epoch under the centre, Home shows
the whole night. A dashed cursor runs across all rows with the time and the
epoch number. `xaxis="clock"` shows wall-clock time. In a notebook,
`viz.show("night.html")` embeds the file.

For a print-quality 30-s page use `plot_epoch`, or export the pages of the
epochs you care about and link them from the browser: a click on a hypnogram
epoch opens its page.

```python
from physioex.viz import night_browser
from physioex.viz.interactive import export_epoch_pages, top_relevance_epochs

links = export_epoch_pages(night, top_relevance_epochs(rel_night, k=20), "out/pages")
night_browser(night, "out/night.html", probs=probs, rel_night=rel_night,
              rel_rows=["C4", "E1", "Chin"], epoch_links=links)
```

`night_app(night, probs=probs)` serves the same rows through
plotly-resampler and Dash on `127.0.0.1` and a free port. The server
resamples on every zoom and shows the raw samples whenever a view holds at
most `n_shown` of them (default 8000, a 30-s epoch at 256 Hz). Run it in an interactive session, not in a batch job; on a cluster,
reach it with `ssh -L <port>:127.0.0.1:<port> <node>`. Needs
`pip install "physioex[viz-live]"`; `night_browser` needs only
`pip install "physioex[viz-interactive]"`.

## Sleep statistics and agreement

`physioex.metrics.sleep_stats(hyp, epoch_sec, lights_off=..., lights_on=...)`
returns TIB, TST, SPT, WASO, final wake, SOL, REM latency, SE, SME and the
stage minutes and percentages, with the definitions written in its docstring.
They match YASA's `sleep_statistics` except REM latency, which is counted from
sleep onset (AASM) rather than from lights off. Without lights-off and
lights-on times the whole recording is used, with a warning. Hypnograms are
read as AASM 5-class unless `n_classes=4` is passed.

`plot_bland_altman(ref, pred, metric)` follows Menghini et al. (2021): one
point per night, bias and limits of agreement with 95 % confidence intervals
(t-based by default, `ci="boot"` for the bootstrap), the proportional-bias
line when its slope is significant, and a heteroscedasticity flag. When the
bias is proportional, the limits of agreement follow the regression method of
Bland and Altman (1999) (`loa="auto"`; `"constant"` or `"regression"` force
one). It warns when one subject contributes several nights, when pairs are
dropped for missing values, and below 20 pairs.

```python
from physioex.metrics import sleep_stats
from physioex.viz import plot_bland_altman

ref = [sleep_stats(h, lights_off=lo, lights_on=ln) for h, lo, ln in reference]
pred = [sleep_stats(h, lights_off=lo, lights_on=ln) for h, lo, ln in predicted]
ax = plot_bland_altman(ref, pred, "TST")
```

## Display conventions

* **Hypnogram**: W, REM, N1, N2, N3 from top to bottom (W, REM, Light, Deep with
  4 classes); REM is drawn as a thick vermilion segment; unscored epochs (`-1`) are a
  gap with a hatched span, never a line at W. With `ref=`, disagreements are
  shaded.
* **Hypnodensity**: stages stacked in the same order, W on top (Stephansen et
  al. 2018). Rows that do not sum to 1 trigger a warning and are drawn as given.
* **Signal pages**: rows ordered EEG (F, C, O), EOG, chin EMG, ECG, leg EMG,
  airflow and effort, SpO2. EEG and EOG are drawn negative-up. Each row is
  labelled with the amplitude of half a row height (adult: EEG/EOG 75 µV, EMG
  50 µV, ECG 1 mV; pediatric EEG/EOG 150 µV, chosen from the subject's age);
  SpO2 spans 50–100 %, and lower values are clipped with the minimum written
  on the row; respiration and other channels without a fixed sensitivity use
  one gain for the whole night, so an apnea stays flat. A calibration bar
  marks half a row height. Display band-pass filters
  (EEG/EOG 0.3–35 Hz, EMG 10–100 Hz, ECG 0.3–70 Hz, respiration 0.1–15 Hz) are
  zero-phase and skipped for channels the pipeline already filtered. Missing
  channels are an empty labelled row, never a flat zero trace.
* **Events** are drawn with their true duration on every row of the modality
  they are scored on: respiratory on the airflow and effort rows, arousals on
  the EEG rows, limb movements on leg EMG, desaturations on SpO2. Respiratory
  events are coloured by concept (obstructive, central, mixed, hypopnea, RERA).
* **Colours**: stages W yellow, REM vermilion, N1 light blue, N2 blue, N3 dark
  navy, unscored grey. Every pair stays apart under deutan, protan and tritan
  vision and in greyscale. Event colours avoid the stage colours.
* **Stage scheme**: hypnograms are read as AASM 5-class (W, N1, N2, N3, REM)
  unless `n_classes=4` is passed or the dataset uses the `aasm4` label
  transform; the two cannot be told apart from the labels of a night without
  N3 or REM.
* **Time axis**: `xaxis="hours"` (default), `"epochs"`, `"seconds"` or `"clock"`
  (needs the recording start time), the same in every panel; `plot_signals`
  defaults to seconds. Epoch numbers in API arguments (`plot_epoch(epoch=...)`,
  label arrays) are 0-based; epoch numbers on screen are 1-based, as in
  clinical viewers.
* **Paper sizes**: inside `with viz.paper(width_mm=85):` (or 180 for two
  columns) every figure is created at that width, with text set from
  `font_pt` (default 8 pt). Composite figures also take `figsize=`.
  Figures are pyplot-free: in a notebook, `viz.show(fig)` displays one.

## Attributions

* `plot_attribution_epoch` takes the relevance that explains one target
  epoch: for a sequence model this covers all `L` input epochs, so the
  context epochs are faded and the target is framed. The method, baseline and
  explained class go in the title; an LRP `ConservationReport` adds `ΣR/f`
  (median and range over the batch). Signed relevance is averaged over 0.5-s
  blocks (`block_sec=`): sample-level relevance flips sign from one sample to
  the next and reads as noise.
* Signed relevance uses a diverging map centred at 0 with symmetric limits;
  absolute relevance uses a sequential map from 0. Limits are the 99th
  percentile of `|R|` over everything drawn (`norm="global"`), and colour bars
  say so; a per-channel scale is available and labelled.
* `plot_attribution_night` shows, for each epoch, the relevance of that epoch's
  own input for its own prediction, summed as `Σ|R|` per channel (or signed per
  band). Relevance taken from context epochs is not included. By default each
  cell is the channel's share of the epoch total (`norm="share"`), so channels
  on different input scales (EEG and EMG) can be compared; the epoch totals sit
  in a thin ribbon above, so a low-confidence epoch does not look as important
  as a confident one. `norm="global"` draws raw sums on one scale. Unscored
  epochs are grey; missing channels are hatched.
* `plot_attribution_compare` compares methods by percentile rank by default
  (where they look, whatever their scales), with Spearman's ρ on 1-s block
  means; `normalization="pooled"` warns when the scales differ.
* `plot_band_attribution` draws the model's own bands with their real widths,
  rebuilt with `sg_band_edges(fs, signal_length, freq_step)` exactly as
  `SpectralGradients` groups the DFT bins; the sleep bands δ θ α σ β are shaded
  for orientation.

## Examples

These figures use synthetic data and are generated when the docs are built. Passing a pyplot figure as `fig=`
is how to use the composites inside a notebook or a figure of your own.

```{eval-rst}
.. plot::
   :filename-prefix: viz-night

   import matplotlib.pyplot as plt
   import numpy as np
   from physioex.viz import plot_night
   from physioex.viz._common import Night, Signal

   rng = np.random.default_rng(0)
   n, fs = 480, 64
   t = np.arange(n * 30 * fs) / fs
   slow = np.sin(2 * np.pi * 1.0 * t) * (40 * (np.sin(2 * np.pi * t / 5400) > 0.3))
   eeg = rng.normal(0, 10, t.size) + slow
   hyp = np.clip(np.round(2 + 1.5 * np.sin(2 * np.pi * np.arange(n) / 180)), 0, 4).astype(int)
   probs = np.full((n, 5), 0.05)
   probs[np.arange(n), hyp] = 0.8
   night = Night(signals={"C4-M1": Signal("C4-M1", eeg, fs, "uV", "EEG")}, labels=hyp)
   fig, axes = plot_night(night, probs=probs, fig=plt.figure(figsize=(12, 7), layout="constrained"))
```

```{eval-rst}
.. plot::
   :filename-prefix: viz-attribution

   import matplotlib.pyplot as plt
   import numpy as np
   from physioex.viz import plot_attribution_epoch

   rng = np.random.default_rng(1)
   fs, T = 100, 3000
   x = rng.normal(0, 20, (3, 2, T))
   rel = np.zeros_like(x)
   rel[1, 0, 1200:1500] = np.hanning(300)
   rel += rng.normal(0, 0.05, x.shape)
   fig, axes = plot_attribution_epoch(x, rel, fs, channel_names=["C4-M1", "E1-M2"],
                                      method="Integrated Gradients", baseline="zeros",
                                      explained="predicted N2",
                                      fig=plt.figure(figsize=(12, 4), layout="constrained"))
```
