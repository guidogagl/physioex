"""Shared helpers: array conversion, figure creation, time axes, decimation and
the ``Night`` container built from a dataset item.

Nothing here touches pyplot state: figures are created as
:class:`matplotlib.figure.Figure` objects, so no window opens, no global
backend changes and nothing has to be closed by the caller.
"""

from __future__ import annotations

import datetime as _dt
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure

from ._constants import (
    AASM4_NAMES,
    AASM5_NAMES,
    HYPNO_ORDER,
    MODALITY_ORDER,
    PHYSICAL_UNITS,
)

ArrayLike = Any  # numpy array, torch tensor or nested sequence

#: Pipeline step classes that change amplitude units (output is no longer µV).
_AMPLITUDE_STEPS = (
    "ZScore",
    "ZScoreNormalize",
    "Clip",
    "XSleepNetSpectrogram",
    "JonesECGPreprocess",
)
#: Pipeline step classes that already filter the signal.
_FILTER_STEPS = ("BandpassFilter", "HighPassFilter", "NotchFilter", "ChebyshevLowpass")


# ── Arrays ──────────────────────────────────────────────────────────────────
def to_numpy(x: ArrayLike, dtype=None) -> np.ndarray:
    """Convert a torch tensor / sequence to a numpy array (detached, on CPU)."""
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    return arr.astype(dtype, copy=False) if dtype is not None else arr


def stage_scheme(n_classes: int) -> Tuple[Tuple[str, ...], Tuple[int, ...]]:
    """Return ``(class_names, display_order)`` for 4 or 5 classes."""
    if n_classes == 5:
        return AASM5_NAMES, HYPNO_ORDER[5]
    if n_classes == 4:
        return AASM4_NAMES, HYPNO_ORDER[4]
    raise ValueError(
        f"Only 4- and 5-class staging is supported, got n_classes={n_classes}"
    )


def infer_n_classes(
    *hyps: Optional[np.ndarray], n_classes: Optional[int] = None
) -> int:
    """Number of stage classes: ``n_classes`` if given, else 5 (AASM5, the
    physioex default). A label above 4 is an error. Pass ``n_classes=4`` for
    AASM4 hypnograms: it cannot be told apart from an AASM5 night without
    N3/REM by looking at the labels."""
    if n_classes is not None:
        return int(n_classes)
    for h in hyps:
        if h is not None and np.size(h) and np.nanmax(h) > 4:
            raise ValueError(
                f"stage label {int(np.nanmax(h))} > 4: not an AASM hypnogram"
            )
    return 5


# ── Figures ─────────────────────────────────────────────────────────────────
#: Active paper mode (set by :func:`paper`): target figure width in inches.
_PAPER: Dict[str, Optional[float]] = {"width_in": None}


def _sized(figsize) -> Tuple[float, float]:
    """``figsize``, rescaled to the paper width when :func:`paper` is active."""
    w, h = figsize
    target = _PAPER["width_in"]
    if target is None or w <= 0:
        return (w, h)
    return (target, h * target / w)


@contextmanager
def paper(width_mm: float = 180.0, font_pt: float = 8.0):
    """Context manager for journal-size figures.

    Inside the block every figure that physioex.viz creates itself is
    ``width_mm`` wide (height scaled with it, so layouts keep their shape) and
    text is set from ``font_pt``, so labels stay legible after placement
    (85 mm = one column, 180 mm = two columns). An explicit ``figsize=`` or a
    ``fig=``/``ax=`` you pass is left alone. Example::

        with viz.paper(width_mm=85):
            fig, axes = viz.plot_night(night, probs=p)
            fig.savefig("night.pdf")
    """
    import matplotlib as mpl

    rc = {
        "font.size": font_pt,
        "axes.titlesize": font_pt,
        "axes.labelsize": font_pt,
        "xtick.labelsize": font_pt - 1,
        "ytick.labelsize": font_pt - 1,
        "legend.fontsize": font_pt - 1,
        "legend.title_fontsize": font_pt - 1,
        "figure.titlesize": font_pt + 1,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.0,
        "hatch.linewidth": 0.5,
    }
    prev = _PAPER["width_in"]
    _PAPER["width_in"] = width_mm / 25.4
    try:
        with mpl.rc_context(rc):
            yield
    finally:
        _PAPER["width_in"] = prev


def new_axes(ax: Optional[Axes], figsize=(10, 2.5)) -> Axes:
    """Return ``ax`` or a fresh Axes on a pyplot-free Figure."""
    if ax is not None:
        return ax
    fig = Figure(figsize=_sized(figsize), layout="constrained")
    return fig.add_subplot()


def new_figure(
    fig: Optional[Union[Figure, SubFigure]], figsize=(12, 6), explicit=None
) -> Union[Figure, SubFigure]:
    """Return ``fig`` or a fresh pyplot-free Figure.

    ``explicit`` is the caller's ``figsize=`` argument: used as is when given;
    otherwise the default ``figsize`` is rescaled in :func:`paper` mode.
    """
    if fig is not None:
        return fig
    size = tuple(explicit) if explicit is not None else _sized(figsize)
    return Figure(figsize=size, layout="constrained")


def show(fig, height: int = 800) -> None:
    """Display a physioex.viz figure, or a ``night_browser`` HTML file, in Jupyter.

    The figures are pyplot-free, so notebooks do not show them by themselves
    (a cell returns the ``(fig, axes)`` tuple). ``viz.show(fig)`` renders it
    as a PNG output; ``viz.show("night.html")`` embeds the browser in an
    iframe (path relative to the notebook). Outside IPython it raises
    ``RuntimeError``.
    """
    try:
        from IPython import get_ipython
        from IPython.display import Image as _IImage
        from IPython.display import display
    except ImportError as err:  # pragma: no cover - IPython absent
        raise RuntimeError("viz.show needs IPython; use fig.savefig(...)") from err
    if get_ipython() is None:
        raise RuntimeError(
            "viz.show works inside IPython/Jupyter; use fig.savefig(...)"
        )
    import io
    import os

    if isinstance(fig, (str, os.PathLike)):
        from IPython.display import IFrame

        display(IFrame(os.fspath(fig), width="100%", height=height))
        return
    buf = io.BytesIO()
    getattr(fig, "figure", fig).savefig(buf, format="png", dpi=100)
    display(_IImage(data=buf.getvalue()))


# ── Time axis ───────────────────────────────────────────────────────────────
class TimeAxis:
    """Map seconds-from-recording-start to x coordinates.

    ``xaxis`` is ``"hours"`` (default), ``"epochs"`` (1-based epoch number at the
    epoch start), ``"seconds"`` or ``"clock"`` (needs ``start_time``).
    """

    def __init__(
        self,
        xaxis: str = "hours",
        epoch_sec: float = 30.0,
        start_time: Optional[_dt.datetime] = None,
    ):
        if xaxis not in ("hours", "epochs", "seconds", "clock"):
            raise ValueError(f"xaxis must be hours|epochs|seconds|clock, got {xaxis!r}")
        if xaxis == "clock" and start_time is None:
            raise ValueError("xaxis='clock' needs start_time")
        self.xaxis, self.epoch_sec, self.start_time = (
            xaxis,
            float(epoch_sec),
            start_time,
        )

    def x(self, sec: ArrayLike) -> np.ndarray:
        s = np.asarray(sec, dtype=float)
        if self.xaxis == "hours":
            return s / 3600.0
        if self.xaxis == "epochs":
            return s / self.epoch_sec + 1.0
        if self.xaxis == "seconds":
            return s
        import matplotlib.dates as mdates

        return mdates.date2num(self.start_time) + s / 86400.0

    @property
    def label(self) -> str:
        return {
            "hours": "Time (h)",
            "epochs": "Epoch",
            "seconds": "Time (s)",
            "clock": "Clock time",
        }[self.xaxis]

    def format(self, ax: Axes) -> None:
        ax.set_xlabel(self.label)
        if self.xaxis == "clock":
            import matplotlib.dates as mdates

            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))


# ── Decimation ──────────────────────────────────────────────────────────────
def minmax_envelope(
    y: np.ndarray, max_points: int = 4000
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Min/max envelope of ``y`` in at most ``max_points // 2`` bins.

    Returns ``(bin_index_centre, ymin, ymax)`` with indices in sample units, so
    the caller converts them to time. NaNs are ignored inside a bin.
    """
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    n_bins = max(1, max_points // 2)
    if n <= max_points:
        idx = np.arange(n, dtype=float)
        return idx, y, y
    width = int(np.ceil(n / n_bins))
    pad = width * n_bins - n
    yp = np.concatenate([y, np.full(pad, np.nan)]) if pad else y
    blocks = yp.reshape(n_bins, width)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(blocks, axis=1), np.nanmax(blocks, axis=1)
    centre = np.arange(n_bins) * width + (width - 1) / 2.0
    keep = centre < n
    return centre[keep], lo[keep], hi[keep]


def decimate_columns(
    img: np.ndarray, max_columns: int = 2000
) -> Tuple[np.ndarray, int]:
    """Average adjacent columns (axis 1) until at most ``max_columns`` remain.

    NaN-aware; the last, shorter group is kept (no trailing columns dropped).
    """
    n = img.shape[1]
    if n <= max_columns:
        return img, 1
    f = int(np.ceil(n / max_columns))
    pad = (-n) % f
    x = np.asarray(img, dtype=float)
    if pad:
        x = np.concatenate([x, np.full((x.shape[0], pad), np.nan)], axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN groups stay NaN
        out = np.nanmean(x.reshape(x.shape[0], -1, f), axis=2)
    return out, f


# ── Units ───────────────────────────────────────────────────────────────────
def unit_factor_to_uv(unit: Optional[str]) -> Optional[float]:
    """Factor converting ``unit`` to µV, or ``None`` if not a physical voltage."""
    if not unit:
        return None
    return PHYSICAL_UNITS.get(str(unit).strip().lower())


# ── Night container ─────────────────────────────────────────────────────────
@dataclass
class Signal:
    """One continuous channel: ``data`` is 1-D, sampled at ``fs`` Hz."""

    name: str
    data: np.ndarray
    fs: float
    unit: str = ""
    modality: str = "OTHER"
    available: bool = True
    physical: bool = True
    prefiltered: bool = False

    @property
    def duration(self) -> float:
        return self.data.shape[0] / self.fs


@dataclass
class Image:
    """A per-epoch 2-D pipeline output, e.g. a spectrogram, stacked over epochs.

    ``data`` has shape ``(n_epochs, n_time, n_freq)``; ``freqs`` is ``None`` when
    the frequency axis of the preset is unknown (then axes show bin indices).
    """

    name: str
    data: np.ndarray
    modality: str = "OTHER"
    freqs: Optional[np.ndarray] = None
    available: bool = True


@dataclass
class Night:
    """Everything a night-level plot needs, in plain numpy."""

    signals: Dict[str, Signal] = field(default_factory=dict)
    images: Dict[str, Image] = field(default_factory=dict)
    labels: Optional[np.ndarray] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    epoch_sec: float = 30.0
    start_time: Optional[_dt.datetime] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    n_classes: int = 5

    @property
    def n_epochs(self) -> int:
        if self.labels is not None:
            return int(self.labels.shape[0])
        for s in self.signals.values():
            return int(round(s.duration / self.epoch_sec))
        for im in self.images.values():
            return int(im.data.shape[0])
        return 0

    @property
    def population(self) -> str:
        """``"pediatric"`` when the subject metadata says age < 18, else ``"adult"``."""
        age = self.meta.get("age")
        try:
            return "pediatric" if age is not None and float(age) < 18 else "adult"
        except (TypeError, ValueError):
            return "adult"


def event_color(ev: Dict[str, Any]) -> str:
    """Display colour of an event: by concept when known, else by family."""
    from ._constants import CONCEPT_COLORS, EVENT_STYLE

    c = str(ev.get("concept") or "").lower()
    if ev.get("type") == "respiratory":
        for key, col in CONCEPT_COLORS:
            if key in c:
                return col
    return EVENT_STYLE.get(ev.get("type"), ("", "#999999"))[1]


def event_label(ev: Dict[str, Any]) -> str:
    """Legend label of an event: the concept for respiratory events, else the family."""
    if ev.get("type") == "respiratory" and ev.get("concept"):
        return str(ev["concept"]).replace("_", " ")
    return str(ev.get("type") or "event").replace("_", " ")


def _unique_name(existing: Dict[str, Any], name: str) -> str:
    """``name``, or ``name #2``, ``name #3``... if already taken."""
    if name not in existing:
        return name
    k = 2
    while f"{name} #{k}" in existing:
        k += 1
    return f"{name} #{k}"


def check_labels(
    labels: ArrayLike, n_classes: int, *, n: Optional[int] = None, what: str = "labels"
) -> np.ndarray:
    """Validate a stage sequence: 1-D, integer codes in ``[-1, n_classes)``
    (``-1`` or NaN = unscored), optional length ``n``. Returns int codes."""
    x = to_numpy(labels)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1:
        raise ValueError(
            f"{what} must be 1-D stage codes, got shape {x.shape}"
            + (
                "; for (N, C) probabilities use plot_hypnodensity or probs.argmax(-1)"
                if x.ndim == 2
                else ""
            )
        )
    x = np.where(np.isfinite(x.astype(float)), x, -1).astype(int)
    if n is not None and x.shape[0] != n:
        raise ValueError(f"{what} has {x.shape[0]} epochs, expected {n}")
    if x.size and (x.max() >= n_classes or x.min() < -1):
        raise ValueError(
            f"{what} contain code {int(x.max() if x.max() >= n_classes else x.min())}, "
            f"outside [-1, {n_classes}) for n_classes={n_classes}"
        )
    return x


def flatten_events(events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop exact duplicates (same type, concept, onset, duration), keep order."""
    return dedup_events([events])


def dedup_events(per_epoch: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Flatten per-epoch event lists; events spanning epochs appear once."""
    seen, out = set(), []
    for lst in per_epoch or []:
        for ev in lst or []:
            key = (
                ev.get("type"),
                ev.get("concept"),
                round(float(ev["onset_sec"]), 6),
                round(float(ev["duration_sec"]), 6),
            )
            if key not in seen:
                seen.add(key)
                out.append(dict(ev))
    out.sort(key=lambda e: e["onset_sec"])
    return out


def _pipeline_steps(dataset, pipeline_hash: Optional[str]) -> Optional[List[str]]:
    """Step class names of the dataset pipeline with ``pipeline_hash`` (or None)."""
    if dataset is None or pipeline_hash is None:
        return None
    for pipe in getattr(dataset, "_pipelines_spec", {}).values():
        try:
            if pipe.hash() == pipeline_hash:
                return [type(s).__name__ for s in pipe.steps]
        except Exception:  # pragma: no cover - defensive, foreign pipeline objects
            continue
    return None


def _channel_label(ci: Dict[str, Any], key: str) -> str:
    """Display name of a channel: the resolved physical channel (``C4-M1``), else the request."""
    phys = ci.get("physical")
    if isinstance(phys, (list, tuple)) and phys:
        return "-".join(str(p) for p in phys)
    if isinstance(phys, str) and phys:
        return phys
    return str(ci.get("original_name", key))


def _dataset_n_classes(dataset) -> int:
    """4 when the dataset applies the AASM4 label transform, else 5."""
    from physioex.data.labels import get_label_transform

    t = getattr(dataset, "label_transform", None)
    return 4 if t is not None and t is get_label_transform("aasm4") else 5


def night_from_item(
    item: Dict[str, Any],
    dataset=None,
    physical: Optional[bool] = None,
    epoch_sec: Optional[float] = None,
) -> Night:
    """Build a :class:`Night` from a ``BasePhysioDataset`` item.

    Use a whole-night item (dataset built with ``sequence_length=0``) for night
    plots. Time-domain channels ``(L, T)`` are concatenated into one signal;
    2-D pipeline outputs ``(L, T, F)`` become :class:`Image` entries.

    Amplitudes are labelled in physical units only when they still are: pass
    ``dataset`` so the pipeline of each channel can be inspected, or force it
    with ``physical=True/False``. Without either, amplitudes are "a.u.",
    SpO2 and respiration included (the pipeline may have rescaled them).
    Channels resolving to the same name get a ``#2`` suffix.
    """
    info = item.get("channel_info", {})
    order = item.get("channel_order") or list(item["signals"].keys())
    meta = dict(item.get("subject") or {})
    missing = set(meta.get("missing_channels") or [])
    if epoch_sec is None:
        epoch_sec = float(getattr(dataset, "epoch_length_sec", 30.0) or 30.0)
    night = Night(epoch_sec=float(epoch_sec), meta=meta)
    if dataset is not None:
        night.n_classes = _dataset_n_classes(dataset)

    labels = item.get("labels")
    if labels is not None:
        lab = to_numpy(labels).astype(int)
        night.labels = lab if lab.ndim == 1 else None

    for key in order:
        arr = to_numpy(item["signals"][key]).astype(np.float32, copy=False)
        ci = info.get(key, {})
        name = _channel_label(ci, key)
        modality = str(ci.get("modality", key.rsplit("_", 1)[0])).upper()
        available = bool(ci.get("available", True)) and not (
            {name, str(ci.get("original_name", key))} & missing
        )
        steps = _pipeline_steps(dataset, ci.get("pipeline_hash"))
        if arr.ndim == 2:
            fs = ci.get("fs_out") or (arr.shape[1] / epoch_sec)
            if physical is not None:
                phys = physical
            elif steps is not None:
                phys = not any(s in _AMPLITUDE_STEPS for s in steps)
            else:
                phys = False
            unit = str(ci.get("unit", "")) if phys else "a.u."
            if (
                phys
                and unit_factor_to_uv(unit) is None
                and modality not in ("SPO2", "RESP", "PPG", "HR", "POS")
            ):
                phys, unit = False, "a.u."
            name = _unique_name(night.signals, name)
            night.signals[name] = Signal(
                name=name,
                data=arr.reshape(-1),
                fs=float(fs),
                unit=unit,
                modality=modality,
                available=available,
                physical=phys,
                prefiltered=bool(steps and any(s in _FILTER_STEPS for s in steps)),
            )
        elif arr.ndim == 3:
            night.images[name] = Image(
                name=name, data=arr, modality=modality, available=available
            )
        else:
            raise ValueError(f"channel {key!r}: unsupported per-item shape {arr.shape}")

    night.events = dedup_events(item.get("events") or [])
    return night


def sort_channels(
    signals: Dict[str, Signal], channels: Optional[Sequence[str]] = None
) -> List[Signal]:
    """Clinical row order: by modality (``MODALITY_ORDER``), then EEG F/C/O, then name."""
    if channels is not None:
        return [signals[c] for c in channels]

    def key(s: Signal):
        m = (
            MODALITY_ORDER.index(s.modality)
            if s.modality in MODALITY_ORDER
            else len(MODALITY_ORDER)
        )
        region = (
            {"F": 0, "C": 1, "O": 2}.get(s.name.split()[-1][:1].upper(), 3)
            if s.modality == "EEG"
            else 0
        )
        return (m, region, s.name)

    return sorted(signals.values(), key=key)


def raw_night(
    dataset, subject=None, channels=None, epoch_sec: Optional[float] = None
) -> Night:
    """Build a :class:`Night` from the raw recording of one subject.

    Signals come from ``dataset.read_raw`` (native rate, physical units, no
    pipeline), so amplitudes and spectrograms are those of the recording.
    Labels and events are the dataset's own, aligned on the same origin.

    Note:
        With ``trim_excess_wake=True`` (the dataset default) long wake before
        and after sleep is relabelled ``-1``; build the dataset with
        ``trim_excess_wake=False`` when the wake periods matter (display of
        the whole night, sleep statistics).
    """
    from physioex.data.events import events_to_dicts

    spec = dataset._spec_for(subject)
    raw = dataset.read_raw(spec.subject_id, channels=channels)
    if epoch_sec is None:
        epoch_sec = float(getattr(dataset, "epoch_length_sec", 30.0) or 30.0)
    meta = dict(dataset.get_subject_metadata(spec.subject_id) or {})
    labels = np.asarray(dataset._get_labels(spec), dtype=int)
    transform = getattr(dataset, "label_transform", None)
    if transform is not None:
        labels = np.asarray(transform(labels), dtype=int)
    night = Night(
        labels=labels,
        epoch_sec=float(epoch_sec),
        meta=meta,
        n_classes=_dataset_n_classes(dataset),
    )
    found = {str(ch.request) for ch in raw.values()}
    for name, ch in raw.items():
        phys = unit_factor_to_uv(ch.unit) is not None or ch.modality in (
            "SPO2",
            "RESP",
            "PPG",
            "HR",
            "POS",
        )
        night.signals[name] = Signal(
            name=name,
            data=np.asarray(ch.data, dtype=np.float32),
            fs=ch.fs,
            unit=ch.unit if phys else "a.u.",
            modality=ch.modality,
            physical=phys,
        )
    missing = set(meta.get("missing_channels") or [])
    unresolved = [str(r) for r in (channels or dataset.channels) if str(r) not in found]
    if unresolved:
        warnings.warn(
            f"requested channel(s) not in the recording: {unresolved}; shown as missing rows",
            stacklevel=2,
        )
    missing |= set(unresolved)
    for req in missing:
        if req not in {s.name for s in night.signals.values()}:
            night.signals[str(req)] = Signal(
                name=str(req),
                data=np.zeros(1, np.float32),
                fs=1.0,
                modality=str(req).upper(),
                available=False,
            )
    night.events = sorted(
        events_to_dicts(dataset.get_subject_events(spec.subject_id) or []),
        key=lambda e: e["onset_sec"],
    )
    return night
