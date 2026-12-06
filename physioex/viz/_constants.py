"""Display conventions shared by every plot in :mod:`physioex.viz`.

All tables are plain module-level dicts / tuples so a user can override them
(``physioex.viz._constants.STAGE_COLORS["REM"] = "red"``) or pass explicit
arguments to the plotting functions instead.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# ── Sleep stages ────────────────────────────────────────────────────────────
#: Class names of the AASM 5-class scheme, indexed by label code.
AASM5_NAMES: Tuple[str, ...] = ("W", "N1", "N2", "N3", "REM")
#: Class names of the AASM 4-class scheme (``physioex.data.labels.AASM4_CLASS_NAMES``).
AASM4_NAMES: Tuple[str, ...] = ("W", "Light", "Deep", "REM")

#: Hypnogram display order, top to bottom, as label codes (AASM / Profusion
#: convention: W, REM, N1, N2, N3). Keyed by number of classes.
HYPNO_ORDER: Dict[int, Tuple[int, ...]] = {
    5: (0, 4, 1, 2, 3),
    4: (0, 3, 1, 2),
}

#: Stage colours (Okabe-Ito based). Chosen so that every pair, unscored
#: included, stays apart under normal, deutan, protan and tritan vision
#: (min CIE76 ΔE 28.5, Machado 2009 simulation) and the stages keep distinct
#: grey levels (L* W 89, N1 70, REM 54, N2 43, N3 17).
STAGE_COLORS: Dict[str, str] = {
    "W": "#F0E442",
    "REM": "#D55E00",
    "N1": "#56B4E9",
    "N2": "#2166AC",
    "N3": "#1B2A49",
    "Light": "#56B4E9",
    "Deep": "#1B2A49",
}
#: Colour for unscored / missing epochs and missing channels.
UNSCORED_COLOR = "#9E9E9E"

# ── Channels ────────────────────────────────────────────────────────────────
#: Row order of a clinical page, by ``ModalityType`` name.
MODALITY_ORDER: Tuple[str, ...] = (
    "EEG",
    "EOG",
    "EMG",
    "ECG",
    "LEG",
    "RESP",
    "SPO2",
    "PPG",
    "HR",
    "POS",
)

#: Display sensitivity: half-height of one channel row, in µV, for
#: (adult, pediatric) recordings. ``None`` = robust autoscale per channel.
SENSITIVITY_UV: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "EEG": (75.0, 150.0),
    "EOG": (75.0, 150.0),
    "EMG": (50.0, 50.0),
    "LEG": (50.0, 50.0),
    "ECG": (1000.0, 1000.0),
    "RESP": (None, None),
    "PPG": (None, None),
}
#: Fixed display range for oxygen saturation, in %. Lower values are clipped
#: and the page reports the minimum.
SPO2_RANGE: Tuple[float, float] = (50.0, 100.0)

#: Display-only band-pass per modality, (low, high) Hz; ``None`` = no filter.
DISPLAY_FILTERS: Dict[str, Optional[Tuple[float, float]]] = {
    "EEG": (0.3, 35.0),
    "EOG": (0.3, 35.0),
    "EMG": (10.0, 100.0),
    "LEG": (10.0, 100.0),
    "ECG": (0.3, 70.0),
    "RESP": (0.1, 15.0),
    "PPG": (0.3, 8.0),
    "SPO2": None,
}

#: Modalities drawn negative-up (clinical EEG convention).
NEGATIVE_UP = ("EEG", "EOG")

#: Window length presets for :func:`physioex.viz.plot_signals`, in seconds.
WINDOW_PRESETS: Dict[str, float] = {
    "staging": 30.0,
    "arousal": 180.0,
    "respiratory": 300.0,
}

# ── Events ──────────────────────────────────────────────────────────────────
#: Event family -> (modality row it is drawn on, colour).
#: Colours avoid the stage palette, so events and stages are never confused.
EVENT_STYLE: Dict[str, Tuple[str, str]] = {
    "respiratory": ("RESP", "#009E73"),
    "desaturation": ("SPO2", "#8C510A"),
    "arousal": ("EEG", "#CC79A7"),
    "limb_movement": ("LEG", "#999933"),
    "artifact": ("EEG", "#555555"),
}
#: Finer colours by event concept (substring match on ``concept``, first hit
#: wins); events whose concept matches none use their family colour above.
CONCEPT_COLORS: Tuple[Tuple[str, str], ...] = (
    ("central", "#7FCDBB"),
    ("mixed", "#1B7837"),
    ("hypopnea", "#A6DBA0"),
    ("obstructive", "#009E73"),
    ("apnea", "#009E73"),
    ("rera", "#66A61E"),
)

# ── Frequency bands (AASM / sleep literature) ───────────────────────────────
SLEEP_BANDS: Dict[str, Tuple[float, float]] = {
    "δ": (0.5, 4.0),
    "θ": (4.0, 8.0),
    "α": (8.0, 12.0),
    "σ": (12.0, 16.0),
    "β": (16.0, 30.0),
}

#: Units treated as physical amplitudes (anything else is shown as "a.u.").
PHYSICAL_UNITS = {
    "uv": 1.0,
    "µv": 1.0,
    "μv": 1.0,
    "mv": 1e3,
    "v": 1e6,
    "nv": 1e-3,
}
