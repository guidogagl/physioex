"""Static plots of PSG signals, model predictions and attributions (provisional API).

Everything is matplotlib-only and headless-safe: functions never call
``plt.show()``, never change the backend, and create pyplot-free
:class:`~matplotlib.figure.Figure` objects when no target is given, so nothing
has to be closed. Save with ``fig.savefig(path)``.

Two tiers:

* panel functions draw in one Axes (``ax=None``) and return it:
  :func:`plot_hypnogram`, :func:`plot_hypnodensity`, :func:`plot_spectrogram`;
* composites take ``fig=None`` (a ``Figure`` or ``SubFigure``) and return
  ``(fig, axes_dict)``: :func:`plot_signals`, :func:`plot_epoch`,
  :func:`plot_night`, :func:`plot_attribution_epoch`,
  :func:`plot_attribution_night`.

Inputs are arrays (numpy or torch); ``night_from_item`` turns a whole-night
dataset item (``sequence_length=0``) into the ``Night`` container used by the
signal and night views; ``raw_night`` builds it from the raw recording instead
(native rate, physical units). ``to_mne`` exports a night to MNE. ``night_browser`` writes an offline
interactive HTML of a night (plotly) and ``night_app`` serves a live one
(plotly-resampler); both import their optional dependency lazily. The API is provisional until physioex 2.1.0.
"""

from ._common import Night, Signal, night_from_item, paper, raw_night, show
from .agreement import (
    bland_altman_stats,
    plot_bland_altman,
    plot_psd_by_stage,
    plot_transitions,
    transition_matrix,
)
from .attribution import (
    plot_attribution_compare,
    plot_attribution_epoch,
    plot_attribution_night,
    plot_band_attribution,
    plot_tf_attribution,
    sg_band_edges,
)
from .mne_bridge import to_mne
from .interactive import (
    export_epoch_pages,
    night_app,
    night_browser,
    top_relevance_epochs,
)
from .hypnogram import plot_confidence, plot_hypnodensity, plot_hypnogram
from .night import plot_night
from .signals import multitaper_spectrogram, plot_epoch, plot_signals, plot_spectrogram

__all__ = [
    "paper",
    "show",
    "plot_hypnogram",
    "plot_hypnodensity",
    "plot_signals",
    "plot_epoch",
    "plot_spectrogram",
    "plot_night",
    "plot_attribution_epoch",
    "plot_attribution_night",
    "plot_bland_altman",
    "raw_night",
    "to_mne",
    "night_browser",
    "night_app",
]
