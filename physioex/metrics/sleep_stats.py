"""Standard sleep statistics from a hypnogram, with explicit definitions.

Definitions (all durations in minutes; epochs from lights off to lights on):

* **TIB** time in bed: lights off -> lights on (the whole recording if unknown).
* **TST** total sleep time: epochs scored N1, N2, N3 or REM (Light, Deep, REM
  with 4 classes).
* **Sleep onset**: first sleep epoch, or, with ``persistent_min``, the first
  epoch of the first run of at least that many minutes of uninterrupted sleep.
* **SOL** sleep onset latency: lights off -> sleep onset.
* **SPT** sleep period time: sleep onset -> last sleep epoch (inclusive).
* **WASO** wake after sleep onset: epochs scored W within SPT. Unscored epochs
  within SPT are not counted as wake (reported in ``n_unscored``); with no
  unscored epochs WASO = SPT - TST.
* **Final wake**: epochs scored W after the last sleep epoch, up to lights on.
* **SE** sleep efficiency = TST / TIB (%); **SME** sleep maintenance
  efficiency = sleep within SPT / SPT (%). With ``persistent_min`` some sleep
  can fall before the persistent onset: it counts in TST, not in SPT or SME.
* **REM latency**: sleep onset -> first REM epoch (NaN without REM).
* **Stage %**: each sleep stage as a share of TST; wake as a share of TIB.

These match ``yasa.sleep_statistics`` (checked against YASA 0.8.1) for TIB,
SPT, WASO, TST, SE, SME, SOL and the stage percentages. REM latency differs by
definition: YASA's ``Lat_REM`` counts from lights off (= SOL + REM latency
here); here it counts from sleep onset, as in the AASM scoring manual.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import numpy as np

_NAMES = {5: ("W", "N1", "N2", "N3", "REM"), 4: ("W", "Light", "Deep", "REM")}


@dataclass(frozen=True)
class SleepStats:
    """Result of :func:`sleep_stats`. Durations in minutes, efficiencies in %."""

    TIB: float
    TST: float
    SPT: float
    WASO: float
    final_wake: float
    SOL: float
    REM_latency: float
    SE: float
    SME: float
    stage_min: Dict[str, float] = field(default_factory=dict)
    stage_pct_tst: Dict[str, float] = field(default_factory=dict)
    wake_pct_tib: float = math.nan
    n_unscored: int = 0
    n_classes: int = 5

    def as_dict(self) -> Dict[str, float]:
        """Flat dict (stage entries as ``"N2_min"``, ``"N2_pct"``)."""
        d = {
            k: v
            for k, v in asdict(self).items()
            if k not in ("stage_min", "stage_pct_tst")
        }
        d.update({f"{k}_min": v for k, v in self.stage_min.items()})
        d.update({f"{k}_pct": v for k, v in self.stage_pct_tst.items()})
        return d


def sleep_stats(
    hyp,
    epoch_sec: float = 30.0,
    *,
    lights_off: Optional[float] = None,
    lights_on: Optional[float] = None,
    n_classes: Optional[int] = None,
    persistent_min: Optional[float] = None,
) -> SleepStats:
    """Compute sleep statistics from a hypnogram.

    Args:
        hyp: stage per epoch (AASM5 ``W=0 N1=1 N2=2 N3=3 REM=4`` or AASM4
            ``W=0 Light=1 Deep=2 REM=3``); ``-1`` = unscored. Numpy or torch.
        epoch_sec: epoch length in seconds.
        lights_off, lights_on: seconds from recording start. When unknown the
            whole recording is used and a warning is raised (SOL and SE then
            include the time before lights off / after lights on).
        n_classes: 5 (AASM5, default) or 4 (AASM4). Not inferred: a 5-class
            night without N3 and REM looks like a 4-class one.
        persistent_min: define sleep onset as the start of the first run of
            at least this many minutes of sleep (e.g. 10); default: first
            sleep epoch.

    Note:
        Datasets built with ``trim_excess_wake=True`` (the default) relabel
        long pre- and post-sleep wake as ``-1``; build them with
        ``trim_excess_wake=False`` before computing statistics.
    """
    h = hyp.detach().cpu().numpy() if hasattr(hyp, "detach") else np.asarray(hyp)
    h = np.asarray(h, dtype=float).reshape(-1)
    h = np.where(np.isfinite(h), h, -1).astype(int)  # NaN = unscored
    if n_classes is None:
        n_classes = 5  # AASM5 is the physioex default; AASM4 must be declared
    if h.max(initial=0) >= n_classes:
        raise ValueError(
            f"stage label {int(h.max())} out of range for n_classes={n_classes}"
        )
    if n_classes not in _NAMES:
        raise ValueError("n_classes must be 4 or 5")
    names = _NAMES[n_classes]
    rem = names.index("REM")
    ep_min = epoch_sec / 60.0
    if lights_off is None or lights_on is None:
        if lights_off is None and lights_on is None:
            warnings.warn(
                "lights off/on unknown: statistics use the whole recording",
                stacklevel=2,
            )
    for t in (lights_off, lights_on):
        if t is not None and abs(t / epoch_sec - round(t / epoch_sec)) > 1e-6:
            warnings.warn(
                f"lights time {t} s is not a multiple of epoch_sec={epoch_sec}: "
                "rounded to the nearest epoch boundary",
                stacklevel=2,
            )
    lo = int(round((lights_off or 0.0) / epoch_sec))
    hi = int(round(lights_on / epoch_sec)) if lights_on is not None else h.shape[0]
    if not 0 <= lo <= hi <= h.shape[0]:
        raise ValueError(
            f"lights window [{lo}, {hi}) outside the hypnogram (0..{h.shape[0]} epochs)"
        )
    w = h[lo:hi]
    scored = w >= 0
    sleep = scored & (w != 0)
    wake = w == 0
    tib = w.shape[0] * ep_min
    tib_ok = bool(scored.any())  # all-unscored: SE and wake % undefined
    tst = float(sleep.sum()) * ep_min
    stage_min = {names[c]: float((w == c).sum()) * ep_min for c in range(1, n_classes)}
    nan = math.nan

    idx = np.flatnonzero(sleep)
    if idx.size == 0:
        return SleepStats(
            TIB=tib,
            TST=0.0,
            SPT=0.0,
            WASO=0.0,
            final_wake=float(wake.sum()) * ep_min,
            SOL=nan,
            REM_latency=nan,
            SE=0.0 if tib and tib_ok else nan,
            SME=nan,
            stage_min=stage_min,
            stage_pct_tst={k: nan for k in stage_min},
            wake_pct_tib=float(100.0 * wake.sum() * ep_min / tib)
            if tib and tib_ok
            else nan,
            n_unscored=int((~scored).sum()),
            n_classes=n_classes,
        )
    onset = int(idx[0])
    if persistent_min:
        need = max(1, int(math.ceil(persistent_min / ep_min)))
        run = 0
        onset = None
        for i, s in enumerate(sleep):
            run = run + 1 if s else 0
            if run >= need:
                onset = i - need + 1
                break
        if onset is None:
            warnings.warn(
                f"no run of {persistent_min} min of sleep: sleep onset falls back "
                "to the first sleep epoch",
                stacklevel=2,
            )
            onset = int(idx[0])
    last = int(idx[-1])
    spt_mask = np.zeros_like(sleep)
    spt_mask[onset : last + 1] = True
    spt = (last - onset + 1) * ep_min
    waso = float((wake & spt_mask).sum()) * ep_min
    final_wake = float(wake[last + 1 :].sum()) * ep_min
    rem_idx = np.flatnonzero(w[onset:] == rem)
    return SleepStats(
        TIB=tib,
        TST=tst,
        SPT=spt,
        WASO=waso,
        final_wake=final_wake,
        SOL=onset * ep_min,
        REM_latency=float(rem_idx[0]) * ep_min if rem_idx.size else nan,
        SE=100.0 * tst / tib if tib else nan,
        SME=100.0 * float((sleep & spt_mask).sum()) * ep_min / spt if spt else nan,
        stage_min=stage_min,
        stage_pct_tst={k: 100.0 * v / tst for k, v in stage_min.items()},
        wake_pct_tib=float(100.0 * wake.sum() * ep_min / tib) if tib else nan,
        n_unscored=int((~scored).sum()),
        n_classes=n_classes,
    )
