"""Autoregressive rollouts of the PatchAR across one stage transition (sleep-lens#33).

From a context of true patches that ends ``g`` patches before the change, the AR samples the next patches one at a
time and reads each sampled patch back as context (:meth:`physioex.models.eeg_ar.PatchAR.rollout`: plain next-patch
layout, so any distance is in the training layout; only the fed-back patches are new to it). Does the sampled future
show the change, and from how far before it? Nothing is trained.

The change is placed without stages: the change point of the delta power (0.5 - 2 Hz) of the scan signal over
``--side`` epochs around the scorer's boundary. Every rollout is decoded by its codec and read twice: delta power of
each patch (dB) and, secondary, P(stage) of the codec's stage head on each epoch (the head saw stage labels in
training, the AR never did). Controls: the same rollouts from contexts in stable N2 and stable N3 of the same night,
read at the same distances from their start, measure the drift of the fed-back samples.

Decision rule (sleep-lens#33, fixed before the run), per start before the change, on the AR of A at the first
temperature: the AR predicts the change from ``g`` patches before it when the rise of the rollouts over the readout
window, minus the rise of the N2 controls at the same distance, is at least half of the true rise with its bootstrap
95 % interval above 0, and the rollouts cross the half-way level within 30 s of the true change more often than the
controls do at the same distance. The horizon is the largest such ``g``. If the N2 controls drift by half of the
true rise or more within that distance, the start is not assessable (degraded samples), not a "no".

``--sampler bank`` (sleep-lens#34): every step is a real patch. A bank of ``--bank-patches`` patches is drawn once
from the other nights of ``--bank-units`` (same picks in the dumps of A and C); at each step the head gives the
exact log-probability of every bank patch and the next one is drawn with ``p ∝ exp(score / T)``
(:meth:`physioex.models.eeg_ar.PatchAR.rollout_bank`). The decision temperature is then the lowest of ``--temps``
whose median number of effective candidates ``exp(H)`` over the steps of the N2 controls of A is at least 2 (the
highest when none is). Reported besides: the effective candidates, the repetition of picks and the share of picks
from N3 epochs of their source night (a readout only: the sampler never sees stages).

    python -m physioex.train.bin.ar_rollout --codec A --codes A/dump --ar AR_A --twin-codec C --twin-codes C/dump \\
        --twin-ar AR_C --scan SCAN --units mass_ss03 --out OUT.npz

``OUT.npz`` holds signal (scan signal, decoded rollouts): private pages only, never in a repository or an issue.
``OUT.json`` holds the starts, the rule and the aggregate numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time

import numpy as np

from physioex.train.bin.ar_horizon import pick_transition
from physioex.train.bin.surprise_counterfactual import EPP, SPP, TPP, _raw_window, decode_window, load_night

FS = 100.0
WIN = 2 * EPP  # patches of the readout window after the change and of the baseline before a start (60 s)
SMOOTH = EPP  # patches of the centred moving average used for the crossing time (30 s)
ON_TIME = EPP  # a crossing within this many patches of the change is on time (30 s)


def band_db(wave, lo: float = 0.5, hi: float = 2.0, fs: float = FS) -> np.ndarray:
    """Waveforms ``(..., n * SPP)`` -> power in ``[lo, hi]`` Hz of each patch, dB ``(..., n)``; NaN where the patch
    has a NaN."""
    w = np.asarray(wave, np.float64)
    w = w.reshape(*w.shape[:-1], -1, SPP)
    bad = ~np.isfinite(w).all(-1)
    w = np.where(np.isfinite(w), w, 0.0)
    w = w - w.mean(-1, keepdims=True)
    f = np.fft.rfftfreq(SPP, 1 / fs)
    p = (np.abs(np.fft.rfft(w, axis=-1)) ** 2)[..., (f >= lo) & (f <= hi)].sum(-1) / SPP
    out = 10 * np.log10(p + 1e-9)
    out[bad] = np.nan
    return out


def change_point(v, min_seg: int = EPP):
    """Best single split of ``v`` into two constant means (least squares): first index of the second segment, R^2."""
    v = np.asarray(v, np.float64)
    n = len(v)
    c1, c2 = np.cumsum(v), np.cumsum(v ** 2)
    s = np.arange(min_seg, n - min_seg + 1)
    sl, ql = c1[s - 1], c2[s - 1]
    sse = (ql - sl ** 2 / s) + (c2[-1] - ql - (c1[-1] - sl) ** 2 / (n - s))
    i = int(np.argmin(sse))
    return int(s[i]), float(1 - sse[i] / (c2[-1] - c1[-1] ** 2 / n))


def smooth(v, n: int = SMOOTH) -> np.ndarray:
    """Centred moving average over ``n`` patches along the last axis (shorter windows at the edges)."""
    v = np.asarray(v, np.float64)
    c = np.concatenate([np.zeros(v.shape[:-1] + (1,)), np.cumsum(v, -1)], -1)
    i = np.arange(v.shape[-1])
    lo, hi = np.maximum(i - n // 2, 0), np.minimum(i - n // 2 + n, v.shape[-1])
    return (c[..., hi] - c[..., lo]) / (hi - lo)


def first_crossing(sm, theta, start: int) -> np.ndarray:
    """First index ``>= start`` where ``sm (..., n) >= theta`` (scalar or ``(...)``), -1 where there is none."""
    hit = sm[..., start:] >= np.asarray(theta, np.float64)[..., None]
    return np.where(hit.any(-1), hit.argmax(-1) + start, -1)


def timing(p, event: int, tol: int = ON_TIME) -> dict:
    """Fractions of crossing patches ``p`` (-1: none) before, within ``tol`` of, and after ``event``, and never."""
    p = np.asarray(p).reshape(-1)
    never = p < 0
    early, late = ~never & (p < event - tol), ~never & (p > event + tol)
    on = ~never & ~early & ~late
    return {k: round(float(v.mean()), 3) for k, v in (("early", early), ("on_time", on), ("late", late),
                                                      ("never", never))}


def pick_controls(stage_p, stage: int, W: int, horizon: int, n: int, avoid, min_frac: float = 0.8):
    """Up to ``n`` context ends ``c`` (the last true patch) with at least ``min_frac`` of the ``W - 1`` context
    patches in ``stage`` and the ``horizon`` patches after ``c`` all in ``stage``, clear of the patches ``avoid =
    (lo, hi)`` and of each other, spread over the night."""
    ok = []
    for c in range(W - 2, len(stage_p) - horizon - 1):
        if avoid[0] - horizon <= c <= avoid[1] + W - 2:
            continue
        ctx, fut = stage_p[c - W + 2:c + 1], stage_p[c + 1:c + 1 + horizon]
        if (fut == stage).all() and (ctx == stage).mean() >= min_frac:
            ok.append(c)
    picked = []
    for c in ok:
        if not picked or c >= picked[-1] + horizon + W:
            picked.append(c)
    if len(picked) > n:
        picked = [picked[i] for i in np.linspace(0, len(picked) - 1, n).round().astype(int)]
    return picked


def boot_diff(x, y, rng, n: int = 2000):
    """Bootstrap 95 % interval of ``mean(x) - mean(y)``, each resampled on its own."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1) - y[rng.integers(0, len(y), (n, len(y)))].mean(1)
    return [round(float(np.quantile(m, 0.025)), 3), round(float(np.quantile(m, 0.975)), 3)]


def decode_batch(codec, seq, dev, chunk: int = 8) -> np.ndarray:
    """Packed codes ``(B, n, groups)`` -> decoded waveforms ``(B, n * SPP)``."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(seq), chunk):
            c = torch.from_numpy(np.ascontiguousarray(seq[i:i + chunk])).to(dev)
            out.append(codec.decode_codes(c).float().cpu().numpy())
    return np.concatenate(out)


def stage_probs(codec, seq, first_patch: int, dev):
    """P(stage) of the codec's stage head on every whole epoch of the packed codes ``seq (B, n, groups)``, whose
    first patch is night patch ``first_patch``: ``(B, n_e, n_stages)`` and the epoch numbers ``(n_e,)``; ``None``
    without a head."""
    import torch

    head, sd = getattr(codec, "stage_head", None), int(getattr(codec, "sem_dims", 0) or 0)
    if head is None or not sd:
        return None, None
    e0 = -(-first_patch // EPP)
    e1 = (first_patch + seq.shape[1]) // EPP
    if e1 <= e0:
        return None, None
    a = e0 * EPP - first_patch
    with torch.no_grad():
        g = codec.fsq.lookup(torch.from_numpy(np.ascontiguousarray(seq[:, a:a + (e1 - e0) * EPP])).to(dev))
        g = g[..., :sd].float().reshape(len(seq) * (e1 - e0), EPP, sd)
        p = torch.softmax(head(g)[0].float(), -1).cpu().numpy()
    return p.reshape(len(seq), e1 - e0, -1), np.arange(e0, e1)


def true_entropy(m, codes, lo: int, hi: int, W: int, dev, batch: int = 32) -> np.ndarray:
    """Entropy (nats, summed over dimensions) of the plain next-patch prediction of each true patch ``lo .. hi - 1``
    from its ``W - 1`` true patches before."""
    out = []
    for i in range(lo, hi, batch):
        wins = [codes[t - W + 1:t + 1] for t in range(i, min(i + batch, hi))]
        _, ent = m.score_windows(wins, dev)
        out.append(ent[:, W - 1].sum(-1))
    return np.concatenate(out)


def load_bank(codes_dir: str, twin_dir: str, units, exclude: str, n: int, seed: int, L: int, dedup: bool = False):
    """``n`` real patches drawn uniformly (seed ``seed``) from the shift ``c0`` of every night of ``units`` in the
    dumps of A (``codes_dir``) and C (``twin_dir``) except ``exclude`` (``unit/sid``), among patches of epochs
    scored W, N1, N2, N3 or R; the same (night, patch) picks in both dumps. Returns the codes of A and C
    ``(n, L)``, the stage of the epoch of every pick, its night index and the night keys. ``dedup`` (sleep-lens#35)
    then drops every pick whose code row of A occurs more than once among the picks: real EEG does not repeat an
    exact code, identical rows come from constant (flat) stretches."""
    keys, ca, cc, st = [], [], [], []
    for u in units:
        for f in sorted(os.listdir(os.path.join(codes_dir, u))):
            key = f"{u}/{f[:-4]}"
            if not f.endswith(".npz") or key == exclude or not os.path.exists(os.path.join(twin_dir, u, f)):
                continue
            za, zc = np.load(os.path.join(codes_dir, u, f)), np.load(os.path.join(twin_dir, u, f))
            a_, c_ = za["c0"][:, :L], zc["c0"][:, :L]
            if len(a_) != len(c_) or int(za["e0"]) != int(zc["e0"]):
                continue
            s = np.full(len(a_), -1, np.int8)
            y = np.repeat(np.asarray(za["y"], np.int8), EPP)[:len(a_)]
            s[:len(y)] = y
            keys.append(key)
            ca.append(a_)
            cc.append(c_)
            st.append(s)
    assert keys, "ar_rollout: empty bank"
    stage = np.concatenate(st)
    night = np.concatenate([np.full(len(s), i, np.int16) for i, s in enumerate(st)])
    ok = np.flatnonzero((stage >= 0) & (stage <= 4))
    pick = np.sort(np.random.default_rng(seed).choice(ok, size=min(n, len(ok)), replace=False))
    A, C = np.concatenate(ca)[pick], np.concatenate(cc)[pick]
    if dedup:
        _, inv, cnt = np.unique(A, axis=0, return_inverse=True, return_counts=True)
        one = cnt[inv.ravel()] == 1
        A, C, pick = A[one], C[one], pick[one]
    return A, C, stage[pick], night[pick], keys


def bank_summary(starts, bent, bidx, bank_stage, step, W):
    """Draws over the bank of one AR and temperature: effective candidates ``exp(H)`` over the steps of the N2
    controls and of the starts of the transition; repetition (share of picks already drawn in the previous
    ``W - 1`` steps of the same rollout); share of picks from N3 epochs of their source night, per start of the
    transition before the change and over the readout window, against the N2 controls at the same steps."""
    ctl = [i for i, s in enumerate(starts) if s[0] == "N2"]
    trn = [i for i, s in enumerate(starts) if s[0] == "T"]

    def eff(ii):
        if not ii:
            return None
        v = np.exp(np.concatenate([bent[i, :, :starts[i][3]].ravel() for i in ii]))
        return {q: round(float(np.quantile(v, p)), 3) for q, p in (("q10", 0.1), ("median", 0.5), ("q90", 0.9))}

    def rep(ii):
        hit = tot = 0
        for i in ii:
            n = starts[i][3]
            t = np.arange(n)
            d = t[:, None] - t[None, :]
            seq = bidx[i, :, :n]
            hit += int((((seq[:, :, None] == seq[:, None, :]) & (d > 0) & (d <= W - 1)).any(-1)).sum())
            tot += seq.size
        return round(hit / tot, 4) if tot else None

    n3 = {i: bank_stage[np.maximum(bidx[i], 0)] == 3 for i in ctl + trn}  # (samples, steps)
    rows = []
    for i in trn:
        _, off, c, n = starts[i]
        r0 = max(step, c + 1)
        a0 = r0 - c - 1  # step that draws patch r0
        row = {"off": off, "gap": step - c,
               "n3_pre": round(float(n3[i][:, :a0].mean()), 3) if a0 > 0 else None,
               "n3_post": round(float(n3[i][:, a0:a0 + WIN].mean()), 3)}
        cv = [n3[k][:, a0:a0 + WIN].mean() for k in ctl if starts[k][3] >= a0 + WIN]
        row["n3_ctrl_post"] = round(float(np.mean(cv)), 3) if cv else None
        rows.append(row)
    bins = {}
    for a0, b0 in ((0, WIN // 2), (WIN // 2, WIN), (WIN, 2 * WIN), (2 * WIN, 3 * WIN)):
        v = [n3[k][:, a0:b0].mean() for k in ctl if starts[k][3] >= b0]
        bins[f"N2ctrl_{a0 + 1}_{b0}"] = round(float(np.mean(v)), 3) if v else None
    return {"eff_N2": eff(ctl), "eff_T": eff(trn), "repeat_N2": rep(ctl), "repeat_T": rep(trn),
            "n3_share": rows, "n3_share_ctrl": bins}


def decision_temperature(summ, temps, sampler: str, model: str = "A"):
    """The temperature of the decision rule: the first one for the free sampler; for the bank sampler the lowest
    with a median of at least 2 effective candidates over the steps of the N2 controls (the highest if none)."""
    if sampler != "bank":
        return {"temp": temps[0], "key": f"{model}_t0", "near_deterministic": None, "rule": "first temperature"}
    eff = {i: summ[f"{model}_t{i}"]["bank"]["eff_N2"]["median"] for i in range(len(temps))}
    order = sorted(range(len(temps)), key=lambda i: temps[i])
    ok = [i for i in order if eff[i] >= 2]
    di = ok[0] if ok else order[-1]
    return {"temp": temps[di], "key": f"{model}_t{di}", "near_deterministic": not ok,
            "eff_N2_median": {str(temps[i]): eff[i] for i in order},
            "rule": "lowest temperature with median exp(H) >= 2 over the steps of the N2 controls; else the highest"}


def main(argv=None):
    import torch

    from physioex.train.bin.eeg_ar import load_model
    from physioex.train.bin.patch_codec import load_codec

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--codec", required=True, help="codec run of A")
    ap.add_argument("--codes", required=True, help="codes dump of A")
    ap.add_argument("--ar", required=True, help="AR run on the codes of A")
    ap.add_argument("--twin-codec", required=True, help="codec run of C (zero-phase twin)")
    ap.add_argument("--twin-codes", required=True, help="codes dump of C")
    ap.add_argument("--twin-ar", required=True, help="AR run on the codes of C")
    ap.add_argument("--scan", required=True, help="concept_scan dump (ts, y, x_eeg; refs/, m1/, scale.json)")
    ap.add_argument("--units", default="mass_ss03", help="units searched in order for the transition")
    ap.add_argument("--night", default=None, help="unit/sid; default: the first night of --units with the transition")
    ap.add_argument("--stages", default="2,3", help="stage before and stage after (2 N2, 3 N3)")
    ap.add_argument("--side", type=int, default=6, help="epochs of each stage around the transition (as ar_horizon)")
    ap.add_argument("--starts", default="-150,-120,-90,-60,-45,-30,-20,-15,-10,-5,0,5,10,20,45",
                    help="context ends (last true patch) relative to the scorer's boundary, in patches")
    ap.add_argument("--after", type=int, default=60, help="patches rolled out after the change")
    ap.add_argument("--samples", type=int, default=32, help="rollouts per start")
    ap.add_argument("--temps", default="1.0,0.7", help="sampling temperatures; the first one is the primary")
    ap.add_argument("--controls", type=int, default=4, help="starts in stable N2 (half as many in stable N3)")
    ap.add_argument("--keep-waves", type=int, default=2,
                    help="rollouts of A kept as waves, per start of the transition and temperature")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampler", choices=("free", "bank"), default="free",
                    help="free: every code sampled from its softmax (#33); bank: real patches drawn by the AR (#34)")
    ap.add_argument("--bank-units", default="mass_ss03", help="units whose other nights make the bank")
    ap.add_argument("--bank-patches", type=int, default=300000, help="patches in the bank")
    ap.add_argument("--bank-seed", type=int, default=0)
    ap.add_argument("--bank-dedup", action="store_true", help="drop bank patches whose code row of A repeats (#35)")
    ap.add_argument("--issue", default="xmai-lab/sleep-lens#33")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = {}
    for name, cdir, rdir in (("A", a.codec, a.ar), ("C", a.twin_codec, a.twin_ar)):
        _, codec = load_codec(cdir, dev)
        run, model = load_model(rdir, dev)
        runs[name] = {"codec": codec.eval(), "model": model, "run": run}
    W = int(runs["A"]["run"]["args"]["window"])
    L = runs["A"]["model"].levels
    first, second = (int(v) for v in a.stages.split(","))
    temps = [float(v) for v in a.temps.split(",")]
    H = a.side * EPP
    min_ep = -(-(W + H) // EPP) + 1  # as ar_horizon, so that the same transition is found
    scale_js = json.load(open(os.path.join(a.scan, "scale.json")))
    cand = [a.night] if a.night else [f"{u}/{f[:-4]}" for u in a.units.split(",")
                                      for f in sorted(os.listdir(os.path.join(a.scan, u))) if f.endswith(".npz")]
    nd = j = None
    for key in cand:
        unit, sid = key.split("/")
        if not os.path.exists(os.path.join(a.twin_codes, unit, f"{sid}.npz")):
            continue
        nd = load_night(a, unit, sid, L, scale_js)
        if nd is None or nd["x_scan"] is None:
            continue
        j = pick_transition(nd["stage"], nd["n_ep"], a.side, first, second, min_ep)
        if j is not None:
            break
    if j is None:
        raise SystemExit("ar_rollout: no night with the transition")
    zc, za = np.load(os.path.join(a.twin_codes, unit, f"{sid}.npz")), np.load(os.path.join(a.codes, unit, f"{sid}.npz"))
    assert int(zc["e0"]) == int(za["e0"]) and len(zc["c0"]) == nd["P"], "ar_rollout: A and C dumps disagree"
    codes = {"A": nd["codes"], "C": np.ascontiguousarray(zc["c0"][:, :L]).astype(np.int64)}
    bank = b_stage = None
    if a.sampler == "bank":
        ba, bc, b_stage, b_night, b_keys = load_bank(a.codes, a.twin_codes, a.bank_units.split(","), nd["key"],
                                                     a.bank_patches, a.bank_seed, L, a.bank_dedup)
        bank = {"A": runs["A"]["model"].bank(ba), "C": runs["C"]["model"].bank(bc)}
        b_share = {s: round(float((b_stage == v).mean()), 4) for s, v in (("W", 0), ("N1", 1), ("N2", 2), ("N3", 3),
                                                                          ("R", 4))}
        print(f"[rollout] bank: {len(b_stage)} patches from {len(b_keys)} nights; stages {b_share} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    P, pb, sc = nd["P"], j * EPP, nd["scale"]
    stage_p = np.full(P, -1, np.int64)
    sp = nd["stage"].reshape(-1, TPP)[:, 0]
    stage_p[:len(sp)] = sp

    # the change, without stages: change point of the scan's delta power over the --side epochs around the boundary
    d_s = band_db(_raw_window(nd, pb - H, pb + H, sc))
    assert np.isfinite(d_s).all(), "ar_rollout: the scan misses epochs around the transition"
    si, r2 = change_point(d_s)
    step = pb - H + si
    offs = [int(v) for v in a.starts.split(",")]
    cs = [pb + o for o in offs]
    E = max(step + a.after, max(cs) + 1 + WIN)  # rollouts of the transition run to patch E - 1
    assert min(cs) >= W - 2 + WIN and max(cs) < E - 1 and E < P, "ar_rollout: starts outside the night"
    lo_all = min(cs) - WIN + 1
    gaps = [step - c for c in cs]
    h_need = max(max(g, 1) for g in gaps) + WIN  # furthest readout of a control
    n_t = E - min(cs) - 1
    c_n2 = pick_controls(stage_p, first, W, h_need, a.controls, (lo_all, E))
    if len(c_n2) < 2:
        c_n2 = pick_controls(stage_p, first, W, h_need, a.controls, (lo_all, E), min_frac=0.6)
    c_n3 = pick_controls(stage_p, second, W, 3 * EPP * 2, max(1, a.controls // 2), (lo_all, E))
    print(f"[rollout] {nd['key']}: boundary epoch {j} (patch {pb}); delta change point {step - pb:+d} patches "
          f"(R2 {r2:.3f}); starts {offs}; N2 controls {c_n2}; N3 controls {c_n3}", flush=True)
    starts = ([("T", o, pb + o, E - (pb + o) - 1) for o in offs] + [("N2", None, c, n_t) for c in c_n2]
              + [("N3", None, c, 3 * EPP * 2) for c in c_n3])
    n_max = max(s[3] for s in starts)
    save = {"pb": pb, "step": step, "E": E, "lo_all": lo_all, "offs": np.array(offs), "W": W, "temps": np.array(temps),
            "starts_kind": np.array([s[0] for s in starts]), "starts_c": np.array([s[2] for s in starts]),
            "starts_n": np.array([s[3] for s in starts]), "x_raw": _raw_window(nd, lo_all, E, sc),
            "stage": stage_p[lo_all:E]}
    if bank is not None:
        save["bank_stage"], save["bank_night"] = b_stage, b_night
    gen = torch.Generator(device=dev)
    rng = np.random.default_rng(a.seed)
    summ = {}
    for name, r in runs.items():
        m, codec = r["model"], r["codec"]
        mrg = getattr(codec, "receptive_patches", 1) + 1
        tw = decode_window(codec, codes[name], lo_all, E, [[]], dev)[0].astype(np.float32) * sc
        save[f"{name}_true_delta"], save[f"{name}_true_bb"] = band_db(tw), band_db(tw, 0.5, 30.0)
        if name == "A":
            save["A_true_wave"] = tw
        save[f"{name}_true_ent"] = true_entropy(m, codes[name], lo_all, E, W, dev).astype(np.float32)
        pt, et = stage_probs(codec, codes[name][lo_all:E][None], lo_all, dev)
        if pt is not None:
            save[f"{name}_true_pst"], save["true_epochs"] = pt[0].astype(np.float32), et
        ctrue = {}
        for kind, _, c, n in starts:  # true decode of every start's baseline and future (controls included)
            w = decode_window(codec, codes[name], c - WIN + 1, c + 1 + n, [[]], dev)[0] * sc
            ctrue[c] = band_db(w)
        for ti, temp in enumerate(temps):
            gen.manual_seed(a.seed + 1000 * ti)
            nS = len(starts)
            dl = np.full((nS, a.samples, WIN + n_max), np.nan, np.float32)
            bb = np.full_like(dl, np.nan)
            ent = np.full((nS, a.samples, n_max, 2), np.nan, np.float32)
            bent = np.full((nS, a.samples, n_max), np.nan, np.float32)
            bidx = np.full((nS, a.samples, n_max), -1, np.int32)
            pst, pep = [], []
            waves = []
            for si_, (kind, off, c, n) in enumerate(starts):
                ctx = torch.from_numpy(codes[name][c - W + 2:c + 1])
                if bank is None:  # mrg more patches: no edge in the decode
                    g, e = m.rollout(ctx, n + mrg, W, a.samples, temp, gen)
                else:
                    g, e, hb, bi = m.rollout_bank(ctx, bank[name], n + mrg, W, a.samples, temp, gen)
                    bent[si_, :, :n], bidx[si_, :, :n] = hb[:, :n].cpu().numpy(), bi[:, :n].cpu().numpy()
                g, e = g.numpy(), e.float().cpu().numpy()
                lo = c - WIN + 1
                seq = np.concatenate([np.repeat(codes[name][lo - mrg:c + 1][None], a.samples, 0), g], 1)
                wave = decode_batch(codec, seq, dev)[:, mrg * SPP:(mrg + WIN + n) * SPP] * sc  # patches lo .. c + n
                dl[si_, :, :WIN + n], bb[si_, :, :WIN + n] = band_db(wave), band_db(wave, 0.5, 30.0)
                sd = int(getattr(codec, "sem_dims", 0) or 0)
                ent[si_, :, :n, 0], ent[si_, :, :n, 1] = e[:, :n, :sd].sum(-1), e[:, :n, sd:].sum(-1)
                p, ep = stage_probs(codec, seq[:, mrg:mrg + WIN + n], lo, dev)
                pst.append(p)
                pep.append(ep)
                if name == "A" and kind == "T":
                    waves.append(wave[:a.keep_waves, WIN * SPP:].astype(np.float16))
            key = f"{name}_t{ti}"
            save[f"{key}_delta"], save[f"{key}_bb"], save[f"{key}_ent"] = dl, bb, ent
            if pst[0] is not None:
                n_e = max(len(v) for v in pep)
                pp = np.full((nS, a.samples, n_e, pst[0].shape[-1]), np.nan, np.float32)
                ee = np.full((nS, n_e), -1, np.int64)
                for i, (p, ep) in enumerate(zip(pst, pep)):
                    pp[i, :, :len(ep)], ee[i, :len(ep)] = p, ep
                save[f"{key}_pst"], save[f"{key}_pst_epochs"] = pp, ee
            if waves:
                wv = np.full((len(waves), a.keep_waves, n_max * SPP), np.nan, np.float16)
                for i, w in enumerate(waves):
                    wv[i, :, :w.shape[1]] = w
                save[f"{key}_waves"] = wv
            summ[key] = summarize(starts, dl, ctrue, pst, pep, ent, step, E, rng, save.get(f"{name}_true_pst"),
                                  save.get("true_epochs"), save[f"{name}_true_ent"], lo_all, stage_p)
            s0 = summ[key]
            if bank is not None:
                save[f"{key}_bank_ent"], save[f"{key}_bank_idx"] = bent, bidx
                s0["bank"] = bank_summary(starts, bent, bidx, b_stage, step, W)
            print(f"[rollout] {key} (T={temp}): horizon {s0['horizon']} patches; "
                  f"{[(x['off'], x['f'], x['timing']['on_time']) for x in s0['starts'] if x['kind'] == 'T']} "
                  + (f"drift N2 {s0['ctrl_drift']}; eff {s0['bank']['eff_N2']}, repeat {s0['bank']['repeat_N2']} "
                     if bank is not None else "") + f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **save)
    info = {"issue": a.issue, "sampler": a.sampler, "night": nd["key"], "stages": [first, second],
            "boundary_epoch": int(j),
            "boundary_patch": int(pb), "step_patch": int(step), "step_rel_s": (step - pb) * 2, "step_r2": round(r2, 4),
            "window": W, "after": a.after, "samples": a.samples, "temps": temps, "scale": sc,
            "controls": {"N2": c_n2, "N3": c_n3}, "summary": summ,
            "decision": decision_temperature(summ, temps, a.sampler), "host": socket.gethostname(),
            "minutes": round((time.time() - t0) / 60, 2), "args": vars(a)}
    if bank is not None:
        info["bank"] = {"units": a.bank_units, "patches": int(len(b_stage)), "nights": b_keys, "seed": a.bank_seed,
                        "dedup": a.bank_dedup,
                        "stage_share": b_share}
    json.dump(info, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"[rollout] -> {a.out} ({info['minutes']} min)", flush=True)


def summarize(starts, dl, ctrue, pst, pep, ent, step, E, rng, true_pst, true_ep, true_ent, lo_all, stage_p):
    """Readouts of one AR and temperature: per start of the transition, the rise over the readout window against
    the truth and the N2 controls at the same distance, the crossing time, P(N3), and the decision rule."""
    ctl = [i for i, s in enumerate(starts) if s[0] == "N2"]
    n3c = [i for i, s in enumerate(starts) if s[0] == "N3"]
    base = {s[2]: float(np.mean(ctrue[s[2]][:WIN])) for s in starts}  # true delta of the last minute of context
    rows = []
    for i, (kind, off, c, n) in enumerate(starts):
        if kind != "T":
            continue
        r0 = max(step, c + 1)  # the readout window: the minute after the change, or after the start if later
        h0 = r0 - c
        b = base[c]
        tr = ctrue[c]
        r_true = float(np.mean(tr[r0 - c + WIN - 1:r0 - c + 2 * WIN - 1])) - b
        rs = np.nanmean(dl[i, :, r0 - c + WIN - 1:r0 - c + 2 * WIN - 1], -1) - b
        rc = np.concatenate([np.nanmean(dl[k, :, h0 + WIN - 1:h0 + 2 * WIN - 1], -1) - base[starts[k][2]]
                             for k in ctl]) if ctl else np.array([np.nan])
        rct = [float(np.mean(ctrue[starts[k][2]][h0 + WIN - 1:h0 + 2 * WIN - 1])) - base[starts[k][2]] for k in ctl]
        theta = b + r_true / 2
        sm = smooth(dl[i, :, :WIN + n])
        cross = first_crossing(sm, theta, WIN)
        p_roll = np.where(cross >= 0, c - WIN + 1 + cross, -1)
        sm_t = smooth(tr)
        ct = first_crossing(sm_t, theta, WIN)
        p_true = int(c - WIN + 1 + ct) if ct >= 0 else -1
        fa = []
        for k in ctl:
            ck = starts[k][2]
            ck_cross = first_crossing(smooth(dl[k, :, :WIN + starts[k][3]]), base[ck] + r_true / 2, WIN)
            fa.append(np.where(ck_cross >= 0, ck - WIN + 1 + ck_cross - (ck - c), -1))  # on the start's clock
        row = {"kind": kind, "off": off, "c": c, "gap": step - c, "h0": h0, "r_true": round(r_true, 3),
               "r_pred": round(float(rs.mean()), 3), "r_ctrl": round(float(np.nanmean(rc)), 3),
               "r_ctrl_true": round(float(np.mean(rct)), 3) if rct else None,
               "diff_ci": boot_diff(rs, rc, rng) if ctl else None,
               "f": round(float((rs.mean() - np.nanmean(rc)) / r_true), 3) if abs(r_true) > 1e-6 else None,
               "timing": timing(p_roll, step), "timing_ctrl": timing(np.concatenate(fa), step) if fa else None,
               "cross_true": p_true - step if p_true >= 0 else None,
               "cross_med": (int(np.median(p_roll[p_roll >= 0])) - step) if (p_roll >= 0).any() else None}
        if pst[i] is not None:
            ep, pp = pep[i], pst[i]
            sel = (ep * EPP >= r0) & ((ep + 1) * EPP <= r0 + WIN)
            row["pN3_pred"] = round(float(pp[:, sel, 3].mean()), 3)
            if true_pst is not None:
                row["pN3_true"] = round(float(true_pst[np.isin(true_ep, ep[sel]), 3].mean()), 3)
            pc = []
            for k in ctl:
                ek, pk, ck = pep[k], pst[k], starts[k][2]
                pc.append(pk[:, (ek * EPP >= ck + h0) & ((ek + 1) * EPP <= ck + h0 + WIN), 3].mean())
            row["pN3_ctrl"] = round(float(np.mean(pc)), 3) if pc else None
        if c < step and ctl:  # the decision rule (module docstring)
            degraded = abs(row["r_ctrl"]) >= abs(r_true) / 2
            row["degraded"] = bool(degraded)
            row["pass"] = bool(not degraded and row["f"] is not None and row["f"] >= 0.5 and row["diff_ci"][0] > 0
                               and row["timing"]["on_time"] > row["timing_ctrl"]["on_time"])
        rows.append(row)
    passing = [r["gap"] for r in rows if r.get("pass")]
    drift = {}
    for h in (WIN, 2 * WIN, 4 * WIN, 6 * WIN):
        v = [np.nanmean(smooth(dl[k, :, :WIN + starts[k][3]])[:, WIN - 1 + h]) - base[starts[k][2]]
             for k in ctl if starts[k][3] > h]
        drift[f"N2_{h}"] = round(float(np.mean(v)), 3) if v else None
        v = [np.nanmean(smooth(dl[k, :, :WIN + starts[k][3]])[:, WIN - 1 + h]) - base[starts[k][2]]
             for k in n3c if starts[k][3] > h]
        drift[f"N3_{h}"] = round(float(np.mean(v)), 3) if v else None
    st_true = stage_p[lo_all:E]
    ent_true = {s: round(float(true_ent[st_true == v].mean()), 2) for s, v in (("N2", 2), ("N3", 3))
                if (st_true == v).any()}
    e_tot = np.nansum(ent, -1)  # (starts, samples, steps)
    ent_roll = {f"steps_{a0 + 1}_{b0}": round(float(np.nanmean(e_tot[ctl, :, a0:b0])), 2) if ctl else None
                for a0, b0 in ((0, 10), (50, 100), (150, 200))}
    return {"starts": rows, "horizon": max(passing) if passing else None, "passing_gaps": passing,
            "ctrl_drift": drift, "entropy_true": ent_true, "entropy_rollout_N2ctrl": ent_roll}


if __name__ == "__main__":
    main()
