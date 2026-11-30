"""Surprise of a patch seen from k patches back: the horizon profile of the PatchAR (sleep-lens#17, demo).

For a target patch t and a horizon k, ``s_t(k) = sum_l (nll_l - H_l)`` of patch t predicted from the patches up to
``t - k``. k = 1 is the plain next-patch prediction (layout ``[BOS] ...``). k = 2 .. max_span + 1 uses the FIM layout
``[PRE] t-W+1 .. t-k [SUF] t [MID] t-k+1 .. t-1``: its SUF place predicts patch t with the k - 1 patches before it
hidden. The AR was trained on holes of 1 .. max_span patches (``eeg_ar fit --fim --max-span``), so nothing is
trained again and nothing is sampled. ``D_t = s_t(K) - s_t(1)`` is what the last K - 1 patches add to the
prediction of patch t: flat profiles in stable background, a step after a change of state.

One night and one stage transition (default: the first night of ``--units`` with ``--side`` epochs of N2 followed by
``--side`` epochs of N3, all in the scan), with the ARs of the two T1 tokenizers: A (the codec) and C (its zero-phase
twin). For each target patch of the window and each k it keeps the nll and entropy per part (g_s and the rest) and
the prediction decoded with the other patches true: the expected FSQ values (mean), the most likely value of each
dimension (mode) and one draw from the factorised distribution, with their distance to the decode of the true codes.

    python -m physioex.train.bin.ar_horizon --codec A --codes A/dump --ar AR_A \\
        --twin-codec C --twin-codes C/dump --twin-ar AR_C --scan SCAN --units mass_ss03 --out OUT.npz

``OUT.npz`` holds signal (scan signal, decoded patches): private pages only, never in a repository or an issue.
``OUT.json`` holds the choice of the night and aggregate numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time

import numpy as np

from physioex.train.bin.surprise_counterfactual import EPP, SPP, TPP, T, _raw_window, decode_window, load_night

MASK_KEYS = ("slow_wave", "k_complex_rule", "spindle_rule", "m1:kc_m1", "m1:arousal_m1")


def pick_transition(stage_tok, n_ep: int, side: int, first: int, second: int, min_ep: int):
    """First epoch j >= ``min_ep`` with ``side`` epochs of ``first`` before it and ``side`` epochs of ``second`` from
    it (stages per token, -1 outside the scan), or None."""
    y = np.asarray(stage_tok).reshape(n_ep, T)[:, 0]
    for j in range(max(side, min_ep), n_ep - side + 1):
        if (y[j - side:j] == first).all() and (y[j:j + side] == second).all():
            return j
    return None


def horizon_logp(model, codes, targets, ks, W: int, device, batch: int = 64) -> np.ndarray:
    """Log-probabilities ``(n_t, n_k, L, V)`` of patch t predicted from the patches up to ``t - k``, for the unpacked
    codes ``(P, L)`` of one night; ``model`` is a :class:`physioex.models.eeg_ar.PatchAR` with one vocabulary, ``W``
    its window (context, hole and target). Every target needs ``t >= W - 1``."""
    import torch

    items, place = [], []
    for t in targets:
        assert t >= W - 1, (t, W)
        win = codes[t - W + 1:t + 1]
        for k in ks:
            assert 1 <= k <= W - 1, (k, W)
            items.append((win, None if k == 1 else (W - k, W - 1)))
            place.append(W - 1 if k == 1 else W - k + 1)  # the place whose target is patch t (window patch W - 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(items), batch):
            b = {kk: v.to(device) for kk, v in model.make_batch(items[i:i + batch]).items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h = model.hidden(b["codes"], b["kind"], b["src"], b["pos"])
            idx = torch.as_tensor(place[i:i + batch], device=device)
            lps = model.log_probs(h[torch.arange(len(idx), device=device), idx].float())
            assert len(lps) == 1, "ar_horizon: one vocabulary for every level"
            out.append(lps[0].float().cpu().numpy())
    lp = np.concatenate(out)
    return lp.reshape(len(targets), len(ks), *lp.shape[1:])


def fsq_table(codec, groups: int, group: int, levels: int, device) -> np.ndarray:
    """FSQ value of each level index for every dimension, ``(levels, dims)``, read through the codec's lookup."""
    import torch

    unit = sum(levels ** j for j in range(group))  # the packed code with the same index in every dimension
    c = (torch.arange(levels, device=device) * unit)[:, None, None].expand(levels, 1, groups).contiguous()
    with torch.no_grad():
        return codec.fsq.lookup(c)[:, 0].float().cpu().numpy()


def decode_predictions(codec, codes, targets, qs, scale: float, device) -> np.ndarray:
    """Patch t decoded with its FSQ values replaced by each prediction ``qs[i] (n_t, n_k, dims)`` and the other
    patches true: ``(n_t, n_k, len(qs), SPP)`` in the units of the scan (decoded values x ``scale``)."""
    import torch

    m = getattr(codec, "receptive_patches", 1) + 1  # as decode_window: equal to the decode of the whole night
    n_k = qs[0].shape[1]
    out = np.zeros((len(targets), n_k, len(qs), SPP), np.float32)
    with torch.no_grad():
        for i, t in enumerate(targets):
            zq = codec.embed(torch.from_numpy(np.ascontiguousarray(codes[t - m:t + m + 1])[None]).to(device))
            q = torch.from_numpy(np.stack([qq[i] for qq in qs], 1).reshape(n_k * len(qs), -1)).float().to(device)
            z = zq.repeat(len(q), 1, 1)
            z[:, m] = codec.fsq_out(q).to(z.dtype)
            y = codec.decode(z).float().cpu().numpy()[:, m * SPP:(m + 1) * SPP] * scale
            out[i] = y.reshape(n_k, len(qs), SPP)
    return out


def _profile(S, sel):
    return [round(float(v), 3) for v in S[sel].mean(0)]


def recon_metrics(pred, true, fs: float = 100.0):
    """Decoded prediction ``pred (n_t, n_k, SPP)`` against the decode of the true codes ``true (n_t, SPP)``:
    Pearson correlation, log-spectral distance (dB, 0.5 - 30 Hz) and log10 of the delta power ratio (0.5 - 2 Hz),
    each ``(n_t, n_k)``."""
    t = true[:, None]
    pc, tc = pred - pred.mean(-1, keepdims=True), t - t.mean(-1, keepdims=True)
    corr = (pc * tc).sum(-1) / np.sqrt((pc ** 2).sum(-1) * (tc ** 2).sum(-1) + 1e-12)
    f = np.fft.rfftfreq(pred.shape[-1], 1 / fs)
    pp, pt = np.abs(np.fft.rfft(pred, axis=-1)) ** 2 + 1e-12, np.abs(np.fft.rfft(t, axis=-1)) ** 2 + 1e-12
    band = (f >= 0.5) & (f <= 30)
    lsd = np.sqrt(((10 * np.log10(pp[..., band] / pt[..., band])) ** 2).mean(-1))
    d = (f >= 0.5) & (f <= 2)
    dlog = np.log10(pp[..., d].sum(-1) / pt[..., d].sum(-1))
    return corr, lsd, dlog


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
    ap.add_argument("--side", type=int, default=6, help="epochs of each stage around the transition (targets)")
    ap.add_argument("--kmax", type=int, default=0, help="largest horizon; 0: max_span + 1 of the AR run")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = {}
    for name, cdir, ddir, rdir in (("A", a.codec, a.codes, a.ar), ("C", a.twin_codec, a.twin_codes, a.twin_ar)):
        _, codec = load_codec(cdir, dev)
        run, model = load_model(rdir, dev)
        runs[name] = {"codec": codec.eval(), "model": model, "run": run, "dump": ddir}
    W = int(runs["A"]["run"]["args"]["window"])
    kmax = a.kmax or int(runs["A"]["run"]["args"].get("max_span", 10)) + 1
    ks = np.arange(1, kmax + 1)
    L = runs["A"]["model"].levels
    first, second = (int(v) for v in a.stages.split(","))
    H = a.side * EPP
    min_ep = -(-(W + H) // EPP) + 1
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
        raise SystemExit("ar_horizon: no night with the transition")
    zc = np.load(os.path.join(a.twin_codes, unit, f"{sid}.npz"))
    za = np.load(os.path.join(a.codes, unit, f"{sid}.npz"))
    assert int(zc["e0"]) == int(za["e0"]) and len(zc["c0"]) == nd["P"], "ar_horizon: A and C dumps disagree"
    codes = {"A": nd["codes"], "C": np.ascontiguousarray(zc["c0"][:, :L]).astype(np.int64)}
    pb = j * EPP
    targets = np.arange(pb - H, pb + H)
    print(f"[horizon] {nd['key']}: transition {first}->{second} at epoch {j} (patch {pb}), W {W}, k 1..{kmax}, "
          f"{len(targets)} targets", flush=True)
    lo, hi = int(targets[0]), int(targets[-1]) + 1
    save = {"targets": targets, "ks": ks, "pb": pb, "x_raw": _raw_window(nd, lo, hi, nd["scale"]),
            "stage": nd["stage"][lo * TPP:hi * TPP]}
    for mk in MASK_KEYS:
        if mk in nd["masks"]:
            save["mask_" + mk.replace(":", "_")] = nd["masks"][mk][lo * TPP:hi * TPP]
    rel = targets - pb
    groups = {"N2": rel < -2 * EPP, "bordo": np.abs(rel) < EPP, "N3": rel >= 2 * EPP}  # >= 1 min / within 30 s
    rng = np.random.default_rng(0)
    summ = {}
    for name, r in runs.items():
        m, codec = r["model"], r["codec"]
        cu = m.unpack(codes[name])
        lp = horizon_logp(m.model, cu, targets, ks, W, dev)  # (n_t, n_k, dims, levels)
        tgt = cu[targets].astype(np.int64)
        nll = -np.take_along_axis(lp, tgt[:, None, :, None], -1)[..., 0]
        p = np.exp(lp)
        ent = -(p * lp).sum(-1)
        sd = int(getattr(codec, "sem_dims", 0) or 0)
        for part, sl in (("sem", slice(0, sd)), ("det", slice(sd, None))):
            save[f"{name}_nll_{part}"] = nll[..., sl].sum(-1).astype(np.float32)
            save[f"{name}_ent_{part}"] = ent[..., sl].sum(-1).astype(np.float32)
        table = fsq_table(codec, m.levels, m.group, m.fsq_levels, dev)  # (levels, dims)
        q_mean = (p * table.T[None, None]).sum(-1)
        dims = np.arange(table.shape[1])
        q_mode = table[lp.argmax(-1), dims]
        u = rng.random(p.shape[:-1])[..., None]  # one draw from the factorised distribution
        q_draw = table[np.minimum((p.cumsum(-1) < u).sum(-1), p.shape[-1] - 1), dims]
        pred = decode_predictions(codec, codes[name], targets, [q_mean, q_mode, q_draw], nd["scale"], dev)
        true = decode_window(codec, codes[name], lo, hi, [[]], dev)[0].astype(np.float32) * nd["scale"]
        save[f"{name}_pred"], save[f"{name}_true"] = pred, true
        S = {"tot": (nll - ent).sum(-1), "sem": (nll - ent)[..., :sd].sum(-1), "det": (nll - ent)[..., sd:].sum(-1)}
        summ[name] = {part: {g: _profile(v, sel) for g, sel in groups.items()} for part, v in S.items()}
        summ[name]["D_tot"] = {g: round(float((S["tot"][sel, -1] - S["tot"][sel, 0]).mean()), 3)
                               for g, sel in groups.items()}
        corr, lsd, dlog = recon_metrics(pred[:, :, 0].astype(np.float64), true.reshape(len(targets), SPP))
        save[f"{name}_corr"], save[f"{name}_lsd"], save[f"{name}_dlog_delta"] = corr, lsd, dlog
        summ[name]["recon_mean"] = {m: {g: _profile(v, sel) for g, sel in groups.items()}
                                    for m, v in (("corr", corr), ("lsd_db", lsd), ("dlog_delta", dlog))}
        print(f"[horizon] {name}: S_tot(k=1) N2 {summ[name]['tot']['N2'][0]:.1f} bordo "
              f"{summ[name]['tot']['bordo'][0]:.1f} N3 {summ[name]['tot']['N3'][0]:.1f}; D_tot {summ[name]['D_tot']} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **save)
    info = {"issue": "sleep-lens#17", "night": nd["key"], "stages": [first, second], "boundary_epoch": int(j),
            "boundary_patch": int(pb), "boundary_h": round(pb * SPP / 100 / 3600, 3), "window": W, "kmax": int(kmax),
            "side": a.side, "scale": nd["scale"], "sem_dims": sd, "groups": {g: int(s.sum()) for g, s in groups.items()},
            "summary": summ, "host": socket.gethostname(), "minutes": round((time.time() - t0) / 60, 2),
            "args": vars(a)}
    json.dump(info, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"[horizon] -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
