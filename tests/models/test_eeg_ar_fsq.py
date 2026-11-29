"""PatchAR on FSQ codes (T3, xmai-lab/sleep-lens#28): unpacking of the codec's packed codes, the wrapper that takes
packed codes, fit and score of a synthetic FSQ dump with the surprise split into ``g_s`` and the rest, and the
score keys of ``surprise_eval``. CPU, tiny models."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from physioex.models.eeg_ar import FSQPatchAR, PatchAR, fsq_pack, fsq_unpack
from physioex.models.patch_codec import FSQ

G, GROUP, LEV = 3, 4, 9  # 3 packed codes of 4 dimensions with 9 levels: 12 levels for the AR


def test_unpack_matches_the_fsq_digits_and_packs_back():
    rng = np.random.default_rng(0)
    r = rng.integers(-4, 5, (7, 5, G * GROUP))
    fsq = FSQ(G, GROUP, LEV)
    codes = fsq.codes_of(torch.from_numpy(r)).numpy()
    u = fsq_unpack(codes, GROUP, LEV)
    assert u.shape == r.shape and (u == r + 4).all()
    assert (fsq_pack(u, GROUP, LEV) == codes).all()
    assert np.allclose(fsq.lookup(torch.from_numpy(codes)).numpy() * 4, r)  # the codec reads the same values


def test_wrapper_scores_and_infills_packed_codes():
    torch.manual_seed(0)
    m = FSQPatchAR(PatchAR([LEV] * (G * GROUP), d_model=32, layers=2, heads=4), GROUP, LEV).eval()
    assert m.levels == G and m.dims == G * GROUP
    w = np.random.default_rng(1).integers(0, LEV ** GROUP, (2, 20, G))
    n, e = m.score_windows(list(w))
    assert n.shape == (2, 20, G * GROUP) and np.isfinite(n).all() and (e >= 0).all()
    ref, _ = m.model.score_windows([fsq_unpack(x, GROUP, LEV) for x in w])
    assert np.allclose(n, ref)
    f = m.infill(torch.from_numpy(w[0]), 5, 8, 4, 1.0, torch.Generator().manual_seed(0))
    assert f.shape == (4, 3, G) and int(f.min()) >= 0 and int(f.max()) < LEV ** GROUP


def _fsq_dump(root, n_train=12, n_eval=2, P=400, sem=4):
    """Synthetic FSQ dump: dimension 0 repeats with period 5 (predictable), the others are noise."""
    rng = np.random.default_rng(0)
    meta = {"nights": {}, "levels": G, "n_codes": LEV ** GROUP, "offsets": [0, 50, 100, 150], "patch": 200,
            "fs": 100, "fsq": {"group": GROUP, "levels": LEV, "groups": G, "dims": G * GROUP, "sem_dims": sem}}
    for i in range(n_train + n_eval):
        key = f"u{i % 2}/n{i}"
        grids = {}
        for g in ("c0", "c50", "c100", "c150"):
            d = rng.integers(0, LEV, (P, G * GROUP))
            d[:, 0] = np.arange(P) % 5
            grids[g] = fsq_pack(d, GROUP, LEV).astype(np.int16)
        os.makedirs(root / key.split("/")[0], exist_ok=True)
        np.savez(root / f"{key}.npz", **grids, e0=0, n=P * 200, y=np.full(P * 200 // 3000, 2))
        meta["nights"][key] = {"group": "train" if i < n_train else "eval"}
    json.dump(meta, open(root / "meta.json", "w"))


def test_fit_and_score_split_the_surprise_by_part(tmp_path):
    from physioex.train.bin import eeg_ar

    dump, run = tmp_path / "dump", tmp_path / "run"
    dump.mkdir()
    _fsq_dump(dump)
    eeg_ar.main(["fit", "--dump", str(dump), "--out", str(run), "--model", "patch", "--window", "30",
                 "--d-model", "32", "--layers", "2", "--heads", "4", "--batch", "8", "--steps", "60",
                 "--eval-every", "30", "--val-windows", "16", "--heldout-per-night", "2", "--warmup", "10"])
    r = json.load(open(run / "run.json"))
    assert r["args"]["fsq"] == [GROUP, LEV] and r["args"]["levels"] == G * GROUP and r["args"]["dump_levels"] == G
    assert r["args"]["parts"] == [["sem", 0, 4], ["det", 4, G * GROUP]]
    ev = json.load(open(run / "eval.json"))
    parts = ev["val"]["nll_parts"]
    assert set(parts) == {"sem", "det"} and abs(parts["sem"] + parts["det"] - ev["val"]["nll_patch"]) < 1e-3
    assert parts["sem"] < 4 * np.log(LEV)  # dimension 0 is predictable: g_s below the uniform after 60 steps
    eeg_ar.main(["score", "--run", str(run), "--groups", "eval", "--hop", "15"])
    out = run / "surprise"
    m = json.load(open(out / "meta.json"))
    assert m["nll_ent_parts"] == [["sem", 0, 4], ["det", 4, G * GROUP]] and len(m["nights"]) == 2
    z = np.load(out / "u0" / "n12.npz")
    assert z["nll0"].shape[1] == 2 and {"s", "s_sem", "s_det"} <= set(z.files)
    ok = np.isfinite(z["s"])
    assert ok.any() and np.allclose(z["s"][ok], z["s_sem"][ok] + z["s_det"][ok], atol=1e-2)
    _, model = eeg_ar.load_model(str(run), torch.device("cpu"))
    assert isinstance(model, FSQPatchAR) and model.levels == G
