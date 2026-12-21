"""Cache v2 reader and cache-only mode (docs/CACHE_V2_SPEC.md §4, §5.1, §5.6, §7)."""

import multiprocessing as mp
import pickle
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from physioex.data.cache_v2 import (
    CacheOnlyError,
    load_night,
    open_cache,
    plan_dataset,
    readonly_v1_cache,
    resample_night,
    write_dataset,
)
from physioex.data.cleaning.night import CLEAN_CHANNELS
from physioex.data.collate import dict_collate_fn
from physioex.data.events import SleepEvent
from physioex.data.steps.normalize import clean_pipelines

from tests.test_cache_v2_writer import EP, SynDataset

NIGHT_REQS = ["EEG_clean", "EOG_clean", "EMG_clean", "EMG_ENV_clean"]


class SynEv(SynDataset):
    """SynDataset with events and a dataset-specific split override."""

    DATASET_NAME = "syn_v2ev"

    def _read_subject_events(self, spec):
        return [
            SleepEvent("arousal", "ASDA arousal", 5.0, 3.0),  # before every window
            SleepEvent("respiratory", "Hypopnea", 80 * EP + 7.0, 40.0),
            SleepEvent("limb_movement", "PLM", 150 * EP, 1.0),
        ]

    def get_splits(self, fold=0):
        ids = [s.subject_id for s in self._subjects]
        rot = ids[fold % len(ids) :] + ids[: fold % len(ids)]
        return rot[:-1], [], rot[-1:]


class SynEvSub(SynEv):
    """Variant sharing the folder of SynEv (same labels/signals, subject subset)."""

    DATASET_NAME = "syn_v2ev_b"
    CACHE_NAME = "syn_v2ev"

    def _list_subjects(self):
        return [s for s in super()._list_subjects() if s.subject_id in ("b", "c")]


class SynEvRev2(SynEv):
    LABELS_REVISION = 2


def _raw(tmp, cls=SynEv, **kw):
    (tmp / "raw").mkdir(parents=True, exist_ok=True)
    args = dict(
        root=str(tmp / "raw"),
        channels=list(NIGHT_REQS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_enabled=False,
    )
    args.update(kw)
    return cls(**args)


def _co(tmp, cls=SynEv, **kw):
    args = dict(
        root=str(tmp / "does-not-exist"),
        channels=list(NIGHT_REQS),
        pipelines=clean_pipelines(),
        sequence_length=1,
        cache_dir=str(tmp / "cache"),
        cache_only=True,
    )
    args.update(kw)
    return cls(**args)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("v2r")
    with readonly_v1_cache():
        ds = _raw(tmp, channels=list(CLEAN_CHANNELS))
        root = write_dataset(plan_dataset(ds), tmp / "cache" / "v2", n_workers=1)
        sub = _raw(tmp, SynEvSub, channels=list(CLEAN_CHANNELS))
        write_dataset(plan_dataset(sub), tmp / "cache" / "v2", append=True)
    return tmp, root


# ----------------------------------------------------------------------------------------------
# reader / public API
# ----------------------------------------------------------------------------------------------


def test_reader_round_trip(built):
    tmp, root = built
    c = open_cache("syn_v2ev", root=tmp / "cache" / "v2")
    assert c.subjects == ["a", "b"]  # "c" excluded (no sleep), canonical order
    assert c.excluded() == {"c": "no_sleep"}
    ref = _raw(tmp)
    for sid in c.subjects:
        spec = ref._spec_for(sid)
        w = c.window(sid)
        lo, n = w["rec_first_epoch"], w["n_epochs"]
        for i, req in enumerate(ref.channels):
            full = ref._load_or_compute_channel(spec, ref._resolved[sid][i])
            want = np.asarray(full, np.float32).astype(np.float16)[lo : lo + n]
            x, fs = c.signal(sid, req)
            assert x.dtype == np.float16 and not x.flags.writeable
            assert x.shape == (n, int(round(fs * EP)))
            np.testing.assert_array_equal(x.view(np.uint16), want.view(np.uint16))
            x2, fs2 = load_night("syn_v2ev", sid, req.replace("_clean", ""), root=tmp / "cache" / "v2")
            assert fs2 == fs and np.array_equal(x2.view(np.uint16), x.view(np.uint16))
        np.testing.assert_array_equal(
            c.labels(sid), np.asarray(ref._load_or_compute_labels(spec))[lo : lo + n]
        )
        assert c.labels(sid).dtype == np.int8
        assert c.header(sid)["patient_meta"] == {"age": "50", "sex": "F"}
        assert c.has_channel(sid, "EEG") and c.has_channel(sid, "EEG_clean")
    assert c.channel_fs("a", "EMG") == 200.0 and c.channel_fs("b", "EMG") == 100.0


def test_events_relative_to_window(built):
    tmp, _ = built
    c = open_cache(SynEv, root=tmp / "cache" / "v2")
    for sid in c.subjects:
        lo = c.window(sid)["rec_first_epoch"]
        orig = c.events_original(sid)
        rel = c.events(sid)
        assert len(rel) == len(orig) == 3
        for o, r in zip(orig, rel):
            assert r["onset_sec"] == pytest.approx(o["onset_sec"] - lo * EP)
        assert rel[0]["onset_sec"] < 0  # outside the window, kept


def test_variant_selection(built):
    tmp, _ = built
    r = tmp / "cache" / "v2"
    assert open_cache("syn_v2ev", root=r).subjects == ["a", "b"]
    v = open_cache("syn_v2ev", root=r, variant="syn_v2ev_b")
    assert v.subjects == ["b"] and v.variant == "syn_v2ev_b"
    assert open_cache(SynEvSub, root=r).subjects == ["b"]  # class -> its own variant
    with pytest.raises(CacheOnlyError, match="variant"):
        open_cache("syn_v2ev", root=r, variant="nope")
    with pytest.raises(CacheOnlyError):
        v.signal("a", "EEG")  # not in this variant
    # cache-only dataset of the variant
    ds = _co(tmp, SynEvSub)
    assert ds.get_subjects() == ["b"]
    tr, va, te = ds.get_splits(0)
    assert set(tr + va + te) <= {"b"}


def test_resample_night():
    x = np.random.default_rng(0).normal(size=(4, 3000)).astype(np.float16)
    y = resample_night(x, 100, 200)
    assert y.shape == (4, 6000) and y.dtype == np.float32
    assert resample_night(x.reshape(-1), 100, 50).shape == (6000,)


# ----------------------------------------------------------------------------------------------
# cache-only BaseDataset
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "opts",
    [
        dict(),
        dict(trim_excess_wake=False),
        dict(trim_mode="main_period"),
        dict(trim_mode="main_period", trim_excess_wake=False),
    ],
)
def test_labels_runtime_options_match_raw(built, opts):
    tmp, _ = built
    raw, co = _raw(tmp, **opts), _co(tmp, **opts)
    c = co._v2
    for sid in co.get_subjects():
        lo, n = c.window(sid)["rec_first_epoch"], c.n_epochs(sid)
        want = np.asarray(raw._get_labels(raw._spec_for(sid)))[lo : lo + n]
        got = np.asarray(co._get_labels(co._spec_for(sid)))
        np.testing.assert_array_equal(got, want)
        assert co._n_epochs[sid] == n  # the window, not the whole recording


def test_subjects_splits_headers(built):
    tmp, _ = built
    raw, co = _raw(tmp), _co(tmp)
    kept = set(co.get_subjects())
    assert co.get_subjects() == [s for s in raw.get_subjects() if s in kept]
    for f in range(5):
        want = tuple([s for s in part if s in kept] for part in raw.get_splits(f))
        assert co.get_splits(f) == want  # the subclass override is served from the index
    with pytest.raises(CacheOnlyError, match="fold 7"):
        co.get_splits(7)
    p = co.probe("a")
    assert p["duration_sec"] == raw.probe("a")["duration_sec"]
    assert p["available_channels"] == raw.probe("a")["available_channels"]
    assert co.get_subject_metadata("a")["clean_level"] is not None
    assert co.get_clean_diagnostics("a")["window_s"] == list(co._night_window(co._spec_for("a")))


def test_items_match_raw_inside_window(built):
    tmp, _ = built
    L = 5
    raw, co = _raw(tmp, sequence_length=L), _co(tmp, sequence_length=L)
    c = co._v2
    rng = random.Random(0)
    for _ in range(20):
        k = rng.randrange(len(co))
        it = co[k]
        sid = it["subject"]["id"]
        lo = c.window(sid)["rec_first_epoch"]
        e0 = int(it["epoch_indices"][0])
        spec = raw._spec_for(sid)
        ref = raw._build_item(spec, lo + e0, lo + e0 + L)
        assert it["channel_order"] == ref["channel_order"]
        for key in it["channel_order"]:
            got = it["signals"][key].numpy()
            want = ref["signals"][key].numpy().astype(np.float16).astype(np.float32)
            np.testing.assert_array_equal(got, want, err_msg=f"{sid}/{key}@{e0}")
            assert it["channel_info"][key]["fs_out"] == ref["channel_info"][key]["fs_out"]
            assert it["channel_info"][key]["pipeline_hash"] == ref["channel_info"][key]["pipeline_hash"]
        np.testing.assert_array_equal(it["labels"].numpy(), ref["labels"].numpy())
        assert [[d["concept"] for d in ep] for ep in it["events"]] == [
            [d["concept"] for d in ep] for ep in ref["events"]
        ]
    batch = dict_collate_fn([co[i] for i in range(4)])  # same subject: one EMG rate
    assert batch["labels"].shape == (4, L)


def test_dataloader_fork_and_pickle(built):
    tmp, _ = built
    # EEG/EOG only: EMG keeps its native rate (200 vs 100 Hz here), which no collate can stack
    co = _co(tmp, sequence_length=5, channels=["EEG_clean", "EOG_clean"])
    co[0]  # open handles in the parent
    dl = torch.utils.data.DataLoader(
        co, batch_size=8, num_workers=2, collate_fn=dict_collate_fn,
        multiprocessing_context="fork",
    )
    n = sum(b["labels"].shape[0] for b in dl)
    assert n == len(co)
    co2 = pickle.loads(pickle.dumps(co))
    assert co2.cache_only and co2._v2._mm == {}
    a, b = co[3], co2[3]
    for key in a["channel_order"]:
        assert torch.equal(a["signals"][key], b["signals"][key])
    assert co2.get_splits(1) == co.get_splits(1)


def _child(c, q):
    pid_before = c._pid
    x, _ = c.signal("a", "EEG")
    q.put((pid_before, c._pid, float(np.asarray(x, np.float32).sum()), len(c._mm)))


def test_fork_reopens_memmaps(built):
    tmp, _ = built
    c = open_cache("syn_v2ev", root=tmp / "cache" / "v2")
    x, _ = c.signal("a", "EEG")
    parent_pid = c._pid
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(c, q))
    p.start()
    before, after, s, nmm = q.get(timeout=60)
    p.join(30)
    assert before == parent_pid and after != parent_pid and nmm == 1
    assert s == float(np.asarray(x, np.float32).sum())


# ----------------------------------------------------------------------------------------------
# negatives
# ----------------------------------------------------------------------------------------------


def test_missing_index_profile_channel(built, tmp_path):
    tmp, root = built
    r = tmp / "cache" / "v2"
    with pytest.raises(CacheOnlyError, match="profile 'p-000000000000'"):
        open_cache("syn_v2ev", profile="p-000000000000", root=r)
    (tmp_path / "v2" / "syn_v2ev" / "clean").mkdir(parents=True)
    with pytest.raises(CacheOnlyError, match="index 'clean'") as ei:
        open_cache("syn_v2ev", root=tmp_path / "v2")
    assert ei.value.dataset == "syn_v2ev"
    with pytest.raises(CacheOnlyError, match="profile"):
        _co(tmp_path, cache_dir=str(tmp_path / "empty"))
    c = open_cache("syn_v2ev", root=r)
    with pytest.raises(CacheOnlyError, match="channel ECG") as ei:
        c.signal("a", "ECG_clean")
    assert ei.value.subject == "a" and "was not built" in str(ei.value)
    with pytest.raises(CacheOnlyError, match="channel ECG"):
        _co(tmp, channels=["EEG_clean", "ECG_clean"])
    with pytest.raises(CacheOnlyError, match="channel 'EEG'"):
        _co(tmp, channels=["EEG"])  # raw modality request
    with pytest.raises(CacheOnlyError, match="pipeline"):
        _co(tmp, pipelines="raw")  # Resample+Bandpass on top of stored data: not cached


def test_invalid_index(built, tmp_path):
    import json
    import shutil

    tmp, root = built
    dst = tmp_path / "v2" / "syn_v2ev" / "clean"
    shutil.copytree(root, dst)
    idx = json.loads((dst / "index.json").read_text())
    idx["subjects"][0]["channels"]["EEG"]["n"] += 1
    (dst / "index.json").write_text(json.dumps(idx))
    with pytest.raises(CacheOnlyError, match="index"):
        open_cache("syn_v2ev", root=tmp_path / "v2")


def test_stale_labels_revision(built):
    tmp, _ = built
    with pytest.raises(CacheOnlyError, match="labels at revision 2") as ei:
        _co(tmp, SynEvRev2)
    assert ei.value.dataset == "syn_v2ev"
    with pytest.raises(CacheOnlyError, match="stale"):
        open_cache(SynEvRev2, root=tmp / "cache" / "v2")


def test_no_raw_access(built, monkeypatch):
    tmp, _ = built

    def boom(self, *a, **k):
        raise AssertionError("raw reader called in cache-only mode")

    for name in (
        "_list_subjects",
        "_read_subject_labels",
        "_read_edf_header",
        "_read_subject_channel",
        "_read_subject_events",
        "_channel_header",
        "_lights_off_on",
    ):
        monkeypatch.setattr(SynDataset, name, boom)
    co = _co(tmp, sequence_length=3)
    for i in range(len(co)):
        co[i]
    co.get_splits(0)
    co.probe("b")
    co.get_subject_events("a")
    monkeypatch.undo()  # restore the guarded hooks: direct calls must name the item
    spec = co._spec_for("a")
    for call, item in (
        (lambda: co._read_subject_channel(spec, co._resolved["a"][0]), "_read_subject_channel"),
        (lambda: co._read_subject_labels(spec), "_read_subject_labels"),
        (lambda: co._list_subjects(), "_list_subjects"),
        (lambda: co.read_raw("a"), "read_raw"),
        (lambda: co._clean_night(spec), "clean night"),
    ):
        with pytest.raises(CacheOnlyError, match=item) as ei:
            call()
        assert ei.value.dataset == "syn_v2ev"


def test_raw_guards_inactive_without_cache_only(built):
    tmp, _ = built
    raw = _raw(tmp)
    assert not raw.cache_only
    assert raw.get_splits(1) == SynEv.get_splits.__wrapped__(raw, 1)


def test_env_flag_and_cli(built, monkeypatch):
    tmp, _ = built
    monkeypatch.setenv("PHYSIOEX_CACHE_ONLY", "1")
    monkeypatch.delenv("PHYSIOEX_DATA", raising=False)
    from physioex.data.base import get_data_root

    assert not Path(get_data_root()).exists()
    ds = SynEv(
        root=str(tmp / "nope"), channels=["EEG_clean"], pipelines=clean_pipelines(),
        sequence_length=1, cache_dir=str(tmp / "cache"),
    )
    assert ds.cache_only and ds.get_subjects() == ["a", "b"]
    monkeypatch.delenv("PHYSIOEX_CACHE_ONLY")

    import argparse

    from physioex.train.bin import _common

    ap = argparse.ArgumentParser()
    _common.add_dataset_cli_args(ap)
    args = ap.parse_args(
        ["--dataset", "syn_v2ev", "--channels", "EEG_clean", "--sequence_length", "1",
         "--cache_dir", str(tmp / "cache"), "--dataset_root", str(tmp / "nope"), "--cache_only"]
    )
    args.pipelines = clean_pipelines()
    import physioex.data.datasets as reg

    monkeypatch.setitem(reg.REGISTRY, "syn_v2ev", SynEv)
    ds, n = _common.build_dataset_from_args(args)
    assert ds.cache_only and n == 1 and len(ds) > 0


class SynEvSubMissing(SynEv):
    """Declares the shared folder but its variant was never written."""

    DATASET_NAME = "syn_v2ev_never_built"
    CACHE_NAME = "syn_v2ev"


class SynEvAlias(SynEv):
    """Property-only alias (``*_wear`` aliases): only ``cache_name`` is
    overridden, ``DATASET_NAME`` is inherited."""

    @property
    def cache_name(self):
        return f"{self.DATASET_NAME}_wear"


def test_missing_subset_variant_raises_alias_falls_back(built):
    tmp, _ = built
    with pytest.raises(CacheOnlyError, match="variant 'syn_v2ev_never_built'"):
        _co(tmp, SynEvSubMissing)
    with pytest.raises(CacheOnlyError, match="variant"):
        open_cache(SynEvSubMissing, root=tmp / "cache" / "v2")
    al = _co(tmp, SynEvAlias)
    assert al.cache_name == "syn_v2ev_wear"
    assert al._v2.dataset == "syn_v2ev" and al._v2.variant == "syn_v2ev"  # base folder, default variant
    assert al.get_subjects() == ["a", "b"]


class SynEvWearwin(SynEv):
    @property
    def cache_name(self):
        return f"{self.DATASET_NAME}_wearwin"


def test_alias_keys_and_wearwin(built):
    from physioex.data.cache_v2 import v2_dataset_key

    tmp, _ = built
    assert v2_dataset_key(SynEvAlias) == "syn_v2ev"
    assert v2_dataset_key(SynEvSub) == "syn_v2ev"

    class Duck:  # not a physioex dataset: its labels_cache_name is used
        DATASET_NAME = "hsp_site_x"
        labels_cache_name = "hsp_challenge"

    assert v2_dataset_key(Duck) == "hsp_challenge"
    with pytest.raises(CacheOnlyError, match="_wearwin"):
        _co(tmp, SynEvWearwin)


def test_identity_and_stored_pipelines(built):
    tmp, _ = built
    with pytest.raises(CacheOnlyError, match="unscaled") as ei:
        _co(tmp, pipelines="identity")
    assert "stored" in str(ei.value)
    co = _co(tmp, pipelines="stored")
    ref = _co(tmp)
    a, b = co[2], ref[2]
    for k in a["channel_order"]:
        assert torch.equal(a["signals"][k], b["signals"][k])
    with pytest.raises(ValueError, match="stored"):
        _raw(tmp, pipelines="stored")


class SynMeta(SynEv):
    """Reads a metadata CSV from its raw root before super().__init__ (as the NSRR readers do)."""

    def __init__(self, root=None, **kwargs):
        from physioex.data.base import get_data_root

        if root is None:
            root = str(get_data_root() / "syn")
        meta = Path(root) / "meta.csv"
        self._meta = meta.read_text() if meta.exists() else None
        super().__init__(root=root, **kwargs)


def test_zero_raw_access_with_existing_raw_root(built, monkeypatch):
    import builtins
    import io
    import os

    tmp, _ = built
    raw = tmp / "rawtree"
    (raw / "syn").mkdir(parents=True, exist_ok=True)
    (raw / "syn" / "meta.csv").write_text("id,age\na,50\n")
    monkeypatch.setenv("PHYSIOEX_DATA", str(raw))
    prefix = str(raw)
    touched = []

    def guard(fn):
        def inner(p, *a, **k):
            s = os.fspath(p) if isinstance(p, (str, bytes, os.PathLike)) else ""
            if isinstance(s, bytes):
                s = s.decode()
            if s.startswith(prefix):
                touched.append((fn.__name__, s))
                raise PermissionError(f"raw access to {s}")
            return fn(p, *a, **k)
        return inner

    for mod, name in ((builtins, "open"), (io, "open"), (os, "stat"), (os, "lstat"),
                      (os, "listdir"), (os, "scandir")):
        monkeypatch.setattr(mod, name, guard(getattr(mod, name)))
    co = SynMeta(channels=list(NIGHT_REQS), pipelines="stored", sequence_length=3,
                 cache_dir=str(tmp / "cache"), cache_only=True)
    co2 = SynMeta(root=str(raw / "syn"), channels=["EEG_clean"], pipelines="stored",
                  sequence_length=3, cache_dir=str(tmp / "cache"), cache_only=True)
    for i in range(len(co)):
        co[i]
    co2[0]
    assert co._meta is None and co2._meta is None
    assert co.get_subject_metadata("a")["age"] == "50"  # from the index header
    assert touched == []
    monkeypatch.undo()
    # the raw path does read it
    (tmp / "raw").mkdir(exist_ok=True)
    r = SynMeta(root=str(raw / "syn"), channels=["EEG_clean"], pipelines=clean_pipelines(),
                sequence_length=1, cache_enabled=False)
    assert r._meta is not None


def test_multidataset_sampler_recording_mode(built):
    from physioex.data.multi import MultiDataset
    from physioex.data.sampling import make_site_sampler

    tmp, _ = built
    chans = ["EEG_clean", "EOG_clean"]
    m = MultiDataset([_co(tmp, sequence_length=4, channels=chans),
                      _co(tmp, SynEvSub, sequence_length=4, channels=chans)])
    tr, va, te = m.split(1)  # fold 0 tests on "c", which is excluded
    assert len(tr) > 0 and len(va) + len(te) > 0
    it = m[int(tr[0])]
    assert it["labels"].shape == (4,)
    sampler, report = make_site_sampler(m, tr, ["s1", "s2"], num_samples=16)
    sub = torch.utils.data.Subset(m, [int(i) for i in tr])
    dl = torch.utils.data.DataLoader(sub, batch_size=8, sampler=sampler, collate_fn=dict_collate_fn)
    assert sum(b["labels"].shape[0] for b in dl) == 16
    rec = _co(tmp, sequence_length=-1, channels=chans)
    assert len(rec) == 2
    r = rec[0]
    assert r["labels"].shape[0] == rec._v2.n_epochs("a") == r["recording_length"]


def test_cli_stored_pipeline_flag(built, monkeypatch):
    import argparse

    import physioex.data.datasets as reg
    from physioex.train.bin import _common

    tmp, _ = built
    monkeypatch.setitem(reg.REGISTRY, "syn_v2ev", SynEv)
    ap = argparse.ArgumentParser()
    _common.add_dataset_cli_args(ap)
    args = ap.parse_args(
        ["--dataset", "syn_v2ev", "--channels", "EEG_clean", "EOG_clean", "--pipelines", "stored",
         "--sequence_length", "3", "--cache_dir", str(tmp / "cache"),
         "--dataset_root", str(tmp / "nope"), "--cache_only"]
    )
    ds, n = _common.build_dataset_from_args(args)
    assert ds.cache_only and n == 2
    # "stored" = the profile's pipelines, reported as such
    key = ds[0]["channel_order"][0]
    assert ds[0]["channel_info"][key]["pipeline_hash"] == clean_pipelines()["EEG_clean"].hash()


def _v1_to_100hz(x, fs):
    """Verbatim copy of the v1 model-input resampler (physioex-channelnet clean_cache.to_100hz)."""
    from fractions import Fraction

    from scipy.signal import resample_poly

    EPOCH = 3000
    if fs == 100.0:
        return x.astype(np.float32)
    fr = Fraction(100.0 / fs).limit_denominator(4096)
    y = resample_poly(x.astype(np.float32).reshape(-1), fr.numerator, fr.denominator)
    n = len(x)
    y = np.pad(y, (0, max(0, n * EPOCH - len(y))))[: n * EPOCH]
    return y.reshape(n, EPOCH).astype(np.float32)


@pytest.mark.parametrize("fs", [1023.5, 256.016, 200.0, 512.0, 100.0])
def test_resample_night_matches_v1_to_100hz(fs):
    rng = np.random.default_rng(0)
    n_ep = 7
    sps = int(round(30 * fs))
    x = (rng.standard_normal((n_ep, sps)) * 40).astype(np.float16)
    y = resample_night(x, fs, 100.0)
    ref = _v1_to_100hz(x, fs)
    assert y.dtype == np.float32 and y.shape == ref.shape == (n_ep, 3000)
    np.testing.assert_array_equal(y, ref)
