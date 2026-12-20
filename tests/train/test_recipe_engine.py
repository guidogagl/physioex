"""C5: one training engine, model-specific parts in a recipe.

A toy two-modality model (dict inputs, tuple outputs, auxiliary heads, variable-length nights)
exercises every capability the zoo's loops need: param groups and freezing, per-batch random
transforms, aux losses, a regulariser, step validation with patience/min_vals, selection,
per-step LR schedule, non-finite skip, wall-clock timeout, suspend/resume with the same
trajectory, progress units with validation thresholds, voting evaluation of variants.
"""

import itertools

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from physioex.train import DefaultRecipe, TrainResult, evaluate_recipe
from physioex.train.trainer import Trainer

MODS = ("A", "B")
F, C = 8, 3


class Nights(Dataset):
    """Variable-length sequences: dict of modalities, labels (-1 after the length)."""

    def __init__(self, n=10, Lmax=6, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.items = []
        for i in range(n):
            L = int(torch.randint(3, Lmax + 1, (1,), generator=g))
            y = torch.randint(0, C, (L,), generator=g)
            x = {m: torch.randn(L, F, generator=g) + y[:, None].float() for m in MODS}
            self.items.append((x, y))
        self.Lmax = Lmax

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(items):
    Lmax = max(len(y) for _, y in items)
    B = len(items)
    sig = {m: torch.zeros(B, Lmax, F) for m in MODS}
    lab = torch.full((B, Lmax), -1, dtype=torch.long)
    lengths = torch.zeros(B, dtype=torch.long)
    for b, (x, y) in enumerate(items):
        n = len(y)
        for m in MODS:
            sig[m][b, :n] = x[m]
        lab[b, :n] = y
        lengths[b] = n
    return {"signals": sig, "labels": lab, "lengths": lengths}


class Fusion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = torch.nn.ModuleDict({m: torch.nn.Linear(F, 16) for m in MODS})
        self.aux = torch.nn.ModuleDict({m: torch.nn.Linear(16, C) for m in MODS})
        self.head = torch.nn.Linear(16, C)
        self.drop = torch.nn.Dropout(0.2)
        self.disabled = set()

    def forward(self, x, lengths, occlude=None):
        h = {}
        for m in MODS:
            z = self.drop(torch.relu(self.enc[m](x[m])))
            if occlude is not None:
                z = z * (~occlude[m]).float()[:, None, None]
            if m in self.disabled:
                z = torch.zeros_like(z)
            h[m] = z
        mask = (
            torch.arange(next(iter(x.values())).shape[1])[None, :] < lengths[:, None]
        ).float()
        fused = sum(h.values()) * mask[..., None]
        return self.head(fused), {m: self.aux[m](h[m]) for m in MODS}


class ToyRecipe:
    def __init__(self, aux=0.3, freeze="A", occ_p=0.3, nan_at=None, l2=1e-4):
        self.aux, self.freeze, self.occ_p, self.nan_at, self.l2 = (
            aux,
            freeze,
            occ_p,
            nan_at,
            l2,
        )
        self.ce = torch.nn.CrossEntropyLoss(ignore_index=-1)
        self.loss_fn = self.ce
        self.calls = 0
        self.theta0 = None

    def param_groups(self, model):
        self.theta0 = {n: p.detach().clone() for n, p in model.head.named_parameters()}
        for p in model.enc[self.freeze].parameters():
            p.requires_grad_(False)
        rest = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("head")
        ]
        return [
            {"params": list(model.head.parameters()), "lr": 1e-2},
            {"params": rest, "lr": 1e-3},
        ]

    def on_batch(self, batch, step):
        self.calls += 1  # training batches only
        B = batch["labels"].shape[0]
        batch["occlude"] = {m: torch.rand(B) < self.occ_p for m in MODS}
        return batch

    def forward(self, model, batch, variant=None):
        variant = variant or {}
        model.disabled = set(variant.get("off", ()))
        try:
            return model(batch["signals"], batch["lengths"], batch.get("occlude"))
        finally:
            model.disabled = set()

    def loss(self, outputs, batch):
        logits, aux = outputs
        y = batch["labels"].reshape(-1)
        main = self.ce(logits.reshape(-1, C), y)
        a = sum(self.ce(aux[m].reshape(-1, C), y) for m in MODS)
        total = main + self.aux * a
        if (
            self.nan_at is not None
            and self.calls == self.nan_at
            and logits.requires_grad
        ):
            total = total * float("nan")
        return total, {"aux_loss": float(a)}

    def regularizer(self, model):
        return self.l2 * sum(
            ((p - self.theta0[n]) ** 2).sum() for n, p in model.head.named_parameters()
        )

    def predictions(self, outputs, batch, variant=None):
        logits, aux = outputs
        head = (variant or {}).get("head")
        return (aux[head] if head else logits), batch["labels"]

    def eval_variants(self):
        return {"only_A": {"off": ["B"]}, "head_B": {"head": "B"}}


def loaders(seed=0, bs=2):
    tr = DataLoader(
        Nights(10, seed=seed), batch_size=bs, shuffle=True, collate_fn=collate
    )
    va = DataLoader(
        Nights(4, seed=seed + 1), batch_size=2, shuffle=False, collate_fn=collate
    )
    return tr, va


def _fit(tmp, **kw):
    torch.manual_seed(0)
    model = Fusion()
    args = dict(
        recipe=ToyRecipe(), checkpoint_path=str(tmp), logger=None, seed=0, val_every=2
    )
    args.update(kw)
    return Trainer.fit(model=model, dataset=loaders(), **args)


def test_toy_recipe_trains_5_steps(tmp_path):
    torch.manual_seed(0)
    model = Fusion()
    frozen0 = [p.detach().clone() for p in model.enc["A"].parameters()]
    res = Trainer.fit(
        model=model,
        dataset=loaders(),
        recipe=ToyRecipe(),
        checkpoint_path=str(tmp_path),
        logger=None,
        max_steps=5,
        val_every=2,
    )
    assert isinstance(res, TrainResult)
    assert res.status == "completed" and res.step == 5 and len(res.train_losses) == 5
    assert all(torch.isfinite(torch.tensor(res.train_losses)))
    assert len(res.validations) == 2  # steps 2 and 4
    for p, p0 in zip(model.enc["A"].parameters(), frozen0):
        assert torch.equal(p, p0)  # frozen by param_groups
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    assert (tmp_path / "metrics.jsonl").read_text().count("\n") == 2


def _lr_warmup(units, budget):
    return min(1.0, (units + 1) / 4)


@pytest.mark.parametrize(
    "stop", [3, 7]
)  # mid first pass (5 batches/pass) and mid second pass
def test_suspend_resume_same_trajectory(tmp_path, stop):
    kw = dict(max_steps=12, lr_schedule=_lr_warmup, scheduler_interval="step")
    full = _fit(tmp_path / "full", **kw)
    part = _fit(tmp_path / "part", suspend_at_step=stop, **kw)
    assert part.status == "suspended" and part.step == stop
    # a fresh process: new model and recipe objects, state from last.pt
    rest = _fit(tmp_path / "part", resume=True, **kw)
    assert rest.status == "completed"
    assert rest.train_losses == full.train_losses
    for a, b in zip(rest.model.state_dict().values(), full.model.state_dict().values()):
        assert torch.equal(a, b)
    best_a = torch.load(tmp_path / "full" / "best.pt")
    best_b = torch.load(tmp_path / "part" / "best.pt")
    assert all(torch.equal(best_a[k], best_b[k]) for k in best_a)
    assert [v["valid"]["loss"] for v in rest.validations] == [
        v["valid"]["loss"] for v in full.validations
    ]
    # resuming a finished run does nothing
    again = _fit(tmp_path / "part", resume=True, **kw)
    assert again.status == "completed" and again.step == 12


def test_suspend_minutes_with_clock(tmp_path):
    t = itertools.count()
    res = _fit(
        tmp_path, max_steps=20, suspend_minutes=0.5, clock=lambda: next(t) * 10.0
    )
    assert res.status == "suspended" and res.step < 20
    assert (
        torch.load(tmp_path / "last.pt", weights_only=False)["state"]["status"]
        == "suspended"
    )


def test_timeout_validates_and_stops(tmp_path):
    t = itertools.count()
    res = _fit(
        tmp_path,
        max_steps=50,
        max_minutes=1.0,
        val_every=100,
        clock=lambda: next(t) * 7.0,
    )
    assert res.status == "timeout"
    assert len(res.validations) == 1  # the forced final validation


def test_patience_min_vals_and_start_competes(tmp_path):
    res = _fit(
        tmp_path,
        max_steps=40,
        val_every=1,
        lr=0.0,
        optimizer=None,
        patience=1,
        min_vals=3,
        validate_at_start=True,
        select=lambda m: -m["loss"],
        lr_schedule=lambda u, b: 0.0,
    )
    assert res.status == "early_stopped"
    assert res.validations[0]["tag"] == "start"
    assert len(res.validations) == 1 + 3  # start + min_vals
    assert res.best_score == pytest.approx(-res.validations[0]["valid"]["loss"])


def test_select_kappa(tmp_path):
    res = _fit(tmp_path, max_steps=6, select="kappa")
    assert res.best_score == max(v["valid"]["kappa"] for v in res.validations)


def test_nonfinite_gradient_is_skipped(tmp_path):
    torch.manual_seed(0)
    res = Trainer.fit(
        model=Fusion(),
        dataset=loaders(),
        recipe=ToyRecipe(nan_at=2),
        checkpoint_path=str(tmp_path),
        logger=None,
        max_steps=4,
        val_every=10,
    )
    assert res.step == 4
    assert all(torch.isfinite(p).all() for p in res.model.parameters())
    with pytest.raises(FloatingPointError):
        Trainer.fit(
            model=Fusion(),
            dataset=loaders(),
            recipe=ToyRecipe(nan_at=2),
            checkpoint_path=str(tmp_path / "r"),
            logger=None,
            max_steps=4,
            nonfinite="raise",
        )


class CountingRecipe(ToyRecipe):
    def progress(self, batch):
        return int((batch["labels"] >= 0).sum())


def test_progress_units_and_thresholds(tmp_path):
    torch.manual_seed(0)
    res = Trainer.fit(
        model=Fusion(),
        dataset=loaders(),
        recipe=CountingRecipe(),
        checkpoint_path=str(tmp_path),
        logger=None,
        budget=60,
        val_every=[20, 40, 60],
        lr_schedule=lambda u, b: 1.0 - u / b,
    )
    assert res.status == "completed" and res.units >= 60
    assert [v["units"] >= th for v, th in zip(res.validations, (20, 40, 60))] == [
        True
    ] * 3
    assert len(res.validations) == 3


def test_evaluate_variants_voting_whole_night():
    torch.manual_seed(0)
    model = Fusion()
    nights = DataLoader(Nights(3, Lmax=13, seed=5), batch_size=1, collate_fn=collate)
    out = evaluate_recipe(model, ToyRecipe(), nights, voting_L=4)
    assert set(out) == {"default", "only_A", "head_B"}
    assert all(0.0 <= r["acc"] <= 1.0 for r in out.values())
    tiled = evaluate_recipe(model, ToyRecipe(), nights, variants=False)
    assert set(tiled) == {"default"}
    assert model.disabled == set() and model.training


# --- legacy path and DefaultRecipe ----------------------------------------------------------


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(F, C)

    def forward(self, x):
        return self.lin(x)


def tuple_loaders():
    g = torch.Generator().manual_seed(3)
    X = torch.randn(40, 5, F, generator=g)
    Y = torch.randint(0, C, (40, 5), generator=g)
    ds = torch.utils.data.TensorDataset(X, Y)
    return (
        DataLoader(ds, batch_size=4, shuffle=True),
        DataLoader(ds, batch_size=8, shuffle=False),
    )


def test_default_recipe_matches_legacy_train(tmp_path, monkeypatch):
    legacy_losses = []
    orig = Trainer._train_step.__func__

    def spy(cls, **kw):
        out = orig(cls, **kw)
        legacy_losses.append(out[0])
        return out

    monkeypatch.setattr(Trainer, "_train_step", classmethod(spy))
    torch.manual_seed(1)
    m1 = Tiny()
    Trainer.train(
        model=m1,
        dataset=tuple_loaders(),
        max_epochs=2,
        checkpoint_path=str(tmp_path / "legacy"),
        logger=None,
        seed=7,
        log_confusion_matrix=False,
    )
    monkeypatch.undo()
    torch.manual_seed(1)
    m2 = Tiny()
    res = Trainer.fit(
        model=m2,
        dataset=tuple_loaders(),
        recipe=DefaultRecipe(),
        max_epochs=2,
        checkpoint_path=str(tmp_path / "engine"),
        logger=None,
        seed=7,
    )
    assert res.train_losses == legacy_losses and len(legacy_losses) == 20
    for a, b in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)


def test_train_dispatch_and_multidevice_delegation(tmp_path):
    from physioex.train.multidevicetrainer import Trainer as MultiTrainer

    torch.manual_seed(0)
    m = Trainer.train(
        model=Fusion(),
        dataset=loaders(),
        recipe=ToyRecipe(),
        max_steps=3,
        checkpoint_path=str(tmp_path / "a"),
        logger=None,
    )
    assert isinstance(m, Fusion)
    m = MultiTrainer.train(
        model=Fusion(),
        dataset=loaders(),
        recipe=ToyRecipe(),
        gpu_ids=[],
        max_steps=3,
        checkpoint_path=str(tmp_path / "b"),
        logger=None,
    )
    assert isinstance(m, Fusion)
    with pytest.raises(NotImplementedError):
        MultiTrainer.train(
            model=Fusion(),
            dataset=loaders(),
            recipe=ToyRecipe(),
            gpu_ids=[0, 1],
            logger=None,
        )
    with pytest.raises(ValueError, match="early_stopping_patience"):
        Trainer.train(
            model=Fusion(),
            dataset=loaders(),
            recipe=ToyRecipe(),
            early_stopping_patience=2,
            logger=None,
        )
