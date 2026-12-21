"""Step-based training engine behind ``Trainer.fit`` and ``Trainer.train(recipe=...)`` (C5).

One loop for every model; the model-specific part is a :class:`~physioex.train.recipe.Recipe`.
It adds to the legacy epoch loop of ``Trainer.train``:

- a budget in *units* (optimizer steps by default; a recipe's ``progress(batch)`` can count, for
  example, labelled epochs seen) and validation every ``val_every`` units or at given thresholds;
- model selection by validation loss, kappa or any callable, with ``patience`` / ``min_vals``,
  an optional validation before the first step that competes for ``best.pt``;
- a per-step learning-rate schedule (``lr_schedule(units_done, budget) -> factor``) or a torch
  scheduler stepped per step or per validation;
- skipping updates with a non-finite gradient;
- a wall-clock budget (``max_minutes``, over all resumed runs) and suspension (``suspend_minutes``
  per process, or ``suspend_at_step``): ``last.pt`` holds model, optimizer, scheduler, recipe
  state, counters, RNG states and the position in the data, so ``resume=True`` continues the
  same trajectory (same batches, same random draws);
- evaluation of the recipe's variants with voting over sliding windows.

Files in ``checkpoint_path``: ``best.pt`` (state_dict of the selected model), ``last.pt``
(training state) and ``metrics.jsonl`` (one record per validation).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import torch

from physioex.train.recipe import batch_to_device, iter_variants, window_batch

__all__ = ["TrainResult", "evaluate_recipe", "fit"]

STATUS_COMPLETED = "completed"
STATUS_EARLY_STOPPED = "early_stopped"
STATUS_TIMEOUT = "timeout"
STATUS_SUSPENDED = "suspended"


@dataclass
class TrainResult:
    """Outcome of :func:`fit`.

    ``status`` is ``"completed"`` (budget used), ``"early_stopped"`` (patience),
    ``"timeout"`` (``max_minutes``) or ``"suspended"`` (``last.pt`` written; call again with
    ``resume=True``).
    """

    model: torch.nn.Module
    status: str
    step: int
    units: int
    best_score: Optional[float]
    best_path: Optional[str]
    last_path: Optional[str]
    train_losses: List[float] = field(default_factory=list)
    validations: List[Dict[str, Any]] = field(default_factory=list)


# ----------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------


def _night_length(batch: Any) -> int:
    from collections.abc import Mapping

    if isinstance(batch, Mapping):
        y = batch["labels"]
    else:
        y = batch[1]
    return int(y.shape[1])


def _metrics(yt: np.ndarray, yp: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

    if yt.size == 0:
        return {"acc": float("nan"), "kappa": float("nan"), "macro_f1": float("nan")}
    return {
        "acc": float(accuracy_score(yt, yp)),
        "kappa": float(cohen_kappa_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro")),
    }


def _loss_value(out: Any) -> torch.Tensor:
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def _voted_logits(model, recipe, batch, variant, L: int):
    """Voting over L offsets of whole-night windows: (logits (B, N, C), targets (B, N))."""
    n = _night_length(batch)
    window = getattr(recipe, "window", None)
    if n <= L:
        out = recipe.forward(model, batch, variant)
        return recipe.predictions(out, batch, variant)
    votes = counts = targets = None
    for o in range(L):
        if window is not None:
            wb, k = window(batch, o, L)
        else:
            wb, k = window_batch(batch, o, L, n)
        if k == 0:
            continue
        out = recipe.forward(model, wb, variant)
        lg, _ = recipe.predictions(out, wb, variant)
        B = lg.shape[0] // k
        lg = lg.reshape(B, k * L, lg.shape[-1]).float()
        if votes is None:
            votes = torch.zeros(B, n, lg.shape[-1], device=lg.device)
            counts = torch.zeros(B, n, device=lg.device)
        votes[:, o : o + k * L] += lg
        counts[:, o : o + k * L] += 1
    return votes / counts.clamp(min=1).unsqueeze(-1), _targets(recipe, batch)


def _targets(recipe, batch):
    fn = getattr(recipe, "targets", None)
    if fn is not None:
        return fn(batch)
    from collections.abc import Mapping

    return batch["labels"] if isinstance(batch, Mapping) else batch[1]


@torch.no_grad()
def evaluate_recipe(
    model: torch.nn.Module,
    recipe: Any,
    data: Iterable,
    device: Union[str, torch.device] = "cpu",
    voting_L: Optional[int] = None,
    variants: Union[bool, Sequence[str]] = True,
) -> Dict[str, Dict[str, float]]:
    """Evaluate ``model`` on ``data`` for the default and the recipe's variants.

    Args:
        voting_L: with an int, each batch is a whole night and the logits are voted over sliding
            windows of this length at every offset (``Trainer.voting_evaluate`` protocol);
            ``None`` evaluates the batches as they are (tiled).
        variants: ``True`` = default + ``recipe.eval_variants()``; ``False`` = default only;
            a list of names = those.

    Returns:
        ``{variant: {"loss", "acc", "kappa", "macro_f1", "n"}}``. ``loss`` is the recipe loss
        (tiled) or the cross-entropy of the voted logits (``recipe.loss_fn`` when it has one).
    """
    device = torch.device(device)
    if variants is True:
        todo = iter_variants(recipe)
    elif variants is False:
        todo = iter_variants(recipe, include=["default"])
    else:
        todo = iter_variants(recipe, include=["default", *variants])
    ce = getattr(recipe, "loss_fn", None) or torch.nn.CrossEntropyLoss(ignore_index=-1)
    was_training = model.training
    model.eval()
    results: Dict[str, Dict[str, float]] = {}
    try:
        for name, variant in todo.items():
            losses, yt, yp = [], [], []
            for batch in data:
                batch = batch_to_device(batch, device)
                if voting_L is not None:
                    logits, targets = _voted_logits(
                        model, recipe, batch, variant, voting_L
                    )
                    lv = ce(
                        logits.reshape(-1, logits.shape[-1]),
                        targets.reshape(-1).to(logits.device),
                    )
                else:
                    out = recipe.forward(model, batch, variant)
                    lv = _loss_value(recipe.loss(out, batch))
                    logits, targets = recipe.predictions(out, batch, variant)
                losses.append(float(lv))
                t = targets.reshape(-1).cpu().numpy()
                p = logits.argmax(-1).reshape(-1).cpu().numpy()
                m = t >= 0
                yt.append(t[m])
                yp.append(p[m])
            res = _metrics(
                np.concatenate(yt) if yt else np.zeros(0),
                np.concatenate(yp) if yp else np.zeros(0),
            )
            res["loss"] = float(np.mean(losses)) if losses else float("nan")
            res["n"] = int(sum(len(x) for x in yt))
            results[name] = res
    finally:
        model.train(was_training)
    return results


# ----------------------------------------------------------------------------------------------
# state helpers
# ----------------------------------------------------------------------------------------------


def _rng_state() -> Dict[str, Any]:
    st = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: Dict[str, Any]) -> None:
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _set_epoch(data: Any, epoch: int) -> None:
    for obj in (
        data,
        getattr(data, "dataset", None),
        getattr(data, "sampler", None),
        getattr(data, "batch_sampler", None),
    ):
        fn = getattr(obj, "set_epoch", None)
        if callable(fn):
            fn(epoch)
            return


def _atomic_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _scorer(select: Union[str, Callable[[Dict[str, float]], float]]):
    if callable(select):
        return select
    if select == "loss":
        return lambda m: -m["loss"]
    if select == "kappa":
        return lambda m: m["kappa"]
    raise ValueError(f"select must be 'loss', 'kappa' or a callable, got {select!r}")


# ----------------------------------------------------------------------------------------------
# fit
# ----------------------------------------------------------------------------------------------


def fit(
    model: torch.nn.Module,
    train_data: Iterable,
    valid_data: Optional[Iterable],
    recipe: Any,
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    adam_eps: float = 1e-8,
    scheduler: Any = None,
    scheduler_interval: str = "validation",
    lr_schedule: Optional[Callable[[int, int], float]] = None,
    max_epochs: Optional[int] = None,
    max_steps: Optional[int] = None,
    budget: Optional[int] = None,
    val_every: Union[int, Sequence[int], None] = None,
    patience: Optional[int] = None,
    min_vals: int = 0,
    select: Union[str, Callable[[Dict[str, float]], float]] = "loss",
    validate_at_start: bool = False,
    start_competes: bool = True,
    voting_L: Optional[int] = None,
    accumulate_grad_batches: int = 1,
    grad_clip: Optional[float] = None,
    nonfinite: str = "skip",
    max_minutes: Optional[float] = None,
    suspend_minutes: Optional[float] = None,
    suspend_at_step: Optional[int] = None,
    checkpoint_every_minutes: Optional[float] = None,
    resume: bool = False,
    restore_best: bool = False,
    seed: Optional[int] = 42,
    logger: Any = None,
    log: Callable[[str], None] = print,
    clock: Callable[[], float] = time.monotonic,
) -> TrainResult:
    """Train ``model`` with ``recipe``; see the module docstring and ``Trainer.fit``.

    The budget is ``budget`` units if given, else ``max_steps`` optimizer steps, else
    ``max_epochs`` passes over ``train_data`` (needs ``len``). Units are optimizer steps unless the
    recipe defines ``progress(batch)``. ``val_every`` is a period in units or an increasing list
    of thresholds; default 10 % of a pass.
    """
    from physioex.train.trainer import seed_everything

    if nonfinite not in ("skip", "raise", "ignore"):
        raise ValueError(
            f"nonfinite must be 'skip', 'raise' or 'ignore', got {nonfinite!r}"
        )
    if scheduler_interval not in ("step", "validation"):
        raise ValueError("scheduler_interval must be 'step' or 'validation'")
    if lr_schedule is not None and scheduler is not None:
        raise ValueError("give lr_schedule or scheduler, not both")
    if seed is not None and not resume:
        seed_everything(seed)
    elif (
        seed is not None and resume and not (Path(checkpoint_path) / "last.pt").exists()
    ):
        seed_everything(seed)

    device = torch.device(device)
    ckpt = Path(checkpoint_path)
    ckpt.mkdir(parents=True, exist_ok=True)
    best_path, last_path = ckpt / "best.pt", ckpt / "last.pt"
    model = model.to(device)

    try:
        steps_per_pass = len(train_data)  # type: ignore[arg-type]
    except TypeError:
        steps_per_pass = None
    progress_fn = getattr(recipe, "progress", None)
    if budget is None:
        if max_steps is not None:
            budget = int(max_steps)
        elif max_epochs is not None and steps_per_pass is not None:
            budget = int(max_epochs) * steps_per_pass // max(1, accumulate_grad_batches)
        else:
            raise ValueError(
                "give budget, max_steps, or max_epochs with a sized train_data"
            )
    if val_every is None:
        if steps_per_pass is None:
            raise ValueError("val_every is required when train_data has no len()")
        val_every = max(1, int(steps_per_pass * 0.1))
    if isinstance(val_every, int):
        period = int(val_every)
        if period <= 0:
            raise ValueError("val_every must be positive")

        def threshold(i: int) -> int:
            return (i + 1) * period

    else:
        val_at = [int(v) for v in val_every]
        if val_at != sorted(val_at):
            raise ValueError("val_every thresholds must be increasing")

        def threshold(i: int) -> int:
            return val_at[i] if i < len(val_at) else math.inf  # type: ignore[return-value]

    groups = recipe.param_groups(model)
    if optimizer is None:
        params = groups if groups is not None else model.parameters()
        optimizer = torch.optim.Adam(
            params, lr=lr, weight_decay=weight_decay, eps=adam_eps
        )
    elif groups is not None:
        log(
            "[Warning] optimizer given: the recipe's param_groups are not used "
            "(build the optimizer from recipe.param_groups(model) yourself)"
        )
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    if scheduler is None and lr_schedule is None:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.1, patience=10
        )
        scheduler_interval = "validation"
    score = _scorer(select)

    # ---- state
    s: Dict[str, Any] = dict(
        step=0,
        micro=0,
        units=0,
        pass_idx=0,
        batch_in_pass=0,
        val_idx=0,
        best=None,
        bad=0,
        n_vals=0,
        minutes=0.0,
        train_losses=[],
        validations=[],
        status=None,
        pass_rng=None,
        last_n=0,
        skipped=0,
    )
    resumed = False
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scheduler is not None and ck.get("scheduler") is not None:
            scheduler.load_state_dict(ck["scheduler"])
        if ck.get("recipe") is not None and hasattr(recipe, "load_state_dict"):
            recipe.load_state_dict(ck["recipe"])
        s.update(ck["state"])
        resumed = True
        log(
            f"[Info] resumed from {last_path} at step {s['step']} "
            f"(pass {s['pass_idx']}, batch {s['batch_in_pass']}, status {s['status']})"
        )
        if s["status"] in (STATUS_COMPLETED, STATUS_EARLY_STOPPED, STATUS_TIMEOUT):
            if restore_best and best_path.exists():
                model.load_state_dict(torch.load(best_path, map_location=device))
            return _result(model, s, best_path, last_path)

    t_proc = clock()
    t_ckpt = clock()
    minutes0 = s["minutes"]
    mf = open(ckpt / "metrics.jsonl", "a")

    def elapsed_total() -> float:
        return minutes0 + (clock() - t_proc) / 60.0

    def save_last(status: Optional[str]) -> None:
        s["status"] = status
        s["minutes"] = elapsed_total()
        _atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "recipe": recipe.state_dict()
                if hasattr(recipe, "state_dict")
                else None,
                "state": dict(s, rng=_rng_state()),
            },
            last_path,
        )

    def validate(tag: str) -> Optional[Dict[str, float]]:
        if valid_data is None:
            return None
        m = evaluate_recipe(
            model, recipe, valid_data, device, voting_L=voting_L, variants=False
        )["default"]
        rec: Dict[str, Any] = {
            "tag": tag,
            "step": s["step"],
            "units": s["units"],
            "pass": s["pass_idx"],
            "minutes": round(elapsed_total(), 3),
            "valid": m,
            "lr": [g["lr"] for g in optimizer.param_groups],
        }
        k = s["n_vals"]
        recent = s["train_losses"][s["last_n"] :]
        s["last_n"] = len(s["train_losses"])
        if recent:
            rec["train_loss"] = float(np.mean(recent))
        hook = getattr(recipe, "on_validation", None)
        if hook is not None:
            extra = hook(model, m, dict(s))
            if extra:
                rec.update(extra)
        mf.write(json.dumps(rec, default=float) + "\n")
        mf.flush()
        s["validations"].append(rec)
        if logger is not None:
            logger.log(
                stage="validation",
                epoch=s["pass_idx"],
                step=s["step"],
                loss=m["loss"],
                accuracy=m["acc"],
                extra_metrics={"kappa": m["kappa"], "macro_f1": m["macro_f1"]},
            )
            logger.update()
        log(
            f"[val] step {s['step']} units {s['units']} loss {m['loss']:.4f} "
            f"kappa {m['kappa']:.4f} (validation {k})"
        )
        return m

    def consider(m: Optional[Dict[str, float]], counts: bool) -> None:
        if m is None:
            return
        sc = score(m)
        if s["best"] is None or sc > s["best"]:
            s["best"], s["bad"] = sc, 0
            _atomic_save(model.state_dict(), best_path)
        elif counts:
            s["bad"] += 1

    if not resumed and validate_at_start:
        m0 = validate("start")
        if start_competes:
            consider(m0, counts=False)

    model.train()
    status: Optional[str] = None
    try:
        while status is None:
            # ---- start (or re-enter) a pass over the training data
            if s["batch_in_pass"] == 0 or s["pass_rng"] is None:
                if resumed:  # suspended on a pass boundary
                    _set_rng_state(ck["state"]["rng"])
                    resumed = False
                s["pass_rng"] = _rng_state()
                s["batch_in_pass"] = 0
                _set_epoch(train_data, s["pass_idx"])
                it = iter(train_data)
            else:  # resume inside a pass: same shuffle, skip the batches already used
                cur = _rng_state()
                _set_rng_state(s["pass_rng"])
                _set_epoch(train_data, s["pass_idx"])
                it = iter(train_data)
                for _ in range(s["batch_in_pass"]):
                    next(it)
                _set_rng_state(ck["state"]["rng"] if resumed else cur)
                resumed = False
            for batch in it:
                s["batch_in_pass"] += 1
                if s["micro"] % accumulate_grad_batches == 0:
                    optimizer.zero_grad()
                    if lr_schedule is not None:
                        f = float(lr_schedule(s["units"], budget))
                        for g, b in zip(optimizer.param_groups, base_lrs):
                            g["lr"] = b * f
                batch = batch_to_device(batch, device)
                batch = recipe.on_batch(batch, s["step"])
                out = recipe.forward(model, batch, None)
                lo = recipe.loss(out, batch)
                loss, extra = lo if isinstance(lo, tuple) else (lo, None)
                reg = getattr(recipe, "regularizer", None)
                if reg is not None:
                    loss = loss + reg(model)
                lv = float(loss.detach())
                if nonfinite == "raise" and not math.isfinite(lv):
                    raise FloatingPointError(f"non-finite loss at step {s['step']}")
                (loss / accumulate_grad_batches).backward()
                if progress_fn is not None:
                    s["units"] += int(progress_fn(batch))
                s["micro"] += 1
                if s["micro"] % accumulate_grad_batches != 0:
                    continue
                # ---- optimizer step (end of an accumulation cycle)
                gn = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.grad is not None],
                    grad_clip if grad_clip else float("inf"),
                )
                if nonfinite == "skip" and not torch.isfinite(gn):
                    optimizer.zero_grad()
                    s["skipped"] += 1
                    log(
                        f"[Warning] non-finite gradient at step {s['step']}: update skipped"
                    )
                    continue
                optimizer.step()
                if scheduler is not None and scheduler_interval == "step":
                    scheduler.step()
                s["step"] += 1
                if progress_fn is None:
                    s["units"] += 1
                s["train_losses"].append(lv)
                if logger is not None:
                    logger.log(
                        stage="train",
                        epoch=s["pass_idx"],
                        step=s["step"],
                        loss=lv,
                        accuracy=0.0,
                        extra_metrics=extra,
                    )
                timeout = max_minutes is not None and elapsed_total() > max_minutes
                validated = False
                while s["units"] >= threshold(s["val_idx"]) or (
                    timeout and not validated
                ):
                    if s["units"] >= threshold(s["val_idx"]):
                        s["val_idx"] += 1
                    m = validate("step")
                    validated = True
                    if m is not None:
                        if scheduler is not None and scheduler_interval == "validation":
                            if isinstance(
                                scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                            ):
                                scheduler.step(m["loss"])
                            else:
                                scheduler.step()
                        consider(m, counts=True)
                        s["n_vals"] += 1
                    model.train()
                    if timeout:
                        break
                if timeout:
                    status = STATUS_TIMEOUT
                elif (
                    patience is not None
                    and s["n_vals"] >= min_vals
                    and s["bad"] >= patience
                ):
                    status = STATUS_EARLY_STOPPED
                elif s["units"] >= budget:
                    status = STATUS_COMPLETED
                if status is not None:
                    break
                if (suspend_at_step is not None and s["step"] >= suspend_at_step) or (
                    suspend_minutes is not None
                    and (clock() - t_proc) / 60.0 > suspend_minutes
                ):
                    save_last(STATUS_SUSPENDED)
                    log(
                        f"[Info] suspended at step {s['step']}: resume with resume=True"
                    )
                    return _result(model, s, best_path, last_path)
                if (
                    checkpoint_every_minutes is not None
                    and (clock() - t_ckpt) / 60.0 > checkpoint_every_minutes
                ):
                    save_last(None)
                    t_ckpt = clock()
            else:  # pass exhausted
                s["pass_idx"] += 1
                s["batch_in_pass"] = 0
                s["pass_rng"] = None
                if steps_per_pass == 0:
                    raise ValueError("train_data is empty")
                continue
    finally:
        mf.close()

    if valid_data is None or s["best"] is None:
        _atomic_save(model.state_dict(), best_path)
    save_last(status)
    log(f"[Info] training {status} at step {s['step']} ({s['units']} units)")
    if restore_best and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
    return _result(model, s, best_path, last_path)


def _result(model, s, best_path: Path, last_path: Path) -> TrainResult:
    return TrainResult(
        model=model,
        status=s["status"],
        step=s["step"],
        units=s["units"],
        best_score=s["best"],
        best_path=str(best_path) if best_path.exists() else None,
        last_path=str(last_path) if last_path.exists() else None,
        train_losses=list(s["train_losses"]),
        validations=list(s["validations"]),
    )
