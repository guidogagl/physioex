"""Training recipes (C5): the model-specific part of a training run.

physioex has one training engine (:class:`physioex.train.trainer.Trainer`). What
differs between models (how a batch reaches the model, which outputs enter the
loss, which parameters train at which learning rate, what to evaluate) lives in
a *recipe*. A model package (for example ``physioex_zoo``) writes its recipes on
top of this protocol; physioex never imports them.

Required methods (:class:`Recipe`):

- ``forward(model, batch, variant=None) -> outputs`` (any structure: tensor, tuple, dict);
- ``loss(outputs, batch) -> Tensor`` or ``(Tensor, {name: float})`` (extra scalars are logged);
- ``predictions(outputs, batch, variant=None) -> (logits (B, L, C), targets (B, L))``:
  the primary logits and the labels used for accuracy, kappa and voting (``-1`` = unscored);
- ``param_groups(model) -> list of optimizer groups`` or ``None`` (all parameters, one group);
- ``on_batch(batch, step) -> batch``: per-batch transform (occlusion masks, crops, ...),
  called on the device batch before ``forward``; ``step`` = optimizer steps done;
- ``eval_variants() -> {name: variant}``: extra evaluations (modality subsets, heads, ...).
  The variant object is passed back to ``forward`` and ``predictions``.

Optional hooks (looked up with ``getattr``; absent = default):

- ``regularizer(model) -> Tensor``: added to the loss (for example L2-SP towards pretrained
  weights, which needs the model);
- ``progress(batch) -> int``: units of the training budget this batch consumes (default 1 = one
  optimizer step; a whole-night recipe returns the labelled epochs of the batch);
- ``window(batch, start, length) -> batch``: one time window of a whole-night batch, for
  voting evaluation (default :func:`window_batch`);
- ``on_validation(model, metrics, state) -> dict``: extra values for the validation record;
- ``state_dict()`` / ``load_state_dict(d)``: recipe state saved in ``last.pt``.

Batches may be tensors, tuples, lists or dicts of them, nested. A batch may carry
``lengths`` for variable-length sequences: the engine only moves it to the device and passes
it on; the recipe forwards it to the model and masks padding with label ``-1``.

Example (dict inputs, tuple outputs, an auxiliary loss)::

    class FusionRecipe(Recipe):
        def __init__(self, aux=0.3):
            self.aux, self.ce = aux, torch.nn.CrossEntropyLoss(ignore_index=-1)

        def forward(self, model, batch, variant=None):
            return model(batch["signals"], batch.get("lengths"))   # -> (logits, aux_logits)

        def loss(self, outputs, batch):
            logits, aux = outputs
            y = batch["labels"].reshape(-1)
            main = self.ce(logits.reshape(-1, logits.shape[-1]), y)
            extra = self.ce(aux.reshape(-1, aux.shape[-1]), y)
            return main + self.aux * extra, {"aux_loss": float(extra)}

        def predictions(self, outputs, batch, variant=None):
            return outputs[0], batch["labels"]
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Tuple

import torch

__all__ = [
    "DefaultRecipe",
    "Recipe",
    "batch_to_device",
    "window_batch",
]


class Recipe(Protocol):
    """Model-specific part of a training run (see the module docstring)."""

    def forward(self, model: torch.nn.Module, batch: Any, variant: Any = None) -> Any:
        ...

    def loss(self, outputs: Any, batch: Any) -> Any:
        ...

    def predictions(
        self, outputs: Any, batch: Any, variant: Any = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ...

    def param_groups(self, model: torch.nn.Module) -> Optional[List[Dict[str, Any]]]:
        ...

    def on_batch(self, batch: Any, step: int) -> Any:
        ...

    def eval_variants(self) -> Mapping[str, Any]:
        ...


def batch_to_device(batch: Any, device: torch.device) -> Any:
    """Move every tensor of a (nested) batch to ``device``."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, Mapping):
        return {k: batch_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, tuple):
        return tuple(batch_to_device(v, device) for v in batch)
    if isinstance(batch, list):
        return [batch_to_device(v, device) for v in batch]
    return batch


def window_batch(batch: Any, start: int, length: int, night_length: int) -> Any:
    """Windows of a whole-night batch for voting.

    Tensors whose dimension 1 equals ``night_length`` are cut at ``[start, start + k*length)``
    (``k`` = whole windows that fit) and reshaped to ``(B*k, length, ...)``; other tensors with a
    batch dimension are repeated ``k`` times per sample (per-night values such as ``offset_db``).
    Returns ``(windowed batch, k)``; ``k == 0`` when no window fits.
    """
    usable = night_length - start
    k = usable // length
    if k <= 0:
        return batch, 0

    def cut(v):
        if isinstance(v, torch.Tensor):
            if v.dim() >= 2 and v.shape[1] == night_length:
                x = v[:, start : start + k * length]
                return x.reshape(v.shape[0] * k, length, *v.shape[2:])
            if v.dim() >= 1:
                return v.repeat_interleave(k, dim=0)
            return v
        if isinstance(v, Mapping):
            return {kk: cut(vv) for kk, vv in v.items()}
        if isinstance(v, tuple):
            return tuple(cut(vv) for vv in v)
        if isinstance(v, list):
            return [cut(vv) for vv in v]
        return v

    return cut(batch), k


def _labels(batch: Any) -> torch.Tensor:
    if isinstance(batch, Mapping):
        return batch["labels"]
    return batch[1]


class DefaultRecipe:
    """Today's ``Trainer._step``: one input tensor, one output tensor, one loss.

    Inputs: ``batch["embeddings"]``, ``stack_channels(batch)`` for ``batch["signals"]``, or the
    first element of a ``(inputs, targets)`` tuple. The forward pass runs under
    ``torch.autocast`` of the batch's device type, as in ``Trainer._step``.
    """

    def __init__(self, loss_fn: Optional[torch.nn.Module] = None):
        self.loss_fn = (
            loss_fn
            if loss_fn is not None
            else torch.nn.CrossEntropyLoss(ignore_index=-1)
        )

    @staticmethod
    def inputs(batch: Any) -> torch.Tensor:
        if isinstance(batch, Mapping) and "embeddings" in batch:
            return batch["embeddings"]
        if isinstance(batch, Mapping) and "signals" in batch:
            from physioex.data.collate import stack_channels

            return stack_channels(batch)
        return batch[0]

    def forward(self, model, batch, variant=None):
        x = self.inputs(batch)
        with torch.autocast(x.device.type if "cuda" in x.device.type else "cpu"):
            return model(x)

    def loss(self, outputs, batch):
        return self.loss_fn(
            outputs.reshape(-1, outputs.shape[-1]), _labels(batch).reshape(-1)
        )

    def predictions(self, outputs, batch, variant=None):
        return outputs, _labels(batch)

    def param_groups(self, model):
        return None

    def on_batch(self, batch, step):
        return batch

    def eval_variants(self):
        return {}


def iter_variants(
    recipe: Any, include: Optional[Iterable[str]] = None
) -> Dict[str, Any]:
    """``{"default": None, **recipe.eval_variants()}``, optionally restricted to ``include``."""
    out: Dict[str, Any] = {"default": None}
    out.update(dict(recipe.eval_variants() or {}))
    if include is not None:
        keep = set(include)
        out = {k: v for k, v in out.items() if k in keep}
    return out
