"""Canonizers for LRP over PhysioEx architectures.

Layer-wise Relevance Propagation (LRP) is *not* implementation-invariant: a
``BatchNorm -> Linear`` block is attributed differently from ``Linear ->
BatchNorm``.  Zennit **canonizers** temporarily rewrite the model into a
canonical form (merging BatchNorm into the adjacent linear / convolution) so
relevance is propagated consistently.

The canonizers are applied automatically by the composite while it is
registered; they are undone on exit.  Do **not** save ``model.state_dict()``
while a canonizer is active — it would persist the merged (modified) weights.

``zennit`` is an optional dependency (install ``physioex[explain]``); it is
imported lazily so ``import physioex.explain`` stays lightweight.
"""

from __future__ import annotations

from typing import List

#: ``eps`` given to a BatchNorm after merging. Zennit sets it to 0 so that the layer computes the
#: identity (running_var = 1, mean = 0, weight = 1, bias = 0), but torch >= 2.11 refuses
#: ``eps <= 0`` in ``F.batch_norm``. 1e-30 is far below float32 and float64 resolution next to
#: ``running_var = 1``, so ``sqrt(1 + 1e-30) == 1`` and the merged layer stays an exact identity.
MERGED_BN_EPS = 1e-30


def merge_batchnorm_canonizer():
    """Return a zennit ``SequentialMergeBatchNorm`` that leaves the merged BatchNorm with a positive ``eps``.

    Same merge as zennit's, which zeroes the merged BatchNorm's ``eps``; torch 2.11 rejects that. ``remove()``
    still restores the original parameters, ``eps`` included.
    """
    from zennit.canonizers import SequentialMergeBatchNorm

    class _PositiveEpsMergeBatchNorm(SequentialMergeBatchNorm):
        @staticmethod
        def merge_batch_norm(modules, batch_norm):
            SequentialMergeBatchNorm.merge_batch_norm(modules, batch_norm)
            object.__setattr__(batch_norm, "eps", MERGED_BN_EPS)

    return _PositiveEpsMergeBatchNorm()


def default_canonizers(model=None) -> List:
    """Return the default canonizer list for a PhysioEx model.

    Currently merges sequential ``BatchNorm`` layers into their neighbouring
    linear / convolution modules — needed by e.g. ``tinysleepnet``.
    Models without BatchNorm are unaffected (the
    canonizer simply finds nothing to merge).

    Args:
        model: unused for now; accepted so callers can pass the model and we
            can later dispatch model-specific canonizers (e.g. GroupNorm layers
            or the ``protosleepnet`` prototype head).
    """
    return [merge_batchnorm_canonizer()]
