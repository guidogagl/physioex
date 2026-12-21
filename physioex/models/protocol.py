"""Model contract (C2): what physioex expects from a sleep-staging model.

physioex owns the signal; model packages (for example ``physioex_zoo``) own the
models. A model package does not have to subclass anything from physioex: a
model is usable by physioex (``embed``, ``explain``, evaluation) when it
satisfies :class:`SleepStager`, a structural :class:`typing.Protocol`:

- ``input_spec``: an :class:`InputSpec` saying which cache channels, at which
  rates, the model reads;
- ``n_classes``: number of output classes;
- ``stage(batch)``: logits of shape ``(B, L, n_classes)``.

``forward`` stays free: real models have different signatures (a dict of
modalities, an ``offset_db`` argument, sequence ``lengths``). ``stage`` is a thin
adapter written by the model package; physioex calls only ``stage``.

Example::

    import torch
    from torch import nn
    from physioex.models.protocol import InputSpec, SleepStager

    class TinyStager(nn.Module):
        input_spec = InputSpec(channels=("EEG",), fs={"EEG": 100.0}, seq_len=21)
        n_classes = 5

        def __init__(self):
            super().__init__()
            self.head = nn.Linear(3000, self.n_classes)

        def forward(self, x):                      # (B, L, 3000)
            return self.head(x)

        def stage(self, batch):
            return self(batch["signals"]["EEG"])  # (B, L, 5)

    assert isinstance(TinyStager(), SleepStager)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional, Protocol, Tuple, runtime_checkable

import torch

__all__ = ["InputSpec", "SleepStager"]


@dataclass(frozen=True)
class InputSpec:
    """What a model reads from the cache.

    Args:
        channels: cache v2 channel names (``"EEG"``, ``"EOG"``, ``"EMG"``, ``"ECG"``, ...),
            in the order the model expects them.
        fs: sampling rate per channel in Hz; ``None`` for a channel means "native rate,
            whatever the cache stores" (the model resamples or does not care).
        epoch_sec: length of one scoring epoch in seconds.
        seq_len: number of epochs per sample; ``None`` = variable length (whole night).
        needs_offset_db: the model takes the per-night ``offset_db`` argument.
        needs_lengths: the model takes the per-sample sequence ``lengths``.
        cache_profile: cache v2 profile the model was trained on (``"clean"`` by default).
        dtype: dtype of the tensors the model expects (``"float32"`` by default).

    Example::

        spec = InputSpec(channels=("EEG", "EOG"), fs={"EEG": 100.0, "EOG": 100.0}, seq_len=21)
        spec.to_dict()   # JSON-ready
    """

    channels: Tuple[str, ...]
    fs: Mapping[str, Optional[float]] = field(default_factory=dict)
    epoch_sec: float = 30.0
    seq_len: Optional[int] = None
    needs_offset_db: bool = False
    needs_lengths: bool = False
    cache_profile: str = "clean"
    dtype: str = "float32"

    def __post_init__(self):
        chans = tuple(str(c) for c in self.channels)
        if not chans:
            raise ValueError("InputSpec.channels is empty")
        if len(set(chans)) != len(chans):
            raise ValueError(f"InputSpec.channels has duplicates: {chans}")
        unknown = set(self.fs) - set(chans)
        if unknown:
            raise ValueError(
                f"InputSpec.fs names channels not in channels: {sorted(unknown)}"
            )
        object.__setattr__(self, "channels", chans)
        object.__setattr__(
            self,
            "fs",
            {c: (None if self.fs.get(c) is None else float(self.fs[c])) for c in chans},
        )
        if self.seq_len is not None and int(self.seq_len) <= 0:
            raise ValueError(
                f"InputSpec.seq_len must be positive or None, got {self.seq_len}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready dict (inverse of :meth:`from_dict`)."""
        d = asdict(self)
        d["channels"] = list(self.channels)
        d["fs"] = dict(self.fs)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "InputSpec":
        """Build from :meth:`to_dict` output; unknown keys are rejected."""
        known = set(cls.__dataclass_fields__)
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown InputSpec keys: {sorted(extra)}")
        d = dict(d)
        d["channels"] = tuple(d["channels"])
        return cls(**d)


@runtime_checkable
class SleepStager(Protocol):
    """Structural contract of a sleep stager (C2).

    Any object with ``input_spec``, ``n_classes`` and ``stage`` satisfies it;
    ``isinstance(model, SleepStager)`` checks the attributes exist (not their types).

    ``stage(batch)`` takes the batch as produced by the model package's data
    pipeline (typically a dict with ``"signals"``: ``{channel: (B, L, samples)}``
    and, when ``input_spec`` asks for them, ``"offset_db"`` and ``"lengths"``)
    and returns logits of shape ``(B, L, n_classes)``.
    """

    input_spec: InputSpec
    n_classes: int

    def stage(self, batch: Any) -> torch.Tensor:
        ...
