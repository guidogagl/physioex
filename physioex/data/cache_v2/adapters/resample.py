"""Whole-night resampling of a cache v2 channel.

Channels are stored at their native rate (§5.4). A model that needs another rate resamples
at load time, **always over the whole night** (one polyphase filter over the concatenated
epochs). Resampling epoch by epoch is forbidden: every 30-s epoch would get its own filter
edge transients at both ends, a periodic artefact the models learn.
"""

from __future__ import annotations

# One implementation only: ``api.resample_night`` (infers the epoch length from the 2-D shape).
from physioex.data.cache_v2.api import resample_night

__all__ = ["resample_night"]
