"""DeprecationWarning for the historical staging classes kept frozen in physioex 2.x.

The class bodies, names and module paths do not change (4rooms ``config.json`` files,
spectralgradients and the LRP qualname table resolve them by string). Only instantiation warns.
"""

from __future__ import annotations

import functools
import warnings

ZOO_URL = "https://xmai-lab.github.io/physioex-model-zoo"


def deprecate_init(cls: type) -> type:
    """Wrap ``cls.__init__`` so that creating an instance emits a DeprecationWarning."""
    init = cls.__init__
    name = f"{cls.__module__}.{cls.__qualname__}"

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        warnings.warn(
            f"{name} is deprecated: it stays frozen in physioex 2.x for the 4rooms pretrained "
            f"entries and existing code; new models live in model packages such as physioex_zoo "
            f"({ZOO_URL}).",
            DeprecationWarning,
            stacklevel=2,
        )
        init(self, *args, **kwargs)

    cls.__init__ = __init__
    return cls
