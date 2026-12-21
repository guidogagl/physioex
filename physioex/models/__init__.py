from physioex.models.pretrained import (
    ModelRemovedError,
    list_pretrained,
    load_from_pretrained,
)
from physioex.models.protocol import InputSpec, SleepStager
from physioex.models.registry import ModelEntry
from physioex.models.checkpoint import (
    CacheCompatError,
    CacheNotIndexedError,
    ModelConfig,
    check_cache_compat,
)
from physioex.models.embed import extract_embeddings, load_embeddings, linear_probe

# The foundation-model encoders moved to physioex_zoo in 2.2.0: their old names raise
# ModelRemovedError with a pointer (physioex never imports the zoo).
from physioex.models import _removed

_removed.install_finder()


def __getattr__(name):
    err = _removed.class_removed(name)
    if err is not None:
        raise err
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "load_from_pretrained",
    "list_pretrained",
    "ModelRemovedError",
    # Contracts for external model packages (C2-C4)
    "InputSpec",
    "SleepStager",
    "ModelEntry",
    "ModelConfig",
    "check_cache_compat",
    "CacheCompatError",
    "CacheNotIndexedError",
    "extract_embeddings",
    "load_embeddings",
    "linear_probe",
]
