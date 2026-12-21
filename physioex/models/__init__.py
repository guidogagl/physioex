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

# Foundation encoders
from physioex.models.cbramod import CBraModEncoder
from physioex.models.bendr import BENDREncoder
from physioex.models.labram import LaBraMEncoder
from physioex.models.biot import BIOTEncoder
from physioex.models.sleepfm import SleepFMEncoder
from physioex.models.tfc import TFCEncoder
from physioex.models.reve import REVEEncoder
from physioex.models.sjepa import SJEEncoder
from physioex.models.neurolm import NeuroLMEncoder
from physioex.models.foundation_base import FoundationEncoder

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
    # Foundation encoders
    "FoundationEncoder",
    "CBraModEncoder",
    "BENDREncoder",
    "LaBraMEncoder",
    "BIOTEncoder",
    "SleepFMEncoder",
    "TFCEncoder",
    "REVEEncoder",
    "SJEEncoder",
    "NeuroLMEncoder",
]
