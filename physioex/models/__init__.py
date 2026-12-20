from physioex.models.pretrained import load_from_pretrained, list_pretrained
from physioex.models.protocol import InputSpec, SleepStager
from physioex.models.registry import ModelEntry
from physioex.models.checkpoint import (
    CacheCompatError,
    CacheNotIndexedError,
    ModelConfig,
    check_cache_compat,
)
from physioex.models.embed import extract_embeddings, load_embeddings, linear_probe
from physioex.models.jones_ecg import JonesECGNet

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
from physioex.models.sleepppgnet import SleepPPGNet

# Cardiorespiratory sleep staging
from physioex.models.wav2sleep import Wav2Sleep

__all__ = [
    "load_from_pretrained",
    "list_pretrained",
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
    "JonesECGNet",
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
    # Cardiorespiratory sleep staging
    "Wav2Sleep",
    "SleepPPGNet",
]
