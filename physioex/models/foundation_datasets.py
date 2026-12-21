"""Per-dataset channel registry of the foundation encoders (moved).

The table now lives in the data layer, as the channel list of the cache v2 ``eeg_multi``
profile: :mod:`physioex.data.cache_v2.profiles.eeg_multi_channels`. This module re-exports it
for the foundation encoders, which leave physioex for the model zoo.
"""
from physioex.data.cache_v2.profiles.eeg_multi_channels import (  # noqa: F401
    DATASET_CONFIGS,
    DatasetConfig,
    available_dataset_configs,
    get_dataset_config,
)

__all__ = [
    "DATASET_CONFIGS",
    "DatasetConfig",
    "available_dataset_configs",
    "get_dataset_config",
]
