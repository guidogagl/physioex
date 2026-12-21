"""Dataset registry.

As more datasets are implemented, they get added here. Users can instantiate by
string name via ``get_dataset(name)``.
"""
from physioex.data.datasets.hmc import HMCDataset
from physioex.data.datasets.sleepedf import SleepEDFDataset
from physioex.data.datasets.dcsm import DCSMDataset
from physioex.data.datasets.mesa import MESADataset
from physioex.data.datasets.mros import MrOSDataset
from physioex.data.datasets.hpap import HPAPDataset
from physioex.data.datasets.wsc import WSCDataset
from physioex.data.datasets.mass import MASSDataset
from physioex.data.datasets.alzheimers import AlzheimersDataset
from physioex.data.datasets.parkinsons import ParkinsonsDataset
from physioex.data.datasets.shhs import SHHSDataset
from physioex.data.datasets.stages import STAGESDataset
from physioex.data.datasets.ccshs import CCSHSDataset
from physioex.data.datasets.cfs import CFSDataset
from physioex.data.datasets.abc import ABCDataset
from physioex.data.datasets.mnc import MNCDataset
from physioex.data.datasets.pats import PATSDataset
from physioex.data.datasets.chat import CHATDataset
from physioex.data.datasets.rasp import RASPDataset
from physioex.data.datasets.hsp_challenge import HSPChallengeDataset
from physioex.data.datasets.hsp_pediatric import HSPPediatricDataset
from physioex.data.datasets.dreams import DREAMSDataset
from physioex.data.datasets.lsec import LeuvenSleepEpilepsyChildrenDataset

REGISTRY = {
    "hmc": HMCDataset,
    "sleepedf": SleepEDFDataset,
    "dcsm": DCSMDataset,
    "mesa": MESADataset,
    "mros": MrOSDataset,
    "hpap": HPAPDataset,
    "wsc": WSCDataset,
    "mass": MASSDataset,
    "alzheimers": AlzheimersDataset,
    "parkinsons": ParkinsonsDataset,
    "shhs": SHHSDataset,
    "stages": STAGESDataset,
    "ccshs": CCSHSDataset,
    "cfs": CFSDataset,
    "abc": ABCDataset,
    "mnc": MNCDataset,
    "pats": PATSDataset,
    "chat": CHATDataset,
    "rasp": RASPDataset,
    "hsp_challenge": HSPChallengeDataset,
    "hsp_i0003": HSPPediatricDataset,
    "dreams": DREAMSDataset,
    "lsec": LeuvenSleepEpilepsyChildrenDataset,
}


def get_dataset(name: str):
    if name not in REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {sorted(REGISTRY)}")
    return REGISTRY[name]


def available_datasets() -> list:
    return sorted(REGISTRY.keys())


__all__ = [
    "HMCDataset",
    "SleepEDFDataset",
    "DCSMDataset",
    "MESADataset",
    "MrOSDataset",
    "HPAPDataset",
    "WSCDataset",
    "MASSDataset",
    "AlzheimersDataset",
    "ParkinsonsDataset",
    "SHHSDataset",
    "STAGESDataset",
    "CCSHSDataset",
    "ABCDataset",
    "MNCDataset",
    "PATSDataset",
    "CFSDataset",
    "CHATDataset",
    "RASPDataset",
    "HSPChallengeDataset",
    "HSPPediatricDataset",
    "DREAMSDataset",
    "LeuvenSleepEpilepsyChildrenDataset",
    "REGISTRY",
    "get_dataset",
    "available_datasets",
]
