"""REVE: M1/M2 reference names and transformers pin.

Offline: random weights or tiny fakes; skips when braindecode is not importable.
"""
import pytest
import torch
import torch.nn as nn


@pytest.mark.parametrize(
    "name,std",
    [
        ("C4-M1", "C4"),
        ("C3-M2", "C3"),
        ("O1-M2", "O1"),
        ("O2-M1", "O2"),
        ("F3-M2", "F3"),
        ("F4-M1", "F4"),
        ("c4-m1", "C4"),
        ("C3-A2", "C3"),
        ("C4-A1", "C4"),
        ("T3", "T7"),
        ("C4", "C4"),
    ],
)
def test_reve_reference_names_map_to_standard(name, std):
    from physioex.models.reve import _to_standard_name

    assert _to_standard_name(name) == std


def test_reve_edf_priority_names_all_resolve():
    from physioex.data.readers.edf import DEFAULT_EEG_PREFERENCES
    from physioex.models.reve import _to_standard_name

    for pref in DEFAULT_EEG_PREFERENCES:
        if isinstance(pref, tuple):
            pref = "-".join(pref)
        if "-" in pref:
            assert "-" not in _to_standard_name(pref), pref


def test_reve_transformers_pin():
    import re
    from pathlib import Path

    text = (Path(__file__).parents[2] / "pyproject.toml").read_text()
    line = next(l for l in text.splitlines() if l.startswith("foundation ="))
    assert re.search(r"transformers>=4\.\d+(\.\d+)?,\s*<4\.57", line), line

