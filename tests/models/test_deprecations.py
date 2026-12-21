"""The 8 historical staging classes: frozen, warn on instantiation only."""

import warnings

import pytest

LEGACY = {
    "tinysleepnet": "TinySleepNet",
    "tsinalis": "TsinalisCNN",
    "seqsleepnet": "SeqSleepNet",
    "sleeptransformer": "SleepTransformer",
    "protosleepnet": "ProtoSleepNet",
    "chambon2018": "Chambon2018Net",
    "coresleep": "CoReSleep",
    "lseqsleepnet": "LSeqSleepNet",
}


def test_import_is_silent_and_class_path_unchanged():
    """Importing the modules emits none of our DeprecationWarnings (fresh interpreter)."""
    import subprocess
    import sys

    code = (
        "import importlib, warnings\n"
        "warnings.filterwarnings('error', message='physioex.models.', category=DeprecationWarning)\n"
        f"legacy = {LEGACY!r}\n"
        "for m, n in legacy.items():\n"
        "    try:\n"
        "        mod = importlib.import_module('physioex.models.' + m)\n"
        "    except OSError:\n"
        "        continue  # optional native dependency missing in this environment\n"
        "    c = getattr(mod, n)\n"
        "    assert c.__module__ == 'physioex.models.' + m and c.__qualname__ == n, (m, n)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_instantiation_warns():
    from physioex.models.tinysleepnet import TinySleepNet

    with pytest.warns(DeprecationWarning, match="physioex_zoo"):
        TinySleepNet()


def test_blocks_do_not_warn():
    from physioex.models.seqsleepnet import AttentionLayer
    from physioex.models.sleeptransformer import PositionalEncoding

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        AttentionLayer(8, 4)
        PositionalEncoding(8)
