"""Check import side effects without running a model."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("standalone", [True, False], ids=["script", "package"])
def test_ablang2_import_leaves_working_directory_unchanged(tmp_path, standalone):
    root = Path(__file__).resolve().parents[1]
    adapter_dir = root / "zero_shot" / "modelzoo" / "ablang2"
    import_path = adapter_dir if standalone else root
    module = "adapter" if standalone else "zero_shot.modelzoo.ablang2.adapter"
    # Isolate module state. Importing the adapter requires no tensor operations.
    script = """
import importlib
import sys
import types

sys.modules["torch"] = types.ModuleType("torch")
sys.path.insert(0, sys.argv[1])
before = list(sys.path)
adapter = importlib.import_module(sys.argv[2])
assert adapter.AbLang2PairedHuggingFaceAdapter
assert sys.path == before
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(import_path), module],
        cwd=tmp_path,
        check=True,
    )
    assert not list(tmp_path.iterdir())
