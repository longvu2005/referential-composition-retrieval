"""Annotation CI entry points must not need any model runtime."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "tools.data.select_samples",
        "tools.data.prepare_review",
        "tools.report",
        "labelstudio.review.app",
        "labelstudio.positives.app",
    ],
)
def test_annotation_entrypoint_without_torch(module):
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import runpy
import sys
class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('torch blocked by annotation regression')
sys.meta_path.insert(0, NoTorch())
sys.path[:0] = [sys.argv[1], sys.argv[1] + '/src']
entry = sys.argv[2]
sys.argv = [entry, '--help']
runpy.run_module(entry, run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(root), module],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout
