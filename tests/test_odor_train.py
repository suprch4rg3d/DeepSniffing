"""The training entry point: ``ds-train`` calls ``main``, and ``python -m`` must reach it too."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_the_training_module_can_be_run_with_python_m():
    result = subprocess.run(
        [sys.executable, "-m", "scripts.core.train", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--stage" in result.stdout
