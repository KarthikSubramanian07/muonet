"""The committed benchmark results must be what the code produces today."""

import json
from pathlib import Path

import pytest

from muonet.cli import main

ROOT = Path(__file__).parent.parent
# PoCA is plain arithmetic. The network's output moves slightly between CPUs.
TOLERANCE = {"poca": 0.001, "learned": 0.02}


def test_bench_reproduces_committed_results(tmp_path):
    checkpoint = ROOT / "checkpoints" / "muonet.pt"
    assert main(["bench", "--checkpoint", str(checkpoint), "--out", str(tmp_path)]) == 0
    for name in ("dosage_curve.json", "realism_ablation.json"):
        committed = json.loads((ROOT / "benchmarks" / "results" / name).read_text())
        produced = json.loads((tmp_path / name).read_text())
        assert len(produced) == len(committed)
        for new, old in zip(produced, committed, strict=True):
            for row in (new, old):
                del row["runtime_s"]
            tolerance = TOLERANCE[old["method"]]
            assert new == {
                key: pytest.approx(value, abs=tolerance) if isinstance(value, float) else value
                for key, value in old.items()
            }
