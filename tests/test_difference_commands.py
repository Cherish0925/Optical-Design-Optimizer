"""Both public comparison commands must honor explicit derivative budgets."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("entry", ["baseline", "experimental"])
@pytest.mark.parametrize("method,side_calls", [("central", 4), ("forward", 4), ("forward-first", 2)])
def test_comparison_commands_forward_difference_method_and_step(tmp_path, entry, method, side_calls):
    root = Path(__file__).resolve().parents[1]
    lens = tmp_path/"analytic.json"
    lens.write_text("{}")
    command = tmp_path/"command.json"
    command.write_text(json.dumps([sys.executable, str(root/"tests/fixtures/optical_worker.py"),
                                   str(tmp_path/"worker")]))
    output = tmp_path/"result"
    common = ["--command-file", str(command), "--lens", str(lens), "--output", str(output),
              "--fd-method", method, "--fd-relative-step", "1e-4"]
    if entry == "baseline":
        invoke = [sys.executable, "-m", "optical_design_optimizer.zemax.compare", "--max-iterations", "1"]
    else:
        invoke = [sys.executable, str(root/"experiments/paired_retracted.py"),
                  "--iterations", "1", "--jacobian-policy", "secant"]
    subprocess.run([*invoke, *common], env={**os.environ, "PYTHONPATH": str(root/"src")},
                   check=True, capture_output=True, text=True, timeout=30)
    if entry == "baseline":
        settings = json.loads((output/"baseline-settings.json").read_text())["finite_difference"]
        result = json.loads((output/"baseline.json").read_text())
        work = result
    else:
        report = json.loads((output/"comparison.json").read_text())
        settings = report["finite_difference"]
        result = report["independent"]
        work = result["work"]
    assert settings["method"] == method
    assert settings["relative_step"] == 1e-4
    expected_jacobians = 2 if entry == "baseline" else 1
    assert work["jacobian_requests"] == expected_jacobians
    # Two-variable affine residuals: one base, side points, one trial. The
    # baseline also refreshes J at the accepted point; its base is cached.
    # Final native verification lies outside the solver's evaluation counter.
    assert work["residual_evaluations"] == 2 + expected_jacobians*side_calls
