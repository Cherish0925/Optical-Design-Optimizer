"""Both public comparison commands must honor explicit derivative budgets."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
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


@pytest.mark.parametrize("method,side_calls", [("central", 4), ("forward-first", 2)])
def test_experiment_records_response_intervals_in_current_coordinates_without_auxiliary_norms(tmp_path, method, side_calls):
    root = Path(__file__).resolve().parents[1]
    lens = tmp_path/"analytic.json"
    lens.write_text("{}")
    command = tmp_path/"command.json"
    command.write_text(json.dumps([sys.executable, str(root/"tests/fixtures/optical_worker.py"),
                                   str(tmp_path/"worker")]))
    coordinates = tmp_path/"coordinates.npz"
    np.savez(coordinates, offset=np.zeros(2), scale=np.array([.2, 7.]),
             factor=np.array([[1., .4], [0., 1.]]), variable_ids=np.array(["0", "1"]))
    penalties = tmp_path/"penalties.json"
    penalties.write_text(json.dumps({"variable_ids": ["0", "1"], "groups": [],
                                    "observation_rows": [1]}))
    output = tmp_path/"result"
    subprocess.run([
        sys.executable, str(root/"experiments/paired_retracted.py"),
        "--command-file", str(command), "--lens", str(lens), "--output", str(output),
        "--coordinates", str(coordinates), "--penalties", str(penalties),
        "--iterations", "2", "--jacobian-policy", "exact", "--fd-method", method,
        "--fd-relative-step", "1e-4", "--fd-response-scaled",
    ], env={**os.environ, "PYTHONPATH": str(root/"src")},
       check=True, capture_output=True, text=True, timeout=30)
    report = json.loads((output/"comparison.json").read_text())
    assert report["finite_difference"]["response_scaled"] is True
    first, last = [np.load(output/name) for name in ["initial-model.npz", "last-model.npz"]]
    assert len(last["residual"]) == 3
    assert last["finite_difference_primary_residual_count"] == 2
    np.testing.assert_allclose(first["finite_difference_steps"], [1e-4, 1e-4])
    lengths = np.linalg.norm(last["residual"][:2])/np.linalg.norm(first["coordinate_jacobian"][:2], axis=0)
    geometric = np.maximum(np.abs(last["coordinate_x"]), 1.)
    np.testing.assert_allclose(last["finite_difference_steps"], 1e-4*np.minimum(geometric, lengths), rtol=1e-12)
    assert np.all(last["finite_difference_steps"] < 1e-4*geometric)
    assert report["independent"]["work"]["jacobian_requests"] == 2
    # The second Jacobian is used by a second trial; no unused terminal sweep.
    assert report["independent"]["work"]["residual_evaluations"] == 3+2*side_calls
