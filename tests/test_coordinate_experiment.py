"""Exercise physical state delivery through the actual comparison command."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("primitive_curvature", [False, True])
def test_coordinate_experiment_reuses_reference_and_saves_native_variables(tmp_path, primitive_curvature):
    root = Path(__file__).resolve().parents[1]
    lens = tmp_path / "analytic-input.json"
    lens.write_text("{}")
    command = tmp_path / "command.json"
    workspace = tmp_path / "worker"
    command.write_text(json.dumps([sys.executable, str(root/"tests/fixtures/optical_worker.py"), str(workspace)]))
    coordinates = tmp_path / "coordinates.npz"
    np.savez(coordinates, offset=np.zeros(2), scale=np.array([.3, 7.]),
             factor=np.array([[1., .4], [0., 1.]]), variable_ids=np.array(["0", "1"]))
    environment = {**os.environ, "PYTHONPATH": str(root/"src")}
    common = ["--command-file", str(command), "--lens", str(lens)]
    reference = tmp_path / "reference"
    subprocess.run([sys.executable, str(root/"experiments/native_reference.py"),
                    *common, "--output", str(reference), "--cores", "1"],
                   env=environment, check=True, capture_output=True, text=True, timeout=30)
    result_dir = tmp_path / "independent"
    extra = []
    if primitive_curvature:
        mask = tmp_path / "smooth-rows.json"
        mask.write_text(json.dumps([True, True]))
        extra = ["--primitive-curvature", str(mask)]
    subprocess.run([sys.executable, str(root/"experiments/paired_retracted.py"),
                    *common, "--output", str(result_dir), "--coordinates", str(coordinates),
                    "--reference-result", str(reference/"result.json"),
                    "--iterations", "40", "--jacobian-policy", "secant", *extra],
                   env=environment, check=True, capture_output=True, text=True, timeout=30)
    result = json.loads((result_dir/"comparison.json").read_text())
    assert result["status"] == "finished"
    assert result["options"]["primitive_curvature"] == primitive_curvature
    assert len(list(workspace.glob("*/reference-called"))) == 1
    np.testing.assert_allclose(result["independent"]["x"], [2., -1.], atol=1e-8)
    saved = json.loads(Path(result["independent_lens"]["path"]).read_text())
    np.testing.assert_allclose(saved, result["independent"]["x"], atol=0.)
    assert not np.allclose(result["independent"]["coordinate_x"], saved)
    model = np.load(result_dir/"initial-model.npz")
    np.testing.assert_allclose(model["x"], [0., 0.], atol=0.)
    np.testing.assert_allclose(model["jacobian"], np.diag([1., 2.]), rtol=1e-8, atol=1e-8)
