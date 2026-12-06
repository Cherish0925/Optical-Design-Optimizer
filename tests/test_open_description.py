"""Metadata reuse through real adapter methods and an analytic API stand-in."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from optical_design_optimizer.zemax.client import ZemaxResidualEvaluator
from optical_design_optimizer.zemax.compare import compare
from optical_design_optimizer.zemax.merit import weighted_residual
from optical_design_optimizer.zemax.worker import Worker
from optical_design_optimizer.zemax.zosapi import Variable, ZOSAPIBackend


class AnalyticAPIBackend(ZOSAPIBackend):
    """Exercise native snapshot/metadata plumbing, not optical performance."""

    def __init__(self):
        self.application = self.trace = None
        self.cells = [SimpleNamespace(DoubleValue=0.) for _ in range(2)]
        self.description_calls = self.calculation_calls = self.reference_calls = 0
        self.rows = [SimpleNamespace(
            Type="TEST", IsActive=True, Target=0., Weight=1., Value=0.,
            **{key + "Cell": SimpleNamespace(IsActive=True)
               for key in ("Target", "Weight", "Value")}) for _ in range(2)]
        self.system = SimpleNamespace(
            LoadFile=self.load, SaveAs=self.save_as,
            MCE=SimpleNamespace(CurrentConfiguration=1),
            MFE=SimpleNamespace(NumberOfOperands=2, CalculateMeritFunction=self.calculate,
                                GetOperandAt=lambda index: self.rows[index - 1]))

    def info(self):
        return {"engine": "analytic API stand-in", "version": "test-only"}

    def load(self, path, _):
        for cell, value in zip(self.cells, json.loads(Path(path).read_text())):
            cell.DoubleValue = value

    def save_as(self, path):
        Path(path).write_text(json.dumps([cell.DoubleValue for cell in self.cells]))

    def _discover_variables(self):
        return [Variable(str(i), cell, "test coordinate") for i, cell in enumerate(self.cells)]

    def calculate(self):
        self.calculation_calls += 1
        x, y = [cell.DoubleValue for cell in self.cells]
        residual = np.array([x - 2., 2. * (y + 1.)])
        for row, value in zip(self.rows, np.sqrt(2.) * residual):
            row.Value = float(value)
        return float(np.linalg.norm(residual))

    def describe(self):
        self.description_calls += 1
        return super().describe()

    def run_reference(self, cores=None):
        self.reference_calls += 1
        self.reset()
        initial, _, _ = self._calculate()
        self._apply([2.125, -.875])
        merit, residual, _ = self._calculate()
        return {"initial_merit": initial, "final_merit": merit,
                "final_x": self._x(), "final_residual": residual.tolist(),
                "elapsed_seconds": .001, "settings": {"cores": cores}}


class DispatchClient:
    """JSON-copy each result as the process transport does; optionally mimic old open."""

    def __init__(self, tmp_path, *, legacy=False):
        self.backend = AnalyticAPIBackend()
        self.worker = Worker(tmp_path / "worker", lambda: self.backend)
        self.legacy = legacy
        self.calls = []
        self.wall_seconds = self.worker_seconds = 0.

    def request(self, operation, **parameters):
        self.calls.append(operation)
        result = self.worker.dispatch(operation, parameters)
        if self.legacy and operation == "open":
            result.pop("description")
        return json.loads(json.dumps(result, allow_nan=False))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.worker.close()


def initial_lens(tmp_path):
    path = tmp_path / "analytic.zmx"
    path.write_text(json.dumps([.12345678901234567, -.25]))
    return path


def test_open_delivers_one_full_initial_calculation_and_frozen_metadata(tmp_path):
    source = initial_lens(tmp_path)
    with DispatchClient(tmp_path) as client:
        opened = client.request("open", lens_path=str(source))
        description = opened["description"]
        evaluator = ZemaxResidualEvaluator(client, opened["session"], description=description)
        assert client.backend.calculation_calls == client.backend.description_calls == 1
        assert client.calls == ["open"]
        assert description["variables"][0]["value"] == .12345678901234567
        initial = weighted_residual(description["operands"], description["merit"])
        np.testing.assert_allclose(initial, [.12345678901234567 - 2., 1.5], rtol=1e-15)
        frozen = json.dumps(description)
        np.testing.assert_allclose(evaluator.residual(np.array([3., 2.])), [1., 6.])
        assert client.backend.calculation_calls == 2
        assert json.dumps(description) == frozen
        current = client.request("describe", session=opened["session"])
        assert [v["value"] for v in current["variables"]] == [3., 2.]
        assert current["merit"] == np.sqrt(37.)
        assert client.backend.calculation_calls == 3
        assert json.dumps(description) == frozen
        # Explicit descriptions still read the native definition, so an
        # out-of-contract edit cannot hide behind the initial snapshot.
        client.backend.rows[0].Target = 1.
        with pytest.raises(ValueError, match="Merit definition changed"):
            client.request("describe", session=opened["session"])
        assert source.read_text() == json.dumps([.12345678901234567, -.25])


@pytest.mark.parametrize("legacy", [False, True])
def test_comparison_reuses_initial_metadata_after_verified_reset(tmp_path, legacy):
    with DispatchClient(tmp_path, legacy=legacy) as client:
        result = compare(client, str(initial_lens(tmp_path)), tmp_path / "result")
    assert client.backend.description_calls == 1 + int(legacy)
    assert client.calls.count("describe") == int(legacy)
    assert client.backend.reference_calls == 1
    assert client.calls.count("open") == client.calls.count("close") == 1
    problem = json.loads((tmp_path / "result/problem.json").read_text())
    assert 'description' not in json.loads((tmp_path / 'result/session.json').read_text())
    assert [v["value"] for v in problem["variables"]] == [.12345678901234567, -.25]
    np.testing.assert_allclose(result["reference"]["final_residual"], [.125, .25])
    np.testing.assert_allclose(result["baseline"]["x"], [2., -1.], atol=1e-8)
    assert result["reference"]["initial_merit"] == result["initial_merit"]


@pytest.mark.parametrize("legacy", [False, True])
def test_native_reference_saves_full_vectors_without_replaying_effects(tmp_path, monkeypatch, legacy):
    path = Path(__file__).parents[1] / "experiments/native_reference.py"
    spec = importlib.util.spec_from_file_location("native_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = DispatchClient(tmp_path, legacy=legacy)
    monkeypatch.setattr(module, "WorkerClient", lambda command: client)
    command = tmp_path / "command.json"
    command.write_text('["fixture"]')
    output = tmp_path / "reference"
    monkeypatch.setattr(sys, "argv", [str(path), "--command-file", str(command),
                        "--lens", str(initial_lens(tmp_path)), "--output", str(output), "--cores", "4"])
    module.main()
    result = json.loads((output / "result.json").read_text())
    problem = json.loads((output / "problem.json").read_text())
    assert result["stage"] == "finished"
    assert 'description' not in result['opened']
    assert client.backend.description_calls == 1 + int(legacy)
    assert client.calls.count("describe") == int(legacy)
    assert client.backend.reference_calls == 1
    assert client.calls.count("open") == client.calls.count("save") == client.calls.count("close") == 1
    assert [v["value"] for v in problem["variables"]] == [.12345678901234567, -.25]
    assert result["reference"]["settings"]["cores"] == 4
    np.testing.assert_allclose(result["reference"]["final_residual"], [.125, .25])
    assert json.loads(Path(result["saved"]["path"]).read_text()) == result["reference"]["final_x"]
