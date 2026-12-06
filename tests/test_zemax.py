import io
import json
from pathlib import Path
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from optical_design_optimizer.zemax.client import WorkerClient, WorkerError, ZemaxResidualEvaluator
from optical_design_optimizer.zemax.compare import compare
from optical_design_optimizer.zemax.merit import read_merit_export, weighted_residual
from optical_design_optimizer.zemax.worker import Worker, serve
from optical_design_optimizer.zemax.zosapi import Variable, ZOSAPIBackend
from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares
from optical_design_optimizer.problem import Bounds


def command(workspace):
    fixture = Path(__file__).parent / "fixtures" / "optical_worker.py"
    return [sys.executable, str(fixture), str(workspace)]


def lens(tmp_path):
    path = tmp_path / "synthetic-input.txt"
    path.write_text("unchanged test input")
    return str(path)


def test_merit_normalization_and_zero_weight_operands():
    rows = [{"active": True, "weight": 3., "value": 4., "target": 2.},
            {"active": True, "weight": 1., "value": -1., "target": 1.},
            {"active": True, "weight": 0., "value": float("nan"), "target": 0.},
            {"active": False, "weight": 100., "value": 2., "target": 0.}]
    np.testing.assert_allclose(weighted_residual(rows, 2.), [np.sqrt(3.), -1.])
    with pytest.raises(ValueError, match="does not reproduce"):
        weighted_residual(rows, 1.)
    rows[0]["weight"] = -3.
    # Scalar merit uses absolute weights; constraint semantics are reported
    # separately by describe, never silently discarded by compare.
    np.testing.assert_allclose(weighted_residual(rows, 2.), [np.sqrt(3.), -1.])


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_bulk_merit_values_preserve_constraints_and_skip_comment_text(tmp_path, encoding):
    rows = [{"type": "EFFL", "active": True, "target": 10., "weight": -1., "value": 10.},
            {"type": "BLNK", "active": False, "target": None, "weight": None, "value": None},
            {"type": "OPDX", "active": True, "target": 0., "weight": 3., "value": 0.}]
    path = tmp_path / "current.mf"
    text = ("VERS 260127\n"
            "EFFL 0 1 0 0 0 0 0 0 1.000000000000E+01 -1.000000000000E+00 1.200000000000E+01\n"
            "BLNK this comment has enough words to look like a numeric operand row\n"
            "OPDX 1 1 0 0 0 0 0 0 0 3.000000000000E+00 2.000000000000E+00\n")
    path.write_text(text, encoding=encoding)
    updated = read_merit_export(path, rows)
    np.testing.assert_allclose(weighted_residual(updated, 2.), [1., np.sqrt(3.)])
    assert updated[0]["weight"] == -1 and rows[0]["value"] == 10
    path.write_text(text.replace("-1.000000000000E+00", "1.000000000000E+00"), encoding=encoding)
    with pytest.raises(ValueError, match="targets or weights changed"):
        read_merit_export(path, rows)


def test_material_model_preserves_other_glass_coordinates():
    model = SimpleNamespace(IndexNd=1.5, AbbeVd=60., VaryIndex=True, VaryAbbe=True)
    solve = SimpleNamespace(_S_MaterialModel=model)
    cell = SimpleNamespace(GetSolveData=lambda: solve, SetSolveData=lambda data: None)
    index = Variable("glass:nd", cell, "IndexNd", "model_glass", "IndexNd")
    abbe = Variable("glass:vd", cell, "AbbeVd", "model_glass", "AbbeVd")
    index.write(1.6)
    abbe.write(55.)
    assert index.read() == 1.6 and abbe.read() == 55.
    assert model.VaryIndex and model.VaryAbbe


def test_editor_control_rows_do_not_contribute_non_numeric_residuals():
    def operand(kind, target, weight, value, cells_active):
        return SimpleNamespace(Type=kind, IsActive=True, Target=target, Weight=weight, Value=value,
                               **{name + "Cell": SimpleNamespace(IsActive=cells_active)
                                  for name in ("Target", "Weight", "Value")})

    operands = [operand("numeric", 1., 1., 3., True),
                operand("blank", float("nan"), float("nan"), float("nan"), False),
                operand("control", float("inf"), float("inf"), float("inf"), False),
                operand("diagnostic", 0., 0., float("nan"), True)]
    backend = ZOSAPIBackend.__new__(ZOSAPIBackend)
    backend.system = SimpleNamespace(MFE=SimpleNamespace(
        NumberOfOperands=len(operands), GetOperandAt=lambda index: operands[index - 1]))
    rows = backend._operands()
    np.testing.assert_allclose(weighted_residual(rows, 2.), [2.])
    assert [row["active"] for row in rows] == [True, False, False, True]
    assert rows[1]["weight"] is None and rows[2]["value"] is None
    json.dumps(rows, allow_nan=False)
    # A failed weighted calculation must remain an error, not be omitted.
    operands[0].Value = float("nan")
    with pytest.raises(ValueError, match="Non-finite merit operand"):
        weighted_residual(backend._operands(), 2.)


def test_plane_radius_can_cross_zero_curvature():
    cell = SimpleNamespace(DoubleValue=float("inf"))
    variable = Variable("radius", cell, "Radius", "curvature")
    assert variable.read() == 0.
    variable.write(-0.02)
    assert cell.DoubleValue == -50.
    variable.write(0.)
    assert np.isinf(cell.DoubleValue)


def test_native_operand_observations_keep_objective_and_perturbed_state_separate():
    # A simple native-function stand-in makes the observed value depend on the
    # current trial point and mode. No merit-editor mutation API is available.
    backend = ZOSAPIBackend.__new__(ZOSAPIBackend)
    backend.point = np.array([2.])
    backend._x = lambda: backend.point.tolist()
    backend._apply = lambda x, current=None: setattr(backend, "point", np.asarray(x, dtype=float))
    backend._record = lambda record: None
    backend.api = SimpleNamespace(Editors=SimpleNamespace(MFE=SimpleNamespace(
        MeritOperandType=SimpleNamespace(ETVA="edge"))))
    calls = []

    def native_value(kind, surface, code, unused, mode, *other):
        calls.append((kind, surface, code, mode))
        return backend.point[0] ** 2 + 10 * mode

    backend.system = SimpleNamespace(MCE=SimpleNamespace(NumberOfConfigurations=1, CurrentConfiguration=1),
                                     MFE=SimpleNamespace(GetOperandValue=native_value))

    def calculate(source):
        residual = np.array([backend.point[0] - 3.])
        return abs(residual[0]), residual, [{"value": backend.point[0] + 5.}]

    backend._calculate = calculate
    query = {"type": "ETVA", "parameters": [2, 0, 0, 1, 0, 0, 0, 0]}
    result = backend.evaluate([4.], observation_rows=[1], observation_operands=[query])
    assert result["residual"] == [1.] and result["merit"] == 1.
    assert result["objective"] == .5 and result["observations"] == [9., 26.]
    assert result["work"]["residual_evaluations"] == 1
    assert result["work"]["native_operand_evaluations"] == 1
    assert calls == [("edge", 2, 0, 1.)]

    class Observed:
        n_variables = 1
        bounds = Bounds(np.array([-np.inf]), np.array([np.inf]))

        def residual(self, x):
            result = backend.evaluate(x, observation_operands=[query])
            return np.r_[result["residual"], result["observations"]]

    differenced = FiniteDifferenceLeastSquares(Observed(), step_scale=np.ones(1))
    np.testing.assert_allclose(differenced.jacobian(np.array([4.])), [[1.], [8.]], rtol=1e-9)
    previous = backend.point.copy()
    bad = {**query, "parameters": [2.5, 0, 0, 1, 0, 0, 0, 0]}
    with pytest.raises(ValueError, match="first two are integers"):
        backend.evaluate([7.], observation_operands=[bad])
    np.testing.assert_array_equal(backend.point, previous)
    backend.system.MCE.NumberOfConfigurations = 2
    with pytest.raises(ValueError, match="explicit configuration"):
        backend.evaluate([7.], observation_operands=[query])
    np.testing.assert_array_equal(backend.point, previous)


@pytest.mark.parametrize("failure", [None, "native", "nonfinite"])
def test_native_observations_use_requested_configurations_and_restore_after_failure(failure):
    backend = ZOSAPIBackend.__new__(ZOSAPIBackend)
    backend.api = SimpleNamespace(Editors=SimpleNamespace(MFE=SimpleNamespace(
        MeritOperandType=SimpleNamespace(ETVA="edge"))))
    mce = SimpleNamespace(NumberOfConfigurations=3, CurrentConfiguration=3)
    mce.SetCurrentConfiguration = lambda c: setattr(mce, "CurrentConfiguration", c)
    seen = []

    def native_value(kind, surface, *parameters):
        seen.append(mce.CurrentConfiguration)
        if mce.CurrentConfiguration == 1:
            if failure == "native":
                raise RuntimeError("native query failed")
            if failure == "nonfinite":
                return np.nan
        return 10 * mce.CurrentConfiguration + surface

    backend.system = SimpleNamespace(MCE=mce, MFE=SimpleNamespace(GetOperandValue=native_value))
    queries = [{"type": "ETVA", "parameters": [4, 0, 0, 1, 0, 0, 0, 0], "configuration": c}
               for c in (2, 1, 2)]
    if failure:
        from optical_design_optimizer.problem import EvaluationFailure
        expected = RuntimeError if failure == "native" else EvaluationFailure
        with pytest.raises(expected):
            backend._observe_operands(queries)
        assert seen == [2, 1]
    else:
        assert backend._observe_operands(queries) == [24., 14., 24.]
        assert seen == [2, 1, 2]
    assert mce.CurrentConfiguration == 3


@pytest.mark.parametrize("configuration", [None, True, 0, 4, 1.5, 2.0, "2"])
def test_invalid_observation_configuration_does_not_query_or_change_native_state(configuration):
    backend = ZOSAPIBackend.__new__(ZOSAPIBackend)
    backend.system = SimpleNamespace(MCE=SimpleNamespace(NumberOfConfigurations=3, CurrentConfiguration=2))
    query = {"type": "ETVA", "parameters": [4, 0, 0, 1, 0, 0, 0, 0]}
    if configuration is not None:
        query["configuration"] = configuration
    # Neither a setter nor an MFE query exists: validation must finish first.
    with pytest.raises(ValueError, match="configuration"):
        backend._observe_operands([query])
    assert backend.system.MCE.CurrentConfiguration == 2


def test_persistent_process_reset_batch_and_stale_session(tmp_path):
    path = lens(tmp_path)
    with WorkerClient(command(tmp_path / "worker")) as client:
        pid = client.process.pid
        opened = client.request("open", lens_path=path)
        session = opened["session"]
        evaluator = ZemaxResidualEvaluator(client, session)
        np.testing.assert_allclose(evaluator.residual(np.array([3., 2.])), [1., 6.])
        assert evaluator.work.residual_evaluations == 1
        assert evaluator.work.residual_seconds == 0.001
        with pytest.raises(WorkerError):
            client.request("open", lens_path=path)
        with pytest.raises(WorkerError):
            client.request("evaluate", session=session, x=[0.])
        values = client.request("evaluate_batch", session=session, points=[[2., -1.], [3., -1.]])
        assert [v["merit"] for v in values] == [0., 1.]
        assert client.request("reset", session=session)["x"] == [0., 0.]
        assert pid == client.process.pid
        client.request("close", session=session)
        reopened = client.request("open", lens_path=path)["session"]
        assert reopened != session
        with pytest.raises(WorkerError):
            client.request("evaluate", session=session, x=[0., 0.])
    assert Path(path).read_text() == "unchanged test input"


def test_parallel_clients_do_not_share_state(tmp_path):
    path = lens(tmp_path)
    with WorkerClient(command(tmp_path / "one")) as one, WorkerClient(command(tmp_path / "two")) as two:
        s1 = one.request("open", lens_path=path)["session"]
        s2 = two.request("open", lens_path=path)["session"]
        one.request("evaluate", session=s1, x=[8., 9.])
        second = two.request("describe", session=s2)
        assert [v["value"] for v in second["variables"]] == [0., 0.]


def test_complete_comparison_restores_initial_and_saves_final_not_fd_probe(tmp_path):
    path = lens(tmp_path)
    with WorkerClient(command(tmp_path / "worker")) as client:
        result = compare(client, path, tmp_path / "results")
    assert result["engine"] == "analytic transport fixture"
    assert result["initial_merit"] == result["reference"]["initial_merit"]
    baseline = result["baseline"]
    np.testing.assert_allclose(baseline["x"], [2., -1.], atol=1e-8)
    assert baseline["final_merit"] < 1e-8
    saved = json.loads(Path(baseline["lens"]["path"]).read_text())
    np.testing.assert_array_equal(saved, baseline["x"])
    assert baseline["residual_evaluations"] > baseline["jacobian_requests"]
    assert baseline["jacobian_evaluations"] == 0
    assert json.loads((tmp_path / "results/comparison.json").read_text())["gui_api_equivalence"].startswith("not established")


def test_malformed_request_does_not_break_next_request_or_stdout(tmp_path):
    class DiagnosticBackend:
        def info(self):
            print("backend diagnostic")
            return {"engine": "test"}

        def close(self):
            pass

    output = io.StringIO()
    serve(Worker(tmp_path, DiagnosticBackend), io.StringIO('[]\n{"id":7,"operation":"probe"}\n'), output)
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(responses) == 2 and "error" in responses[0]
    assert responses[1]["id"] == 7 and responses[1]["result"] == {"engine": "test"}


def test_native_diagnostics_do_not_corrupt_protocol_or_shutdown(tmp_path):
    script = r'''
import os
from pathlib import Path
import sys
from optical_design_optimizer.zemax.worker import Worker, serve, _protocol_stream

class Backend:
    def info(self):
        os.write(1, b"native diagnostic\n")
        print("Python diagnostic")
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetStdHandle.restype = wintypes.HANDLE
            kernel.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
            written = wintypes.DWORD()
            message = ctypes.create_string_buffer(b"Windows handle diagnostic\n")
            assert kernel.WriteFile(kernel.GetStdHandle(-11), message, len(message.value), ctypes.byref(written), None)
        return {"engine": "native-output fixture"}

    def close(self):
        os.write(1, b"native shutdown diagnostic\n")

with _protocol_stream() as output:
    serve(Worker(Path(sys.argv[1]), Backend), sys.stdin, output)
'''
    requests = ''.join(json.dumps({"id": identifier, "operation": "probe"}) + '\n' for identifier in (1, 2))
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], input=requests,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    responses = [json.loads(line) for line in result.stdout.splitlines()]
    assert [response["id"] for response in responses] == [1, 2]
    assert all(response["result"]["engine"] == "native-output fixture" for response in responses)
    assert result.stderr.count("native diagnostic") == 2
    assert "Python diagnostic" in result.stderr
    assert "native shutdown diagnostic" in result.stderr
    if sys.platform == "win32":
        assert result.stderr.count("Windows handle diagnostic") == 2
