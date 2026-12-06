"""Exercise snapshot restoration and fresh values without a Windows runtime."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from optical_design_optimizer.zemax.zosapi import Variable, ZOSAPIBackend


class NativeSystem:
    def __init__(self):
        self.cell = SimpleNamespace(DoubleValue=0.)
        self.MCE = SimpleNamespace(CurrentConfiguration=1)
        self.MFE = self
        self.api_row_reads = 0

    def LoadFile(self, filename, unused):
        self.state = json.loads(Path(filename).read_text())
        self.cell.DoubleValue = self.state["x"]

    def SaveAs(self, filename):
        Path(filename).write_text(json.dumps({**self.state, "x": self.cell.DoubleValue}))

    @property
    def NumberOfOperands(self):
        return 3

    def CalculateMeritFunction(self):
        x = self.cell.DoubleValue
        self.values = [x * x, 3 * x, x + 7 if self.state.get("numeric_control") else None]
        return abs(self.values[0] - self.state["target"])

    def GetOperandAt(self, index):
        self.api_row_reads += 1
        value = self.values[index - 1]
        active = index < 3
        return SimpleNamespace(
            Type=self.state["kind"] if index == 1 else ("OBS" if index == 2 else "CTRL"),
            IsActive=True, Target=self.state["target"] if index == 1 else 0.,
            Weight=1. if index == 1 else 0., Value=value,
            TargetCell=SimpleNamespace(IsActive=active),
            WeightCell=SimpleNamespace(IsActive=active),
            ValueCell=SimpleNamespace(IsActive=value is not None))

    def SaveMeritFunction(self, filename):
        # The native bulk format omits numerical interpretation of controls.
        lines = ["VERS 1"]
        for kind, target, weight, value in (
                (self.state["kind"], self.state["target"], 1., self.values[0]),
                ("OBS", 0., 0., self.values[1])):
            lines.append(f"{kind} 0 0 0 0 0 0 0 0 {target:.12e} {weight:.12e} {value:.12e}")
        lines.append("CTRL comment")
        Path(filename).write_text("\n".join(lines) + "\n")


def backend_and_lens(tmp_path, **changes):
    backend = ZOSAPIBackend.__new__(ZOSAPIBackend)
    backend.system = NativeSystem()
    backend.trace = None
    backend._initial_merit_definition = None
    backend.info = lambda: {"engine": "test-native"}
    backend._discover_variables = lambda: [Variable("x", backend.system.cell, "x")]
    source = tmp_path / "source.zmx"
    source.write_text(json.dumps({"x": 2., "target": 1., "kind": "REAL", **changes}))
    directory = tmp_path / "session"
    directory.mkdir()
    return backend, source, directory


def test_reset_reuses_initial_structure_but_calculates_every_value(tmp_path):
    backend, source, directory = backend_and_lens(tmp_path)
    try:
        initial = backend.open(source, directory)["description"]
        assert backend.system.api_row_reads == 3
        # Neither a returned mutable description nor an intervening native
        # operation may replace the definition of the saved initial lens.
        initial["operands"][0].update(target=999., value=-999.)
        backend.system.state["target"] = 11.
        backend.system.cell.DoubleValue = 7.
        for point in (3., 4.):
            assert backend.reset()["x"] == [2.]
            result = backend.evaluate([point], value_source="merit_file", observation_rows=[2])
            assert result["residual"] == [point * point - 1.]
            assert result["observations"] == [3 * point]
        assert backend.system.api_row_reads == 3
        fresh = backend.describe()
        assert fresh["merit"] == 15. and fresh["operands"][1]["value"] == 12.
        assert backend.system.api_row_reads == 6
    finally:
        backend.close_lens()


def test_reopen_replaces_snapshot_structure(tmp_path):
    backend, source, directory = backend_and_lens(tmp_path)
    try:
        backend.open(source, directory)
        backend.close_lens()
        source.write_text(json.dumps({"x": 3., "target": 4., "kind": "NEXT"}))
        second = tmp_path / "second"
        second.mkdir()
        described = backend.open(source, second)["description"]
        assert described["operands"][0]["type"] == "NEXT"
        backend.reset()
        result = backend.evaluate([4.], value_source="merit_file")
        np.testing.assert_equal(result["residual"], [12.])
        assert backend.system.api_row_reads == 6
    finally:
        backend.close_lens()


def test_numeric_control_preserves_api_refresh_after_reset(tmp_path):
    backend, source, directory = backend_and_lens(tmp_path, numeric_control=True)
    try:
        backend.open(source, directory)
        backend.reset()
        result = backend.evaluate([4.], value_source="merit_file", observation_rows=[3])
        assert result["observations"] == [11.]
        assert backend.system.api_row_reads == 6
    finally:
        backend.close_lens()


@pytest.mark.parametrize("change, message", [({"kind": "EDIT"}, "types changed"),
                                             ({"target": 2.}, "targets or weights changed")])
def test_restored_structure_still_rejects_changed_merit(tmp_path, change, message):
    backend, source, directory = backend_and_lens(tmp_path)
    try:
        backend.open(source, directory)
        backend.reset()
        backend.system.state.update(change)
        with pytest.raises(ValueError, match=message):
            backend.evaluate([3.], value_source="merit_file")
        assert backend._x() == [2.]
    finally:
        backend.close_lens()
