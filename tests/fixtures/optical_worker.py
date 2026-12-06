"""Analytic transport fixture. This is NOT a Zemax simulator or optical result."""
import json
from pathlib import Path
import sys

import numpy as np

from optical_design_optimizer.zemax.worker import Worker, serve


class AnalyticBackend:
    def __init__(self):
        self.x = np.zeros(2)

    def info(self):
        return {"engine": "analytic transport fixture", "version": "test-only"}

    def open(self, source, directory):
        self.directory = directory
        self.source = source
        if not source.is_file():
            raise FileNotFoundError(source)
        self.reset()
        return {**self.info(), "snapshot_sha256": "fixture", "source_sha256": "fixture", "n_variables": 2}

    def describe(self):
        return {**self.info(), "variables": [
            {"id": str(i), "value": float(v), "lower": None, "upper": None}
            for i, v in enumerate(self.x)],
            "merit": float(np.linalg.norm([self.x[0]-2, 2*(self.x[1]+1)])),
            "n_residuals": 2,
            "operands": [{"row": i+1, "type": "TEST", "active": True,
                          "target": 0., "weight": 1., "value": float(v)}
                         for i, v in enumerate(np.sqrt(2)*np.array([self.x[0]-2, 2*(self.x[1]+1)]))],
            "capabilities": {"unconstrained_baseline_comparable": True}}

    def evaluate(self, x, observation_rows=None, **_):
        if len(x) != 2 or not np.all(np.isfinite(x)):
            raise ValueError("Expected two finite coordinates")
        self.x = np.array(x, dtype=float)
        r = np.array([self.x[0] - 2, 2 * (self.x[1] + 1)])
        return {"merit": float(np.linalg.norm(r)), "objective": float(r @ r / 2),
                "residual": r.tolist(), "jacobian": None,
                "observations": [float(np.sqrt(2)*r[row-1]) for row in (observation_rows or [])],
                "work": {"residual_evaluations": 1, "native_jacobian_evaluations": 0},
                "timing": {"residual_seconds": 0.001, "jacobian_seconds": 0., "total_seconds": 0.001}}

    def reset(self):
        self.x = np.zeros(2)
        return {"x": self.x.tolist(), "snapshot_sha256": "fixture"}

    def run_reference(self, cores=None):
        (self.directory / "reference-called").write_text("one analytic reference call")
        self.reset()
        initial = self.evaluate(self.x)["merit"]
        self.x = np.array([2., -1.])
        return {"initial_merit": initial, "final_merit": 0., "final_x": self.x.tolist(),
                "elapsed_seconds": 0.001, "settings": {"method": "analytic test solution", "cores": cores or 1}}

    def save(self, name):
        path = self.directory / name
        path.write_text(json.dumps(self.x.tolist()))
        return {"path": str(path)}

    def close(self):
        print("fixture closed", file=sys.stderr)

    def close_lens(self):
        self.directory = None


if __name__ == "__main__":
    serve(Worker(Path(sys.argv[1]), AnalyticBackend), sys.stdin, sys.stdout)
