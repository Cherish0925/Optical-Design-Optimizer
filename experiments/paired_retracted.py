"""Compare retracted LM with native DLS on one unchanged optical definition."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from optical_design_optimizer.problem import Bounds, EvaluationFailure, EvaluationWork
from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares
from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend
from profile_merit_export import merit_file_values
from retracted_lm import Options, solve


class ExportEvaluator:
    def __init__(self, backend, description, directory):
        self.backend = backend
        self.n_variables = len(description["variables"])
        self.bounds = Bounds.unbounded(self.n_variables)
        active = [v for v in description["operands"] if v["active"] and v["weight"] != 0]
        self.indices = np.array([v["row"]-1 for v in active])
        self.targets = np.array([v["target"] for v in active])
        self.weights = np.sqrt(np.abs([v["weight"] for v in active]))
        self.weights /= np.linalg.norm(self.weights)
        self.equalities = [i for i,v in enumerate(active) if v["weight"] < 0]
        self.work = EvaluationWork()
        self.path = directory / "current.mf"

    def residual(self, x):
        started = perf_counter()
        self.backend._apply(x)
        mfe = self.backend.system.MFE
        merit = float(mfe.CalculateMeritFunction())
        if merit == 9.0e9:
            raise EvaluationFailure("OpticStudio could not evaluate this trial (9e9)")
        mfe.SaveMeritFunction(str(self.path))
        values = merit_file_values(self.path, self.indices)[self.indices]
        r = self.weights*(values-self.targets)
        if not np.isclose(np.linalg.norm(r), merit, rtol=1e-8, atol=1e-12):
            raise ValueError("Exported residual does not reproduce engine merit")
        self.work = EvaluationWork(
            residual_evaluations=self.work.residual_evaluations+1,
            residual_seconds=self.work.residual_seconds+perf_counter()-started,
        )
        return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--jacobian-policy", choices=("exact", "secant"), default="exact")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"lens": str(args.lens), "status": "starting"}
    def save():
        p = args.output / "comparison.tmp"
        p.write_text(json.dumps(report, indent=2))
        p.replace(args.output / "comparison.json")
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    try:
        report["opened"] = backend.open(args.lens, args.output)
        description = backend.describe()
        (args.output / "problem.json").write_text(json.dumps(description, indent=2))
        x0 = np.array([v["value"] for v in description["variables"]])
        report["initial_mf"] = description["merit"]
        report["reference"] = backend.run_reference(cores=1)
        report["reference_lens"] = backend.save("native-reference.zos")
        report["reference_constraints"] = [v for v in backend._operands() if v["active"] and v["weight"] < 0]
        backend.reset()
        direct = ExportEvaluator(backend, description, args.output)
        # These initial relative scales are explicit experiment inputs. They
        # will need physical units for zero/high-order variables in new lenses.
        scales = np.maximum(np.abs(x0), 1e-3)
        report["finite_difference_scales"] = scales.tolist()
        class Derivatives(FiniteDifferenceLeastSquares):
            count = 0
            def jacobian(self, x):
                J = super().jacobian(x)
                name = "initial-model.npz" if self.count == 0 else "last-model.npz"
                np.savez(args.output/name, x=x, residual=self._cached_residual, jacobian=J)
                self.count += 1
                return J
        evaluator = Derivatives(direct, step_scale=scales)
        options = Options(iterations=args.iterations, damping=args.damping,
                          jacobian_policy=args.jacobian_policy)
        report["options"] = asdict(options)
        report["status"] = "optimizing"
        save()
        def progress(record):
            with (args.output/"iterations.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            report["latest"] = record
            save()
        result = solve(evaluator, x0, direct.equalities, options, progress)
        report["independent"] = result
        exact = backend.evaluate(result["x"])
        report["full_precision_final_mf"] = exact["merit"]
        report["final_constraints"] = [v for v in backend._operands() if v["active"] and v["weight"] < 0]
        report["independent_lens"] = backend.save("independent.zos")
        report["status"] = "finished"
        save()
    except Exception:
        report["error"] = traceback.format_exc()
        report["status"] = "failed"
        save()
        raise
    finally:
        backend.close()


if __name__ == "__main__":
    main()
