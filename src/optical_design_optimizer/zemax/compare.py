"""Run a paired reference/baseline experiment through one persistent worker."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from ..evaluators.finite_difference import FiniteDifferenceLeastSquares, FiniteDifferenceOptions
from ..optimizers.dls import DampedLeastSquares, DLSOptions
from .client import WorkerClient, ZemaxResidualEvaluator


def compare(client, lens_path, output: Path, *, cores=None, options=None,
            difference_options=None, step_scale=None):
    """Retain partial results if a later operation fails. Output must be new."""
    output.mkdir(parents=True, exist_ok=False)
    opened = client.request("open", lens_path=lens_path)
    session = opened["session"]
    try:
        initial_description = opened.pop("description", None)
        _write(output / "session.json", opened)
        evaluator = ZemaxResidualEvaluator(client, session, description=initial_description)
        description = evaluator.description
        _write(output / "problem.json", description)
        if not description["capabilities"]["unconstrained_baseline_comparable"]:
            raise ValueError("Lens has Lagrangian operands; connect explicit equality handling before claiming a matched DLS comparison")
        x0 = np.array([v["value"] for v in description["variables"]])
        initial = client.request("evaluate", session=session, x=x0.tolist())
        _write(output / "initial.json", initial)

        reference = client.request("run_reference_local_optimization", session=session, cores=cores)
        _write(output / "reference.json", reference)
        reference["lens"] = client.request("save", session=session, name="reference.zos")
        _write(output / "reference.json", reference)

        restored = client.request("reset", session=session)
        if restored["snapshot_sha256"] != opened["snapshot_sha256"] or not np.array_equal(restored["x"], x0):
            raise ValueError("Reference and baseline initial states differ")
        evaluator = ZemaxResidualEvaluator(client, session, description=description)
        differenced = FiniteDifferenceLeastSquares(evaluator, difference_options, step_scale)
        settings = options or DLSOptions()
        _write(output / "baseline-settings.json", {"dls": asdict(settings),
               "finite_difference": asdict(difference_options or FiniteDifferenceOptions()),
               "step_scale": step_scale})
        wall_start, cpu_start = perf_counter(), process_time()
        remote_start, worker_start = client.wall_seconds, client.worker_seconds
        result = DampedLeastSquares(settings).solve(differenced, x0)
        wall_elapsed, cpu_elapsed = perf_counter() - wall_start, process_time() - cpu_start
        remote_elapsed = client.wall_seconds - remote_start
        worker_elapsed = client.worker_seconds - worker_start
        baseline = {**asdict(result), "optimizer_F": result.merit,
                    "timing": {"solve_wall_seconds": wall_elapsed,
                               "linux_process_cpu_seconds": cpu_elapsed,
                               "remote_call_wall_seconds": remote_elapsed,
                               "worker_dispatch_seconds": worker_elapsed,
                               "outside_worker_call_seconds": max(0., remote_elapsed - worker_elapsed),
                               "optical_residual_seconds": evaluator.work.residual_seconds}}
        _write(output / "baseline.json", baseline)
        # Differencing may leave the optical engine at a perturbation. Always
        # reapply the accepted final vector before evaluating/saving the lens.
        final = client.request("evaluate", session=session, x=result.x.tolist())
        if not np.isclose(final["objective"], result.merit, rtol=1e-8, atol=1e-20):
            raise ValueError("Final engine evaluation differs from optimizer residual objective")
        baseline.update({"final_merit": final["merit"],
                         "lens": client.request("save", session=session, name="baseline.zos")})
        _write(output / "baseline.json", baseline)
        summary = {"engine": opened["engine"], "version": opened["version"],
                   "snapshot_sha256": opened["snapshot_sha256"],
                   "initial_merit": initial["merit"], "reference": reference, "baseline": baseline,
                   "gui_api_equivalence": "not established by this command",
                   "reference_work_counts": "unavailable from this adapter; null does not mean zero"}
        _write(output / "comparison.json", summary)
        return summary
    finally:
        client.request("close", session=session)


def _json_value(value):
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, dict):
        return {k: _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None  # Undefined diagnostic ratios, never optical merit values.
    return value


def _write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_json_value(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", required=True, help="Lens path on the worker host")
    parser.add_argument("--output", type=Path, required=True, help="New private local result directory")
    parser.add_argument("--command-file", type=Path, required=True, help="JSON list of worker/SSH arguments")
    parser.add_argument("--cores", type=int)
    parser.add_argument("--max-iterations", type=int, default=200)
    parser.add_argument("--max-residual-evaluations", type=int, default=2000)
    parser.add_argument("--fd-method", choices=("central", "forward", "forward-first"), default="central")
    parser.add_argument("--fd-relative-step", type=float)
    parser.add_argument("--fd-minimum-step", type=float, default=1e-12)
    parser.add_argument("--step-scale-file", type=Path, help="JSON array in actual variable coordinates")
    args = parser.parse_args()
    difference_options = FiniteDifferenceOptions(method=args.fd_method,
                                                relative_step=args.fd_relative_step,
                                                minimum_step=args.fd_minimum_step)
    difference_options.validate()
    command = json.loads(args.command_file.read_text(encoding="utf-8"))
    scale = json.loads(args.step_scale_file.read_text()) if args.step_scale_file else None
    with WorkerClient(command) as client:
        summary = compare(client, args.lens, args.output, cores=args.cores,
                          options=DLSOptions(max_iterations=args.max_iterations,
                                             max_residual_evaluations=args.max_residual_evaluations),
                          difference_options=difference_options,
                          step_scale=scale)
        print(json.dumps({"results": str(args.output), "initial_MF": summary["initial_merit"],
                          "reference_MF": summary["reference"]["final_merit"],
                          "baseline_MF": summary["baseline"]["final_merit"]}))


if __name__ == "__main__":
    main()
