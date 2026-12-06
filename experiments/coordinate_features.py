"""Measure three initial-state features for a physical/focal coordinate choice.

The first structured physical step and metric are exactly those used by
run_optiland.py. No outcome, task name or optical-family identifier enters
the feature vector. Every finite-difference forward call is retained.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from time import perf_counter, process_time

import numpy as np

FEATURE_NAMES = [
    "focal_cost_fraction",
    "scaled_objective_focal_gradient_cosine",
    "log1p_relative_focal_nonlinearity",
]


def measure(task, output):
    from optical_design_optimizer.evaluators.finite_difference import (
        FiniteDifferenceLeastSquares, FiniteDifferenceOptions,
    )
    from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
    from composite_step import HingePenalties
    from optiland_focal import TangentFocalGeometry

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started, cpu_started = perf_counter(), process_time()
    evaluator = OptilandResidualEvaluator(task)
    geometry = TangentFocalGeometry(evaluator)
    original_residual = evaluator.residual
    trace = (output / "evaluations.jsonl").open("w")

    def residual(point):
        row = {"x": np.asarray(point).tolist()}
        try:
            value = original_residual(point)
            row.update(valid=True, mf=float(np.linalg.norm(value)))
            return value
        except Exception as error:
            row.update(valid=False, error=f"{type(error).__name__}: {error}")
            raise
        finally:
            row.update(calls=evaluator.work.residual_evaluations,
                       seconds=perf_counter()-started)
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            trace.flush()

    evaluator.residual = residual
    difference = FiniteDifferenceLeastSquares(
        evaluator,
        options=FiniteDifferenceOptions(method="forward-first",
            relative_step=6.055454452393343e-6,
            response_scaled=True, domain_contraction=True),
        step_scale=evaluator.step_scale,
    )
    x = evaluator.x0.copy()
    try:
        r = difference.residual(x)
        J = difference.jacobian(x)
    finally:
        trace.close()
    penalties = HingePenalties(evaluator.penalty_groups())
    scale = np.linalg.norm(J, axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.)
    step, step_info = penalties.step(x, r, J, [], scale, .001)

    # Analytic paraxial work adds no full ray-trace evaluation. Use the same
    # fixed-index model already verified by TangentFocalGeometry.
    matrix, derivative = geometry.model.matrix_and_derivatives(x)
    focal0 = -geometry.model.indices[-1] / matrix[1, 0]
    focal_gradient = (geometry.model.indices[-1] * derivative[:, 1, 0]
                      / matrix[1, 0]**2)
    coefficient = evaluator.focal_weight / evaluator.length
    a_gradient = coefficient * focal_gradient
    focal_trial = geometry.model.focal_length(x + step)
    nonlinear = abs(coefficient * (focal_trial-focal0) - a_gradient @ step)
    norm = float(np.linalg.norm(r))
    g = (J.T @ r) / scale
    gf = a_gradient / scale
    denominator = np.linalg.norm(g) * np.linalg.norm(gf)
    cosine = float(g @ gf / denominator) if denominator else 0.
    features = [
        float((r[evaluator.n_image_residuals] / norm)**2) if norm else 0.,
        float(np.clip(cosine, -1., 1.)),
        float(np.log1p(nonlinear / norm)) if norm else 0.,
    ]
    if not np.all(np.isfinite(features)):
        raise ValueError("The initial focal model produced nonfinite features")
    np.savez_compressed(output / "initial-model.npz", x=x, residual=r,
                        jacobian=J, scale=scale, step=step,
                        focal_residual_gradient=a_gradient)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1], text=True).strip()
    result = {
        "feature_names": FEATURE_NAMES, "features": features,
        "task": task, "source_revision": revision,
        "engine": "Optiland", "engine_version": evaluator.engine_version,
        "initial_mf": norm, "variables": evaluator.n_variables,
        "residuals": len(r), "feature_forward_calls": evaluator.work.residual_evaluations,
        "work": asdict(difference.work), "optical_work": asdict(evaluator.work),
        "evaluator_failures": evaluator.failures,
        "elapsed_seconds": perf_counter()-started,
        "cpu_seconds": process_time()-cpu_started,
        "focal_model": geometry.description,
        "step_damping": .001, "step_info": step_info,
        "focal_linearization_error": float(nonlinear),
        "analytic_work": "Paraxial matrix algebra and a focal value at the physical trial; no trial ray trace.",
        "scope": "Initial-state measurements only; no optimization outcome used.",
    }
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(json.loads(args.task.read_text()), args.output)
    print(json.dumps({key: result[key] for key in
                     ["features", "feature_forward_calls", "elapsed_seconds"]}))


if __name__ == "__main__":
    main()
