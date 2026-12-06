"""Small same-state calculations for the frozen asphere comparison.

Reads completed public trajectories; it never optimizes or alters them.
Run with PYTHONPATH=src:experiments and an Optiland 0.6.3 environment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from composite_step import HingePenalties
from optiland_shape_coordinates import shape_coordinates
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions,
)
from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator


RELATIVE_STEP = 6.055454452393343e-6


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def locate(root, identifier):
    matches = list(root.glob(f"*/{identifier}/experiment/result.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one archived result for {identifier}")
    return matches[0].parent


def derivative(evaluator, point, *, central=False):
    difference = FiniteDifferenceLeastSquares(
        evaluator,
        options=FiniteDifferenceOptions(
            method="central" if central else "forward-first",
            relative_step=RELATIVE_STEP, response_scaled=True,
            domain_contraction=True,
        ),
        step_scale=evaluator.step_scale,
    )
    residual = difference.residual(point)
    return residual, difference.jacobian(point), difference


def condition(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return float(singular[0] / singular[-1])


def initial_geometry(task, stored_scale):
    begun = perf_counter()
    evaluator = OptilandResidualEvaluator(task)
    residual, jacobian, difference = derivative(evaluator, evaluator.x0)
    scale = np.linalg.norm(jacobian, axis=0)
    scale = np.where(scale > np.finfo(float).eps, scale, 1.)
    np.testing.assert_allclose(scale, stored_scale, rtol=5e-8, atol=1e-15)
    geometry = shape_coordinates(evaluator)
    transform = geometry.to_native_jacobian(np.zeros(evaluator.n_variables))
    mapped = jacobian @ transform
    mapped_norm = np.linalg.norm(mapped, axis=0)
    # Measure both metrics in the same dimensionless physical coordinate q.
    # delta_x = diag(s) delta_q = B delta_y.
    physical_metric = np.diag((scale * evaluator.step_scale) ** 2)
    mapped_metric = geometry.factor.T @ np.diag(mapped_norm ** 2) @ geometry.factor
    normalization = np.sqrt(np.diag(physical_metric))
    relative_metric = mapped_metric / normalization[:, None] / normalization[None, :]
    eigenvalues = np.linalg.eigvalsh(relative_metric)
    return {
        "variables": evaluator.n_variables,
        "initial_mf": float(np.linalg.norm(residual)),
        "initial_scale_reproduced": True,
        "physical_dimensionless_jacobian_condition": condition(jacobian * evaluator.step_scale),
        "physical_column_normalized_jacobian_condition": condition(jacobian / scale),
        "sag_column_normalized_common_jacobian_condition": condition(mapped / mapped_norm),
        "relative_damping_metric_eigenvalue_range": [float(eigenvalues[0]), float(eigenvalues[-1])],
        "relative_damping_metric_off_diagonal_norm": float(np.linalg.norm(relative_metric - np.diag(np.diag(relative_metric)))),
        "forward_calls": evaluator.work.residual_evaluations,
        "elapsed_seconds": perf_counter() - begun,
    }


def archived_trial(root, task, coordinates, iteration):
    directory = locate(root, f"{task['family']}-002-structured-{coordinates}")
    trace = load_lines(directory / "trajectory.jsonl")
    evaluations = {row["calls"]: row for row in load_lines(directory / "evaluations.jsonl")}
    row = trace[iteration]
    assert row["iteration"] == iteration and not row["accepted"]
    assert not row["jacobian_fresh"] and "evaluation_failure" not in row
    # A rejected half trial is the last call; the full trial precedes it.
    call = row["residual_evaluations"] - int("half_step_trial" in row)
    trial = evaluations[call]
    return {"task": f"{task['family']}-002", "coordinates": coordinates,
            "iteration": iteration, "original_full_trial_call": call,
            "base_x": trace[iteration - 1]["x"], "trial_x": trial["x"],
            "base_mf": row["mf"], "trial_mf": trial["mf"],
            "recorded_secant_predicted_reduction": row["predicted_reduction"],
            "recorded_secant_ratio": row["ratio"],
            "focal_residual": {"recorded_secant_model": row["largest_model_cost_errors"][0]["model"]}}


def rejected_trial(task, saved):
    x = np.asarray(saved["base_x"])
    candidate = np.asarray(saved["trial_x"])
    step = candidate - x
    begun = perf_counter()
    evaluator = OptilandResidualEvaluator(task)
    residual, jacobian, difference = derivative(evaluator, x, central=True)
    observed = evaluator.residual(candidate)
    np.testing.assert_allclose(np.linalg.norm(residual), saved["base_mf"], rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(observed), saved["trial_mf"], rtol=1e-9, atol=1e-14)
    penalties = HingePenalties(evaluator.penalty_groups())
    modeled = penalties.model(x, residual, jacobian, step)
    cost = .5 * float(residual @ residual)
    predicted = cost - .5 * float(modeled @ modeled)
    actual = cost - .5 * float(observed @ observed)
    # Two cheap directional differences at the identical state test the
    # measured J*p, without another full Jacobian or any optimization step.
    checks = []
    direction_scale = max(float(np.linalg.norm(step / evaluator.step_scale)), 1.)
    for h in (1e-4 / direction_scale, 5e-5 / direction_scale):
        plus = evaluator.residual(x + h * step)
        minus = evaluator.residual(x - h * step)
        directional = (plus - minus) / (2 * h)
        smooth = np.ones(len(residual), dtype=bool)
        smooth[penalties.indices] = False
        checks.append({
            "fraction_of_trial": h,
            "relative_smooth_directional_error": float(np.linalg.norm((directional - jacobian @ step)[smooth]) /
                                                         max(np.linalg.norm(directional[smooth]), np.finfo(float).tiny)),
        })
    focal = evaluator.n_image_residuals
    return {
        "task": saved["task"], "coordinates": saved["coordinates"],
        "iteration": saved["iteration"], "original_full_trial_call": saved["original_full_trial_call"],
        "base_x": x.tolist(), "trial_x": candidate.tolist(),
        "base_mf": saved["base_mf"], "trial_mf": saved["trial_mf"],
        "recorded_secant_predicted_reduction": saved["recorded_secant_predicted_reduction"],
        "fresh_central_predicted_reduction": predicted,
        "actual_reduction": actual,
        "recorded_secant_ratio": saved["recorded_secant_ratio"],
        "fresh_central_ratio": actual / predicted if predicted > 0 else None,
        "focal_residual": {
            "base": float(residual[focal]),
            "recorded_secant_model": saved["focal_residual"]["recorded_secant_model"],
            "fresh_central_model": float(modeled[focal]),
            "actual": float(observed[focal]),
        },
        "derivative": "Independent physical central FD, geometric intervals; not a replay of the run's response-scaled refresh",
        "directional_checks": checks,
        "forward_calls": evaluator.work.residual_evaluations,
        "elapsed_seconds": perf_counter() - begun,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--campaign", type=Path)
    inputs.add_argument("--data", type=Path,
                        help="Published results.json, beside same-state-models.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    portable = json.loads(args.data.read_text()) if args.data else None
    result = {"scope": "Same-state analysis only; no optimizer continuation", "initial_geometry": []}
    for name in ("aspheric_singlet-002", "aspheric_double_gauss-002", "aspheric_tessar-000"):
        if portable:
            task = portable["tasks"][name]
            stored = next(row for row in portable["runs"] if row["id"] == f"{name}-structured-physical")
        else:
            task = json.loads((args.campaign / "tasks-vertex" / f"{name}.json").read_text())
            stored = json.loads((locate(args.campaign, f"{name}-structured-physical") / "result.json").read_text())
        result["initial_geometry"].append({"task": name, **initial_geometry(task, stored["initial_scale"])})
    if portable:
        task = portable["tasks"]["aspheric_double_gauss-002"]
        trials = json.loads(args.data.with_name("same-state-models.json").read_text())["rejected_trials"]
    else:
        task = json.loads((args.campaign / "tasks-vertex/aspheric_double_gauss-002.json").read_text())
        trials = [archived_trial(args.campaign, task, "physical", 2),
                  archived_trial(args.campaign, task, "sag-slope", 9)]
    result["rejected_trials"] = [rejected_trial(task, saved) for saved in trials]
    result["additional_forward_calls"] = sum(r["forward_calls"] for r in
        result["initial_geometry"] + result["rejected_trials"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
