"""Collect matched refresh/reuse continuations from one public optical task.

Only the first decision differs. Both continuations then use the unchanged
monotone structured solver, and both pay for every forward in a common cap.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

import numpy as np

from composite_step import HingePenalties
from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares, FiniteDifferenceOptions
from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
from optical_design_optimizer.problem import EvaluationFailure
from retracted_lm import Options, solve


FEATURE_NAMES = ["log_mf", "log_damping", "log1p_secant_age", "log1p_calls_since_jacobian",
                 "log_model_disagreement", "log_scaled_gradient_alignment",
                 "log_last_relative_predicted_decrease", "refresh_fraction"]
FD_ARRAYS = ("_cached_x", "_cached_residual", "_response_column_norms", "_last_requested_steps")
FD_FIELDS = FD_ARRAYS + ("_last_domain_failures", "last_jacobian_calls", "last_jacobian_seconds",
                        "last_jacobian_ending_call")


class Limit(Exception):
    pass


class AcquisitionComplete(Exception):
    pass


class TrackedDifference(FiniteDifferenceLeastSquares):
    def __init__(self, evaluator):
        super().__init__(evaluator, options=FiniteDifferenceOptions(
            method="forward-first", relative_step=6.055454452393343e-6,
            response_scaled=True, domain_contraction=True), step_scale=evaluator.step_scale)
        self.last_jacobian_calls = 0
        self.last_jacobian_seconds = 0.
        self.last_jacobian_ending_call = 0

    def jacobian(self, x, **kwargs):
        before = self._evaluator.work.residual_evaluations
        started = perf_counter()
        try:
            return super().jacobian(x, **kwargs)
        finally:
            self.last_jacobian_calls = self._evaluator.work.residual_evaluations - before
            self.last_jacobian_seconds = perf_counter() - started
            self.last_jacobian_ending_call = self._evaluator.work.residual_evaluations

    def snapshot(self):
        return {name: deepcopy(getattr(self, name)) for name in FD_FIELDS}

    def restore(self, state):
        for name in FD_FIELDS:
            setattr(self, name, deepcopy(state[name]))


def environment(task, cap):
    evaluator = OptilandResidualEvaluator(task)
    original = evaluator.residual

    def residual(x):
        if evaluator.work.residual_evaluations >= cap:
            raise Limit("evaluation_limit")
        return original(x)

    evaluator.residual = residual
    difference = TrackedDifference(evaluator)
    return evaluator, difference, HingePenalties(evaluator.penalty_groups())


def features(state, difference, record, age, current_calls, branch_calls):
    norm = np.linalg.norm(state.residual)
    scales = np.linalg.norm(state.jacobian, axis=0)
    scales = np.where(scales > np.finfo(float).eps, scales, 1.)
    if state.scale is not None:
        scales = np.maximum(state.scale, scales)
    gradient = np.max(np.abs((state.jacobian / scales).T @ state.residual)) / max(norm, 1e-300)
    ratio = record["ratio"]
    old_cost = .5 * record["mf"] ** 2
    relative_prediction = record["predicted_reduction"] / max(old_cost, 1e-300)
    return [float(np.log10(max(norm, 1e-300))),
            float(np.log10(max(state.damping, 1e-300))), float(np.log1p(age)),
            float(np.log1p(current_calls - difference.last_jacobian_ending_call)),
            float(np.log10(max(abs(1-ratio), 1e-12))),
            float(np.log10(max(gradient, 1e-300))),
            float(np.log10(max(relative_prediction, 1e-300))),
            difference.last_jacobian_calls / branch_calls]


def save_state(path, state, fd_state, info):
    path.mkdir(parents=True, exist_ok=True)
    arrays = {"x": state.x, "residual": state.residual, "jacobian": state.jacobian,
              "scale": state.scale, "initial_scale": state.initial_scale}
    arrays.update({"fd" + key: fd_state[key] for key in FD_ARRAYS if fd_state[key] is not None})
    np.savez_compressed(path / "state.npz", **arrays)
    scalar = {"damping": state.damping, "jacobian_fresh": state.jacobian_fresh,
              "jacobian_seconds": state.jacobian_seconds,
              "fd_metadata": {key: value for key, value in fd_state.items() if key not in FD_ARRAYS},
              "fd_none_arrays": [key for key in FD_ARRAYS if fd_state[key] is None], **info}
    (path / "state.json").write_text(json.dumps(scalar, indent=2, allow_nan=False) + "\n")


def continuation(task, state, fd_state, action, cap, directory):
    started = perf_counter()
    evaluator, difference, penalties = environment(task, cap)
    difference.restore(fd_state)
    setup_seconds = perf_counter() - started
    rows = []
    endpoint = {"x": state.x.tolist(), "mf": float(np.linalg.norm(state.residual))}

    def callback(record):
        endpoint.update(x=record["x"], mf=record["accepted_mf"])
        rows.append(record)

    begun = perf_counter()
    status = "failed"
    failure = None
    try:
        result = solve(difference, state.x, [], Options(iterations=100000, evaluations=cap,
            damping=.001, jacobian_policy="secant", half_step_trial=True), callback=callback,
            penalties=penalties, continuation=state, refresh_initial_jacobian=action == "refresh")
        endpoint.update(x=result["x"], mf=result["mf"])
        status = result["status"]
    except Limit as error:
        status = str(error)
    except Exception:
        failure = traceback.format_exc()
    result = {"action": action, "status": status, "failure": failure, "final_x": endpoint["x"],
              "final_mf": endpoint["mf"], "forward_calls": evaluator.work.residual_evaluations,
              "jacobian_requests": difference.work.jacobian_requests,
              "invalid_forwards": evaluator.failures, "optical_seconds": evaluator.work.residual_seconds,
              "elapsed_seconds": perf_counter() - begun, "setup_seconds": setup_seconds,
              "forward_cap": cap}
    if task.get("verification_pupil_rings"):
        finer = OptilandResidualEvaluator({**task, "pupil_rings": task["verification_pupil_rings"]})
        try:
            residual = finer.residual(endpoint["x"])
            verification = {"valid": True, "mf": float(np.linalg.norm(residual)),
                            "components": finer.components(endpoint["x"], residual)}
        except EvaluationFailure as error:
            verification = {"valid": False, "error": str(error)}
        verification.update(calls=finer.work.residual_evaluations,
                            seconds=finer.work.residual_seconds,
                            pupil_rings=task["verification_pupil_rings"])
        result["verification"] = verification
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (directory / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def collect(task, output, thresholds=(64, 128, 256, 512), acquisition_cap=640, branch_cap=160,
            frozen_policy=None):
    if frozen_policy is not None and frozen_policy["feature_names"] != FEATURE_NAMES:
        raise ValueError("The frozen policy must use the recorded state feature definition")
    output.mkdir(parents=True, exist_ok=False)
    (output / "task.json").write_text(json.dumps(task, indent=2) + "\n")
    evaluator, difference, penalties = environment(task, acquisition_cap)
    snapshots, rows = [], []
    age = 0
    acquisition_status = "failed"
    acquisition_failure = None
    started = perf_counter()

    def callback(record):
        nonlocal age
        age = (0 if record["jacobian_fresh"] else age) + int(record["accepted"])
        rows.append(record)

    def state_callback(state, iteration):
        if state.jacobian_fresh or not rows:
            return
        index = len(snapshots)
        calls = evaluator.work.residual_evaluations
        if calls < thresholds[index]:
            return
        info = {"index": index, "requested_acquisition_calls": thresholds[index],
                "acquisition_calls": calls, "acquisition_seconds": perf_counter()-started,
                "iteration": iteration, "mf": float(np.linalg.norm(state.residual)),
                "features": features(state, difference, rows[-1], age, calls, branch_cap)}
        if frozen_policy is not None:
            from fit_refresh_decision import predict
            value = predict(frozen_policy["model"], info["features"])
            info["frozen_policy"] = {"predicted_log_refresh_value": value,
                                     "choice": "refresh" if value > 0 else "reuse"}
        fd_state = difference.snapshot()
        save_state(output / f"state-{index}", state, fd_state, info)
        snapshots.append((state, fd_state, info))
        if len(snapshots) == len(thresholds):
            raise AcquisitionComplete()

    try:
        result = solve(difference, evaluator.x0, [], Options(iterations=100000, evaluations=acquisition_cap,
            damping=.001, jacobian_policy="secant", half_step_trial=True), callback=callback,
            state_callback=state_callback, penalties=penalties)
        acquisition_status = result["status"]
    except AcquisitionComplete:
        acquisition_status = "requested_states_collected"
    except Limit as error:
        acquisition_status = str(error)
    except Exception:
        acquisition_failure = traceback.format_exc()
    acquisition_seconds = perf_counter()-started
    (output / "acquisition.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = {"task": task, "feature_names": FEATURE_NAMES, "acquisition_status": acquisition_status,
              "acquisition_failure": acquisition_failure,
              "acquisition_calls": evaluator.work.residual_evaluations,
              "acquisition_seconds": acquisition_seconds,
              "acquisition_work": asdict(difference.work), "branch_cap": branch_cap,
              "requested_states": len(thresholds), "states": []}
    result["source_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for index, threshold in enumerate(thresholds):
        if index >= len(snapshots):
            result["states"].append({"index": index, "requested_acquisition_calls": threshold,
                                     "status": "not_acquired", "reason": acquisition_status})
            continue
        state, fd_state, info = snapshots[index]
        record = {**info, "status": "acquired", "branches": {}}
        # Alternate order; both branches instantiate their own optical state.
        order = ("reuse", "refresh") if index % 2 == 0 else ("refresh", "reuse")
        record["execution_order"] = order
        for action in order:
            record["branches"][action] = continuation(task, state, fd_state, action, branch_cap,
                                                       output / f"state-{index}" / action)
        result["states"].append(record)
        (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    result["total_forward_calls"] = result["acquisition_calls"] + sum(
        branch["forward_calls"] + branch.get("verification", {}).get("calls", 0)
        for state in result["states"] for branch in state.get("branches", {}).values())
    result["scope"] = "One initial refresh decision followed by the frozen baseline; not an online multi-decision learned policy"
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, help="Already fitted model; records its choice before either continuation")
    args = parser.parse_args()
    result = collect(json.loads(args.task.read_text()), args.output,
                     frozen_policy=json.loads(args.policy.read_text()) if args.policy else None)
    print(json.dumps({key: result[key] for key in ("acquisition_status", "requested_states", "total_forward_calls")}))


if __name__ == "__main__":
    main()
