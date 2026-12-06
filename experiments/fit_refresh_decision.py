"""Fixed ridge refresh decision, evaluated by excluding complete families.

One decision is followed by the original solver. This is supervised learning
from matched optical continuations, not multi-step reinforcement learning.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def fit(rows):
    x = np.asarray([row["features"] for row in rows])
    y = np.asarray([row["log_refresh_value"] for row in rows])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0., scale, 1.)
    standardized = (x-center)/scale
    # One fixed regularization, no search. The intercept is unpenalized.
    intercept = float(y.mean())
    coefficient = np.linalg.lstsq(np.vstack((standardized, np.eye(x.shape[1]))),
                                 np.r_[y-intercept, np.zeros(x.shape[1])], rcond=None)[0]
    return {"feature_mean": center.tolist(), "feature_scale": scale.tolist(),
            "coefficient": coefficient.tolist(), "intercept": intercept, "ridge_alpha": 1.}


def predict(model, features):
    standardized = (np.asarray(features)-model["feature_mean"])/model["feature_scale"]
    return float(standardized@model["coefficient"] + model["intercept"])


def metrics(rows):
    values = {}
    for policy in ("reuse", "refresh", "learned", "oracle"):
        merits = np.asarray([row["merits"][row[policy + "_choice"]] for row in rows])
        reuse = np.asarray([row["merits"]["reuse"] for row in rows])
        oracle = np.asarray([min(row["merits"].values()) for row in rows])
        ratio = merits/reuse
        values[policy] = {"states": len(rows), "refresh_choices": sum(row[policy + "_choice"] == "refresh" for row in rows),
            "wins_vs_reuse": int(np.sum(ratio < 1-1e-6)),
            "ties_vs_reuse": int(np.sum(np.abs(ratio-1) <= 1e-6)),
            "losses_vs_reuse": int(np.sum(ratio > 1+1e-6)),
            "geometric_mean_mf_ratio_vs_reuse": float(np.exp(np.mean(np.log(ratio)))),
            "maximum_mf_ratio_vs_reuse": float(ratio.max()),
            "mean_log_regret_to_oracle": float(np.mean(np.log(merits/oracle))),
            "selected_forward_calls": sum(row["branch_calls"][row[policy+"_choice"]] for row in rows)}
    return values


def analyze(campaign, frozen_policy=None):
    manifest = json.loads((campaign/"jobs.json").read_text())
    tasks, rows, missing = [], [], []
    for job in manifest["jobs"]:
        path = campaign/"runs"/job["id"]/"experiment/result.json"
        if not path.exists():
            missing.append({"job": job["id"], "status": "no_result"})
            continue
        task = json.loads(path.read_text())
        tasks.append(task)
        for state in task["states"]:
            row = {"task": job["id"], "family": task["task"]["family"], **state}
            row["label_available"] = False
            if state["status"] == "acquired":
                branches = state["branches"]
                for action, branch in branches.items():
                    trace_path = path.parent/f"state-{state['index']}"/action/"trajectory.jsonl"
                    trace = [json.loads(line) for line in trace_path.read_text().splitlines()]
                    trials = len(trace) + sum("half_step_trial" in entry for entry in trace)
                    branch["derivative_forward_calls"] = branch["forward_calls"]-trials
                    branch["initial_refresh_calls"] = (trace[0]["residual_evaluations"]-1-
                        int("half_step_trial" in trace[0]) if trace else branch["forward_calls"]) if action == "refresh" else 0
                row["label_available"] = all(b["failure"] is None and b["final_mf"] > 0 and
                                             np.isfinite(b["final_mf"]) for b in branches.values())
                if row["label_available"]:
                    row["merits"] = {key: b["final_mf"] for key, b in branches.items()}
                    row["branch_calls"] = {key: b["forward_calls"] for key, b in branches.items()}
                    row["log_refresh_value"] = float(np.log(row["merits"]["reuse"]/row["merits"]["refresh"]))
                    row.update(reuse_choice="reuse", refresh_choice="refresh",
                               oracle_choice=min(row["merits"], key=row["merits"].get))
            rows.append(row)
    usable = [row for row in rows if row["label_available"]]
    folds = []
    for family in sorted({row["family"] for row in usable}):
        train = [row for row in usable if row["family"] != family]
        test = [row for row in usable if row["family"] == family]
        model = frozen_policy["model"] if frozen_policy is not None else fit(train)
        for row in test:
            row["predicted_log_refresh_value"] = predict(model, row["features"])
            row["learned_choice"] = "refresh" if row["predicted_log_refresh_value"] > 0 else "reuse"
            if frozen_policy is not None:
                assert row["frozen_policy"]["choice"] == row["learned_choice"]
                np.testing.assert_allclose(row["frozen_policy"]["predicted_log_refresh_value"],
                                           row["predicted_log_refresh_value"], rtol=1e-13, atol=1e-15)
        folds.append({"excluded_family": family, "training_states": len(train) if frozen_policy is None else 0,
                      "test_states": len(test), "model": model, "metrics": metrics(test)})
    acquisition_calls = sum(task["acquisition_calls"] for task in tasks)
    branch_calls = sum(branch["forward_calls"] for row in rows for branch in row.get("branches", {}).values())
    verification_calls = sum(branch.get("verification", {}).get("calls", 0)
                             for row in rows for branch in row.get("branches", {}).values())
    fine_rows = []
    for row in usable:
        if all(branch.get("verification", {}).get("valid") for branch in row["branches"].values()):
            finer = {**row, "merits": {key: branch["verification"]["mf"]
                                      for key, branch in row["branches"].items()}}
            finer["oracle_choice"] = min(finer["merits"], key=finer["merits"].get)
            fine_rows.append(finer)
    return {"scope": "One matched decision at baseline-acquired states; no claim of online learned-policy trajectory improvement",
            "feature_names": tasks[0]["feature_names"], "ridge_alpha": 1.,
            "source_revisions": sorted({task["source_revision"] for task in tasks}),
            "tasks": {job["task"]["family"]+"-"+str(job["task"]["perturbation"]["seed"]):job["task"] for job in tasks},
            "acquisitions": [{"family": task["task"]["family"], "seed": task["task"]["perturbation"]["seed"],
                "status": task["acquisition_status"], "failure": task["acquisition_failure"],
                "calls": task["acquisition_calls"], "seconds": task["acquisition_seconds"]} for task in tasks],
            "expected_state_slots": 4*len(manifest["jobs"]), "recorded_states": len(rows),
            "labeled_states": len(usable), "missing_jobs": missing,
            "acquisition_calls": acquisition_calls, "counterfactual_calls": branch_calls,
            "verification_calls": verification_calls,
            "total_forward_calls": acquisition_calls+branch_calls+verification_calls,
            "folds": folds, "all_excluded_family_predictions": metrics(usable),
            "shape_24_ring_verification_with_same_decisions": metrics(fine_rows) if fine_rows else None,
            "states": rows,
            "frozen_policy": frozen_policy,
            "full_training_model_for_new_families": fit(usable) if frozen_policy is None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-policy", type=Path, help="Evaluate an already recorded new-family decision without fitting")
    args = parser.parse_args()
    result = analyze(args.campaign, json.loads(args.frozen_policy.read_text()) if args.frozen_policy else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({key: result[key] for key in ("recorded_states", "labeled_states",
        "total_forward_calls", "all_excluded_family_predictions")}, indent=2))


if __name__ == "__main__":
    main()
