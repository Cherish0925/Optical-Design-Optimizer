"""Leave-one-family-out ridge decisions from measured optical trajectories.

Training sees both fixed actions. Each held-out decision pays for its own
initial features and is evaluated from the saved accepted trajectory prefix.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np

from coordinate_features import FEATURE_NAMES


def accepted_prefix(result, trajectory, budget):
    """Return a saved accepted state without using a later terminal result."""
    selected = {"mf": result["initial_mf"], "calls": 0, "seconds": 0.,
                "source": "initial_state"}
    for row in trajectory:
        calls = row["residual_evaluations"]
        if calls <= budget:
            selected = {"mf": row["accepted_mf"], "calls": calls,
                        "seconds": row["elapsed_seconds"],
                        "source": "accepted_trajectory", "iteration": row["iteration"]}
    calls = result["work"]["residual_evaluations"]
    if calls <= budget:
        selected = {"mf": result["final_mf"], "calls": calls,
                    "seconds": result["elapsed_seconds"], "source": "completed_run"}
    return selected


def fit_ridge(features, advantage):
    """Fixed lambda=1, train-only standardization and unpenalized intercept."""
    features, advantage = np.asarray(features), np.asarray(advantage)
    centre = features.mean(axis=0)
    spread = features.std(axis=0)
    spread = np.where(spread > 0., spread, 1.)
    design = np.column_stack((np.ones(len(features)), (features-centre)/spread))
    regularizer = np.column_stack((np.zeros(features.shape[1]), np.eye(features.shape[1])))
    coefficients = np.linalg.lstsq(np.vstack((design, regularizer)),
                                  np.r_[advantage, np.zeros(features.shape[1])], rcond=None)[0]
    return {"centre": centre.tolist(), "spread": spread.tolist(),
            "intercept": float(coefficients[0]), "coefficients": coefficients[1:].tolist(),
            "ridge_strength": 1.}


def predict(model, features):
    return model["intercept"] + ((np.asarray(features)-model["centre"])
                                  / model["spread"]) @ model["coefficients"]


def leave_family_out(rows):
    families = sorted({row["family"] for row in rows})
    predictions, folds = [], []
    for family in families:
        train = [row for row in rows if row["family"] != family]
        test = [row for row in rows if row["family"] == family]
        target = np.array([np.log(row["actions"]["physical"]["final_mf"] /
                                 row["actions"]["focal"]["final_mf"]) for row in train])
        model = fit_ridge([row["features"] for row in train], target)
        constant = "focal" if target.mean() > 0. else "physical"
        folds.append({"held_out_family": family, "training_tasks": [r["task"] for r in train],
                      "test_tasks": [r["task"] for r in test], "model": model,
                      "training_selected_constant": constant})
        for row in test:
            advantage = float(predict(model, row["features"]))
            action = "focal" if advantage > 0. else "physical"
            prefix = row["actions"][action]["charged_prefix"]
            predictions.append({**row, "predicted_log_advantage": advantage,
                "observed_log_advantage": float(np.log(row["actions"]["physical"]["final_mf"] /
                                                         row["actions"]["focal"]["final_mf"])),
                "selected_action": action, "training_selected_constant": constant,
                "learned_mf": prefix["mf"],
                "learned_total_forward_calls": prefix["calls"] + row["feature_forward_calls"],
                "remaining_solver_budget": 1500-row["feature_forward_calls"]})
    return predictions, folds


def compare(predictions):
    initial = np.array([row["initial_mf"] for row in predictions])
    values = {
        "fixed_physical": np.array([row["actions"]["physical"]["final_mf"] for row in predictions]),
        "fixed_focal": np.array([row["actions"]["focal"]["final_mf"] for row in predictions]),
        "training_selected_constant": np.array([row["actions"][row["training_selected_constant"]]["final_mf"]
                                                  for row in predictions]),
        "learned_charged": np.array([row["learned_mf"] for row in predictions]),
    }
    result = {"tasks": len(predictions), "families": len({row["family"] for row in predictions}),
              "geometric_mean_final_over_initial": {
                  name: float(np.exp(np.mean(np.log(value/initial)))) for name, value in values.items()},
              "learned_against": {}}
    for name, value in values.items():
        if name == "learned_charged":
            continue
        ratio = values["learned_charged"] / value
        result["learned_against"][name] = {
            "geometric_mean_ratio": float(np.exp(np.mean(np.log(ratio)))),
            "median_ratio": float(np.median(ratio)), "worst_ratio": float(ratio.max()),
            "wins": int(np.sum(ratio < 1.-1e-6)), "losses": int(np.sum(ratio > 1.+1e-6)),
            "relative_tie_tolerance": 1e-6,
        }
    result["prediction_rmse"] = float(np.sqrt(np.mean([
        (row["predicted_log_advantage"]-row["observed_log_advantage"])**2 for row in predictions])))
    result["selected_focal"] = sum(row["selected_action"] == "focal" for row in predictions)
    result["feature_forward_calls"] = sum(row["feature_forward_calls"] for row in predictions)
    result["offline_action_forward_calls"] = sum(
        action["calls"] for row in predictions for action in row["actions"].values())
    return result


def collect_actions(manifest, coordinator, features):
    """Read the recorded output owner; no optical computation is restarted."""
    nodes = {node["name"]: node for node in manifest["nodes"]}
    groups = {}
    for job in manifest["jobs"]:
        metadata = job["metadata"]
        if metadata["method"] != "structured":
            continue
        name = metadata["task"]
        if name not in features:
            continue
        saved = json.loads((coordinator / (job["id"]+".json")).read_text())
        if saved["status"] != "finished" or saved["result"].get("failure"):
            raise ValueError(f"Action {job['id']} has not completed successfully")
        if saved["result"]["budget"]["residual_evaluations"] != 1500:
            raise ValueError("This experiment fixes the action budget to 1500 forward calls")
        if saved["result"]["task"] != features[name]["task"]:
            raise ValueError("Feature acquisition and action must use the identical optical task")
        np.testing.assert_allclose(saved["result"]["initial_mf"], features[name]["initial_mf"],
                                   rtol=1e-10, atol=1e-14)
        groups.setdefault(saved["node"], []).append({"task": name,
            "action": metadata["coordinates"], "output": saved["output"],
            "remaining": 1500-features[name]["feature_forward_calls"]})
    # The remote reader needs only stdlib. Embed the same pure prefix function
    # to keep the budget interpretation identical on every host.
    import inspect
    reader = "import json,pathlib,sys\n" + inspect.getsource(accepted_prefix) + "\n" + r'''
items=json.load(sys.stdin); records=[]
for item in items:
    root=pathlib.Path(item['output'])/'experiment'
    result=json.loads((root/'result.json').read_text())
    trajectory=[json.loads(line) for line in (root/'trajectory.jsonl').read_text().splitlines()]
    prefix=accepted_prefix(result,trajectory,item['remaining'])
    records.append({'task':item['task'],'action':item['action'],'data':{
        'final_mf':result['final_mf'],'calls':result['work']['residual_evaluations'],
        'seconds':result['elapsed_seconds'],'status':result['status'],
        'initial_mf':result['initial_mf'],'charged_prefix':prefix}})
print(json.dumps(records,allow_nan=False))
'''

    def collect(pair):
        name, items = pair
        node = nodes[name]
        command = [sys.executable, "-c", reader]
        if node.get("ssh"):
            command = [*node["ssh"], shlex.join(["python3", "-c", reader])]
        response = subprocess.run(command, input=json.dumps(items), text=True,
                                  capture_output=True, check=True)
        return json.loads(response.stdout)

    actions = {name: {} for name in features}
    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        for records in pool.map(collect, groups.items()):
            for row in records:
                actions[row["task"]][row["action"]] = row["data"]
    if any(set(action) != {"physical", "focal"} for action in actions.values()):
        raise ValueError("Each measured task needs both fixed action trajectories")
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="Feature coordinator directory")
    parser.add_argument("--campaign", type=Path, required=True, help="Action coordinator directory")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    features = {}
    for job in json.loads((args.features / "manifest.json").read_text())["jobs"]:
        saved = json.loads((args.features / (job["id"]+".json")).read_text())
        if saved["status"] != "finished":
            raise ValueError(f"Feature acquisition {job['id']} is incomplete")
        features[job["id"]] = saved["result"]
    actions = collect_actions(json.loads(args.manifest.read_text()), args.campaign, features)
    rows = [{"task": name, "family": feature["task"]["family"],
             "features": feature["features"], "initial_mf": feature["initial_mf"],
             "feature_forward_calls": feature["feature_forward_calls"],
             "feature_seconds": feature["elapsed_seconds"], "actions": actions[name]}
            for name, feature in sorted(features.items())]
    predictions, folds = leave_family_out(rows)
    result = {"feature_names": FEATURE_NAMES, "summary": compare(predictions),
              "predictions": predictions, "folds": folds,
              "analysis_source_revision": subprocess.check_output(
                  ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                  text=True).strip(),
              "feature_source_revisions": sorted({f["source_revision"] for f in features.values()}),
              "action_source_revisions": sorted({job["metadata"]["source_revision"]
                                                  for job in json.loads(args.manifest.read_text())["jobs"]}),
              "scope": "Offline full-information contextual coordinate learning; no multistep RL or commercial benchmark."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
