"""Compare unchanged-model proposals with a few actual optical calls."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
from optical_design_optimizer.problem import EvaluationFailure
from inspect_saved_lm_model import penalties_from_description


def evaluate(state_directory, task, inspection):
    saved = np.load(state_directory / "state.npz")
    x, r, J = (saved[key] for key in ("x", "residual", "jacobian"))
    evaluator = OptilandResidualEvaluator(task)
    penalties = penalties_from_description(evaluator.describe())
    cost = .5 * float(r @ r)
    current, _, undamped = inspection["proposals"]
    proposals = [("saved_state", np.zeros_like(x)),
                 ("current_qp", np.array(current["qp_step"])),
                 ("current_damping_spectral", np.array(current["spectral_step"])),
                 ("zero_damping_spectral", np.array(undamped["spectral_step"])),
                 ("half_current_damping_spectral", .5 * np.array(current["spectral_step"]))]
    records = []
    for name, step in proposals:
        model = penalties.model(x, r, J, step)
        predicted = cost - .5 * float(model @ model)
        begun = perf_counter()
        record = {"proposal": name, "x": (x + step).tolist(),
                  "predicted_reduction": predicted}
        try:
            value = evaluator.residual(x + step)
            actual = cost - .5 * float(value @ value)
            record.update(valid=True, mf=float(np.linalg.norm(value)),
                          actual_reduction=actual,
                          actual_predicted_ratio=actual / predicted if predicted > 0 else None,
                          components=evaluator.components(x + step, value))
            if name == "saved_state":
                record["saved_residual_max_absolute_error"] = float(np.max(np.abs(value - r)))
                np.testing.assert_allclose(value, r, rtol=1e-9, atol=1e-14)
        except EvaluationFailure as error:
            record.update(valid=False, failure=str(error))
        record.update(seconds=perf_counter() - begun,
                      cumulative_forward_calls=evaluator.work.residual_evaluations)
        records.append(record)
    return {"task": task, "source_model_mf": float(np.linalg.norm(r)),
            "proposals": records, "work": asdict(evaluator.work)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.state, json.loads(args.task.read_text()),
                      json.loads(args.inspection.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
