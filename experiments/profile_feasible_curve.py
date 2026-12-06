"""Measure objective curvature along a retracted optical search direction."""
import argparse
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.zemax.client import WorkerClient
from composite_step import HingePenalties


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--penalties", type=Path, required=True)
    parser.add_argument("--command-file", type=Path, required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--damping", type=float, default=0.)
    parser.add_argument("--direction-key", help="Use a direction array from the supplied model instead of a QP step")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0., .001, -.001, .01, -.01, .1, -.1, 1., -1.])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model = np.load(args.model)
    x, J = model["x"], model["jacobian"]
    definition = json.loads(args.penalties.read_text())
    observations = definition.get("observation_rows", [])
    with WorkerClient(json.loads(args.command_file.read_text())) as client:
        opened = client.request("open", lens_path=args.lens)
        session = opened["session"]
        try:
            description = opened.pop("description", None)
            if description is None:
                description = client.request("describe", session=session)
            if [v["id"] for v in description["variables"]] != definition["variable_ids"]:
                raise ValueError("The variable map differs from the saved local model")
            active = [row for row in description["operands"] if row["active"] and row["weight"] != 0]
            eq = np.array([i for i, row in enumerate(active) if row["weight"] < 0], dtype=int)
            penalties = HingePenalties(definition["groups"], range(len(active), len(active)+len(observations)))
            obj = np.ones(J.shape[0], dtype=bool)
            obj[eq] = False
            obj[penalties.auxiliary_indices] = False
            calls = 0

            def evaluate(point):
                nonlocal calls
                value = client.request("evaluate", session=session, x=point.tolist(),
                                       value_source="merit_file", observation_rows=observations)
                calls += 1
                return np.r_[value["residual"], value["observations"]], value["merit"]

            r, mf = evaluate(x)
            scale = np.maximum(np.linalg.norm(J[obj], axis=0), np.finfo(float).eps)
            if args.direction_key:
                p, qp = model[args.direction_key], {"direction_key": args.direction_key}
            else:
                p, qp = penalties.step(x, r, J, eq, scale, args.damping)
            inverse = np.linalg.pinv(J[eq]/scale)
            rows = []
            report = {"source_model": str(args.model), "lens": args.lens,
                      "initial_mf": mf, "step": p.tolist(), "qp": qp,
                      "gauss_newton_curvature": float(np.linalg.norm(J[obj] @ p)**2),
                      "cached_residual_difference": float(np.max(np.abs(r-model["residual"]))),
                      "objective_indices": np.flatnonzero(obj).tolist(),
                      "operand_types": [row["type"] for row in active], "samples": rows}
            for alpha in args.alphas:
                trial_x = x + alpha*p
                trial_r, trial_mf = evaluate(trial_x)
                corrections = 0
                while len(eq) and np.max(np.abs(trial_r[eq])) > 1e-10 and corrections < 8:
                    trial_x -= (inverse @ trial_r[eq])/scale
                    trial_r, trial_mf = evaluate(trial_x)
                    corrections += 1
                prediction = penalties.model(x, r, J, trial_x-x)
                rows.append({"alpha": alpha, "mf": trial_mf,
                             "cost": float(.5 * (trial_r[obj] @ trial_r[obj])),
                             "model_cost": float(.5 * (prediction[obj] @ prediction[obj])),
                             "constraint_inf": float(np.max(np.abs(trial_r[eq]))) if len(eq) else 0.,
                             "corrections": corrections, "residual": trial_r.tolist(), "x": trial_x.tolist()})
                print(json.dumps({k: v for k, v in rows[-1].items() if k not in {"residual", "x"}}), flush=True)
                report["residual_evaluations"] = calls
                (args.output/"curve.json").write_text(json.dumps(report, indent=2))
            summaries = []
            for alpha in [a for a in args.alphas if a > 0 and -a in args.alphas and 0. in args.alphas]:
                plus = next(row for row in rows if row["alpha"] == alpha)
                minus = next(row for row in rows if row["alpha"] == -alpha)
                rplus, rminus = np.array(plus["residual"]), np.array(minus["residual"])
                summaries.append({"alpha": alpha,
                    "actual_curvature": (plus["cost"]+minus["cost"]-float(r[obj]@r[obj]))/alpha**2,
                    "composite_model_curvature": (plus["model_cost"]+minus["model_cost"]-float(r[obj]@r[obj]))/alpha**2,
                    "residual_curvature_term": float(r[obj] @ ((rplus+rminus-2*r)[obj]/alpha**2)),
                    "odd_residual_term": float(np.linalg.norm((rplus-rminus)[obj]/(2*alpha))**2)})
            report["curvature"] = summaries
            (args.output/"curve.json").write_text(json.dumps(report, indent=2))
            print(json.dumps({"gauss_newton_curvature": report["gauss_newton_curvature"],
                              "curvature": summaries, "calls": calls}, indent=2))
        finally:
            client.request("close", session=session)


if __name__ == "__main__":
    main()
