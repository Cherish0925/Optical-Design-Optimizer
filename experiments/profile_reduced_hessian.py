"""Measure the omitted Lagrangian curvature in weak optical directions."""
import argparse
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.zemax.client import WorkerClient
from composite_step import HingePenalties
from retracted_lm import curvature_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "penalties", "command-file", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--dimension", type=int, default=6)
    parser.add_argument("--increment", type=float, default=.05)
    parser.add_argument("--damping", type=float, default=0.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    saved = np.load(args.model)
    x, J = saved["x"], saved["jacobian"]
    definition = json.loads(args.penalties.read_text())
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
            observations = definition.get("observation_rows", [])
            penalties = HingePenalties(definition["groups"], range(len(active),len(active)+len(observations)))
            obj = np.ones(J.shape[0], dtype=bool); obj[eq] = False; obj[penalties.auxiliary_indices] = False
            calls = 0

            def evaluate(point):
                nonlocal calls
                result = client.request("evaluate", session=session, x=point.tolist(),
                                        value_source="merit_file", observation_rows=observations)
                calls += 1
                return np.r_[result["residual"], result["observations"]]

            r = evaluate(x)
            D = np.maximum(np.linalg.norm(J[obj], axis=0), np.finfo(float).eps)
            A = J[eq]/D
            _, s, vt = np.linalg.svd(A, full_matrices=True)
            rank = int(np.sum(s > s[0]*max(A.shape)*np.finfo(float).eps)) if len(s) else 0
            Z = vt[rank:].T
            _, sigma, v = np.linalg.svd((J[obj]/D)@Z, full_matrices=False)
            dimension = min(args.dimension, Z.shape[1])
            U = Z @ v[-dimension:].T
            basis = U / D[:, None]
            multiplier = np.linalg.lstsq(A.T, -(J[obj]/D).T@r[obj], rcond=None)[0]
            weights = curvature_weights(x, r, obj, eq, multiplier, penalties)
            S = np.zeros((dimension, dimension))
            h = args.increment
            for i in range(dimension):
                plus, minus = evaluate(x+h*basis[:,i]), evaluate(x-h*basis[:,i])
                S[i,i] = weights @ (plus+minus-2*r) / h**2
                for j in range(i):
                    pp = evaluate(x+h*(basis[:,i]+basis[:,j]))
                    pm = evaluate(x+h*(basis[:,i]-basis[:,j]))
                    mp = evaluate(x+h*(-basis[:,i]+basis[:,j]))
                    mm = evaluate(x-h*(basis[:,i]+basis[:,j]))
                    S[i,j] = S[j,i] = weights @ (pp-pm-mp+mm)/(4*h**2)
                print(json.dumps({"row": i, "diagonal": S[i,i], "evaluations": calls}), flush=True)
            gn_diagonal = sigma[-dimension:]**2
            report = {"dimension": dimension, "increment": h, "residual_evaluations": calls,
                      "gn_diagonal": gn_diagonal.tolist(), "correction": S.tolist(),
                      "correction_eigenvalues": np.linalg.eigvalsh(S).tolist(),
                      "total_eigenvalues": np.linalg.eigvalsh(np.diag(gn_diagonal)+S).tolist(),
                      "multiplier": multiplier.tolist()}
            eigenvalues, vectors = np.linalg.eigh(S)
            positive = eigenvalues > 0
            factor = (np.sqrt(eigenvalues[positive])[:, None]*vectors[:, positive].T) @ U.T * D
            step, qp = penalties.step(x, r, J, eq, D, args.damping, curvature_factor=factor)
            report["convex_candidate"] = {"damping": args.damping, "qp": qp}
            np.savez(args.output/"reduced-model.npz", x=x, residual=r, jacobian=J,
                     scale=D, basis=U, correction=S, weights=weights)
            np.savez(args.output/"convex-model.npz", x=x, residual=r, jacobian=J,
                     step=step, curvature_factor=factor)
            (args.output/"curvature.json").write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
        finally:
            client.request("close", session=session)


if __name__ == "__main__":
    main()
