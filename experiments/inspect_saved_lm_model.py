"""Inspect a saved optical model and its composite proposals without ray tracing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from composite_step import HingePenalties


def penalties_from_description(description):
    variables = description["variables"]
    thickness = [i for i, variable in enumerate(variables) if variable["kind"] == "thickness"]
    start = 2*description["n_rays"] + 1 + int(description["image_scale_target"] is not None)
    groups = []
    for offset, sign, thresholds in [(0, -1., description["spacing_lower"]),
                                     (len(thickness), 1., description["spacing_upper"])]:
        for j, (index, threshold) in enumerate(zip(thickness, thresholds)):
            row = np.zeros(len(variables)); row[index] = sign
            groups.append({"matrix": [row.tolist()], "offset": [-sign*threshold],
                "coefficient": description["spacing_weight"]/abs(description["focal_target"]),
                "residual_sign": 1., "aggregation": "sum", "residual_index": start+offset+j})
    return HingePenalties(groups)


def inspect(state_directory, description):
    meta = json.loads((state_directory/"state.json").read_text())
    saved = np.load(state_directory/"state.npz")
    x, r, J = (saved[key] for key in ("x", "residual", "jacobian"))
    norms = np.linalg.norm(J, axis=0)
    D = np.maximum(saved["scale"], np.where(norms > np.finfo(float).eps, norms, 1.))
    penalties = penalties_from_description(description)
    np.testing.assert_allclose(penalties.residual(x, r), r[penalties.indices], rtol=1e-9, atol=1e-13)
    smooth = np.ones(len(r), dtype=bool); smooth[penalties.indices] = False
    A = J[smooth]/D
    U, singular, vt = np.linalg.svd(A, full_matrices=False)
    projection = U.T@r[smooth]
    cost = .5*float(r@r)
    records = []
    for damping in (meta["damping"], meta["damping"]*1e-3, 0.):
        # This is the exact smooth spectral expression for the stored matrix,
        # without truncating weak singular directions. Composite penalties
        # are evaluated separately at the resulting proposed point.
        components = -singular*projection/(singular**2+damping)
        spectral_step = (vt.T@components)/D
        model = penalties.model(x, r, J, spectral_step)
        record = {"damping": damping, "lambda_over_sigma_squared": (damping/singular**2).tolist(),
            "spectral_scaled_components": components.tolist(), "spectral_step": spectral_step.tolist(),
            "spectral_scaled_step_norm": float(np.linalg.norm(D*spectral_step)),
            "spectral_composite_predicted_reduction": cost-.5*float(model@model),
            "spectral_penalty_norm": float(np.linalg.norm(model[penalties.indices]))}
        try:
            step, info = penalties.step(x, r, J, [], D, damping)
            qp_model = penalties.model(x, r, J, step)
            record.update(qp=info, qp_step=step.tolist(), qp_scaled_step_norm=float(np.linalg.norm(D*step)),
                qp_singular_components=(vt@(D*step)).tolist(),
                qp_predicted_reduction=cost-.5*float(qp_model@qp_model),
                qp_penalty_norm=float(np.linalg.norm(qp_model[penalties.indices])),
                qp_smooth_stationarity_inf=float(np.max(np.abs(A.T@qp_model[smooth]+damping*(D*step)))))
        except RuntimeError as error:
            record["qp_failure"] = str(error)
        records.append(record)
    return {"index": meta["index"], "mf": float(np.linalg.norm(r)), "cost": cost,
            "x": x.tolist(), "effective_scale": D.tolist(), "smooth_singular_values": singular.tolist(),
            "projected_smooth_residual": projection.tolist(), "penalty_rows": penalties.indices.tolist(),
            "initial_penalty_norm": float(np.linalg.norm(r[penalties.indices])),
            "proposals": records, "additional_optical_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.state, json.loads(args.problem.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"mf": result["mf"], "sigma_min_squared": result["smooth_singular_values"][-1]**2,
        "proposals": [{key: value for key,value in record.items() if key in
                       ("damping", "spectral_scaled_step_norm", "spectral_composite_predicted_reduction",
                        "spectral_penalty_norm", "qp_scaled_step_norm", "qp_predicted_reduction", "qp")}
                       for record in result["proposals"]]}, indent=2))


if __name__ == "__main__":
    main()
