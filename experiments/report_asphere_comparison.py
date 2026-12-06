"""Export public asphere results and draw the complete nine-start comparison.

This reads archived results only. --data redraws from the portable JSON;
--campaign first exports the small public numerical dataset from an archive.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHODS = ("structured-physical", "structured-sag-slope", "trf-physical")


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def locate(root, identifier):
    paths = list(root.glob(f"*/{identifier}/experiment/result.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one archived result for {identifier}")
    return paths[0].parent


def export(campaign, destination):
    source = json.loads((campaign / "results.json").read_text())
    keys = ("id", "task", "method", "coordinates", "status", "failure", "variables",
            "residuals", "initial_mf", "final_mf", "elapsed_seconds", "cpu_seconds",
            "work", "evaluator_failures", "verification", "quadrature_verification",
            "final_components")
    data = {key: source[key] for key in ("source_revision", "optimization_pupil_rings",
                "verification_pupil_rings", "optimization_forward_calls", "verification_forward_calls")}
    data["scope"] = "Nine starts of three public prescriptions with declared aspheric variables; 1500 actual forward-call cap."
    data["public_reproduction_revision"] = "9ce3169ccbcb66cfebffdc7d739ade63be1a03fa"
    data["engine"] = {"name": "Optiland", "version": "0.6.3"}
    data["tasks"] = {p.stem: json.loads(p.read_text()) for p in sorted((campaign / "tasks-vertex").glob("*.json"))}
    data["comparisons"] = [{k: v for k, v in row.items() if k != "rows"} for row in source["comparisons"]]
    data["runs"] = []
    for row in source["records"]:
        directory = locate(campaign, row["id"])
        result = json.loads((directory / "result.json").read_text())
        problem = json.loads((directory / "problem.json").read_text())
        trace = load_lines(directory / "trajectory.jsonl")
        record = {key: row[key] for key in keys}
        record["initial_x"] = problem["initial_x"]
        record["final_x"] = result["x"]
        record["initial_scale"] = result["initial_scale"]
        record["surface_basis"] = result["surface_basis"]
        if row["method"] == "structured":
            half = [r["half_step_trial"] for r in trace if "half_step_trial" in r]
            full_trials = len(trace)
            # No equality/observable retraction was enabled in this cohort.
            # Remaining calls include all derivative probes and a possibly
            # incomplete final derivative sweep.
            derivative_calls = row["work"]["residual_evaluations"] - 1 - full_trials - len(half)
            focal = 2 * problem["n_rays"]
            errors = [r["largest_model_cost_errors"][0] for r in trace if r.get("largest_model_cost_errors")]
            record["trajectory_summary"] = {
                "iterations": len(trace), "accepted": sum(r["accepted"] for r in trace),
                "half_trials": len(half), "half_accepted": sum(r["accepted"] for r in half),
                "derivative_forward_calls_including_partial_sweep": derivative_calls,
                "full_trial_failures": sum("evaluation_failure" in r for r in trace),
                "finite_rejections": len(errors),
                "finite_rejections_with_largest_error_in_focal_row": sum(r["residual_index"] == focal for r in errors),
                "qp_seconds": sum(r.get("qp_seconds", 0.) for r in trace),
            }
        data["runs"].append(record)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    return data


def table(data, filename):
    with filename.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task", "method", "mf_12_rings", "mf_24_rings", "spot_24_rings_nm",
                         "forward_calls", "jacobian_requests", "optimizer_seconds", "invalid_forwards"])
        for row in data["runs"]:
            fine = row["quadrature_verification"]
            writer.writerow([row["task"], row["method"] + "-" + row["coordinates"],
                row["final_mf"], fine["final_mf"], fine["final_components"]["polychromatic_spot_rms_mm"] * 1e6,
                row["work"]["residual_evaluations"], row["work"]["jacobian_requests"],
                row["elapsed_seconds"], row["evaluator_failures"]])


def figure(data, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = ("aspheric_singlet", "aspheric_double_gauss", "aspheric_tessar")
    titles = ("Aspheric singlet", "Aspheric Double Gauss", "Aspheric Tessar")
    labels = ("Structured, physical", "Structured, sag/slope", "SciPy TRF, physical")
    colors = ("#2368a2", "#d16517", "#377c4a")
    markers = ("o", "s", "^")
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.3), layout="constrained")
    for axis, family, title in zip(axes, families, titles):
        for method, label, color, marker in zip(METHODS, labels, colors, markers):
            values = [next(row for row in data["runs"]
                           if row["id"] == f"{family}-{i:03d}-{method}")["quadrature_verification"]["final_mf"]
                      for i in range(3)]
            axis.plot(range(3), values, color=color, marker=marker, label=label, linewidth=1.1, markersize=5)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Start")
        axis.set_xticks(range(3), ("000", "001", "002"))
        axis.grid(axis="y", alpha=.22)
        if family == "aspheric_singlet":
            axis.set_yscale("log")
        else:
            axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Final MF, 24-ring verification")
    axes[1].legend(fontsize=8, frameon=False)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=180)
    fig.savefig(filename.with_suffix(".svg"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    data = export(args.campaign, args.data) if args.campaign else json.loads(args.data.read_text())
    table(data, args.data.with_suffix(".csv"))
    figure(data, args.figure)


if __name__ == "__main__":
    main()
