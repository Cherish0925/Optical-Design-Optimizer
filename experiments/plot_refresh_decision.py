"""Redraw held-family and fixed reflected-family refresh predictions."""
import argparse
import csv
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [("learning.json", "Excluded refractive family", "o", "#286b9b"),
              ("hubble-transfer.json", "Fixed model, new reflected starts", "x", "#353535"),
              ("hubble-known-gap.json", "Fixed model, known-gap reflected start", "+", "#b86118")]
    fig, ax = plt.subplots(figsize=(6.8, 4.5), layout="constrained")
    values = []
    with (args.data/"decisions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cohort", "task", "state", "status", "predicted_log_refresh_gain",
                         "observed_log_refresh_gain", "selected_action", "reuse_mf", "refresh_mf",
                         "reuse_calls", "refresh_calls"])
        for filename, label, marker, color in series:
            data = json.loads((args.data/filename).read_text())
            usable = [row for row in data["states"] if row.get("label_available")]
            x = [row["predicted_log_refresh_value"] for row in usable]
            y = [row["log_refresh_value"] for row in usable]
            values.extend(x+y)
            ax.scatter(x, y, s=34, marker=marker, color=color, alpha=.8, label=label)
            for row in data["states"]:
                writer.writerow([filename, row["task"], row["index"], row["status"],
                    row.get("predicted_log_refresh_value"), row.get("log_refresh_value"),
                    row.get("learned_choice"), row.get("merits", {}).get("reuse"),
                    row.get("merits", {}).get("refresh"), row.get("branch_calls", {}).get("reuse"),
                    row.get("branch_calls", {}).get("refresh")])
    lower, upper = min(values), max(values)
    padding = .07*(upper-lower)
    limits = (lower-padding, upper+padding)
    ax.plot(limits, limits, color=".65", linestyle="--", linewidth=1., label="Exact prediction")
    ax.axhline(0, color=".8", linewidth=.8)
    ax.axvline(0, color=".8", linewidth=.8)
    ax.set(xlim=limits, ylim=limits, xlabel="Predicted log refresh gain",
           ylabel="Observed log(MF reuse / MF refresh)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.16)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180)
    fig.savefig(args.figure.with_suffix(".svg"))


if __name__ == "__main__":
    main()
