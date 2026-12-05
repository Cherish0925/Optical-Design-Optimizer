"""Plot measured accepted merit versus elapsed optimization time."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("comparison", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native-cycles", type=Path)
    p.add_argument("--native-continuous", type=Path)
    a = p.parse_args()
    data = json.loads(a.comparison.read_text())
    reference = data["reference"]
    history = data["independent"]["history"]
    times = [row["elapsed_seconds"] for row in history]
    merits = [row["accepted_mf"] for row in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    ax.step(times, merits, where="post", color="#2864b7", linewidth=1.8,
            label="Independent: accepted states")
    ax.axhline(reference["final_merit"], color="#555555", linestyle="--", linewidth=1)
    ax.scatter([reference["elapsed_seconds"]], [reference["final_merit"]],
               marker="D", color="#222222", label="Zemax DLS: one Automatic run", zorder=3)
    ax.scatter([data["independent"]["elapsed_seconds"]], [data["full_precision_final_mf"]],
               color="#2864b7", zorder=4, label="Independent: returned result")
    if a.native_cycles:
        cases = json.loads(a.native_cycles.read_text())["cases"]
        rows = next(case["rows"] for case in cases if case["cycles"] == "Automatic")
        ax.plot([row["cumulative_native_seconds"] for row in rows], [row["mf"] for row in rows],
                marker=".", color="#b76c23", linewidth=1.2,
                label="Repeated native Automatic (tool time)")
    if a.native_continuous:
        rows = json.loads(a.native_continuous.read_text())["cases"][0]["rows"]
        ax.scatter([row["seconds"] for row in rows], [row["mf"] for row in rows],
                   marker="s", color="#6b6b6b", label="Native continuous DLS")
    ax.axvline(10*reference["elapsed_seconds"], color="#ae7932", linestyle=":",
               label="10 x native elapsed time")
    ax.set(xscale="log", xlabel="Optimization elapsed time (seconds)", ylabel="Native merit function",
           title=f"One optical sample, {data['opened']['n_variables']} variables")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.6f"))
    ax.grid(alpha=.18)
    ax.legend(fontsize=8, loc="best")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.output.with_suffix(".png"), dpi=180)
    fig.savefig(a.output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
