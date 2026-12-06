"""Export public optical outcomes and reproduce their paired numerical figure."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


RELATIVE_TIE = 1e-6


def method_name(result):
    if result["method"] == "trf":
        return "trf_fd"
    suffix = "_nonmonotone" if result.get("nonmonotone_memory", 0.) else ""
    if result.get("coordinates", "physical") == "focal":
        return "structured_focal_fd"+suffix
    if result["task"].get("backend") == "hybrid":
        return "structured_hybrid_ad"+suffix
    return "structured_fd"+suffix


def terminal_failure(result):
    return result.get("status") == "failed" or bool(result.get("failure"))


def select_state(result, trajectory, evaluations, cutoff):
    """Retain owner-confirmed states; never select an unaccepted FD probe.

    Structured trajectories use a solver clock; trial rows use the CLI budget
    clock. A timed state must satisfy both clocks. Its most recent matching
    residual call, up to that callback's work count, must finish by the cutoff.
    This preserves an earlier accepted state when a last call overruns.
    """
    if cutoff is None:
        return {"mf": result["final_mf"], "x": result["x"],
                "solver_seconds": result["elapsed_seconds"],
                "evaluation_seconds": None,
                "calls": result["work"]["residual_evaluations"],
                "selection": "returned_state"}
    by_point = defaultdict(list)
    for row in evaluations:
        if row.get("valid") and "mf" in row:
            by_point[tuple(row["x"])].append(row)
    # The initial optical state was evaluated during setup, before the budget.
    selected = {"mf": result["initial_mf"], "x": None,
                "solver_seconds": 0., "evaluation_seconds": 0., "calls": 0,
                "selection": "initial_state"}
    for row in trajectory:
        if row["elapsed_seconds"] > cutoff:
            continue
        point = row.get("best_x", row["x"])
        merit = row.get("best_mf", row["accepted_mf"])
        candidates = [trial for trial in by_point[tuple(point)]
                      if trial["calls"] <= row["residual_evaluations"]]
        if not candidates:
            raise ValueError("Accepted state has no recorded optical evaluation")
        trial = candidates[-1]
        if trial["seconds"] > cutoff:
            continue
        if abs(trial["mf"]-merit) > 1e-10*max(abs(trial["mf"]),1e-300):
            raise ValueError("Accepted merit differs from the corresponding optical evaluation")
        selected = {"mf": merit, "x": point,
                    "solver_seconds": row["elapsed_seconds"],
                    "evaluation_seconds": trial["seconds"],
                    "calls": row["residual_evaluations"],
                    "selection": "accepted_prefix_both_clocks"}
    return selected


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run_record(result, directory, compute_group, cutoff):
    problem = json.loads((directory/"problem.json").read_text())
    trajectory = read_jsonl(directory/"trajectory.jsonl")
    evaluations = read_jsonl(directory/"evaluations.jsonl") if cutoff is not None else []
    selected = select_state(result, trajectory, evaluations, cutoff)
    if selected["x"] is None:
        selected["x"] = problem["initial_x"]
    failure = result.get("failure")
    failure_kind = failure.strip().splitlines()[-1].split(":",1)[0] if failure else None
    return {"task_id": result["task"]["family"]+"-"+str(result["task"]["perturbation"]["seed"]).zfill(3),
        "method": method_name(result), "task": result["task"],
        "paired_compute_group": compute_group,
        "variables": result["variables"], "residuals": result["residuals"],
        "initial_mf": result["initial_mf"], "selected": selected,
        "returned_mf": result["final_mf"], "elapsed_seconds": result["elapsed_seconds"],
        "cpu_seconds": result["cpu_seconds"], "setup_seconds": result["setup_seconds"],
        "work": result["work"], "status": result["status"],
        "failed": terminal_failure(result), "failure_kind": failure_kind,
        "failure_message": failure.strip().splitlines()[-1] if failure else None,
        "evaluator_failures": result["evaluator_failures"],
        "verification_calls_outside_budget": result["verification"]["calls"],
        "object_conjugate": problem.get("object_conjugate"),
        "image_scale_target": problem.get("image_scale_target"),
        "image_scale_normalization": problem.get("image_scale_normalization"),
        "image_scale_weight": problem.get("image_scale_weight")}


def export(campaign, label, source, destination, cutoff):
    summary = json.loads((campaign/"coordinator/summary.json").read_text())
    if summary.get("finished") != summary.get("jobs"):
        raise ValueError("Campaign still has unfinished process results")
    paths = {path.parent.parent.name: path.parent
             for path in campaign.rglob("trajectory.jsonl")}
    hosts = {name: index for index,name in enumerate(sorted({row["node"] for row in summary["results"]}))}
    runs = []
    for job in summary["results"]:
        runs.append(run_record(job["result"], paths[job["id"]], hosts[job["node"]], cutoff))
    runs.sort(key=lambda row:(row["task_id"],row["method"]))
    for task_id in {row["task_id"] for row in runs}:
        group = [r for r in runs if r["task_id"] == task_id]
        if len({r["paired_compute_group"] for r in group}) != 1:
            raise ValueError("A paired optical problem ran on different compute hosts")
    budgets=[row["result"]["budget"] for row in summary["results"]]
    if any(budget != budgets[0] for budget in budgets):
        raise ValueError("The campaign does not use one common budget")
    data = {"campaign": label, "public_source_commit": source,
        "engine": "Optiland", "engine_version": "0.6.3", "python": "3.12.13",
        "numpy": "2.5.5", "scipy": "1.18.1", "osqp": "1.1.3",
        "metric": "Euclidean norm of the task's weighted residual vector",
        "relative_tie_tolerance": RELATIVE_TIE,
        "budget": budgets[0],
        "cutoff_rule": ("Returned state within the forward-call allowance" if cutoff is None else
            "Last owner-confirmed state with solver elapsed <=60s and its most recent matching optical evaluation completed within the CLI 60s clock; setup excluded"),
        "timing": "Single-thread BLAS/OpenMP, shared CPU hosts; each problem's methods use the same compute host. One run per method and start.",
        "runs": runs}
    if label=="extended":
        data["torch"]="2.11.0+cu128 (CPU execution)"
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    write_csv(data,destination.with_suffix(".csv"))
    print(json.dumps(summarize(data),indent=2))


def followup(previous, directories, source, destination):
    """Export corrected reruns separately, retaining their original outcomes."""
    baseline = json.loads(previous.read_text())
    originals = {(r["task_id"],r["method"]):r for r in baseline["runs"]}
    runs = []
    for directory in directories:
        result = json.loads((directory/"result.json").read_text())
        run = run_record(result,directory,None,baseline["budget"]["seconds"])
        original = originals[(run["task_id"],run["method"])]
        canonical = lambda task: {"backend":"numpy","device":"cpu",**task}
        if canonical(run["task"]) != canonical(original["task"]):
            raise ValueError("Follow-up changes the original optical task")
        if run["initial_mf"] != original["initial_mf"] or result["budget"] != baseline["budget"]:
            raise ValueError("Follow-up changes the initial merit or budget")
        run["paired_compute_group"] = original["paired_compute_group"]
        run["original"] = {key:original[key] for key in ["selected","work","status","failure_message"]}
        run["qp_status_counts"] = dict(Counter(row["qp_status"] for row in
            read_jsonl(directory/"trajectory.jsonl") if "qp_status" in row))
        runs.append(run)
    data = {key:value for key,value in baseline.items() if key != "runs"}
    data.update(campaign="qp_followup",public_source_commit=source,
        original_public_source_commit=baseline["public_source_commit"],
        change="Allow solved-inaccurate QP solutions to enter the unchanged nonlinear optical acceptance rule; record solver accuracy. The original cohort is unchanged.",
        runs=sorted(runs,key=lambda row:row["task_id"]))
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    write_csv(data,destination.with_suffix(".csv"))
    print(json.dumps([{key:r[key] for key in ["task_id","selected","status","work","qp_status_counts"]}
                      for r in data["runs"]],indent=2))


def comparison(data, candidate, reference):
    groups = defaultdict(dict)
    for row in data["runs"]:
        groups[row["task_id"]][row["method"]] = row
    rows = []
    for task_id, group in sorted(groups.items()):
        a,b = group[candidate],group[reference]
        ratio = a["selected"]["mf"]/b["selected"]["mf"]
        if a["failed"] or b["failed"]:
            outcome = ("both_failed" if a["failed"] and b["failed"] else
                       "candidate_failed" if a["failed"] else "reference_failed")
        else:
            outcome = "win" if ratio < 1-RELATIVE_TIE else "loss" if ratio > 1+RELATIVE_TIE else "tie"
        rows.append({"task_id":task_id,"family":a["task"]["family"],"seed":a["task"]["perturbation"]["seed"],
                     "ratio":ratio,"outcome":outcome,"candidate":a,"reference":b})
    return rows


def summarize(data):
    import numpy as np
    pairs = [("structured_fd","trf_fd")]
    pairs.append(("structured_focal_fd","structured_fd") if data["campaign"]=="classical" else
                 ("structured_hybrid_ad","structured_fd"))
    if data["campaign"]=="extended":
        pairs.append(("structured_hybrid_ad","trf_fd"))
    out={"campaign":data["campaign"],"runs":len(data["runs"]),"comparisons":{}}
    for a,b in pairs:
        rows=comparison(data,a,b)
        complete=[r for r in rows if r["outcome"] in {"win","tie","loss"}]
        ratios=[r["ratio"] for r in complete]
        out["comparisons"][a+"/"+b]={"outcomes":dict(Counter(r["outcome"] for r in rows)),
            "median_merit_ratio":float(np.median(ratios)),
            "worst_ratio":max(ratios),"best_ratio":min(ratios),
            "median_elapsed_ratio":float(np.median([r["candidate"]["elapsed_seconds"]/r["reference"]["elapsed_seconds"] for r in complete]))}
    out["termination"]={method:dict(Counter(r["status"] for r in data["runs"] if r["method"]==method))
                        for method in sorted({r["method"] for r in data["runs"]})}
    return out


def write_csv(data,path):
    columns=["task_id","method","family","seed","variables","residuals","initial_mf","selected_mf",
             "selected_solver_seconds","selected_evaluation_seconds","selected_calls","returned_mf",
             "elapsed_seconds","residual_evaluations","jacobian_evaluations","jacobian_requests",
             "residual_seconds","jacobian_seconds","status","failed","failure_kind","failure_message","evaluator_failures",
             "image_scale_target","paired_compute_group"]
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator="\n");writer.writeheader()
        for r in data["runs"]:
            row={key:r.get(key) for key in columns}
            row.update(family=r["task"]["family"],seed=r["task"]["perturbation"]["seed"],
                       selected_mf=r["selected"]["mf"],selected_solver_seconds=r["selected"]["solver_seconds"],
                       selected_evaluation_seconds=r["selected"]["evaluation_seconds"],selected_calls=r["selected"]["calls"])
            row.update({key:r["work"][key] for key in ["residual_evaluations","jacobian_evaluations","jacobian_requests","residual_seconds","jacobian_seconds"]})
            writer.writerow(row)


def plot(files,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator
    datasets=[json.loads(path.read_text()) for path in files]
    fig, axes=plt.subplots(len(datasets),2,figsize=(10.5,3.8*len(datasets)),squeeze=False,layout="constrained")
    colors=["#236b8e","#aa5038"]
    for i,data in enumerate(datasets):
        candidates=[("structured_fd","trf_fd","Structured FD / SciPy TRF")]
        candidates.append(("structured_focal_fd","structured_fd","Focal chart / Physical coordinates") if data["campaign"]=="classical" else
                          ("structured_hybrid_ad","structured_fd","Hybrid AD / Structured FD"))
        for j,(a,b,label) in enumerate(candidates):
            ax=axes[i,j];rows=comparison(data,a,b);families=sorted({r["family"] for r in rows})
            for row in rows:
                failed=row["outcome"] not in {"win","tie","loss"}
                y=families.index(row["family"])+(row["seed"]-1)*.14
                ax.scatter(row["ratio"],y,c=colors[j] if not failed else "#b52323",s=27,
                           marker="o" if not failed else "x",linewidths=1.1,zorder=3)
            ax.axvline(1,color="#555555",linewidth=1)
            values=[r["ratio"] for r in rows]
            if max(values)/min(values)>=3:
                ax.set_xscale("log")
                lo,hi=ax.get_xlim()
                ticks=[factor*10.**power for power in range(-8,9) for factor in [1,2,5]
                       if lo<=factor*10.**power<=hi]
                ax.xaxis.set_major_locator(FixedLocator(ticks))
                ax.xaxis.set_minor_locator(NullLocator())
            else:
                ax.xaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value,position:f"{value:g}"))
            ax.set_yticks(range(len(families)),[name.replace("_"," ") for name in families])
            ax.invert_yaxis();ax.grid(axis="x",alpha=.17)
            ax.set_xlabel("Residual-norm ratio (lower is better)")
            counts=Counter(r["outcome"] for r in rows)
            losses="loss" if counts['loss']==1 else "losses"
            tally=f"{counts['win']} wins, {counts['tie']} ties, {counts['loss']} {losses}"
            failures=sum(value for key,value in counts.items() if "failed" in key)
            if failures:tally+=f"\n{failures} failed pairs (crosses)"
            budget="1,500 forward calls" if data["campaign"]=="classical" else "60 seconds"
            ax.set_title(f"{label}\n{budget}; {tally}",fontsize=10)
            ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Public Optiland optical problems: matched starts and fixed methods",fontsize=12)
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in [".svg",".png"]:
        fig.savefig(output.with_suffix(suffix),dpi=190)
    svg=output.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    plt.close(fig)
    for data in datasets:print(json.dumps(summarize(data),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    load=sub.add_parser("export");load.add_argument("--campaign",type=Path,required=True)
    load.add_argument("--label",choices=["classical","extended"],required=True)
    load.add_argument("--public-source",required=True);load.add_argument("--output",type=Path,required=True)
    load.add_argument("--seconds",type=float)
    repair=sub.add_parser("followup");repair.add_argument("--previous",type=Path,required=True)
    repair.add_argument("--runs",type=Path,nargs="+",required=True)
    repair.add_argument("--public-source",required=True);repair.add_argument("--output",type=Path,required=True)
    draw=sub.add_parser("plot");draw.add_argument("data",type=Path,nargs="+");draw.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="export":export(args.campaign,args.label,args.public_source,args.output,args.seconds)
    elif args.command=="followup":followup(args.previous,args.runs,args.public_source,args.output)
    else:plot(args.data,args.output)


if __name__=="__main__":
    main()
