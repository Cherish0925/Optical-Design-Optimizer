"""Compare bulk merit-file values with full-precision API values and derivatives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def merit_file_values(path, indices):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    lines = text.splitlines()
    if not lines[0].startswith("VERS "):
        raise ValueError("Unexpected merit file header")
    values = np.full(len(lines)-1, np.nan)
    for index in indices:
        fields = lines[index+1].split(maxsplit=12)
        values[index] = float(fields[11])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    report = {"samples": [], "derivative_comparisons": []}
    def save():
        (args.output / "export-profile.json").write_text(json.dumps(report, indent=2))
    try:
        report["opened"] = backend.open(args.lens, args.output)
        description = report["opened"].pop("description", None)
        if description is None:
            description = backend.describe()
        (args.output / "problem.json").write_text(json.dumps(description, indent=2))
        active = [row for row in description["operands"] if row["active"] and row["weight"] != 0]
        report["constraints"] = [row for row in active if row["weight"] < 0]
        indices = np.array([row["row"] - 1 for row in active])
        targets = np.array([row["target"] for row in active])
        weights = np.sqrt(np.abs([row["weight"] for row in active]))
        weights /= np.linalg.norm(weights)
        mfe = backend.system.MFE
        operands = [mfe.GetOperandAt(row["row"]) for row in active]
        x0 = np.asarray([v["value"] for v in description["variables"]])
        path = args.output / "current.mf"

        def evaluate(x):
            started = perf_counter()
            backend._apply(x)
            mf = float(mfe.CalculateMeritFunction())
            mfe.SaveMeritFunction(str(path))
            values = merit_file_values(path, indices)
            if len(values) != len(description["operands"]):
                raise ValueError("Merit file row count differs from the API")
            r_file = weights * (values[indices] - targets)
            elapsed = perf_counter() - started
            r_api = weights * (np.array([float(row.Value) for row in operands]) - targets)
            report["samples"].append({"mf": mf, "file_mf": float(np.linalg.norm(r_file)),
                                      "residual_error": float(np.max(np.abs(r_file-r_api))),
                                      "file_evaluation_seconds": elapsed})
            save()
            return r_file, r_api

        evaluate(x0)
        for h in (1e-6, 1e-7, 1e-8, 1e-9):
            xp = x0.copy(); xm = x0.copy()
            xp[0] += h; xm[0] -= h
            fp, ap = evaluate(xp); fm, am = evaluate(xm)
            jf, ja = (fp-fm)/(2*h), (ap-am)/(2*h)
            report["derivative_comparisons"].append({
                "step": h, "relative_error": float(np.linalg.norm(jf-ja)/np.linalg.norm(ja)),
                "maximum_error": float(np.max(np.abs(jf-ja))),
                "api_derivative_norm": float(np.linalg.norm(ja)),
            })
            save()
        backend._apply(x0)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
