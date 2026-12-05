"""Compare scalar and batched transport for one numerical optical Jacobian."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from optical_design_optimizer.zemax.client import WorkerClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "command-file", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--observation-rows", type=int, nargs="*", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    x = np.load(args.model)["x"]
    points = []
    increments = np.cbrt(np.finfo(float).eps) * np.maximum(np.abs(x), 1e-3)
    for i, increment in enumerate(increments):
        for sign in (1, -1):
            point = x.copy()
            point[i] += sign * increment
            points.append(point.tolist())
    with WorkerClient(json.loads(args.command_file.read_text())) as client:
        opened = client.request("open", lens_path=args.lens)
        session = opened["session"]
        try:
            options = dict(session=session, value_source="merit_file",
                           observation_rows=args.observation_rows)
            client.request("evaluate", x=x.tolist(), **options)
            started = perf_counter()
            scalar = [client.request("evaluate", x=point, **options) for point in points]
            scalar_seconds = perf_counter() - started
            started = perf_counter()
            batch = client.request("evaluate_batch", points=points, **options)
            batch_seconds = perf_counter() - started
            def values(rows):
                return np.array([row["residual"] + row.get("observations", []) for row in rows])
            report = {"points": len(points), "scalar_seconds": scalar_seconds,
                      "batch_seconds": batch_seconds,
                      "maximum_residual_difference": float(np.max(np.abs(values(scalar)-values(batch)))),
                      "scalar_native_seconds": sum(row["timing"]["residual_seconds"] for row in scalar),
                      "batch_native_seconds": sum(row["timing"]["residual_seconds"] for row in batch)}
            (args.output / "timing.json").write_text(json.dumps(report, indent=2))
            np.savez(args.output / "evaluations.npz", points=points,
                     scalar=values(scalar), batch=values(batch))
            print(json.dumps(report, indent=2))
        finally:
            client.request("close", session=session)


if __name__ == "__main__":
    main()
