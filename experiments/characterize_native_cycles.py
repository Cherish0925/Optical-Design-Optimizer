"""Measure native DLS continuation separately from one automatic run."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--cycles", nargs="+", default=["Automatic", "Fixed_50_Cycles"])
    parser.add_argument("--seconds", type=float, default=5.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    result = {"lens": str(args.lens), "cases": []}
    try:
        backend.open(args.lens, args.output)
        for cycles in args.cycles:
            repeats = args.repeats if cycles == "Automatic" else 1
            backend.reset()
            backend.describe()
            elapsed = 0.
            rows = []
            for i in range(repeats):
                tool = backend.system.Tools.OpenLocalOptimization()
                try:
                    tool.Algorithm = backend.api.Tools.Optimization.OptimizationAlgorithm.DampedLeastSquares
                    tool.Cycles = getattr(backend.api.Tools.Optimization.OptimizationCycles, cycles)
                    tool.NumberOfCores = 1
                    started = perf_counter()
                    if cycles == "Infinite":
                        tool.RunAndWaitWithTimeout(args.seconds)
                        tool.Cancel()
                        tool.WaitForCompletion()
                    else:
                        tool.RunAndWaitForCompletion()
                    seconds = perf_counter() - started
                    if not tool.Succeeded and cycles != "Infinite":
                        raise RuntimeError(str(tool.ErrorMessage))
                    mf = float(tool.CurrentMeritFunction)
                finally:
                    tool.Close()
                elapsed += seconds
                rows.append({"run": i+1, "mf": mf, "seconds": seconds,
                             "cumulative_native_seconds": elapsed, "x": backend._x()})
                print(json.dumps({k: v for k, v in rows[-1].items() if k != "x"}), flush=True)
            final, _, _ = backend._calculate("merit_file")
            saved = backend.save(cycles + ".zos")
            result["cases"].append({"cycles": cycles, "rows": rows,
                                     "checked_final_mf": final, "saved_lens": saved})
            (args.output / "native-cycles.json").write_text(json.dumps(result, indent=2))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
