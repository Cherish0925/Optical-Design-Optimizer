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
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--repeat-fixed-cycles", action="store_true",
                        help="Reopen the fixed-cycle tool at each preceding endpoint; this is not an uninterrupted native trajectory")
    parser.add_argument("--cycles", nargs="+", default=["Automatic", "Fixed_50_Cycles"])
    parser.add_argument("--seconds", type=float, default=5.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    result = {"lens": str(args.lens), "cases": [], "status": "running"}

    def save():
        temporary = args.output / "native-cycles.tmp"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "native-cycles.json")

    try:
        opened = backend.open(args.lens, args.output)
        result["opened"] = opened
        for cycles in args.cycles:
            repeats = args.repeats if cycles == "Automatic" or args.repeat_fixed_cycles else 1
            backend.reset()
            description = backend.describe()
            elapsed = 0.
            rows = []
            case = {"cycles": cycles, "rows": rows,
                    "initial_mf": description["merit"], "initial_x": backend._x(),
                    "cores": args.cores, "status": "running"}
            result["cases"].append(case)
            save()
            for i in range(repeats):
                tool = backend.system.Tools.OpenLocalOptimization()
                try:
                    tool.Algorithm = backend.api.Tools.Optimization.OptimizationAlgorithm.DampedLeastSquares
                    tool.Cycles = getattr(backend.api.Tools.Optimization.OptimizationCycles, cycles)
                    tool.NumberOfCores = args.cores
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
                save()
                print(json.dumps({k: v for k, v in rows[-1].items() if k != "x"}), flush=True)
            final, _, _ = backend._calculate("merit_file")
            saved = backend.save(cycles + ".zos")
            case.update(checked_final_mf=final, saved_lens=saved, status="finished")
            save()
        result["status"] = "finished"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        backend.close()
        save()


if __name__ == "__main__":
    main()
