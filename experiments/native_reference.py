"""Record an unmodified lens definition and one native Automatic DLS run."""
import argparse
import json
from pathlib import Path
import traceback

from optical_design_optimizer.zemax.client import WorkerClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command-file", type=Path, required=True)
    parser.add_argument("--lens", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cores", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"lens": args.lens, "stage": "opening"}

    def save(name, value):
        path = args.output / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
        temporary.replace(path)

    save("result.json", report)
    with WorkerClient(json.loads(args.command_file.read_text())) as client:
        session = None
        try:
            opened = client.request("open", lens_path=args.lens)
            session = opened["session"]
            description = opened.pop("description", None)
            report["opened"] = opened
            report["stage"] = "describing"
            save("result.json", report)
            if description is None:
                description = client.request("describe", session=session)
            save("problem.json", description)
            report.update(initial_mf=description["merit"], variables=len(description["variables"]),
                          residuals=description["n_residuals"], stage="native_optimization")
            save("result.json", report)
            print(json.dumps({"stage": report["stage"], "initial_mf": report["initial_mf"],
                              "variables": report["variables"], "residuals": report["residuals"]}), flush=True)
            reference = client.request("run_reference_local_optimization", session=session, cores=args.cores)
            report["reference"] = reference
            save("reference.json", reference)
            report["saved"] = client.request("save", session=session, name="native-reference.zos")
            report["stage"] = "finished"
            save("result.json", report)
            print(json.dumps({"stage": report["stage"], "final_mf": reference["final_merit"],
                              "seconds": reference["elapsed_seconds"]}), flush=True)
        except Exception:
            report.update(stage="failed", error=traceback.format_exc())
            save("result.json", report)
            raise
        finally:
            if session is not None:
                client.request("close", session=session)


if __name__ == "__main__":
    main()
