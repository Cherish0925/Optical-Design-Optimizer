"""Prepare a richer sample problem by varying existing positive thicknesses."""
import argparse
import json
from pathlib import Path

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir/"ZOSAPI_NetHelper.dll")
    try:
        backend.system.LoadFile(str(args.lens), False)
        changes = []
        for i in range(1, int(backend.system.LDE.NumberOfSurfaces)-1):
            cell = backend.system.LDE.GetSurfaceAt(i).ThicknessCell
            if cell.IsActive and str(cell.Solve) == "Fixed" and 0 < float(cell.DoubleValue) < float("inf"):
                if not cell.MakeSolveVariable():
                    raise RuntimeError("Could not vary thickness")
                changes.append({"surface": i, "thickness": float(cell.DoubleValue)})
        lens = args.output/"initial.zos"
        backend.system.SaveAs(str(lens))
        (args.output/"definition.json").write_text(json.dumps({
            "source": str(args.lens), "added_variables": changes,
            "merit_definition": "unchanged", "lens": str(lens),
        }, indent=2))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
