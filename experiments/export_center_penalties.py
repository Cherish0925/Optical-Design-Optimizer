"""Export affine center-thickness hinge groups for a single configuration.

This research adapter preserves each native aggregate penalty. It does not
split an operand into independent squared violations or change the lens.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    try:
        backend.open(args.lens, args.output)
        system = backend.system
        if str(system.Mode) != "Sequential" or int(system.MCE.NumberOfConfigurations) != 1:
            raise NotImplementedError("This affine extraction requires one sequential configuration")
        d = backend.describe()
        variables = {v["id"]: i for i, v in enumerate(d["variables"])}
        n = len(variables)
        surfaces = []
        for i in range(1, int(system.LDE.NumberOfSurfaces) - 1):
            surface = system.LDE.GetSurfaceAt(i)
            surfaces.append({"surface": i, "material": str(surface.Material),
                             "thickness": float(surface.Thickness),
                             "solve": str(surface.ThicknessCell.Solve),
                             "variable": variables.get(f"LDE:{i}:{int(surface.ThicknessCell.Col)}")})
        path = args.output / "definition.mf"
        system.MFE.SaveMeritFunction(str(path))
        content = path.read_bytes()
        encoding = "utf-16" if content[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        lines = content.decode(encoding).splitlines()[1:]
        active = [r for r in d["operands"] if r["active"] and r["weight"] != 0]
        total_weight = sum(abs(r["weight"]) for r in active)
        groups = []
        for index, row in enumerate(active):
            kind = row["type"]
            if kind not in {"MNCA", "MXCA", "MNCG", "MXCG", "MNCT", "MXCT"}:
                continue
            if row["weight"] < 0:
                raise NotImplementedError("Negative boundary weights require a different constrained model")
            fields = lines[row["row"] - 1].split()
            first, last = int(fields[1]), int(fields[2])
            selected = [s for s in surfaces if first <= s["surface"] <= last
                        and (kind.endswith("T") or (not s["material"]) == kind.endswith("A"))]
            if any(s["solve"] not in {"Fixed", "Variable"} for s in selected):
                raise NotImplementedError("A solved thickness is not necessarily affine in the variables")
            sign = -1.0 if kind.startswith("MN") else 1.0
            matrix = np.zeros((len(selected), n))
            offset = np.zeros(len(selected))
            for j, surface in enumerate(selected):
                offset[j] = -sign * row["target"]
                if surface["variable"] is None:
                    offset[j] += sign * surface["thickness"]
                else:
                    matrix[j, surface["variable"]] = sign
            coefficient = (row["weight"] / total_weight)**0.5
            x = np.array([v["value"] for v in d["variables"]])
            native = coefficient * (row["value"] - row["target"])
            modeled = sign * coefficient * np.maximum(offset + matrix @ x, 0).sum()
            if not np.isclose(native, modeled, rtol=1e-10, atol=1e-12):
                raise ValueError(f"Affine penalty disagrees with native {kind}: {native} vs {modeled}")
            groups.append({"residual_index": index, "type": kind, "coefficient": coefficient,
                           "residual_sign": sign, "matrix": matrix.tolist(), "offset": offset.tolist(),
                           "surfaces": [s["surface"] for s in selected]})
        (args.output / "center-penalties.json").write_text(json.dumps({
            "lens": str(args.lens), "variable_ids": list(variables), "surfaces": surfaces,
            "groups": groups, "scope": "single-configuration affine center thicknesses",
        }, indent=2))
        print(json.dumps({"groups": len(groups), "surfaces": surfaces}))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
