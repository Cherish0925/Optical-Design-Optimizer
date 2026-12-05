"""Add zero-weight edge observations to a copied single-configuration lens.

The original residual vector must remain unchanged. Observations are extra
forward outputs used by the composite model, never objective terms.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--center-penalties", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    try:
        backend.open(args.lens, args.output)
        original_mf, original_r, rows = backend._calculate()
        if int(backend.system.MCE.NumberOfConfigurations) != 1:
            raise NotImplementedError("Observation configuration must be explicit for a multi-configuration lens")
        definition = json.loads(args.center_penalties.read_text())
        active = [r for r in rows if r["active"] and r["weight"] != 0]
        observations = {}
        for surface in definition["surfaces"]:
            row = backend.system.MFE.AddOperand()
            row.ChangeType(backend.api.Editors.MFE.MeritOperandType.ETVA)
            row.GetCellAt(2).IntegerValue = surface["surface"]
            row.GetCellAt(3).IntegerValue = 0  # +y edge
            row.GetCellAt(5).IntegerValue = 0  # mechanical semi-diameter
            row.Target = 0.
            row.Weight = 0.
            observations[surface["surface"]] = int(row.OperandNumber)
        backend.expected_merit = None
        backend._merit_rows = None
        mf, r, observed_rows = backend._calculate()
        np.testing.assert_allclose(r, original_r, rtol=0., atol=1e-13)
        values = np.array([observed_rows[i-1]["value"] for i in observations.values()])
        total_weight = sum(abs(row["weight"]) for row in active)
        backend.system.MFE.SaveMeritFunction(str(args.output / "observed.mf"))
        text = (args.output / "observed.mf").read_bytes()
        encoding = "utf-16" if text[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        lines = text.decode(encoding).splitlines()[1:]
        for index, row in enumerate(active):
            if row["type"] not in {"MNEA", "MNEG", "MNET", "MXEA", "MXEG", "MXET"}:
                continue
            if row["weight"] < 0:
                raise NotImplementedError("Negative boundary weights require a different constrained model")
            fields = lines[row["row"]-1].split()
            # The current ETVA observations use +y and default mechanical
            # semi-diameter. Other zone/mode definitions need matching outputs.
            if any(float(v) != 0 for v in fields[3:9]):
                raise NotImplementedError("Nondefault edge zone/mode requires matching observation operands")
            selected = [s for s in definition["surfaces"] if int(fields[1]) <= s["surface"] <= int(fields[2])
                        and (row["type"].endswith("T") or (not s["material"]) == row["type"].endswith("A"))]
            feature = [list(observations).index(s["surface"]) for s in selected]
            sign = -1. if row["type"].startswith("MN") else 1.
            coefficient = (row["weight"] / total_weight)**.5
            reconstructed = sign * coefficient * np.maximum(sign*(values[feature]-row["target"]), 0).sum()
            np.testing.assert_allclose(reconstructed, original_r[index], rtol=1e-9, atol=1e-11)
            definition["groups"].append({"type": row["type"], "residual_index": index,
                "coefficient": coefficient, "residual_sign": sign,
                "feature_indices": [len(original_r)+i for i in feature], "threshold": row["target"]})
        definition["observation_rows"] = list(observations.values())
        definition["observation_surfaces"] = list(observations)
        definition["native_residual_count"] = len(original_r)
        definition["scope"] = "single-configuration center and default +y edge thicknesses"
        definition["initial_observations"] = values.tolist()
        definition["original_mf"] = original_mf
        definition["observed_mf"] = mf
        (args.output / "penalties.json").write_text(json.dumps(definition, indent=2))
        backend.save("observed.zos")
        print(json.dumps({"original_mf": original_mf, "observed_mf": mf,
                          "edge_thickness": values.tolist(), "observation_rows": definition["observation_rows"]}))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
