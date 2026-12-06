"""Export native edge observations without modifying the original merit rows."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .export_operand_penalties import configuration_context
else:
    from export_operand_penalties import configuration_context
from optical_design_optimizer.zemax.merit import read_merit_export, weighted_residual
from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def edge_observation_groups(definition, description, surfaces=None, observation_offset=0,
                            *, configuration_surfaces=None):
    """Map grouped edge bounds using native material snapshots and the original MF.

    Multi-configuration snapshots are keyed by explicit configuration number.
    Each edge row uses its original CONF context, including repeated blocks.
    """
    read_merit_export(definition, description["operands"])
    content = definition.read_bytes()
    encoding = "utf-16" if content[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    fields_by_row = [line.split(maxsplit=12) for line in content.decode(encoding).splitlines()[1:]]
    configurations, _, context_error = configuration_context(description["operands"], fields_by_row)
    if context_error:
        raise NotImplementedError(context_error)
    if configuration_surfaces is not None:
        if surfaces is not None:
            raise ValueError("Supply either single-configuration or configuration-tagged surfaces")
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in configuration_surfaces):
            raise ValueError("Surface snapshots require positive integer configuration keys")
    elif surfaces is None:
        raise ValueError("Native surface material snapshots are required")
    active = [r for r in description["operands"] if r["active"] and r["weight"] != 0]
    if not active:
        return [], []
    weights = np.abs([row["weight"] for row in active])
    normalized = weights / weights.max()
    coefficients = np.sqrt(normalized / normalized.sum())
    keys, queries, groups = [], [], []
    for index, row in enumerate(active):
        if row["type"] not in {"MNEA", "MNEG", "MNET", "MXEA", "MXEG", "MXET"}:
            continue
        if row["weight"] < 0:
            raise NotImplementedError("Negative boundary weights require a different constrained model")
        configuration = configurations[row["row"]-1]
        if configuration_surfaces is not None:
            if configuration is None:
                raise NotImplementedError("Multi-configuration edge row requires a preceding explicit CONF")
            if configuration not in configuration_surfaces:
                raise ValueError(f"Missing surface snapshot for configuration {configuration}")
            row_surfaces = configuration_surfaces[configuration]
        else:
            if configuration is not None:
                raise ValueError("CONF edge rows require configuration-tagged surface snapshots")
            row_surfaces = surfaces
        fields = fields_by_row[row["row"]-1]
        bounds = [float(v) for v in fields[1:3]]
        if any(not np.isfinite(v) or not v.is_integer() for v in bounds):
            raise ValueError("Edge surface bounds must be integer indices")
        first, last = map(int, bounds)
        if not 1 <= first <= last <= max((s["surface"] for s in row_surfaces), default=0):
            raise NotImplementedError("Edge range must lie within the supplied non-object LDE surfaces")
        if sorted(s["surface"] for s in row_surfaces if first <= s["surface"] <= last) != list(range(first, last+1)):
            raise ValueError("Surface snapshot must contain every edge-range surface exactly once")
        parameters = [float(v) for v in fields[3:9]]
        zone, mode = parameters[:2]
        if zone != 0 or mode not in (0, 1) or any(parameters[2:]):
            raise NotImplementedError("Edge observations support Zone 0 and native Mode 0 or 1")
        selected = [s for s in row_surfaces if first <= s["surface"] <= last
                    and (row["type"].endswith("T") or (not s["material"]) == row["type"].endswith("A"))]
        features = []
        for surface in selected:
            key = (configuration, surface["surface"], int(mode))
            if key not in keys:
                keys.append(key)
                query = {"type": "ETVA", "parameters": [key[1], 0, 0, key[2], 0, 0, 0, 0]}
                if configuration is not None:
                    query["configuration"] = configuration
                queries.append(query)
            features.append(len(active) + observation_offset + keys.index(key))
        groups.append({"type": row["type"], "aggregation": "sum", "residual_index": index,
                       "source_operand_row": row["row"], "coefficient": float(coefficients[index]),
                       "residual_sign": -1. if row["type"].startswith("MN") else 1.,
                       "feature_indices": features, "threshold": row["target"],
                       "surfaces": [s["surface"] for s in selected], "mode": int(mode)})
        if configuration is not None:
            groups[-1]["source_configuration"] = configuration
    return queries, groups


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
        opened = backend.open(args.lens, args.output)
        d = opened.pop("description", None)
        if d is None:
            d = backend.describe()
        original_r = weighted_residual(d["operands"], d["merit"])
        if str(backend.system.Mode) != "Sequential":
            raise NotImplementedError("Edge observations require a sequential system")
        definition = json.loads(args.center_penalties.read_text())
        if definition["variable_ids"] != [v["id"] for v in d["variables"]]:
            raise ValueError("Penalty variable coordinates do not match the loaded lens")
        if definition.get("observation_rows") or definition.get("observation_operands"):
            raise ValueError("Pass the center definition before adding observations")
        mce = backend.system.MCE
        original_configuration = int(mce.CurrentConfiguration)
        snapshots = {}
        try:
            for configuration in range(1, int(mce.NumberOfConfigurations)+1):
                if int(mce.CurrentConfiguration) != configuration:
                    mce.SetCurrentConfiguration(configuration)
                snapshots[configuration] = [
                    {"surface": i, "material": str(backend.system.LDE.GetSurfaceAt(i).Material)}
                    for i in range(1, int(backend.system.LDE.NumberOfSurfaces)-1)]
        finally:
            if int(mce.CurrentConfiguration) != original_configuration:
                mce.SetCurrentConfiguration(original_configuration)
        path = args.output / "definition.mf"
        backend.system.MFE.SaveMeritFunction(str(path))
        if len(snapshots) == 1 and not any(o["type"] == "CONF" for o in d["operands"]):
            queries, groups = edge_observation_groups(path, d, snapshots[original_configuration])
        else:
            queries, groups = edge_observation_groups(path, d, configuration_surfaces=snapshots)
        result = backend.evaluate(backend._x(), observation_operands=queries)
        np.testing.assert_allclose(result["residual"], original_r, rtol=0., atol=1e-13)
        observed = np.r_[original_r, result["observations"]]
        for group in groups:
            violations = group["residual_sign"] * (observed[group["feature_indices"]] - group["threshold"])
            modeled = group["residual_sign"] * group["coefficient"] * np.maximum(violations, 0).sum()
            np.testing.assert_allclose(modeled, original_r[group["residual_index"]], rtol=1e-9, atol=1e-11)
        # Recalculate after native queries: the original residual vector remains
        # the objective and the caller continues using the original source file.
        restored_mf, restored_r, _ = backend._calculate()
        np.testing.assert_allclose(restored_r, original_r, rtol=0., atol=1e-13)
        definition["groups"].extend(groups)
        definition.update(observation_operands=queries, native_residual_count=len(original_r),
                          initial_observations=result["observations"], original_mf=d["merit"],
                          observed_mf=restored_mf, source_sha256=opened["source_sha256"],
                          scope="Center and native +y edge thicknesses; explicit CONF contexts, Zone 0, Mode 0/1")
        (args.output / "penalties.json").write_text(json.dumps(definition, indent=2))
        print(json.dumps({"original_mf": d["merit"], "observed_mf": restored_mf,
                          "observations": len(queries), "edge_groups": len(groups)}))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
