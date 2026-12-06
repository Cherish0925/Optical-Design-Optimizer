"""Export affine thickness and optional conic hinges for one configuration.

This research adapter preserves each native aggregate penalty. It does not
split an operand into independent squared violations or change the lens.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend
from optical_design_optimizer.zemax.merit import read_merit_export


def center_bound_groups(definition, description, surfaces_by_configuration, row_configurations,
                        *, retained=None):
    """Build original center hinges from native per-configuration affine cells.

    Each surface supplies material, thickness, Fixed/Variable solve and its
    independent variable index (possibly an MCE cell). Configuration labels
    refer to the original MFE calculation, with global row numbering retained.
    The caller resolves MCE ownership before providing these snapshots.
    """
    read_merit_export(definition, description['operands'])
    raw = definition.read_bytes()
    encoding = 'utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    fields = [line.split() for line in raw.decode(encoding).splitlines()[1:]]
    if len(row_configurations) != len(description['operands']):
        raise ValueError('Every original merit row needs its configuration context')
    active = [r for r in description['operands'] if r['active'] and r['weight'] != 0]
    total_weight = sum(abs(r['weight']) for r in active)
    x = np.asarray([v['value'] for v in description['variables']])
    groups = []
    for index, row in enumerate(active):
        kind = row['type']
        if kind not in {'MNCA', 'MXCA', 'MNCG', 'MXCG', 'MNCT', 'MXCT'}:
            continue
        if row['weight'] < 0:
            reason = 'A negative boundary weight is not a squared hinge'
            if retained is None:
                raise NotImplementedError(reason)
            retained.append({'source_operand_row': row['row'], 'type': kind, 'reason': reason})
            continue
        configuration = row_configurations[row['row']-1]
        if configuration not in surfaces_by_configuration:
            raise ValueError('A center operand has no resolved configuration geometry')
        cells = fields[row['row']-1]
        first, last = (float(v) for v in cells[1:3])
        if not first.is_integer() or not last.is_integer() or first > last:
            raise ValueError('A center operand needs an integer surface interval')
        selected = [s for s in surfaces_by_configuration[configuration]
                    if first <= s['surface'] <= last
                    and (kind.endswith('T') or (not s['material']) == kind.endswith('A'))]
        if any(s['solve'] not in {'Fixed', 'Variable'} for s in selected):
            reason = 'A solved thickness requires its actual variable dependence'
            if retained is None:
                raise NotImplementedError(reason)
            retained.append({'source_operand_row': row['row'], 'type': kind, 'reason': reason})
            continue
        sign = -1. if kind.startswith('MN') else 1.
        matrix = np.zeros((len(selected), len(x)))
        offset = np.full(len(selected), -sign*row['target'])
        for j, surface in enumerate(selected):
            if surface['solve'] not in {'Fixed', 'Variable'}:
                raise NotImplementedError('A solved thickness requires its actual variable dependence')
            variable = surface['variable']
            if variable is None:
                if surface['solve'] != 'Fixed':
                    raise ValueError('A variable thickness is absent from the independent variable map')
                offset[j] += sign*surface['thickness']
            else:
                if not np.isclose(x[variable], surface['thickness'], rtol=1e-13, atol=0.):
                    raise ValueError('The native configuration cell differs from its variable snapshot')
                matrix[j, variable] = sign
        coefficient = float(np.sqrt(row['weight']/total_weight))
        native = coefficient*(row['value']-row['target'])
        modeled = sign*coefficient*np.maximum(matrix@x+offset, 0.).sum()
        if not np.isclose(native, modeled, rtol=1e-10, atol=1e-12):
            raise ValueError(f'Affine penalty disagrees with native {kind}: {native} vs {modeled}')
        groups.append({'residual_index': index, 'type': kind,
                       'source_operand_row': row['row'], 'source_configuration': configuration,
                       'coefficient': coefficient, 'residual_sign': sign,
                       'matrix': matrix.tolist(), 'offset': offset.tolist(),
                       'surfaces': [s['surface'] for s in selected]})
    return groups


def conic_bound_groups(definition, description, conics):
    """Preserve COGT/COLT penalties for independently variable or fixed conics.

    ``conics`` is a native surface snapshot with value, solve and optional
    variable-index fields. A pickup or another solve is not a constant.
    """
    read_merit_export(definition, description["operands"])
    raw = definition.read_bytes()
    encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    lines = raw.decode(encoding).splitlines()[1:]
    if {r["type"] for r in description["operands"]} & {"CONF", "ENDX", "GOTO", "SKIS", "SKIN"}:
        raise NotImplementedError("Conic extraction requires unconditional single-configuration data")
    active = [r for r in description["operands"] if r["active"] and r["weight"] != 0]
    total = sum(abs(r["weight"]) for r in active)
    native_x = np.array([v["value"] for v in description["variables"]])
    surfaces = {row["surface"]: row for row in conics}
    groups = []
    for index, row in enumerate(active):
        if row["type"] not in {"COGT", "COLT"}:
            continue
        if row["weight"] < 0:
            raise NotImplementedError("A negative boundary weight is not a squared hinge")
        value = float(lines[row["row"]-1].split()[1])
        if not value.is_integer() or int(value) not in surfaces:
            raise ValueError("Conic operand refers to an unavailable surface")
        surface = surfaces[int(value)]
        if surface["solve"] not in {"Fixed", "Variable"}:
            raise NotImplementedError("A solved conic requires its actual variable dependence")
        sign = -1. if row["type"] == "COGT" else 1.
        matrix = np.zeros((1, len(native_x)))
        offset = np.array([-sign*row["target"]])
        variable = surface["variable"]
        if variable is None:
            if surface["solve"] != "Fixed":
                raise ValueError("A variable conic is absent from the native variable map")
            offset[0] += sign*surface["value"]
        else:
            matrix[0, variable] = sign
            if native_x[variable] != surface["value"]:
                raise ValueError("Conic snapshot does not match the described variable")
        coefficient = float(np.sqrt(row["weight"]/total))
        modeled = sign*coefficient*np.maximum(matrix@native_x+offset, 0.).sum()
        native = coefficient*(row["value"]-row["target"])
        if not np.isclose(modeled, native, rtol=1e-10, atol=1e-12):
            raise ValueError("Conic hinge differs from its original native residual")
        groups.append({"type": row["type"], "residual_index": index,
                       "source_operand_row": row["row"], "coefficient": coefficient,
                       "residual_sign": sign, "matrix": matrix.tolist(),
                       "offset": offset.tolist(), "surfaces": [int(value)]})
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    parser.add_argument("--conic-bounds", action="store_true",
                        help="Also retain original COGT/COLT soft penalties as affine hinges")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    try:
        opened = backend.open(args.lens, args.output)
        system = backend.system
        if str(system.Mode) != "Sequential" or int(system.MCE.NumberOfConfigurations) != 1:
            raise NotImplementedError("This affine extraction requires one sequential configuration")
        d = opened.pop("description", None)
        if d is None:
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
        groups = center_bound_groups(path, d, {1: surfaces}, [1]*len(d['operands']))
        if args.conic_bounds:
            conics = []
            for i in range(1, int(system.LDE.NumberOfSurfaces)-1):
                surface = system.LDE.GetSurfaceAt(i)
                conics.append({"surface": i, "value": float(surface.Conic),
                               "solve": str(surface.ConicCell.Solve),
                               "variable": variables.get(f"LDE:{i}:{int(surface.ConicCell.Col)}")})
            groups.extend(conic_bound_groups(path, d, conics))
        (args.output / "center-penalties.json").write_text(json.dumps({
            "lens": str(args.lens), "variable_ids": list(variables), "surfaces": surfaces,
            "groups": groups, "scope": "single-configuration affine center thicknesses"
            + (" and conic bounds" if args.conic_bounds else ""),
        }, indent=2))
        print(json.dumps({"groups": len(groups), "surfaces": surfaces}))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
