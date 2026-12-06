"""Export supported operand-reference hinges from a frozen MF/API snapshot.

This runs offline and never edits the merit function. Existing primitive Value
cells become observations; unsupported boundary rows keep their native residuals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from optical_design_optimizer.zemax.merit import read_merit_export, weighted_residual


# Native scalar values with no boundary or extremum operation. Smoothness is
# local to a valid optical evaluation, not a promise across ray-trace failures.
SMOOTH_OPERANDS = frozenset({"TTHI", "TOTR", "FCGS", "FCGT", "RAID", "RAED", "WFNO", "RENC"})
FLOW_OPERANDS = frozenset({"ENDX", "GOTO", "SKIS", "SKIN", "OOFF", "USYM"})
STATE_OPERANDS = frozenset({"IMSF", "PRIM", "SVIG", "WLEN", "CVIG", "FDMO", "FDRE"})
# MF values have 13 significant digits. A separate, small absolute allowance
# covers floating-point reevaluation noise near zero (in native output units).
# Keep checking zero-weight rows: agreement of the merit alone cannot certify
# that an observation still describes the same initial state.
VALUE_RTOL = 6e-13
VALUE_ATOL = 64 * np.finfo(float).eps


def configuration_context(original, fields):
    """Label static CONF blocks without renumbering their saved Value cells.

    A label describes when the complete native MFE computed a row. Reading
    that row later must not reevaluate it under the current configuration.
    None denotes the implicit initial context; it is not a guessed config 1.
    """
    unsupported = sorted({o["type"] for o in original} & (FLOW_OPERANDS | STATE_OPERANDS))
    reason = ("conditional flow or dynamic system state is unsupported: " + ", ".join(unsupported)
              if unsupported else None)
    labels, blocks = [], []
    current = None
    for row, cells in zip(original, fields):
        if row["type"] == "CONF":
            try:
                parameters = np.asarray([float(value) for value in cells[1:9]])
                valid = (len(parameters) == 8 and np.all(np.isfinite(parameters))
                         and parameters[0] > 0 and parameters[0].is_integer()
                         and np.all(parameters[1:] == 0) and not row["active"])
            except (ValueError, IndexError):
                valid = False
            if not valid:
                reason = f"CONF row {row['row']} requires a fixed positive integer and unused zero parameters"
                current = None
            else:
                current = int(parameters[0])
                blocks.append({"row": row["row"], "configuration": current})
        labels.append(current)
    return labels, blocks, reason


def export_operand_penalties(definition: Path, description: dict) -> dict:
    """Build observation groups, validating both definition and initial values.

    ``definition`` is an unmodified SaveMeritFunction export, including its VERS
    header. ``description`` is the API description from the same initial state.
    """
    original = description["operands"]
    if [o["row"] for o in original] != list(range(1, len(original) + 1)):
        raise ValueError("API operand rows must be consecutive and one-based")
    exported = read_merit_export(definition, original)
    raw = definition.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    fields = [line.split(maxsplit=12) for line in raw.decode(encoding).splitlines()[1:]]
    value_differences = []
    for api, bulk in zip(original, exported):
        if not api["active"]:
            continue
        difference = abs(api["value"] - bulk["value"])
        tolerance = VALUE_ATOL + VALUE_RTOL * max(abs(api["value"]), abs(bulk["value"]))
        if not np.isfinite(difference) or difference > tolerance:
            raise ValueError(f"Initial operand value differs at row {api['row']}")
        value_differences.append(difference)

    active = [o for o in original if o["active"] and o["weight"] != 0]
    residual = weighted_residual(original, description["merit"])
    bulk_residual = weighted_residual(exported, description["merit"])
    weights = np.abs([o["weight"] for o in active])
    normalized = weights / weights.max()
    normalized /= normalized.sum()
    coefficients = np.sqrt(normalized)
    configurations, blocks, context_error = configuration_context(original, fields)
    observations, groups, retained, checks = [], [], [], []

    def earlier_reference(row, column):
        try:
            value = float(fields[row - 1][column])
        except (ValueError, IndexError):
            return None
        return int(value) if np.isfinite(value) and value.is_integer() and 1 <= value < row else None

    def graph(row):
        if context_error:
            return [], context_error
        if blocks and configurations[row["row"] - 1] is None:
            return [], "boundary precedes the first explicit CONF block"
        if row["weight"] < 0:
            return [], "negative boundary weight remains a native equality residual"
        if row["type"] == "OPVA":
            return [], "OPVA is a signed equality residual, not a one-sided hinge"
        source = earlier_reference(row["row"], 1)
        if source is None:
            return [], "reference must identify an earlier operand"
        if not original[source - 1]["active"]:
            return [], "referenced operand has inactive numeric cells"
        if blocks and configurations[source - 1] is None:
            return [], "referenced operand precedes the first explicit CONF block"
        if original[source - 1]["type"] == "MAXX":
            if row["type"] != "OPLT":
                return [], "a lower bound on MAXX is not a convex maximum hinge"
            first, last = earlier_reference(source, 1), earlier_reference(source, 2)
            if first is None or last is None or first > last:
                return [], "MAXX requires an ordered range of earlier operands"
            primitives = list(range(first, last + 1))
        else:
            primitives = [source]
        for primitive in primitives:
            operand = original[primitive - 1]
            if blocks and configurations[primitive - 1] is None:
                return [], "primitive precedes the first explicit CONF block"
            if operand["type"] not in SMOOTH_OPERANDS or not operand["active"]:
                return [], f"primitive row {primitive} ({operand['type']}) is not supported as smooth"
            if operand["value"] is None or not np.isfinite(operand["value"]):
                return [], f"primitive row {primitive} has no finite initial value"
        return primitives, None

    for index, row in enumerate(active):
        if row["type"] not in {"OPGT", "OPLT", "OPVA"}:
            continue
        primitives, reason = graph(row)
        if reason:
            retained.append({"residual_index": index, "source_operand_row": row["row"],
                             "type": row["type"], "reason": reason})
            continue
        source = earlier_reference(row["row"], 1)
        maximum = original[source - 1]["type"] == "MAXX"
        sign = -1. if row["type"] == "OPGT" else 1.
        for primitive in primitives:
            if primitive not in observations:
                observations.append(primitive)
        values = np.array([original[p - 1]["value"] for p in primitives])
        if maximum and not np.isclose(values.max(), original[source - 1]["value"], rtol=1e-12, atol=1e-12):
            raise ValueError(f"MAXX value differs from its primitive range at row {source}")
        modeled = sign * coefficients[index] * np.maximum(sign * (values - row["target"]), 0.).max()
        if not np.isclose(modeled, residual[index], rtol=1e-9, atol=1e-11):
            raise ValueError(f"Graph does not reproduce initial native residual at row {row['row']}")
        group = {"type": "MAXX_OPLT" if maximum else row["type"],
                 "aggregation": "max" if maximum else "sum", "residual_index": index,
                 "residual_sign": sign, "coefficient": float(coefficients[index]),
                 "threshold": row["target"],
                 "feature_indices": [len(active) + observations.index(p) for p in primitives],
                 "source_operand_row": row["row"], "source_primitive_rows": primitives,
                 "source_configuration": configurations[row["row"] - 1],
                 "source_primitive_configurations": [configurations[p - 1] for p in primitives]}
        if maximum:
            group["source_maximum_row"] = source
            group["source_maximum_configuration"] = configurations[source - 1]
        groups.append(group)
        checks.append({"residual_index": index, "modeled": float(modeled),
                       "native": float(residual[index]),
                       "absolute_error": float(abs(modeled - residual[index]))})

    return {"variable_ids": [v["id"] for v in description["variables"]],
            "native_residual_count": len(active), "observation_rows": observations,
            "observation_configurations": [configurations[p - 1] for p in observations],
            "configuration_blocks": blocks,
            "initial_observations": [original[p - 1]["value"] for p in observations],
            "groups": groups, "retained_boundary_rows": retained,
            "initial_consistency": checks,
            "initial_value_consistency": {
                "relative_tolerance": VALUE_RTOL, "absolute_tolerance_native_units": VALUE_ATOL,
                "maximum_raw_value_difference": max(value_differences, default=0.),
                "weighted_residual_difference_norm": float(np.linalg.norm(bulk_residual-residual)),
                "bulk_residual_norm": float(np.linalg.norm(bulk_residual)),
                "api_residual_norm": float(np.linalg.norm(residual)),
            },
            "scope": "Direct supported scalar OPGT/OPLT and OPLT(MAXX), including fixed positive CONF blocks; no conditional flow or other dynamic system state",
            "observation_semantics": "Values captured during the original complete MFE calculation, using global row references; never reevaluate individual rows under a different configuration",
            "normalization": "sqrt(abs(weight)/sum(abs(active nonzero weights))); native units unchanged",
            "unresolved": ["Initial agreement does not validate inactive-to-active trials or maximum switches",
                           "FTGT, MINN, nested graphs and unsupported primitives retain native residuals"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--definition", type=Path, required=True, help="Full SaveMeritFunction .mf export")
    parser.add_argument("--description", type=Path, required=True, help="API description JSON from the same state")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_operand_penalties(args.definition, json.loads(args.description.read_text()))
    result["sources"] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (args.definition, args.description)}
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"groups": len(result["groups"]),
                      "observations": len(result["observation_rows"]),
                      "retained_boundaries": result["retained_boundary_rows"]}))


if __name__ == "__main__":
    main()
