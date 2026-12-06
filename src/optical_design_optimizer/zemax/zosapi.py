"""Windows-only optical backend. All ZOS-API access stays on one thread."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from .merit import read_merit_export, weighted_residual
from ..problem import EvaluationFailure


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Variable:
    identifier: str
    cell: object
    label: str
    coordinate: str = "cell"
    model_property: str | None = None

    def read(self):
        if self.model_property:
            return float(getattr(self.cell.GetSolveData()._S_MaterialModel, self.model_property))
        value = float(self.cell.DoubleValue)
        if self.coordinate == "curvature":
            return 0.0 if math.isinf(value) else 1.0 / value
        return value

    def write(self, value):
        if self.model_property:
            solve = self.cell.GetSolveData()
            setattr(solve._S_MaterialModel, self.model_property, value)
            self.cell.SetSolveData(solve)
        else:
            if self.coordinate == "curvature":
                value = math.inf if value == 0 else 1.0 / value
            self.cell.DoubleValue = value

    def describe(self):
        return {"id": self.identifier, "label": self.label, "coordinate": self.coordinate,
                "value": self.read(), "lower": None, "upper": None,
                "bounds_source": "no_explicit_box_extracted; lens merit constraints retained"}


class ZOSAPIBackend:
    def __init__(self, install_dir: Path | None = None, net_helper: Path | None = None):
        if os.name != "nt":
            raise OSError("ZOS-API backend requires Windows; run this worker inside the Windows VM")
        import winreg
        import clr
        from System import Console

        Console.SetOut(Console.Error)

        if net_helper is None:
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Zemax") as key:
                    root = Path(winreg.QueryValueEx(key, "ZemaxRoot")[0])
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    "OpticStudio user setup not found. Install and launch OpticStudio "
                    "under this account, or pass --net-helper and --install-dir"
                ) from error
            net_helper = root / "ZOS-API" / "Libraries" / "ZOSAPI_NetHelper.dll"
        if not net_helper.is_file():
            raise FileNotFoundError(f"ZOSAPI_NetHelper.dll missing: {net_helper}; pass --net-helper")
        clr.AddReference(str(net_helper.resolve()))
        import ZOSAPI_NetHelper
        initializer = ZOSAPI_NetHelper.ZOSAPI_Initializer
        initialized = initializer.Initialize(str(install_dir)) if install_dir else initializer.Initialize()
        if not initialized:
            raise RuntimeError("OpticStudio installation not found; pass --install-dir")
        program = Path(initializer.GetZemaxDirectory())
        clr.AddReference(str(program / "ZOSAPI_Interfaces.dll"))
        clr.AddReference(str(program / "ZOSAPI.dll"))
        import ZOSAPI
        self.api = ZOSAPI
        self.connection = ZOSAPI.ZOSAPI_Connection()
        self.application = self.connection.CreateNewApplication()
        if self.application is None:
            raise RuntimeError("Could not start an OpticStudio Standalone application")
        if not self.application.IsValidLicenseForAPI:
            status = str(self.application.LicenseStatus)
            self.application.CloseApplication()
            self.application = None
            raise RuntimeError(f"OpticStudio API license unavailable: {status}")
        self.system = self.application.PrimarySystem
        self.directory = None
        self.variables = []
        self.trace = None
        self._initial_merit_definition = None

    def info(self):
        app = self.application
        return {"engine": "Zemax OpticStudio", "version":
                f"{app.ZOSMajorVersion}.{app.ZOSMinorVersion}.{app.ZOSSPVersion}",
                "license_status": str(app.LicenseStatus),
                "api_license_valid": bool(app.IsValidLicenseForAPI),
                "mode": "Standalone", "number_of_cpus": int(app.NumberOfCPUs)}

    def open(self, source: Path, directory: Path):
        source = source.resolve(strict=True)
        if source.suffix.lower() not in {".zmx", ".zos"}:
            raise ValueError("Expected a .zmx or .zos lens file")
        self.directory = directory
        self._initial_merit_definition = None
        self.initial = directory / "initial.zos"
        self.working = directory / "working.zos"
        self.source_sha256 = file_hash(source)
        self.system.LoadFile(str(source), False)
        self.system.SaveAs(str(self.initial))
        self.initial_sha256 = file_hash(self.initial)
        self.trace = (directory / "evaluations.jsonl").open("a", encoding="utf-8")
        self.reset()
        description = self.describe()
        # Only editor structure belongs to the immutable initial snapshot.
        # Active values are supplied by each new CalculateMeritFunction/export.
        # The bulk format cannot refresh a numeric inactive control cell, so
        # such an editor retains the existing fresh-API path after reset.
        if all(row["active"] or row["value"] is None for row in self._merit_rows):
            self._initial_merit_definition = tuple(
                {**row, "value": None} for row in self._merit_rows
            )
        self._record({"operation": "open", "source_sha256": self.source_sha256,
                      "snapshot_sha256": self.initial_sha256, "description": description})
        return {**self.info(), "n_variables": len(self.variables),
                "n_residuals": description["n_residuals"],
                "capabilities": description["capabilities"],
                "description": description,
                "source_sha256": self.source_sha256, "snapshot_sha256": self.initial_sha256,
                "workspace": str(directory)}

    def reset(self):
        if file_hash(self.initial) != self.initial_sha256:
            raise RuntimeError("Initial snapshot changed")
        self.system.LoadFile(str(self.initial), False)
        self.system.SaveAs(str(self.working))
        self.variables = self._discover_variables()
        self.expected_merit = None
        definition = self._initial_merit_definition
        self._merit_rows = ([row.copy() for row in definition]
                            if definition is not None else None)
        return {"x": self._x(), "snapshot_sha256": self.initial_sha256}

    def _discover_variables(self):
        variables = []
        # Scan editor-defined ranges, including extended asphere columns and
        # configuration cells. Do not assume a fixed number of surface terms.
        name = "LDE" if str(self.system.Mode) == "Sequential" else "NCE"
        for editor_name in (name, "MCE"):
            editor = getattr(self.system, editor_name)
            for row_index in range(int(editor.NumberOfRows)):
                row = editor.GetRowAt(row_index)
                for col in range(int(editor.MinColumn), int(editor.MaxColumn) + 1):
                    cell = row.GetCellAt(col)
                    if cell is None or not cell.IsActive:
                        continue
                    identity = f"{editor_name}:{row_index}:{col}"
                    solve_type = str(cell.Solve)
                    if solve_type == "Variable":
                        if str(cell.DataType) != "Double":
                            raise NotImplementedError(f"Noncontinuous variable {identity}: {cell.DataType}")
                        coordinate = "cell"
                        if editor_name == "LDE":
                            surface = self.system.LDE.GetSurfaceAt(row_index)
                            if col == int(surface.RadiusCell.Col):
                                coordinate = "curvature"
                        variables.append(Variable(identity, cell, str(cell.Header), coordinate))
                    elif solve_type == "MaterialModel":
                        model = cell.GetSolveData()._S_MaterialModel
                        for flag, prop in (("VaryIndex", "IndexNd"), ("VaryAbbe", "AbbeVd"), ("VarydPgF", "dPgF")):
                            if getattr(model, flag):
                                variables.append(Variable(f"{identity}:{prop}", cell, prop,
                                                          "model_glass", prop))
        tool = self.system.Tools.OpenLocalOptimization()
        if tool is None:
            raise RuntimeError("Could not inspect local optimizer variable count")
        try:
            count = int(tool.Variables)
        finally:
            tool.Close()
        if count != len(variables):
            raise NotImplementedError(
                f"Mapped {len(variables)} variables, but OpticStudio reports {count}; "
                "extend the variable adapter before comparing different search spaces"
            )
        if not variables:
            raise ValueError("Lens has no optimizable continuous variables")
        return variables

    def _x(self):
        result = [v.read() for v in self.variables]
        if not np.all(np.isfinite(result)):
            raise ValueError("Variable coordinates are not finite")
        return result

    def _apply(self, x, current=None):
        """Apply a target, optionally skipping writes equal to a live snapshot.

        ``current`` must come from an engine read in this evaluation, never a
        cached requested vector. Full readback and the original full-write
        fallback retain behavior when setters or solves affect other cells.
        Omitting the snapshot always uses full writes, including rollback.
        """
        x = np.asarray(x, dtype=float)
        if x.shape != (len(self.variables),) or not np.all(np.isfinite(x)):
            raise ValueError("x must be a finite vector matching the variable map")
        for index, (variable, value) in enumerate(zip(self.variables, x)):
            if current is None or value != current[index]:
                variable.write(float(value))
        try:
            actual = self._x()
        except ValueError:
            if current is None:
                raise
            self._apply(x)
            return
        if not np.allclose(x, actual, rtol=1e-12, atol=0.0):
            if current is not None:
                self._apply(x)
                return
            raise ValueError("OpticStudio did not retain the requested variable values")

    def _operands(self):
        rows = []
        editor = self.system.MFE
        for index in range(1, int(editor.NumberOfOperands) + 1):
            operand = editor.GetOperandAt(index)
            # These are remote API properties. Read the shared editor once
            # per table and each cell's activity once per row. Nothing is
            # retained across merit calculations or lens changes.
            weight_active = bool(operand.WeightCell.IsActive)
            # IsActive on the row means that it exists. Blank and control rows
            # can still have inactive numeric cells returning NaN or infinity.
            row = {"row": index, "type": str(operand.Type),
                   "active": bool(operand.IsActive and weight_active)}
            for name in ("Target", "Weight", "Value"):
                active = weight_active if name == "Weight" else getattr(operand, name + "Cell").IsActive
                value = float(getattr(operand, name)) if active else math.nan
                row[name.lower()] = value if math.isfinite(value) else None
            rows.append(row)
        return rows

    def _calculate(self, value_source="api"):
        if value_source not in {"api", "merit_file"}:
            raise ValueError("value_source must be api or merit_file")
        configuration = self.system.MCE.CurrentConfiguration
        try:
            merit = float(self.system.MFE.CalculateMeritFunction())
            if merit == 9.0e9:
                raise EvaluationFailure("OpticStudio could not evaluate the merit function (9e9); operand values may be stale")
            if value_source == "merit_file" and self._merit_rows is not None:
                path = self.directory / "evaluation.mf"
                self.system.MFE.SaveMeritFunction(str(path))
                operands = read_merit_export(path, self._merit_rows)
            else:
                operands = self._operands()
        finally:
            if self.system.MCE.CurrentConfiguration != configuration:
                self.system.MCE.SetCurrentConfiguration(configuration)
        signature = [(o["row"], o["type"], o["active"], o["target"], o["weight"]) for o in operands]
        if self.expected_merit is not None and signature != self.expected_merit:
            raise ValueError("Merit definition changed during the experiment")
        residual = weighted_residual(operands, merit)
        self.expected_merit = signature
        self._merit_rows = operands
        return merit, residual, operands

    def describe(self):
        merit, residual, operands = self._calculate()
        negative = [o["row"] for o in operands if o["active"] and o["weight"] < 0]
        return {**self.info(), "variables": [v.describe() for v in self.variables],
                "merit": merit, "n_residuals": residual.size, "operands": operands,
                "residual_relation": "norm(r) = engine_MF; optimizer_F = engine_MF**2 / 2",
                "lagrangian_operand_rows": negative,
                "residual_sources": {"api": "native double values",
                                     "merit_file": "bulk export; 13 significant decimal digits"},
                "capabilities": {"residual_vector": True, "native_jacobian": False,
                                 "explicit_box_bounds": False, "reference_local_optimizer": True,
                                 "native_operand_observations": True,
                                 "unconstrained_baseline_comparable": not negative}}

    def _observe_operands(self, queries):
        """Read native scalar operands without adding rows to the merit editor."""
        if not queries:
            return []
        mce = self.system.MCE
        count, original = int(mce.NumberOfConfigurations), int(mce.CurrentConfiguration)
        prepared = []
        for query in queries:
            if (not isinstance(query, dict) or not {"type", "parameters"} <= set(query)
                    or set(query) - {"type", "parameters", "configuration"}):
                raise ValueError("An operand observation requires type, parameters and optional configuration")
            if count != 1 and "configuration" not in query:
                raise ValueError("Multi-configuration operand observations require an explicit configuration")
            configuration = query.get("configuration", original)
            if (isinstance(configuration, bool) or not isinstance(configuration, int)
                    or not 1 <= configuration <= count):
                raise ValueError("Operand observation configuration must be an existing positive integer")
            kind, parameters = query["type"], query["parameters"]
            if not isinstance(kind, str) or not kind.isupper() or not kind.isalnum():
                raise ValueError("Operand observation type must be a native operand name")
            if (not isinstance(parameters, list) or len(parameters) != 8
                    or any(isinstance(p, bool) or not isinstance(p, (int, float))
                           or not math.isfinite(p) for p in parameters)
                    or any(float(p) != int(p) for p in parameters[:2])):
                raise ValueError("Operand observations require eight finite parameters; the first two are integers")
            operand_type = getattr(self.api.Editors.MFE.MeritOperandType, kind, None)
            if operand_type is None:
                raise ValueError(f"Unknown native observation operand: {kind}")
            arguments = [int(p) for p in parameters[:2]] + [float(p) for p in parameters[2:]]
            prepared.append((configuration, kind, operand_type, arguments))
        values = []
        try:
            for configuration, kind, operand_type, arguments in prepared:
                if int(mce.CurrentConfiguration) != configuration:
                    mce.SetCurrentConfiguration(configuration)
                value = float(self.system.MFE.GetOperandValue(operand_type, *arguments))
                if not math.isfinite(value):
                    raise EvaluationFailure(f"Native observation {kind} has no finite value")
                values.append(value)
        finally:
            if int(mce.CurrentConfiguration) != original:
                mce.SetCurrentConfiguration(original)
        return values

    def evaluate(self, x, want_residual=True, want_jacobian=False, value_source="api", observation_rows=None,
                 observation_operands=None):
        if want_jacobian:
            raise NotImplementedError("No native Jacobian connected; use the finite-difference evaluator")
        started = perf_counter()
        previous = self._x()
        try:
            self._apply(x, current=previous)
            calculation_started = perf_counter()
            merit, residual, operands = self._calculate(value_source)
            observations = None
            if observation_rows is not None or observation_operands is not None:
                observations = []
                for row in observation_rows or []:
                    if not isinstance(row, int) or not 1 <= row <= len(operands):
                        raise ValueError("Observation row is outside the merit editor")
                    value = operands[row-1]["value"]
                    if value is None or not math.isfinite(value):
                        raise ValueError(f"Observation row {row} has no finite value")
                    observations.append(value)
                observations.extend(self._observe_operands(observation_operands or []))
            residual_seconds = perf_counter() - calculation_started
        except Exception as error:
            self._record({"operation": "evaluate", "x": x, "error": str(error)})
            self._apply(previous)
            raise
        result = {"merit": merit, "objective": float(0.5 * (residual @ residual)),
                  "value_source": value_source,
                  "residual": residual.tolist() if want_residual else None, "jacobian": None,
                  "timing": {"total_seconds": perf_counter() - started,
                             "residual_seconds": residual_seconds, "jacobian_seconds": 0.0},
                  "work": {"residual_evaluations": 1, "native_jacobian_evaluations": 0,
                           "native_operand_evaluations": len(observation_operands or [])}}
        if observations is not None:
            result["observations"] = observations
        self._record({"operation": "evaluate", "x": list(x),
                      **{k: v for k, v in result.items() if k not in {"residual", "jacobian"}}})
        return result

    def run_reference(self, cores=None):
        self.reset()
        initial_merit, _, _ = self._calculate()
        tool = self.system.Tools.OpenLocalOptimization()
        if tool is None:
            raise RuntimeError("Could not open local optimizer")
        try:
            tool.Algorithm = self.api.Tools.Optimization.OptimizationAlgorithm.DampedLeastSquares
            tool.Cycles = self.api.Tools.Optimization.OptimizationCycles.Automatic
            if cores is not None:
                if not isinstance(cores, int) or not 1 <= cores <= int(tool.MaxCores):
                    raise ValueError(f"cores must be between 1 and {tool.MaxCores}")
                tool.NumberOfCores = cores
            settings = {"algorithm": str(tool.Algorithm), "cycles": str(tool.Cycles),
                        "cores": int(tool.NumberOfCores), "variables": int(tool.Variables),
                        "targets": int(tool.Targets)}
            started = perf_counter()
            tool.RunAndWaitForCompletion()
            elapsed = perf_counter() - started
            if not tool.Succeeded:
                raise RuntimeError(f"Local optimization failed: {tool.ErrorMessage}")
            reported_merit = float(tool.CurrentMeritFunction)
        finally:
            tool.Close()
        final_merit, final_residual, _ = self._calculate()
        if not np.isclose(final_merit, reported_merit, rtol=1e-8, atol=1e-12):
            raise ValueError("Reference optimizer merit disagrees with subsequent evaluation")
        result = {"initial_merit": initial_merit, "final_merit": final_merit,
                  "final_x": self._x(), "final_residual": final_residual.tolist(),
                  "elapsed_seconds": elapsed, "settings": settings,
                  "work": {"residual_evaluations": None, "native_jacobian_evaluations": None},
                  "snapshot_sha256": self.initial_sha256}
        self._record({"operation": "run_reference_local_optimization", **result})
        return result

    def save(self, name):
        path = self.directory / name
        if path.parent != self.directory or path.suffix.lower() not in {".zos", ".zmx"}:
            raise ValueError("save requires a lens filename inside this session directory")
        if path.exists():
            raise FileExistsError(path)
        self.system.SaveAs(str(path))
        return {"path": str(path), "sha256": file_hash(path)}

    def _record(self, data):
        if self.trace:
            self.trace.write(json.dumps(data, ensure_ascii=True, allow_nan=False) + "\n")
            self.trace.flush()

    def close_lens(self):
        """Release this copied lens session while retaining the application."""
        if self.trace is not None:
            self.trace.close()
            self.trace = None
        self.variables = []
        self.directory = None
        self.expected_merit = None
        self._merit_rows = None
        self._initial_merit_definition = None

    def close(self):
        try:
            if self.application is not None:
                self.application.CloseApplication()
                self.application = None
        finally:
            self.close_lens()
