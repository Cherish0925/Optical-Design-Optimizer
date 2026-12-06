"""Measure forward evaluation and operand transport on a copied optical system."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--install-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"lens": str(args.lens), "measurements": []}

    def save():
        (args.output / "profile.json").write_text(json.dumps(result, indent=2))

    backend = ZOSAPIBackend(args.install_dir, args.install_dir / "ZOSAPI_NetHelper.dll")
    try:
        result["opened"] = backend.open(args.lens, args.output)
        description = result["opened"].pop("description", None)
        if description is None:
            description = backend.describe()
        (args.output / "problem.json").write_text(json.dumps(description, indent=2))
        x0 = np.asarray([v["value"] for v in description["variables"]])
        mfe = backend.system.MFE
        metadata = description["operands"]
        active = [row for row in metadata if row["active"] and row["weight"] != 0]
        operands = [mfe.GetOperandAt(row["row"]) for row in active]
        factors = np.sqrt(np.abs([row["weight"] for row in active]))
        factors /= np.linalg.norm(factors)
        targets = np.asarray([row["target"] for row in active])
        import clr
        clr.AddReference("Microsoft.CSharp")
        from Microsoft.CSharp import CSharpCodeProvider
        from System.CodeDom.Compiler import CompilerParameters
        from System import Array, String
        parameters = CompilerParameters()
        parameters.GenerateInMemory = True
        parameters.ReferencedAssemblies.Add(str(args.install_dir / "ZOSAPI_Interfaces.dll"))
        parameters.ReferencedAssemblies.Add("System.dll")
        source = """using ZOSAPI.Editors.MFE;
public static class OperandReader {
    public static double[] Read(IMFERow[] rows) {
        double[] values = new double[rows.Length];
        for (int i = 0; i < rows.Length; ++i) values[i] = rows[i].Value;
        return values;
    }
}
"""
        assembly = CSharpCodeProvider().CompileAssemblyFromSource(parameters, Array[String]([source]))
        if assembly.Errors.HasErrors:
            raise RuntimeError("\n".join(str(e) for e in assembly.Errors))
        import System
        method = assembly.CompiledAssembly.GetType("OperandReader").GetMethod("Read")
        typed_rows = Array[backend.api.Editors.MFE.IMFERow](operands)
        save()
        for fraction in (0.0, 1e-5, -1e-5, 0.0):
            x = x0.copy()
            x[0] += fraction * max(abs(x[0]), 1e-3)
            start = perf_counter()
            backend._apply(x)
            t_apply = perf_counter() - start
            start = perf_counter()
            mf = float(mfe.CalculateMeritFunction())
            t_forward = perf_counter() - start
            start = perf_counter()
            r = factors * (np.asarray([float(row.Value) for row in operands]) - targets)
            t_cached = perf_counter() - start
            start = perf_counter()
            bulk = np.asarray(list(method.Invoke(None, Array[System.Object]([typed_rows]))))
            t_bulk = perf_counter() - start
            start = perf_counter()
            mfe.SaveMeritFunction(str(args.output / "current.mf"))
            t_export = perf_counter() - start
            start = perf_counter()
            rows = backend._operands()
            t_full = perf_counter() - start
            from optical_design_optimizer.zemax.merit import weighted_residual
            full = weighted_residual(rows, mf)
            result["measurements"].append({
                "fraction": fraction, "merit": mf,
                "cached_merit": float(np.linalg.norm(r)),
                "residual_max_difference": float(np.max(np.abs(r-full))),
                "compiled_max_difference": float(np.max(np.abs(factors*(bulk-targets)-full))),
                "apply_seconds": t_apply, "forward_seconds": t_forward,
                "cached_values_seconds": t_cached, "full_metadata_seconds": t_full,
                "compiled_values_seconds": t_bulk, "export_seconds": t_export,
            })
            save()
        backend._apply(x0)
        result["reference"] = backend.run_reference(cores=1)
        result["reference_lens"] = backend.save("reference.zos")
        save()
    finally:
        backend.close()


if __name__ == "__main__":
    main()
