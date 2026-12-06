"""Compare constrained LM with native DLS through the persistent worker."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from optical_design_optimizer.evaluators.finite_difference import FiniteDifferenceLeastSquares, FiniteDifferenceOptions
from optical_design_optimizer.zemax.client import WorkerClient, ZemaxResidualEvaluator
from retracted_lm import Options, solve


def accepted_prefixes(initial_mf, initial_x, history, native_seconds,
                      merit_source="untouched_primary_native_scalar"):
    """Read accepted original-objective merits without new optical calls."""
    reconstructed = merit_source.startswith("original_operand_values_in_augmented_system")
    history_key = "original_operand_accepted_mf" if reconstructed else "native_accepted_mf"
    result_key = "original_operand_mf" if reconstructed else "native_mf"
    prefixes = []
    for multiplier in (1., 2., 5., 10.):
        budget = multiplier * native_seconds
        available = [row for row in history if row['elapsed_seconds'] <= budget]
        last = available[-1] if available else None
        prefixes.append({'reference_time_multiplier':multiplier, 'seconds':budget,
                         result_key:last[history_key] if last else initial_mf,
                         'merit_source':merit_source,
                         'x':last['x'] if last else list(initial_x),
                         'recorded_at_seconds':last['elapsed_seconds'] if last else 0.,
                         'residual_evaluations':last['residual_evaluations'] if last else 0})
    return prefixes


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lens", required=True, help="Lens path on the optical worker")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--command-file", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--evaluations", type=int, default=2500,
                        help="Primitive residual-evaluation allowance, including finite differences")
    parser.add_argument("--damping", type=float, default=1e-3)
    parser.add_argument("--minimum-model-agreement", type=float, default=1e-4,
                        help="Minimum actual/predicted reduction ratio for full and half trials")
    parser.add_argument("--jacobian-policy", choices=("exact", "secant"), default="exact")
    parser.add_argument("--step-scale-file", type=Path)
    parser.add_argument("--fd-method", choices=("central", "forward", "forward-first"), default="central")
    parser.add_argument("--fd-relative-step", type=float,
                        help="Override the finite-difference method's default relative step")
    parser.add_argument("--fd-response-scaled", action="store_true",
                        help="Experimentally shorten intervals using the previous measured primary Jacobian")
    parser.add_argument("--fd-domain-contraction", action="store_true",
                        help="Shorten a stencil when both native evaluation sides fail")
    parser.add_argument("--coordinates", type=Path,
                        help="NPZ containing a full-dimensional offset, scale, factor and variable_ids")
    parser.add_argument("--focal-map", type=Path,
                        help="JSON containing original variable_ids and independent paraxial maps")
    parser.add_argument("--penalties", "--center-penalties", dest="penalties", type=Path)
    parser.add_argument("--aggregate-opdx", type=Path,
                        help="Controlled norm compression of explicit original positive-weight OPDX row groups")
    parser.add_argument("--inactive-ls", action="store_true",
                        help="Use the smooth constrained minimizer when all modeled soft penalties vanish")
    parser.add_argument("--whiten-active", action="store_true",
                        help="Retain the inactive certificate and whiten the remaining full-rank composite subproblems")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--seconds", type=float, help="Optimization time budget; an in-flight evaluation completes")
    budget.add_argument("--reference-time-multiplier", type=float,
                        help="Set the independent budget from this task's measured native optimization time")
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--final-value-source", choices=("api", "merit_file"), default="api",
                        help="Final residual value source; the native scalar MF is full precision in either mode")
    parser.add_argument("--reference-result", type=Path,
                        help="Reuse a completed native_reference.py result for the identical source and engine")
    parser.add_argument("--residual-curvature", action="store_true",
                        help="Learn a quadratic correction from already evaluated steps")
    parser.add_argument("--derivative-curvature", action="store_true",
                        help="Fit omitted residual curvature from successive measured Jacobians")
    parser.add_argument("--half-step-trial", action="store_true",
                        help="Test one half step after a finite full-step rejection before rebuilding derivatives")
    parser.add_argument("--primitive-curvature", type=Path, metavar="MASK_JSON",
                        help="Optional curvature probes with a boolean smooth-row mask, including appended observations")
    return parser


def run(args, client, *, keep_application=False):
    started = perf_counter()
    if args.coordinates and args.step_scale_file:
        raise ValueError("--coordinates uses dimensionless difference scales; omit --step-scale-file")
    if args.reference_time_multiplier is not None and args.reference_time_multiplier <= 0:
        raise ValueError("The reference-time multiplier must be positive")
    difference_options = FiniteDifferenceOptions(method=args.fd_method, relative_step=args.fd_relative_step,
                                                response_scaled=args.fd_response_scaled,
                                                domain_contraction=args.fd_domain_contraction)
    difference_options.validate()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"lens": args.lens, "status": "starting", "finite_difference": asdict(difference_options),
              "subproblem_solver": ("whiten_active" if args.whiten_active else
                                    "inactive_ls" if args.inactive_ls else "original")}

    def save():
        p = args.output / "comparison.tmp"
        p.write_text(json.dumps(report, indent=2))
        p.replace(args.output / "comparison.json")

    session = None
    try:
        opening = perf_counter()
        report["opened"] = client.request("open", lens_path=args.lens)
        report["timing"] = {"lens_open_seconds": perf_counter()-opening}
        session = report["opened"]["session"]
        initial_description = report["opened"].pop("description", None)
        evaluator = ZemaxResidualEvaluator(client, session, value_source="merit_file",
                                           description=initial_description)
        description = evaluator.description
        merit_source = description.get("iterative_merit_source", "untouched_primary_native_scalar")
        report["iterative_merit_source"] = merit_source
        (args.output / "problem.json").write_text(json.dumps(description, indent=2))
        x0 = np.array([v["value"] for v in description["variables"]])
        native_initial_x = x0.copy()
        measured_merits = {tuple(x0):description['merit']}
        active = [v for v in description["operands"] if v["active"] and v["weight"] != 0]
        equalities = [i for i,v in enumerate(active) if v["weight"] < 0]
        penalties = None
        if args.penalties:
            from composite_step import HingePenalties
            definition = json.loads(args.penalties.read_text())
            if definition["variable_ids"] != [v["id"] for v in description["variables"]]:
                raise ValueError("Penalty variable coordinates do not match this lens")
            observation_count = sum(len(definition.get(key, []))
                                    for key in ("observation_rows", "observation_operands"))
            penalties = HingePenalties(definition["groups"],
                                      range(len(active), len(active)+observation_count),
                                      inactive_least_squares=args.inactive_ls,
                                      whiten_active=args.whiten_active)
            report["composite_penalties"] = definition
        report["composite_penalty_groups"] = len(penalties.groups) if penalties is not None else 0
        report["initial_mf"] = description["merit"]
        if args.reference_result:
            previous = json.loads(args.reference_result.read_text())
            if previous.get("stage") != "finished":
                raise ValueError("The supplied native reference has not finished")
            for key in ("source_sha256", "version"):
                if previous["opened"][key] != report["opened"][key]:
                    raise ValueError(f"The supplied reference has a different {key}")
            if previous["reference"]["settings"]["cores"] != args.cores:
                raise ValueError("The supplied reference used a different CPU setting")
            report["reference"] = previous["reference"]
            report["reference_lens"] = previous["saved"]
            report["reference_result"] = str(args.reference_result)
        else:
            report["reference"] = client.request("run_reference_local_optimization", session=session, cores=args.cores)
            report["reference_lens"] = client.request("save", session=session, name="native-reference.zos")
            restored = client.request("reset", session=session)
            if not np.array_equal(restored["x"], x0):
                raise ValueError("Native comparison did not restore the original variable state")
            report["independent_initial_state"] = restored
        class NativeEvaluator(ZemaxResidualEvaluator):
            def residual(self, x):
                residual = super().residual(x)
                measured_merits[tuple(np.asarray(x))] = self.last_evaluation['merit']
                return residual

        if penalties is not None and observation_count:
            class ObservedEvaluator(NativeEvaluator):
                def residual(self, x):
                    residual = super().residual(x)
                    return np.r_[residual, self.last_evaluation["observations"]]
            evaluator = ObservedEvaluator(client, session, value_source="merit_file", description=description)
            for key in ("observation_rows", "observation_operands"):
                if key in definition:
                    evaluator.evaluation_options[key] = definition[key]
        else:
            evaluator = NativeEvaluator(client, session, value_source="merit_file", description=description)
        if args.aggregate_opdx:
            from aggregate_components import AggregateComponents, original_opdx_groups
            aggregation = json.loads(args.aggregate_opdx.read_text())
            groups = original_opdx_groups(description, aggregation['operand_rows'])
            evaluator = AggregateComponents(evaluator, groups)
            report['component_aggregation'] = aggregation
        # Explicit initial relative scales; high-order and zero variables
        # require appropriate physical scales supplied by the experiment.
        scales = (np.array(json.loads(args.step_scale_file.read_text())) if args.step_scale_file
                  else np.maximum(np.abs(x0), 1e-3))
        focal = None
        if args.focal_map:
            from focal_coordinates import ParaxialFocalMap, IndependentFocalMaps, FocalCoordinateResidual
            definition = json.loads(args.focal_map.read_text())
            if definition['variable_ids'] != [v['id'] for v in description['variables']]:
                raise ValueError('Focal map does not match the native variable order')
            focal = IndependentFocalMaps([ParaxialFocalMap(
                entry['curvatures'], entry['thicknesses'], entry['indices'],
                {int(k): v for k,v in entry['curvature_slots'].items()},
                {int(k): v for k,v in entry['thickness_slots'].items()}, entry['pivot'])
                for entry in definition['maps']])
            evaluator = FocalCoordinateResidual(evaluator, focal)
            x0 = focal.from_native(x0)
            initial_inverse = focal.to_native_jacobian(x0)
            for pivot in focal.pivots:
                scales[pivot] /= abs(initial_inverse[pivot, pivot])
            report['focal_coordinate'] = definition
        coordinates = None
        linear_derivative = None
        if args.coordinates:
            from optical_design_optimizer.evaluators import LinearCoordinateResidual
            data = np.load(args.coordinates)
            if data["variable_ids"].tolist() != [v["id"] for v in description["variables"]]:
                raise ValueError("Coordinate map does not match the native variable order")
            offset, coordinate_scale = data['offset'].copy(), data['scale'].copy()
            factor = data['factor']
            if focal is not None:
                offset = focal.from_native(offset)
                inverse = focal.to_native_jacobian(offset)
                for pivot in focal.pivots:
                    coordinate_scale[pivot] /= abs(inverse[pivot, pivot])
                # Match the complete native tangent basis at the supplied
                # offset. Keeping only pivot scales would change cross
                # terms in the initial damping metric as well as the path.
                factor = ((factor / data['scale']) @ inverse) * coordinate_scale
                report['focal_metric'] = 'native tangent basis at coordinate offset'
            coordinates = LinearCoordinateResidual(evaluator, offset, coordinate_scale, factor)
            linear_derivative = coordinates.scale[:,None]*np.linalg.solve(coordinates.factor, np.eye(len(x0)))
            if penalties is not None and focal is None:
                for group in penalties.groups:
                    if "matrix" in group:
                        matrix = group["matrix"]
                        group["offset"] = group["offset"] + matrix @ coordinates.offset
                        group["matrix"] = np.linalg.solve(coordinates.factor.T,
                                                          (matrix*coordinates.scale).T).T
            evaluator = coordinates
            x0 = coordinates.from_native(x0)
            scales = np.ones(len(x0))
            report["coordinates"] = str(args.coordinates)
        report["finite_difference_scales"] = scales.tolist()

        def native_point(point):
            physical = coordinates.to_native(point) if coordinates is not None else point
            return focal.to_native(physical) if focal is not None else physical

        def native_derivative(point):
            if focal is None:
                return linear_derivative if coordinates is not None else np.eye(len(point))
            chart = coordinates.to_native(point) if coordinates is not None else point
            derivative = focal.to_native_jacobian(chart)
            return derivative @ linear_derivative if coordinates is not None else derivative

        if penalties is not None and focal is not None:
            from mapped_composite import MappedHingePenalties
            class NativeGeometry:
                to_native = staticmethod(native_point)
                to_native_jacobian = staticmethod(native_derivative)
            penalties = MappedHingePenalties(penalties.groups, NativeGeometry(),
                                            penalties.auxiliary_indices,
                                            inactive_least_squares=args.inactive_ls,
                                            whiten_active=args.whiten_active)

        def native_record(record):
            if (coordinates is None and focal is None) or "x" not in record:
                return record
            return {**record, "coordinate_x": record["x"],
                    "x": native_point(record["x"]).tolist()}

        class Derivatives(FiniteDifferenceLeastSquares):
            count = 0
            def jacobian(self, x):
                J = super().jacobian(x)
                if self.last_domain_failures:
                    with (args.output/'derivative-domains.jsonl').open('a') as stream:
                        stream.write(json.dumps({'jacobian': self.count,
                            'failures': self.last_domain_failures,
                            'residual_evaluations': self.work.residual_evaluations})+'\n')
                name = "initial-model.npz" if self.count == 0 else "last-model.npz"
                intervals = {"finite_difference_steps": self.last_requested_steps,
                             "finite_difference_primary_residual_count": len(active)}
                if focal is not None:
                    derivative = native_derivative(x)
                    np.savez(args.output/name, x=native_point(x), residual=self._cached_residual,
                             jacobian=np.linalg.solve(derivative.T, J.T).T,
                             coordinate_x=x, coordinate_jacobian=J,
                             coordinate_native_derivative=derivative, **intervals)
                elif coordinates is None:
                    np.savez(args.output/name, x=x, residual=self._cached_residual, jacobian=J,
                             **intervals)
                else:
                    # Preserve the existing physical-model file contract,
                    # while retaining the directly measured coordinate J.
                    np.savez(args.output/name, x=coordinates.to_native(x), residual=self._cached_residual,
                             jacobian=(J @ coordinates.factor)/coordinates.scale,
                             coordinate_x=x, coordinate_jacobian=J,
                             coordinate_offset=coordinates.offset, coordinate_scale=coordinates.scale,
                             coordinate_factor=coordinates.factor, **intervals)
                self.count += 1
                return J

        differenced = Derivatives(evaluator, difference_options, step_scale=scales,
                                 primary_residual_count=len(active))
        seconds = (args.reference_time_multiplier*report["reference"]["elapsed_seconds"]
                   if args.reference_time_multiplier is not None else args.seconds)
        options = Options(iterations=args.iterations, evaluations=args.evaluations, damping=args.damping,
                          jacobian_policy=args.jacobian_policy, seconds=seconds,
                          residual_curvature=args.residual_curvature,
                          derivative_curvature=args.derivative_curvature,
                          primitive_curvature=args.primitive_curvature is not None,
                          half_step_trial=args.half_step_trial,
                          minimum_model_agreement=args.minimum_model_agreement)
        smooth_rows = None
        if args.primitive_curvature:
            smooth_rows = json.loads(args.primitive_curvature.read_text())
            report["primitive_curvature_mask"] = str(args.primitive_curvature)
        report["options"] = asdict(options)
        report["status"] = "optimizing"
        save()

        def progress(record):
            point = native_point(record['x'])
            native_merit = measured_merits[tuple(point)]
            key = ('original_operand_accepted_mf'
                   if merit_source.startswith('original_operand_values_in_augmented_system')
                   else 'native_accepted_mf')
            record[key] = native_merit
            record['merit_source'] = merit_source
            # Retain only the current incumbent between iteration boundaries;
            # all trial/derivative native merits remain in the worker trace.
            measured_merits.clear()
            measured_merits[tuple(point)] = native_merit
            record = native_record(record)
            with (args.output/"iterations.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            report["latest"] = record
            save()

        result = solve(differenced, x0, equalities, options, progress,
                       penalties=penalties, smooth_rows=smooth_rows)
        if coordinates is not None or focal is not None:
            result = native_record(result)
            result["history"] = [native_record(row) for row in result["history"]]
        report["independent"] = result
        report['accepted_prefixes'] = accepted_prefixes(
            report['initial_mf'], native_initial_x, result['history'],
            report['reference']['elapsed_seconds'], merit_source)
        report["final_residual_value_source"] = args.final_value_source
        exact = client.request("evaluate", session=session, x=result["x"],
                               value_source=args.final_value_source)
        report["full_precision_final_mf"] = exact["merit"]
        report["final_merit_source"] = exact.get("merit_source", "untouched_primary_native_scalar")
        report["final_verification_work"] = exact.get("work", {})
        weights = np.sqrt(np.abs([v["weight"] for v in active])); weights /= np.linalg.norm(weights)
        report["final_constraints"] = [
            {**active[i], "value": active[i]["target"]+exact["residual"][i]/weights[i]}
            for i in equalities
        ]
        report["independent_lens"] = client.request("save", session=session, name="independent.zos")
        report["status"] = "finished"
        save()
        print(json.dumps({"native_mf": report["reference"]["final_merit"],
                          "independent_mf": exact["merit"], "seconds": result["elapsed_seconds"],
                          "termination": result["status"]}))
    except Exception:
        report["error"] = traceback.format_exc()
        report["status"] = "failed"
        save()
        raise
    finally:
        if session is not None:
            closing = perf_counter()
            client.request("close_lens" if keep_application else "close", session=session)
            report.setdefault("timing", {})["lens_close_seconds"] = perf_counter()-closing
        report.setdefault("timing", {})["task_wall_seconds"] = perf_counter()-started
        save()
    return report


def main():
    args = argument_parser().parse_args()
    with WorkerClient(json.loads(args.command_file.read_text())) as client:
        run(args, client)


if __name__ == "__main__":
    main()
