"""Experimental equality-constrained LM using a tangent step and retraction.

Equality residuals retain their original weights but are solved as equations.
Positive-weight residuals determine the tangent metric and descent model.
The evaluator owns all derivatives and counts their primitive work.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from optical_design_optimizer.problem import EvaluationFailure


class ResidualCurvature:
    """Minimum-change scalar curvature interpolation in the current metric.

    For y=D*p and b=2*w.T*(r(x+p)-r(x)-J*p), the least Frobenius-norm
    change satisfying y.T*S_new*y=b is a symmetric rank-one update.
    Steps use its positive part; the interpolant retains negative curvature.
    """
    def __init__(self):
        self.scale = None
        self.matrix = None

    def set_scale(self, scale):
        scale = np.asarray(scale)
        if self.matrix is None:
            self.matrix = np.zeros((len(scale), len(scale)))
        else:
            ratio = self.scale / scale
            self.matrix *= ratio[:, None] * ratio[None, :]
        self.scale = scale.copy()

    def factor(self, scale):
        self.set_scale(scale)
        eigenvalues, vectors = np.linalg.eigh(self.matrix)
        positive = eigenvalues > 0
        return np.sqrt(eigenvalues[positive])[:, None] * vectors[:, positive].T * scale

    def update(self, step, target):
        y = self.scale * step
        norm2 = float(y @ y)
        if norm2 == 0:
            return
        error = target - float(y @ self.matrix @ y)
        self.matrix += error * np.outer(y / norm2, y / norm2)


class DerivativeCurvature(ResidualCurvature):
    """Structured PSB updates from successive measured Jacobians.

    S approximates the residual/Lagrangian Hessian omitted by Gauss--Newton.
    Only independently measured derivatives provide a secant observation;
    residual secant updates must never masquerade as new derivative data.
    The symmetric interpolant retains its negative eigenvalues, while the
    convex step uses its positive part, as in ResidualCurvature.
    """
    def __init__(self):
        super().__init__()
        self.previous_x = self.previous_jacobian = None

    def observe(self, x, J, weights, scale):
        self.set_scale(scale)
        information = {"status": "initial"}
        if self.previous_x is not None:
            displacement = self.scale * (x-self.previous_x)
            length = float(np.linalg.norm(displacement))
            if length > 0:
                # Normalize the secant vector before forming the rank-two
                # update, avoiding squared tiny/large physical displacements.
                direction = displacement / length
                target = ((J-self.previous_jacobian).T @ weights) / self.scale / length
                error = target-self.matrix @ direction
                self.matrix += (np.outer(error, direction)+np.outer(direction, error)
                                -float(error @ direction)*np.outer(direction, direction))
                information = {"status": "updated", "metric_displacement": length,
                               "target_norm": float(np.linalg.norm(target)),
                               "secant_error": float(np.linalg.norm(self.matrix@direction-target))}
            else:
                information = {"status": "same_point"}
        self.previous_x, self.previous_jacobian = x.copy(), J.copy()
        return information


def curvature_weights(x, r, objective, equality_indices, multiplier, penalties=None):
    """Weights for the smooth Lagrangian Hessian omitted by the local model."""
    weights = np.zeros_like(r)
    weights[objective] = r[objective]
    weights[equality_indices] = multiplier
    if penalties is not None:
        weights[penalties.indices] = 0.
        for group in penalties.groups:
            if "feature_indices" in group:
                indices = np.asarray(group["feature_indices"])
                violations = penalties.violations(group, x, r)
                if group["aggregation"] == "max":
                    largest = violations.max(initial=0.)
                    active = (violations == largest) & (largest > 0.)
                    # At a tie no classical Hessian exists. Use the barycentric
                    # subgradient rather than summing every positive feature.
                    selected = active / max(1, np.count_nonzero(active))
                else:
                    selected = violations > 0
                # The two signs cancel when differentiating a lower residual.
                weights[indices] += r[group["residual_index"]] * group["coefficient"] * selected
    return weights


def primitive_directional_curvature(r, response, quarter, half, smooth_rows):
    """Richardson estimate along one step; composed penalties are not smooth.

    q_h=2*(r(x+h*p)-r-h*Jp)/h**2. 2*q_(1/4)-q_(1/2) cancels
    the leading cubic error. The numerical zero test covers arithmetic
    cancellation only, not evaluator noise or an inaccurate Jacobian.
    """
    q_quarter = 32. * (quarter-r-.25*response)
    q_half = 8. * (half-r-.5*response)
    q = 2*q_quarter-q_half
    roundoff = 8*np.finfo(float).eps * (
        64*np.abs(quarter)+8*np.abs(half)+56*np.abs(r)+12*np.abs(response))
    return np.where(smooth_rows & (np.abs(q) > roundoff), q, 0.)


def primitive_curvature_trials(evaluator, x, r, J, step, trial_r, scale, damping,
                               smooth_rows, penalties, can_evaluate):
    """Keep the full trial, sample its curve, and test at most one correction.

    The same composite subproblem receives shifted smooth primitive offsets.
    No activity decision is frozen. Each trial carries the offset used for
    its prediction; actual acceptance always uses the unchanged native rows.
    """
    trials = [{"name": "full", "step": step, "residual": trial_r,
               "fraction": 1., "offset": np.zeros_like(r)}]
    work0 = evaluator.work.residual_evaluations
    info = {"status": "probing", "calls": {"quarter": 0, "half": 0, "corrected": 0},
            "failures": []}
    probes = {}
    for name, fraction in (("quarter", .25), ("half", .5)):
        if not can_evaluate():
            info["status"] = "probe_budget"
            break
        info["calls"][name] += 1
        try:
            value = evaluator.residual(x+fraction*step)
        except EvaluationFailure as error:
            info["failures"].append({"name": name, "error": str(error)})
            info["status"] = "probe_failure"
            break
        probes[name] = value
        trials.append({"name": name, "step": fraction*step, "residual": value,
                       "fraction": fraction, "offset": np.zeros_like(r)})
    if len(probes) == 2:
        q = primitive_directional_curvature(r, J@step, probes["quarter"],
                                            probes["half"], smooth_rows)
        for trial in trials:
            trial["offset"] = .5*trial["fraction"]**2*q
        if not np.any(q):
            info["status"] = "zero_curvature"
        elif not can_evaluate():
            info["status"] = "correction_budget"
        else:
            shifted = r+.5*q
            if penalties is None:
                matrix = np.vstack((J/scale, np.sqrt(damping)*np.eye(len(x))))
                target = np.r_[-shifted, np.zeros(len(x))]
                corrected = np.linalg.lstsq(matrix, target, rcond=None)[0]/scale
            else:
                corrected, qp = penalties.step(x, shifted, J, [], scale, damping)
                info["correction_subproblem"] = qp
            denominator = np.linalg.norm(scale*step)
            info["correction_scaled_norm_ratio"] = (
                float(np.linalg.norm(scale*(corrected-step))/denominator)
                if denominator else None)
            if not can_evaluate():
                info["status"] = "correction_budget"
            else:
                info["calls"]["corrected"] += 1
                try:
                    value = evaluator.residual(x+corrected)
                except EvaluationFailure as error:
                    info["failures"].append({"name": "corrected", "error": str(error)})
                    info["status"] = "correction_failure"
                else:
                    trials.append({"name": "corrected", "step": corrected,
                                   "residual": value, "fraction": None, "offset": .5*q})
                    info["status"] = "evaluated"
    info["additional_residual_evaluations"] = evaluator.work.residual_evaluations-work0
    return trials, info


@dataclass(frozen=True)
class Options:
    iterations: int = 100
    evaluations: int = 2500
    damping: float = 1e-3
    gradient_tolerance: float = 1e-9
    constraint_tolerance: float = 1e-10
    retraction_iterations: int = 6
    jacobian_policy: str = "exact"
    seconds: float | None = None
    residual_curvature: bool = False
    derivative_curvature: bool = False
    primitive_curvature: bool = False
    half_step_trial: bool = False
    nonmonotone_memory: float = 0.0
    minimum_model_agreement: float = 1e-4


@dataclass
class ContinuationState:
    """Numerical state at an iteration boundary of ordinary/composite LM.

    The caller separately preserves the evaluator and finite-difference state.
    Stateful curvature/observable extensions are outside this snapshot.
    Reference-merit motion keeps its current point, reference average and best
    incumbent separately. ``iteration`` is the next absolute iteration index;
    the new solve's limits and work counts apply only to its continuation.
    """

    x: np.ndarray
    residual: np.ndarray
    jacobian: np.ndarray
    scale: np.ndarray | None
    initial_scale: np.ndarray | None
    damping: float
    jacobian_fresh: bool
    jacobian_seconds: float
    iteration: int = 0
    nonmonotone_memory: float = 0.0
    minimum_model_agreement: float = 1e-4
    reference_cost: float | None = None
    reference_weight: float | None = None
    best_cost: float | None = None
    best_x: np.ndarray | None = None
    best_residual: np.ndarray | None = None
    best_iteration: int | None = None

    def copy(self):
        return ContinuationState(
            self.x.copy(), self.residual.copy(), self.jacobian.copy(),
            None if self.scale is None else self.scale.copy(),
            None if self.initial_scale is None else self.initial_scale.copy(),
            self.damping, self.jacobian_fresh, self.jacobian_seconds,
            iteration=self.iteration, nonmonotone_memory=self.nonmonotone_memory,
            minimum_model_agreement=self.minimum_model_agreement,
            reference_cost=self.reference_cost, reference_weight=self.reference_weight,
            best_cost=self.best_cost,
            best_x=None if self.best_x is None else self.best_x.copy(),
            best_residual=None if self.best_residual is None else self.best_residual.copy(),
            best_iteration=self.best_iteration,
        )


def solve(evaluator, x0, equality_indices, options=None, callback=None, penalties=None,
          smooth_rows=None, observables=None, retract_observables=False,
          continuation=None, state_callback=None, refresh_initial_jacobian=False):
    o = options or Options()
    if o.jacobian_policy not in {"exact", "secant"}:
        raise ValueError("jacobian_policy must be exact or secant")
    if o.seconds is not None and o.seconds <= 0:
        raise ValueError("seconds must be positive")
    if not 0 <= o.nonmonotone_memory < 1:
        raise ValueError("nonmonotone_memory must lie in [0, 1)")
    if not 0 <= o.minimum_model_agreement < 1:
        raise ValueError("minimum_model_agreement must lie in [0, 1)")
    if continuation is not None and continuation.nonmonotone_memory != o.nonmonotone_memory:
        raise ValueError("Continuation must retain the same nonmonotone memory")
    if continuation is not None and continuation.minimum_model_agreement != o.minimum_model_agreement:
        raise ValueError("Continuation must retain the same minimum model agreement")
    if o.derivative_curvature and (o.residual_curvature or o.primitive_curvature):
        raise ValueError("Derivative secants, scalar interpolation and primitive probes are separate curvature experiments")
    if o.nonmonotone_memory and (len(equality_indices) or o.residual_curvature or o.derivative_curvature or o.primitive_curvature):
        raise NotImplementedError("Reference-merit motion currently compares ordinary/composite least squares without equality retraction or curvature corrections")
    if retract_observables and observables is None:
        raise ValueError("Soft-observable motion requires its value and derivative model")
    if observables is not None and (len(equality_indices) or o.primitive_curvature or o.residual_curvature or o.derivative_curvature):
        raise NotImplementedError("Soft-observable comparisons currently use ordinary/composite residuals without other curvature corrections")
    if o.half_step_trial and (o.residual_curvature or o.primitive_curvature):
        raise NotImplementedError("The half-step experiment requires ordinary/composite least squares without curvature corrections")
    if (continuation is not None or state_callback is not None) and (
            o.residual_curvature or o.derivative_curvature or o.primitive_curvature or observables is not None):
        raise NotImplementedError("Continuation currently captures ordinary/composite LM without additional stateful models")
    if o.primitive_curvature:
        if len(equality_indices):
            raise NotImplementedError("Primitive curvature currently requires no equality residuals; the baseline equality/retraction method is unchanged")
        if o.residual_curvature:
            raise NotImplementedError("Primitive curvature and scalar Hessian-memory curvature are separate experiments")
        if smooth_rows is None:
            raise ValueError("Primitive curvature requires an explicit smooth-row boolean mask")
    if np.any(np.isfinite(evaluator.bounds.lower)) or np.any(np.isfinite(evaluator.bounds.upper)):
        raise NotImplementedError("This experiment handles equalities and residual penalties; explicit box bounds need a constrained subproblem")
    started = perf_counter()
    work0 = evaluator.work
    x = np.asarray(x0, dtype=float).copy()
    if continuation is None:
        r = evaluator.residual(x)
    else:
        if not np.array_equal(x, continuation.x):
            raise ValueError("The continuation must refer to the supplied initial point")
        r = continuation.residual.copy()
    eq = np.asarray(equality_indices, dtype=int)
    obj = np.ones(r.size, dtype=bool)
    obj[eq] = False
    primary = np.ones(r.size, dtype=bool)
    if penalties is not None:
        obj[penalties.auxiliary_indices] = False
        primary[penalties.auxiliary_indices] = False
        if not np.allclose(penalties.residual(x, r), r[penalties.indices], rtol=1e-9, atol=1e-11):
            raise ValueError("Composite penalty model differs from the actual initial residual")
    if o.primitive_curvature:
        smooth_rows = np.asarray(smooth_rows)
        if smooth_rows.dtype != np.dtype(bool) or smooth_rows.shape != r.shape:
            raise ValueError("smooth_rows must be a boolean mask matching the complete residual/observation vector")
        if penalties is not None and np.any(smooth_rows[penalties.indices]):
            raise ValueError("Mark smooth primitive observations, not composed penalty residuals")
        if not np.any(smooth_rows):
            raise ValueError("smooth_rows must mark at least one smooth primitive")
    def merit(value):
        return float(np.linalg.norm(value[primary]))
    def can_evaluate():
        return (evaluator.work.residual_evaluations-work0.residual_evaluations < o.evaluations
                and (o.seconds is None or perf_counter()-started < o.seconds))
    if o.nonmonotone_memory:
        if continuation is None:
            reference_cost = 0.5 * float(r[obj] @ r[obj])
            reference_weight = 1.0
            best_cost = reference_cost
            best_x, best_r = x.copy(), r.copy()
            best_iteration = -1
        else:
            reference_cost = continuation.reference_cost
            reference_weight = continuation.reference_weight
            best_cost = continuation.best_cost
            best_x, best_r = continuation.best_x.copy(), continuation.best_residual.copy()
            best_iteration = continuation.best_iteration
    damping = o.damping if continuation is None else continuation.damping
    history = []
    status = "iteration_limit"
    scale = None if continuation is None or continuation.scale is None else continuation.scale.copy()
    initial_scale = (None if continuation is None or continuation.initial_scale is None
                     else continuation.initial_scale.copy())
    curvature = None
    if o.residual_curvature:
        curvature = ResidualCurvature()
    elif o.derivative_curvature:
        curvature = DerivativeCurvature()
    if continuation is None or refresh_initial_jacobian:
        jacobian_started = perf_counter()
        J = evaluator.jacobian(x)
        jacobian_seconds = perf_counter()-jacobian_started
        fresh = True
    else:
        J = continuation.jacobian.copy()
        jacobian_seconds = continuation.jacobian_seconds
        fresh = continuation.jacobian_fresh

    iteration_offset = 0 if continuation is None else continuation.iteration
    for local_iteration in range(o.iterations):
        iteration = iteration_offset + local_iteration
        if o.seconds is not None and perf_counter()-started >= o.seconds:
            status = "time_limit"
            break
        if evaluator.work.residual_evaluations-work0.residual_evaluations >= o.evaluations:
            status = "evaluation_limit"
            break
        if state_callback is not None:
            state = ContinuationState(x, r, J, scale, initial_scale, damping, fresh,
                                      jacobian_seconds, iteration=iteration,
                                      nonmonotone_memory=o.nonmonotone_memory,
                                      minimum_model_agreement=o.minimum_model_agreement)
            if o.nonmonotone_memory:
                state.reference_cost = reference_cost
                state.reference_weight = reference_weight
                state.best_cost = best_cost
                state.best_x, state.best_residual = best_x, best_r
                state.best_iteration = best_iteration
            state_callback(state.copy(), iteration)
        norms = np.linalg.norm(J[obj], axis=0)
        norms = np.where(norms > np.finfo(float).eps, norms, 1.0)
        scale = norms if scale is None else np.maximum(scale, norms)
        if initial_scale is None:
            initial_scale = scale.copy()
        if observables is not None:
            # Preserve the same initial metric as the unmodified method.
            # Thereafter all three arms retain their physical secant updates;
            # this control replaces only the declared observable rows.
            observables.refresh(x, r, J)
        B = J[obj]/scale
        A = J[eq]/scale
        u, s, vt = np.linalg.svd(A, full_matrices=True)
        rank = int(np.sum(s > (s[0] * max(A.shape) * np.finfo(float).eps if len(s) else 0)))
        inverse = (vt[:rank].T/s[:rank]) @ u[:, :rank].T
        Z = vt[rank:].T
        tangent = B @ Z
        gradient = tangent.T @ r[obj]
        gradient_norm = float(np.max(np.abs(gradient))) if gradient.size else 0.0
        constraint = float(np.max(np.abs(r[eq]))) if eq.size else 0.0
        if (penalties is None or not penalties.groups) and constraint <= o.constraint_tolerance and gradient_norm <= o.gradient_tolerance:
            if not fresh:
                J = evaluator.jacobian(x)
                fresh = True
                continue
            status = "stationary"
            break
        normal = -inverse @ r[eq]
        curvature_information = None
        if o.derivative_curvature:
            if fresh:
                current_multiplier = np.linalg.lstsq(A.T, -(B.T @ r[obj]), rcond=None)[0]
                weights = curvature_weights(x, r, obj, eq, current_multiplier, penalties)
                curvature_information = curvature.observe(x, J, weights, scale)
            else:
                curvature_information = {"status": "reused_without_observation"}
        factor = curvature.factor(scale) if curvature is not None else None
        step_info = {}
        if penalties is None:
            rhs = -(r[obj] + B @ normal)
            blocks = [tangent, np.sqrt(damping)*np.eye(Z.shape[1])]
            targets = [rhs, np.zeros(Z.shape[1])]
            if factor is not None:
                blocks.append((factor/scale) @ Z)
                targets.append(-(factor/scale) @ normal)
            reduced = np.linalg.lstsq(np.vstack(blocks), np.concatenate(targets), rcond=None)[0]
            step = (normal + Z @ reduced)/scale
        else:
            step, step_info = penalties.step(x, r, J, eq, scale, damping,
                                            curvature_factor=factor)
        trial_x = x + step
        model_step = step
        observable_info = None
        corrections = 0
        target_feasibility = max(o.constraint_tolerance, 0.1*constraint)
        evaluation_failure = None
        failure_stage = "trial"
        try:
            if retract_observables:
                trial_x, trial_r, observable_info = observables.trial(
                    evaluator, x, r, step, scale, can_evaluate)
            else:
                trial_r = evaluator.residual(trial_x)
            for _ in range(o.retraction_iterations):
                if not eq.size or np.max(np.abs(trial_r[eq])) <= target_feasibility:
                    break
                if not can_evaluate():
                    break
                correction = -(inverse @ trial_r[eq])/scale
                trial_x += correction
                failure_stage = "retraction"
                corrections += 1
                trial_r = evaluator.residual(trial_x)
        except EvaluationFailure as error:
            evaluation_failure = str(error)
            if hasattr(error, "information"):
                observable_info = error.information
                failure_stage = "soft_observable"
        primitive_info = half_info = None
        accepted = shortened = False
        if evaluation_failure is None:
            model_offset = np.zeros_like(r)
            if o.primitive_curvature and fresh:
                trials, primitive_info = primitive_curvature_trials(
                    evaluator, x, r, J, trial_x-x, trial_r, scale, damping,
                    smooth_rows, penalties, can_evaluate)
                old_cost = .5*float(r[obj]@r[obj])
                eligible = []
                summaries = []
                for trial in trials:
                    shifted = r+trial["offset"]
                    modeled = (shifted+J@trial["step"] if penalties is None else
                               penalties.model(x, shifted, J, trial["step"]))[obj]
                    observed = trial["residual"][obj]
                    predicted_trial = old_cost-.5*float(modeled@modeled)
                    actual_trial = old_cost-.5*float(observed@observed)
                    ratio_trial = actual_trial/predicted_trial if predicted_trial > 0 else -np.inf
                    admissible = actual_trial > 0 and ratio_trial > o.minimum_model_agreement
                    summaries.append({"name": trial["name"], "fraction": trial["fraction"],
                                      "mf": merit(trial["residual"]),
                                      "predicted_reduction": predicted_trial,
                                      "actual_reduction": actual_trial,
                                      "ratio": float(ratio_trial) if np.isfinite(ratio_trial) else None,
                                      "admissible": bool(admissible)})
                    if admissible:
                        eligible.append(trial)
                chosen = min(eligible, key=lambda trial: np.linalg.norm(trial["residual"][obj])) if eligible else trials[0]
                trial_x, trial_r = x+chosen["step"], chosen["residual"]
                model_offset = chosen["offset"]
                primitive_info.update(selected=chosen["name"], trials=summaries)
            elif o.primitive_curvature:
                primitive_info = {"status": "skipped_secant_jacobian", "additional_residual_evaluations": 0}
            feasible = not eq.size or np.max(np.abs(trial_r[eq])) <= target_feasibility
            cost = 0.5 * float(r[obj] @ r[obj])
            trial_cost = 0.5 * float(trial_r[obj] @ trial_r[obj])
            model_step = step if retract_observables else trial_x-x
            linear = (r + model_offset + J @ model_step if penalties is None
                      else penalties.model(x, r+model_offset, J, model_step))[obj]
            # Retraction has finite accuracy. Compare the first-order corrected
            # constrained objective so a tiny feasibility defect cannot masquerade
            # as progress or prevent a later tangential improvement.
            multiplier = np.linalg.lstsq(A.T, -(B.T @ r[obj]), rcond=None)[0]
            predicted = cost-0.5*float(linear @ linear) - float(multiplier @ (J[eq] @ model_step))
            if factor is not None:
                predicted -= .5 * float(np.linalg.norm(factor @ (trial_x-x))**2)
            actual = cost-trial_cost + float(multiplier @ (r[eq]-trial_r[eq]))
            ratio = actual/predicted if predicted > 0 else -np.inf
            accepted = bool(feasible and actual > 0 and ratio > o.minimum_model_agreement)
            if o.nonmonotone_memory:
                reference_actual = reference_cost-trial_cost
                reference_ratio = reference_actual/predicted if predicted > 0 else -np.inf
                accepted = bool(feasible and reference_actual > 0 and reference_ratio > o.minimum_model_agreement)
            half_info = None
            shortened = False
            if o.half_step_trial and not accepted and can_evaluate():
                # A short optical trial can be much cheaper than a new Jacobian.
                # Retain the original positive-part model at the contracted point.
                half_step = .5*step if retract_observables else .5*(trial_x-x)
                half_x = x+half_step
                if not np.array_equal(half_x, x):
                    half_info = {"fraction": .5, "accepted": False,
                                 "full_ratio": float(ratio) if np.isfinite(ratio) else None}
                    try:
                        if retract_observables:
                            half_x, half_r, half_observable = observables.trial(
                                evaluator, x, r, half_step, scale, can_evaluate)
                            half_info["soft_observable"] = half_observable
                        else:
                            half_r = evaluator.residual(half_x)
                        half_corrections = 0
                        for _ in range(o.retraction_iterations):
                            if not eq.size or np.max(np.abs(half_r[eq])) <= target_feasibility:
                                break
                            if not can_evaluate():
                                break
                            half_x += -(inverse @ half_r[eq])/scale
                            corrections += 1
                            half_corrections += 1
                            half_r = evaluator.residual(half_x)
                        if eq.size:
                            half_info['retraction_evaluations'] = half_corrections
                    except EvaluationFailure as error:
                        half_info["evaluation_failure"] = str(error)
                        if hasattr(error, "information"):
                            half_info["soft_observable"] = error.information
                    else:
                        half_model_step = half_step if retract_observables else half_x-x
                        half_linear = (r+J@half_model_step if penalties is None else
                                       penalties.model(x, r, J, half_model_step))[obj]
                        half_predicted = cost-.5*float(half_linear@half_linear)
                        if factor is not None:
                            half_predicted -= .5*float(np.linalg.norm(factor@half_model_step)**2)
                        half_actual = cost-.5*float(half_r[obj]@half_r[obj])
                        if eq.size:
                            half_predicted -= float(multiplier @ (J[eq] @ half_model_step))
                            half_actual += float(multiplier @ (r[eq]-half_r[eq]))
                        half_ratio = half_actual/half_predicted if half_predicted > 0 else -np.inf
                        half_feasible = not eq.size or np.max(np.abs(half_r[eq])) <= target_feasibility
                        shortened = bool(half_feasible and half_actual > 0 and half_ratio > o.minimum_model_agreement)
                        if o.nonmonotone_memory:
                            half_reference_actual = reference_cost-.5*float(half_r[obj]@half_r[obj])
                            half_reference_ratio = (half_reference_actual/half_predicted
                                                    if half_predicted > 0 else -np.inf)
                            shortened = bool(half_reference_actual > 0 and half_reference_ratio > o.minimum_model_agreement)
                            half_info.update(reference_reduction=half_reference_actual,
                                             reference_ratio=float(half_reference_ratio)
                                             if np.isfinite(half_reference_ratio) else None)
                        half_info.update(accepted=shortened, mf=merit(half_r),
                                         actual_reduction=half_actual, predicted_reduction=half_predicted,
                                         ratio=float(half_ratio) if np.isfinite(half_ratio) else None)
                        if shortened:
                            trial_x, trial_r, linear = half_x, half_r, half_linear
                            actual, predicted, ratio = half_actual, half_predicted, half_ratio
                            if o.nonmonotone_memory:
                                reference_actual, reference_ratio = half_reference_actual, half_reference_ratio
                            model_step = half_model_step
                            accepted = True
        record = {"iteration": iteration, "mf": merit(r), "jacobian_fresh": fresh,
                  "constraint": constraint, "tangent_gradient": gradient_norm,
                  "damping": damping, "accepted": accepted,
                  "retraction_evaluations": corrections,
                  **step_info,
                  "residual_evaluations": evaluator.work.residual_evaluations-work0.residual_evaluations,
                  "elapsed_seconds": perf_counter()-started}
        if iteration == 0:
            record["initial_scale"] = initial_scale.tolist()
        if evaluation_failure is not None:
            record.update(evaluation_failure=evaluation_failure,
                          evaluation_failure_stage=failure_stage,
                          failed_trial_coordinate_x=trial_x.tolist())
        else:
            record.update(ratio=float(ratio) if np.isfinite(ratio) else None,
                          predicted_reduction=predicted, actual_reduction=actual)
        if primitive_info is not None:
            record["primitive_curvature"] = primitive_info
        if curvature_information is not None:
            record["derivative_curvature"] = curvature_information
        if half_info is not None:
            record["half_step_trial"] = half_info
        if observable_info is not None:
            record["soft_observable"] = observable_info
            record["tangent_step"] = model_step.tolist()
        if o.nonmonotone_memory:
            record.update(reference_cost=reference_cost, reference_weight=reference_weight)
            if evaluation_failure is None:
                record.update(reference_reduction=reference_actual,
                              reference_ratio=float(reference_ratio) if np.isfinite(reference_ratio) else None,
                              uphill_accepted=bool(accepted and actual < 0))
        if not accepted and evaluation_failure is None:
            model_cost_error = 0.5*(trial_r[obj]**2-linear**2)
            indices = np.flatnonzero(obj)
            record["largest_model_cost_errors"] = [
                {"residual_index": int(indices[i]), "actual": float(trial_r[obj][i]),
                 "model": float(linear[i]), "cost_error": float(model_cost_error[i])}
                for i in np.argsort(np.abs(model_cost_error))[-5:][::-1]
            ]
        # A useful shorter point does not establish that a reused derivative
        # model is accurate. Preserve the original full-failure refresh rule,
        # but rebuild at the accepted point rather than discarding its descent.
        # Reference slack can permit motion despite poor local prediction.
        # It does not certify the model: retain the ordinary rejection response
        # for damping and derivative refresh, now at the accepted new point.
        poor_model_motion = bool(o.nonmonotone_memory and accepted
                                 and not (actual > 0 and ratio > o.minimum_model_agreement))
        refresh = bool((shortened or poor_model_motion) and not fresh)
        if o.residual_curvature and evaluation_failure is None:
            weights = curvature_weights(x, r, obj, eq, multiplier, penalties)
            target = 2 * float(weights @ (trial_r-r-J @ (trial_x-x)))
            curvature.update(trial_x-x, target)
            record["curvature_target"] = target
        if accepted:
            displacement = trial_x-x
            residual_change = trial_r-r
            x, r = trial_x, trial_r
            if o.nonmonotone_memory:
                accepted_cost = .5*float(r[obj]@r[obj])
                reference_weight = o.nonmonotone_memory*reference_weight+1.
                reference_cost += (accepted_cost-reference_cost)/reference_weight
                if accepted_cost < best_cost:
                    best_cost = accepted_cost
                    best_x, best_r = x.copy(), r.copy()
                    best_iteration = iteration
            if shortened or poor_model_motion:
                # The original full step failed. Preserve its contraction
                # signal even though the shorter point is accepted.
                damping = damping*4 if damping > 0 else 1e-3*float(np.linalg.norm(tangent, 2))**2
            else:
                damping *= max(1/3, 1-(2*ratio-1)**3)
            damping = max(1e-15, damping)
            if o.jacobian_policy == "secant":
                metric_step = scale*displacement
                denominator = float(metric_step @ metric_step)
                if denominator > 0:
                    J += np.outer(residual_change-J@displacement,
                                  scale*metric_step)/denominator
                fresh = False
            else:
                refresh = True
        else:
            if not fresh:
                refresh = True
            else:
                damping = damping*4 if damping > 0 else 1e-3*float(np.linalg.norm(tangent, 2))**2
        record["accepted_mf"] = merit(r)
        record["x"] = x.tolist()
        if o.nonmonotone_memory:
            record.update(reference_cost_next=reference_cost, best_mf=merit(best_r),
                          best_x=best_x.tolist(), best_iteration=best_iteration,
                          poor_model_motion=poor_model_motion)
        history.append(record)
        if callback is not None:
            callback(record)
        if damping > 1e15:
            status = "damping_limit"
            break
        # Every rejected trial, including a domain failure, passes through
        # the same work/termination gates before requesting another model.
        if local_iteration+1 >= o.iterations:
            break
        if not can_evaluate():
            status = "evaluation_limit" if evaluator.work.residual_evaluations-work0.residual_evaluations >= o.evaluations else "time_limit"
            break
        if refresh:
            # A derivative sweep is indivisible at this layer. Do not begin
            # one when its last measured cost exceeds the remaining time.
            if o.seconds is not None and perf_counter()-started+jacobian_seconds >= o.seconds:
                status = "time_limit"
                break
            jacobian_started = perf_counter()
            J = evaluator.jacobian(x)
            jacobian_seconds = perf_counter()-jacobian_started
            fresh = True
    from dataclasses import asdict
    terminal = {}
    if o.nonmonotone_memory:
        terminal = {"terminal_x": x.tolist(), "terminal_mf": merit(r),
                    "best_iteration": best_iteration, "reference_cost": reference_cost}
        x, r = best_x, best_r
    return {"x": x.tolist(), "residual": r.tolist(), "mf": merit(r), **terminal,
            "constraint_inf": float(np.max(np.abs(r[eq]))) if eq.size else 0.0,
            "status": status, "iterations": len(history), "history": history,
            "initial_scale": initial_scale.tolist() if initial_scale is not None else None,
            "work": asdict(evaluator.work-work0), "elapsed_seconds": perf_counter()-started}
