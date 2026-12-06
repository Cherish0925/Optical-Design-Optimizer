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

    def factor(self, scale):
        scale = np.asarray(scale)
        if self.matrix is None:
            self.matrix = np.zeros((len(scale), len(scale)))
        else:
            ratio = self.scale / scale
            self.matrix *= ratio[:, None] * ratio[None, :]
        self.scale = scale.copy()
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


def solve(evaluator, x0, equality_indices, options=None, callback=None, penalties=None):
    o = options or Options()
    if o.jacobian_policy not in {"exact", "secant"}:
        raise ValueError("jacobian_policy must be exact or secant")
    if o.seconds is not None and o.seconds <= 0:
        raise ValueError("seconds must be positive")
    if np.any(np.isfinite(evaluator.bounds.lower)) or np.any(np.isfinite(evaluator.bounds.upper)):
        raise NotImplementedError("This experiment handles equalities and residual penalties; explicit box bounds need a constrained subproblem")
    started = perf_counter()
    work0 = evaluator.work
    x = np.asarray(x0, dtype=float).copy()
    r = evaluator.residual(x)
    eq = np.asarray(equality_indices, dtype=int)
    obj = np.ones(r.size, dtype=bool)
    obj[eq] = False
    primary = np.ones(r.size, dtype=bool)
    if penalties is not None:
        obj[penalties.auxiliary_indices] = False
        primary[penalties.auxiliary_indices] = False
        if not np.allclose(penalties.residual(x, r), r[penalties.indices], rtol=1e-9, atol=1e-11):
            raise ValueError("Composite penalty model differs from the actual initial residual")
    def merit(value):
        return float(np.linalg.norm(value[primary]))
    damping = o.damping
    history = []
    status = "iteration_limit"
    scale = None
    curvature = None
    if o.residual_curvature:
        curvature = ResidualCurvature()
    jacobian_started = perf_counter()
    J = evaluator.jacobian(x)
    jacobian_seconds = perf_counter()-jacobian_started
    fresh = True

    for iteration in range(o.iterations):
        if o.seconds is not None and perf_counter()-started >= o.seconds:
            status = "time_limit"
            break
        if evaluator.work.residual_evaluations-work0.residual_evaluations >= o.evaluations:
            status = "evaluation_limit"
            break
        norms = np.linalg.norm(J[obj], axis=0)
        norms = np.where(norms > np.finfo(float).eps, norms, 1.0)
        scale = norms if scale is None else np.maximum(scale, norms)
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
        corrections = 0
        target_feasibility = max(o.constraint_tolerance, 0.1*constraint)
        try:
            trial_r = evaluator.residual(trial_x)
            for _ in range(o.retraction_iterations):
                if not eq.size or np.max(np.abs(trial_r[eq])) <= target_feasibility:
                    break
                if o.seconds is not None and perf_counter()-started >= o.seconds:
                    break
                correction = -(inverse @ trial_r[eq])/scale
                trial_x += correction
                trial_r = evaluator.residual(trial_x)
                corrections += 1
        except EvaluationFailure as error:
            record = {"iteration": iteration, "mf": merit(r),
                      "accepted_mf": merit(r), "constraint": constraint,
                      "tangent_gradient": gradient_norm, "damping": damping,
                      "accepted": False, "evaluation_failure": str(error),
                      "residual_evaluations": evaluator.work.residual_evaluations-work0.residual_evaluations,
                      "elapsed_seconds": perf_counter()-started}
            history.append(record)
            if callback is not None:
                callback(record)
            damping = damping*4 if damping > 0 else 1e-3*float(np.linalg.norm(tangent, 2))**2
            continue
        feasible = not eq.size or np.max(np.abs(trial_r[eq])) <= target_feasibility
        cost = 0.5 * float(r[obj] @ r[obj])
        trial_cost = 0.5 * float(trial_r[obj] @ trial_r[obj])
        linear = (r + J @ (trial_x-x) if penalties is None
                  else penalties.model(x, r, J, trial_x-x))[obj]
        # Retraction has finite accuracy. Compare the first-order corrected
        # constrained objective so a tiny feasibility defect cannot masquerade
        # as progress or prevent a later tangential improvement.
        multiplier = np.linalg.lstsq(A.T, -(B.T @ r[obj]), rcond=None)[0]
        predicted = cost-0.5*float(linear @ linear) - float(multiplier @ (J[eq] @ (trial_x-x)))
        if factor is not None:
            predicted -= .5 * float(np.linalg.norm(factor @ (trial_x-x))**2)
        actual = cost-trial_cost + float(multiplier @ (r[eq]-trial_r[eq]))
        ratio = actual/predicted if predicted > 0 else -np.inf
        accepted = bool(feasible and actual > 0 and ratio > 1e-4)
        record = {"iteration": iteration, "mf": merit(r),
                  "constraint": constraint, "tangent_gradient": gradient_norm,
                  "damping": damping, "ratio": float(ratio) if np.isfinite(ratio) else None,
                  "accepted": accepted, "retraction_evaluations": corrections,
                  "predicted_reduction": predicted, "actual_reduction": actual,
                  **step_info,
                  "residual_evaluations": evaluator.work.residual_evaluations-work0.residual_evaluations,
                  "elapsed_seconds": perf_counter()-started}
        if not accepted:
            model_cost_error = 0.5*(trial_r[obj]**2-linear**2)
            indices = np.flatnonzero(obj)
            record["largest_model_cost_errors"] = [
                {"residual_index": int(indices[i]), "actual": float(trial_r[obj][i]),
                 "model": float(linear[i]), "cost_error": float(model_cost_error[i])}
                for i in np.argsort(np.abs(model_cost_error))[-5:][::-1]
            ]
        refresh = False
        if curvature is not None:
            weights = curvature_weights(x, r, obj, eq, multiplier, penalties)
            target = 2 * float(weights @ (trial_r-r-J @ (trial_x-x)))
            curvature.update(trial_x-x, target)
            record["curvature_target"] = target
        if accepted:
            displacement = trial_x-x
            residual_change = trial_r-r
            x, r = trial_x, trial_r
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
        history.append(record)
        if callback is not None:
            callback(record)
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
        if damping > 1e15:
            status = "damping_limit"
            break
    from dataclasses import asdict
    return {"x": x.tolist(), "residual": r.tolist(), "mf": merit(r),
            "constraint_inf": float(np.max(np.abs(r[eq]))) if eq.size else 0.0,
            "status": status, "iterations": len(history), "history": history,
            "work": asdict(evaluator.work-work0), "elapsed_seconds": perf_counter()-started}
