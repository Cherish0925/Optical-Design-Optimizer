"""Experimental equality-constrained LM using a tangent step and retraction.

Equality residuals retain their original weights but are solved as equations.
Positive-weight residuals determine the tangent metric and descent model.
The evaluator owns all derivatives and counts their primitive work.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from optical_design_optimizer.problem import EvaluationFailure


@dataclass(frozen=True)
class Options:
    iterations: int = 100
    evaluations: int = 2500
    damping: float = 1e-3
    gradient_tolerance: float = 1e-9
    constraint_tolerance: float = 1e-10
    retraction_iterations: int = 6
    jacobian_policy: str = "exact"


def solve(evaluator, x0, equality_indices, options=None, callback=None):
    o = options or Options()
    if o.jacobian_policy not in {"exact", "secant"}:
        raise ValueError("jacobian_policy must be exact or secant")
    if np.any(np.isfinite(evaluator.bounds.lower)) or np.any(np.isfinite(evaluator.bounds.upper)):
        raise NotImplementedError("This experiment handles equalities and residual penalties; explicit box bounds need a constrained subproblem")
    started = perf_counter()
    work0 = evaluator.work
    x = np.asarray(x0, dtype=float).copy()
    r = evaluator.residual(x)
    eq = np.asarray(equality_indices, dtype=int)
    obj = np.ones(r.size, dtype=bool)
    obj[eq] = False
    damping = o.damping
    history = []
    status = "iteration_limit"
    scale = None
    J = evaluator.jacobian(x)
    fresh = True

    for iteration in range(o.iterations):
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
        if constraint <= o.constraint_tolerance and gradient_norm <= o.gradient_tolerance:
            if not fresh:
                J = evaluator.jacobian(x)
                fresh = True
                continue
            status = "stationary"
            break
        normal = -inverse @ r[eq]
        rhs = -(r[obj] + B @ normal)
        reduced = np.linalg.lstsq(
            np.vstack((tangent, np.sqrt(damping)*np.eye(Z.shape[1]))),
            np.r_[rhs, np.zeros(Z.shape[1])], rcond=None,
        )[0]
        step = (normal + Z @ reduced)/scale
        trial_x = x + step
        corrections = 0
        target_feasibility = max(o.constraint_tolerance, 0.1*constraint)
        try:
            trial_r = evaluator.residual(trial_x)
            for _ in range(o.retraction_iterations):
                if not eq.size or np.max(np.abs(trial_r[eq])) <= target_feasibility:
                    break
                correction = -(inverse @ trial_r[eq])/scale
                trial_x += correction
                trial_r = evaluator.residual(trial_x)
                corrections += 1
        except EvaluationFailure as error:
            record = {"iteration": iteration, "mf": float(np.linalg.norm(r)),
                      "accepted_mf": float(np.linalg.norm(r)), "constraint": constraint,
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
        linear = r[obj] + J[obj] @ (trial_x-x)
        # Retraction has finite accuracy. Compare the first-order corrected
        # constrained objective so a tiny feasibility defect cannot masquerade
        # as progress or prevent a later tangential improvement.
        multiplier = np.linalg.lstsq(A.T, -(B.T @ r[obj]), rcond=None)[0]
        predicted = cost-0.5*float(linear @ linear) - float(multiplier @ (J[eq] @ (trial_x-x)))
        actual = cost-trial_cost + float(multiplier @ (r[eq]-trial_r[eq]))
        ratio = actual/predicted if predicted > 0 else -np.inf
        accepted = bool(feasible and actual > 0 and ratio > 1e-4)
        record = {"iteration": iteration, "mf": float(np.linalg.norm(r)),
                  "constraint": constraint, "tangent_gradient": gradient_norm,
                  "damping": damping, "ratio": float(ratio) if np.isfinite(ratio) else None,
                  "accepted": accepted, "retraction_evaluations": corrections,
                  "residual_evaluations": evaluator.work.residual_evaluations-work0.residual_evaluations,
                  "elapsed_seconds": perf_counter()-started}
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
                J = evaluator.jacobian(x)
                fresh = True
        else:
            if not fresh:
                J = evaluator.jacobian(x)
                fresh = True
            else:
                damping = damping*4 if damping > 0 else 1e-3*float(np.linalg.norm(tangent, 2))**2
        record["accepted_mf"] = float(np.linalg.norm(r))
        record["x"] = x.tolist()
        history.append(record)
        if callback is not None:
            callback(record)
        if damping > 1e15:
            status = "damping_limit"
            break
    from dataclasses import asdict
    return {"x": x.tolist(), "residual": r.tolist(), "mf": float(np.linalg.norm(r)),
            "constraint_inf": float(np.max(np.abs(r[eq]))) if eq.size else 0.0,
            "status": status, "iterations": len(history), "history": history,
            "work": asdict(evaluator.work-work0), "elapsed_seconds": perf_counter()-started}
