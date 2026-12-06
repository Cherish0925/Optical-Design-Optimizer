"""Local motion that realizes a soft observable's linear prediction.

All observables remain in the original residual vector. A full-row-rank
current derivative is required; no observable is fixed to its design target.
"""
from time import perf_counter
from collections import Counter

import numpy as np

from optical_design_optimizer.problem import EvaluationFailure


class RetractionFailure(EvaluationFailure):
    def __init__(self, message, information):
        super().__init__(message)
        self.information = information


class SoftObservableGeometry:
    """Use minimum-D-norm corrections from the current base derivative.

    The oracle supplies Phi and its actual derivative, independently of a
    reused residual Jacobian. For A=Phi'(x)/D, each correction is
    -D^-1 A^+ [Phi(y)-Phi(x)-Phi'(x)p]. All corrections lie in the fixed
    D-normal space at x. Locally the resulting map has derivative identity.
    """

    def __init__(self, indices, oracle, *, max_corrections=6,
                 relative_tolerance=1e-8, absolute_tolerance=1e-12,
                 affine_primitives=None):
        self.indices = np.asarray(indices, dtype=int)
        self.oracle = oracle
        self.max_corrections = max_corrections
        self.relative_tolerance = relative_tolerance
        self.absolute_tolerance = absolute_tolerance
        self.affine_primitives = (None if affine_primitives is None else
                                  np.asarray(affine_primitives, dtype=float))
        self.calls = 0
        self.seconds = 0.
        self.trial_requests = self.residual_requests = self.inner_oracle_requests = 0
        self.outcomes = Counter()
        self._x = self._value = self._jacobian = None

    def at(self, x):
        if self._x is None or not np.array_equal(x, self._x):
            begun = perf_counter()
            try:
                value, jacobian = self.oracle(np.asarray(x))
                value, jacobian = np.asarray(value), np.asarray(jacobian)
                if value.shape != (len(self.indices),) or jacobian.shape != (len(self.indices), len(x)):
                    raise ValueError("Observable value and derivative shapes differ")
                if not np.all(np.isfinite(value)) or not np.all(np.isfinite(jacobian)):
                    raise EvaluationFailure("Observable model is nonfinite")
                self._x, self._value, self._jacobian = np.array(x, copy=True), value, jacobian
            finally:
                self.calls += 1
                self.seconds += perf_counter()-begun
        return self._value.copy(), self._jacobian.copy()

    def refresh(self, x, residual, jacobian):
        value, derivative = self.at(x)
        if not np.allclose(value, residual[self.indices], rtol=1e-9, atol=1e-11):
            raise ValueError("Observable model differs from the actual residual")
        jacobian[self.indices] = derivative

    def trial(self, evaluator, x, residual, tangent_step, scale, can_evaluate):
        self.trial_requests += 1
        value, derivative = self.at(x)
        target = value+derivative@tangent_step
        A = derivative/scale
        basis = None
        affine_rank = 0
        if self.affine_primitives is not None and len(self.affine_primitives):
            if self.affine_primitives.ndim != 2 or self.affine_primitives.shape[1] != len(x):
                raise ValueError("Affine primitive matrix must have one column per variable")
            scaled = self.affine_primitives/scale
            row_norms = np.linalg.norm(scaled, axis=1)
            scaled = scaled[row_norms > 0]/row_norms[row_norms > 0,None]
            _, values, vectors = np.linalg.svd(scaled, full_matrices=True)
            threshold = (values[0]*max(scaled.shape)*np.finfo(float).eps if len(values) else 0.)
            affine_rank = int(np.sum(values > threshold))
            basis = vectors[affine_rank:].T
            A = A@basis
        u, singular, vt = np.linalg.svd(A, full_matrices=False)
        threshold = (singular[0]*max(A.shape)*np.finfo(float).eps if len(singular) else 0.)
        rank = int(np.sum(singular > threshold))
        info = {"rank":rank, "observables":len(value), "corrections":0,
                "affine_primitive_rank":affine_rank,
                "correction_dimension":len(x)-affine_rank,
                "residual_evaluations":0, "oracle_evaluations":0, "initial_phi":value.tolist(),
                "target_phi":target.tolist(), "status":"correcting"}

        def fail(message, status):
            info["status"] = status
            self.outcomes[status] += 1
            raise RetractionFailure(message, info)

        if rank != len(value):
            fail("Soft-observable derivative is not full row rank", "rank_failure")
        info["condition"] = float(singular[0]/singular[-1])
        inverse = (vt.T/singular)@u.T
        correction_map = (inverse if basis is None else basis@inverse)/scale[:,None]
        y = np.asarray(x)+tangent_step
        tolerance = self.absolute_tolerance+self.relative_tolerance*max(
            np.linalg.norm(value, np.inf), np.linalg.norm(target, np.inf),
            np.linalg.norm(derivative@tangent_step, np.inf))
        info["tolerance"] = float(tolerance)
        for correction in range(self.max_corrections+1):
            if not can_evaluate():
                fail("Soft-observable correction exhausted the evaluation allowance", "budget")
            info["oracle_evaluations"] += 1
            self.inner_oracle_requests += 1
            try:
                trial_value, _ = self.at(y)
            except EvaluationFailure as error:
                fail(str(error), "oracle_failure")
            error = trial_value-target
            info.update(error_inf=float(np.linalg.norm(error,np.inf)),
                        scaled_correction_norm=float(np.linalg.norm(scale*(y-x-tangent_step))))
            if self.affine_primitives is not None and len(self.affine_primitives):
                info["affine_correction_error_inf"] = float(np.linalg.norm(
                    self.affine_primitives@(y-x-tangent_step),np.inf))
            if info["error_inf"] <= tolerance:
                if not can_evaluate():
                    fail("Soft-observable endpoint exhausted the evaluation allowance", "budget")
                info["residual_evaluations"] += 1
                self.residual_requests += 1
                try:
                    trial_residual = evaluator.residual(y)
                except EvaluationFailure as error:
                    fail(str(error), "evaluation_failure")
                if not np.allclose(trial_residual[self.indices], trial_value,
                                   rtol=1e-9, atol=1e-11):
                    fail("Observable model differs from the actual endpoint residual", "observable_mismatch")
                info["actual_error_inf"] = float(np.linalg.norm(trial_residual[self.indices]-target,np.inf))
                info["status"] = "converged"
                self.outcomes["converged"] += 1
                return y, trial_residual, info
            if correction == self.max_corrections:
                fail("Soft-observable correction did not converge", "correction_limit")
            y = y-correction_map@error
            info["corrections"] += 1


def optiland_focal_geometry(evaluator):
    """Reuse the verified paraxial prescription; no pivot chart is applied."""
    from optiland_focal import TangentFocalGeometry
    model = TangentFocalGeometry(evaluator).model
    coefficient = evaluator.focal_weight/evaluator.length

    def oracle(x):
        matrix, derivative = model.matrix_and_derivatives(x)
        C = matrix[1,0]
        if C == 0:
            raise EvaluationFailure("Focal observable excludes an afocal state")
        focal = -model.indices[-1]/C
        gradient = model.indices[-1]*derivative[:,1,0]/C**2
        return np.array([(focal-evaluator._focal_reference)*coefficient]), gradient[None,:]*coefficient

    return SoftObservableGeometry([evaluator.n_image_residuals], oracle)


def affine_primitive_matrix(groups, n_variables):
    """Preserve all supplied affine primitives, independently of activity.

    Observed nonlinear primitives have no constant matrix and are not included.
    Offsets, aggregation and weights remain owned by the original merit model.
    """
    matrices = [np.asarray(group['matrix'], dtype=float) for group in groups
                if 'matrix' in group and len(group['matrix'])]
    return np.vstack(matrices) if matrices else np.empty((0,n_variables))
