"""Convex local models preserving sums or maxima of geometric violations.

Each group applies either sum(max(v, 0)) or max(0, v_1, ..., v_k).
The square is applied after aggregation, exactly as in the forward objective.
Smooth residuals are linearized. QR compresses their least-squares term;
auxiliary residuals keep the QP free of explicit normal equations.
"""
import numpy as np
import osqp
from scipy import sparse
from time import perf_counter


class HingePenalties:
    def __init__(self, groups, auxiliary_indices=(), *, inactive_least_squares=False,
                 whiten_active=False):
        self.inactive_least_squares = inactive_least_squares or whiten_active
        self.whiten_active = whiten_active
        self.groups = []
        for g in groups:
            group = {**g, "aggregation": g.get("aggregation", "sum")}
            if group["aggregation"] not in {"sum", "max"}:
                raise ValueError("aggregation must be sum or max")
            if not np.isfinite(group["coefficient"]) or group["coefficient"] < 0:
                raise ValueError("coefficient must be finite and nonnegative")
            if "matrix" in group:
                group["matrix"] = np.asarray(group["matrix"], dtype=float)
                group["offset"] = np.asarray(group["offset"], dtype=float)
                count = len(group["offset"])
            else:
                count = len(group["feature_indices"])
            # An empty primitive set supplies no geometric model. Leave its
            # native residual in the ordinary objective, including its weight.
            # JSON cannot retain the column dimension of an empty matrix.
            if count:
                self.groups.append(group)
        self.indices = np.array([g["residual_index"] for g in self.groups], dtype=int)
        observed = set(auxiliary_indices) | {i for g in groups for i in g.get("feature_indices", [])}
        self.auxiliary_indices = np.array(sorted(observed), dtype=int)

    @staticmethod
    def aggregate(g, violations):
        positive = np.maximum(violations, 0.)
        return positive.sum() if g["aggregation"] == "sum" else positive.max(initial=0.)

    def violations(self, g, x, r):
        return (g["matrix"] @ x + g["offset"] if "matrix" in g else
                g["residual_sign"] * (r[g["feature_indices"]] - g["threshold"]))

    def residual(self, x, r=None):
        return np.array([g["residual_sign"] * g["coefficient"] *
                         self.aggregate(g, self.violations(g, x, r)) for g in self.groups])

    def linearized_violations(self, g, x, r, J):
        matrix = g["matrix"] if "matrix" in g else g["residual_sign"] * J[g["feature_indices"]]
        return matrix, self.violations(g, x, r)

    def model(self, x, r, J, step):
        result = r + J @ step
        for g in self.groups:
            matrix, offset = self.linearized_violations(g, x, r, J)
            result[g["residual_index"]] = g["residual_sign"] * g["coefficient"] * self.aggregate(g, offset + matrix @ step)
        return result

    def step(self, x, r, J, equality_indices, scale, damping, curvature_factor=None):
        n = len(x)
        smooth = np.ones(len(r), dtype=bool)
        smooth[self.indices] = False
        smooth[self.auxiliary_indices] = False
        smooth[equality_indices] = False
        Q, R = np.linalg.qr(J[smooth] / scale, mode="reduced")
        rhs = Q.T @ r[smooth]
        if curvature_factor is not None:
            # This term changes the local curvature, retaining the gradient
            # at p=0. Factors are in the physical variable coordinates.
            factor = np.atleast_2d(curvature_factor) / scale
            R = np.vstack((R, factor))
            rhs = np.r_[rhs, np.zeros(len(factor))]
        certificate = {}
        if self.inactive_least_squares:
            begun = perf_counter()
            # Removing nonnegative hinge squares gives a lower bound. If its
            # minimizer makes every weighted hinge exactly zero, it is also a
            # minimizer of the original composite subproblem. The native trial
            # is still accepted or rejected by the unchanged nonlinear solver.
            matrix = np.vstack((R, np.sqrt(damping) * np.eye(n)))
            target = np.r_[-rhs, np.zeros(n)]
            if len(equality_indices):
                C, d = J[equality_indices] / scale, -r[equality_indices]
                U, singular, vt = np.linalg.svd(C, full_matrices=True)
                threshold = np.finfo(float).eps * max(C.shape) * singular.max(initial=0.)
                rank = np.count_nonzero(singular > threshold)
                normal = (vt[:rank].T / singular[:rank]) @ (U[:, :rank].T @ d)
                null = vt[rank:].T
                equality_error = np.linalg.norm(C @ normal - d)
                roundoff = 64 * np.finfo(float).eps * (
                    np.linalg.norm(C) * np.linalg.norm(normal) + np.linalg.norm(d))
                consistent = equality_error <= roundoff
            else:
                normal, null, consistent = np.zeros(n), np.eye(n), True
            if consistent:
                reduced, _, rank, _ = np.linalg.lstsq(
                    matrix @ null, target - matrix @ normal, rcond=None)
                candidate = (normal + null @ reduced) / scale
                zero = all(group['coefficient'] == 0 or
                           np.all(offset + derivative @ candidate <= 0)
                           for group in self.groups
                           for derivative, offset in [self.linearized_violations(group, x, r, J)])
                certificate.update(inactive_ls_used=bool(zero), inactive_ls_reduced_rank=int(rank))
            else:
                zero = False
                certificate.update(inactive_ls_used=False, inactive_ls_equality_consistent=False)
            certificate['inactive_ls_seconds'] = perf_counter() - begun
            if zero:
                return candidate, {**certificate, 'subproblem_method': 'inactive_least_squares',
                                   'qp_iterations': 0, 'qp_seconds': 0.}
        if self.whiten_active:
            if __package__:
                from .whitened_composite import shifted_whitened_step
            else:
                from whitened_composite import shifted_whitened_step
            candidate, information = shifted_whitened_step(
                self, x, r, J, equality_indices, scale, damping, curvature_factor)
            certificate.update(information)
            if candidate is not None:
                return candidate, certificate
            certificate['subproblem_method'] = 'original_qp'
        m = R.shape[0]
        # Express auxiliary violations in weighted-residual units. This exact
        # variable change keeps angle/length units and small merit weights out
        # of the QP's constraint scaling.
        linearized = []
        for group in self.groups:
            matrix, offset = self.linearized_violations(group, x, r, J)
            linearized.append((group["coefficient"] * matrix,
                               group["coefficient"] * offset))
        counts = [len(offset) for matrix, offset in linearized]
        k, g = sum(counts), len(self.groups)
        sy, su, sz = slice(0, n), slice(n, n+m), slice(n+m, n+m+k)
        size = n+m+k+g
        rows, lower, upper = [], [], []
        block = np.zeros((m, size))
        block[:, sy] = -R
        block[:, su] = np.eye(m)
        rows.append(block); lower.extend(rhs); upper.extend(rhs)
        cursor = n+m
        for i, group in enumerate(self.groups):
            count = counts[i]
            if group["aggregation"] == "sum":
                block = np.zeros((1, size))
                block[0, n+m+k+i] = 1.
                block[0, cursor:cursor+count] = -1.
                rows.append(block); lower.append(0.); upper.append(0.)
            else:
                # z_j >= a_g*max(v_j, 0), v_g >= z_j. Minimizing v_g^2
                # therefore gives v_g = a_g*max(0, v_1, ..., v_k).
                block = np.zeros((count, size))
                block[:, n+m+k+i] = 1.
                block[:, cursor:cursor+count] = -np.eye(count)
                rows.append(block); lower.extend(np.zeros(count)); upper.extend(np.full(count, np.inf))
            cursor += counts[i]
        matrix = np.vstack([matrix for matrix, offset in linearized]) if linearized else np.empty((0, n))
        offsets = np.concatenate([offset for matrix, offset in linearized]) if linearized else np.empty(0)
        block = np.zeros((k, size))
        block[:, sy] = -matrix / scale
        block[:, sz] = np.eye(k)
        rows.append(block); lower.extend(offsets); upper.extend(np.full(k, np.inf))
        block = np.zeros((k, size)); block[:, sz] = np.eye(k)
        rows.append(block); lower.extend(np.zeros(k)); upper.extend(np.full(k, np.inf))
        block = np.zeros((len(equality_indices), size))
        block[:, sy] = J[equality_indices] / scale
        rows.append(block); lower.extend(-r[equality_indices]); upper.extend(-r[equality_indices])
        solver = osqp.OSQP()
        solver.setup(P=sparse.diags(np.r_[np.full(n, damping), np.ones(m), np.zeros(k), np.ones(g)], format="csc"),
                     q=np.zeros(size), A=sparse.csc_matrix(np.vstack(rows)),
                     l=np.asarray(lower), u=np.asarray(upper),
                     verbose=False, eps_abs=1e-9, eps_rel=1e-9, max_iter=100000,
                     polishing=True)
        result = solver.solve(raise_error=False)
        # Both statuses return an approximate minimizer. The nonlinear solver
        # evaluates its actual optical decrease before accepting the step.
        # OSQP's inaccurate status uses ten times the requested KKT tolerance;
        # it is distinct from infeasibility or an unfinished subproblem.
        if result.info.status_val not in (1, 2):
            raise RuntimeError(f"Composite subproblem: {result.info.status}")
        return result.x[sy] / scale, {**certificate, "qp_iterations": result.info.iter,
                                    "qp_status": result.info.status,
                                    "qp_seconds": result.info.run_time,
                                    "qp_primal_residual": result.info.prim_res,
                                    "qp_dual_residual": result.info.dual_res}
