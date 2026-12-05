"""Convex local model preserving sums of positive geometric violations.

For one group, r_g(x) = sign_g * a_g * sum(max(M_g x + b_g, 0)).
The square is applied after summation, exactly as in the forward objective.
Smooth residuals are linearized. QR compresses their least-squares term;
auxiliary residuals keep the QP free of explicit normal equations.
"""
import numpy as np
import osqp
from scipy import sparse


class HingePenalties:
    def __init__(self, groups, auxiliary_indices=()):
        self.groups = []
        for g in groups:
            self.groups.append({**g, "matrix": np.asarray(g["matrix"], dtype=float),
                                "offset": np.asarray(g["offset"], dtype=float)}
                               if "matrix" in g else dict(g))
        self.indices = np.array([g["residual_index"] for g in groups], dtype=int)
        observed = set(auxiliary_indices) | {i for g in groups for i in g.get("feature_indices", [])}
        self.auxiliary_indices = np.array(sorted(observed), dtype=int)

    def violations(self, g, x, r):
        return (g["matrix"] @ x + g["offset"] if "matrix" in g else
                g["residual_sign"] * (r[g["feature_indices"]] - g["threshold"]))

    def residual(self, x, r=None):
        return np.array([g["residual_sign"] * g["coefficient"] *
                         np.maximum(self.violations(g, x, r), 0).sum() for g in self.groups])

    def linearized_violations(self, g, x, r, J):
        matrix = g["matrix"] if "matrix" in g else g["residual_sign"] * J[g["feature_indices"]]
        return matrix, self.violations(g, x, r)

    def model(self, x, r, J, step):
        result = r + J @ step
        for g in self.groups:
            matrix, offset = self.linearized_violations(g, x, r, J)
            result[g["residual_index"]] = g["residual_sign"] * g["coefficient"] * np.maximum(offset + matrix @ step, 0).sum()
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
        m = R.shape[0]
        linearized = [self.linearized_violations(g, x, r, J) for g in self.groups]
        counts = [len(offset) for matrix, offset in linearized]
        k, g = sum(counts), len(self.groups)
        sy, su, sz, sv = slice(0, n), slice(n, n+m), slice(n+m, n+m+k), slice(n+m+k, n+m+k+g)
        size = n+m+k+g
        rows, lower, upper = [], [], []
        block = np.zeros((m, size))
        block[:, sy] = -R
        block[:, su] = np.eye(m)
        rows.append(block); lower.extend(rhs); upper.extend(rhs)
        block = np.zeros((g, size))
        block[:, sv] = np.eye(g)
        cursor = n+m
        for i, group in enumerate(self.groups):
            block[i, cursor:cursor+counts[i]] = -group["coefficient"]
            cursor += counts[i]
        rows.append(block); lower.extend(np.zeros(g)); upper.extend(np.zeros(g))
        matrix = np.vstack([matrix for matrix, offset in linearized])
        offsets = np.concatenate([offset for matrix, offset in linearized])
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
        result = solver.solve(raise_error=True)
        return result.x[sy] / scale, {"qp_iterations": result.info.iter,
                                    "qp_seconds": result.info.run_time,
                                    "qp_primal_residual": result.info.prim_res,
                                    "qp_dual_residual": result.info.dual_res}
