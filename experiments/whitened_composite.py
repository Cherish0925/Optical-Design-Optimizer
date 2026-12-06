"""An equivalent active-hinge QP in smooth-model residual coordinates.

This optional numerical prototype is called only by the explicit active mode.
No singular value is floored. An unavailable full-rank transformation returns
None so a caller can retain its original constrained model and solve path.
"""
from time import perf_counter

import numpy as np
import osqp
from scipy import sparse


def shifted_whitened_step(penalties, x, r, J, equality_indices, scale, damping,
                          curvature_factor=None):
    """Return (physical_step_or_None, information) for the unchanged model.

    Invert the reduced augmented least-squares operator only when its numerical
    rank is full. A zero-dimensional equality nullspace has a unique feasible
    step and needs no QP. Inconsistent equalities and unresolved rank are left
    to the original model's solver, without projecting away a constraint.
    """
    begun = perf_counter()
    n = len(x)
    eq = np.asarray(equality_indices, dtype=int)
    if damping < 0 or np.any(np.asarray(scale) <= 0):
        raise ValueError('The convex model requires nonnegative damping and positive column scales')
    smooth = np.ones(len(r), dtype=bool)
    smooth[penalties.indices] = False
    smooth[penalties.auxiliary_indices] = False
    smooth[eq] = False
    Q, R = np.linalg.qr(J[smooth] / scale, mode='reduced')
    b = Q.T @ r[smooth]
    blocks = [R, np.sqrt(damping) * np.eye(n)]
    targets = [b, np.zeros(n)]
    if curvature_factor is not None:
        factor = np.atleast_2d(curvature_factor) / scale
        blocks.append(factor)
        targets.append(np.zeros(len(factor)))
    M, b = np.vstack(blocks), np.concatenate(targets)
    information = {'subproblem_method': 'shifted_whitened', 'qp_iterations': 0}

    def finish(step, reason):
        information.update(whitening_status=reason, whitening_seconds=perf_counter()-begun)
        return step, information

    if len(eq):
        C, target = J[eq] / scale, -r[eq]
        row_norm = np.linalg.norm(C, axis=1)
        zero = row_norm == 0
        if np.any(target[zero] != 0):
            return finish(None, 'inconsistent_equality')
        C, target = C[~zero] / row_norm[~zero, None], target[~zero] / row_norm[~zero]
        U, singular, vt = np.linalg.svd(C, full_matrices=True)
        tolerance = np.finfo(float).eps * max(C.shape) * singular.max(initial=0.)
        rank = np.count_nonzero(singular > tolerance)
        normal = (vt[:rank].T / singular[:rank]) @ (U[:, :rank].T @ target)
        null = vt[rank:].T
        equality_error = np.linalg.norm(C @ normal - target)
        roundoff = 64*np.finfo(float).eps * (np.linalg.norm(C)*np.linalg.norm(normal)
                                           + np.linalg.norm(target))
        if equality_error > roundoff:
            return finish(None, 'inconsistent_equality')
    else:
        normal, null = np.zeros(n), np.eye(n)
    dimension = null.shape[1]
    if dimension == 0:
        return finish(normal / scale, 'equality_determined')

    reduced = M @ null
    U, singular, vt = np.linalg.svd(reduced, full_matrices=False)
    tolerance = np.finfo(float).eps * max(reduced.shape) * singular.max(initial=0.)
    rank = np.count_nonzero(singular > tolerance)
    information.update(reduced_dimension=dimension, reduced_rank=int(rank))
    if rank != dimension:
        # Keep every original direction in the caller's original QP. Truncating
        # it here could remove a direction resolved only by a hinge penalty.
        return finish(None, 'rank_deficient_augmented_model')
    transform = null @ (vt.T / singular)
    smooth_step = (normal - transform @ (U.T @ (b + M @ normal))) / scale
    linearized = []
    for group in penalties.groups:
        matrix, offset = penalties.linearized_violations(group, x, r, J)
        coefficient = group['coefficient']
        linearized.append((coefficient*(matrix / scale) @ transform,
                           coefficient*(offset + matrix @ smooth_step)))
    at_smooth = np.array([penalties.aggregate(group, offset)
                         for group, (_, offset) in zip(penalties.groups, linearized)])
    unit = float(np.linalg.norm(at_smooth))
    information['residual_unit'] = unit
    if unit == 0:
        return finish(smooth_step, 'inactive_least_squares')

    counts = [len(offset) for _, offset in linearized]
    k, g = sum(counts), len(counts)
    size = dimension + k + g
    rows, lower, upper = [], [], []
    cursor = dimension
    for i, (group, (matrix, offset)) in enumerate(zip(penalties.groups, linearized)):
        count = counts[i]
        block = np.zeros((count, size))
        block[:, :dimension] = -matrix
        block[:, cursor:cursor+count] = np.eye(count)
        rows.append(block); lower.extend(offset / unit); upper.extend(np.full(count, np.inf))
        block = np.zeros((count, size))
        block[:, cursor:cursor+count] = np.eye(count)
        rows.append(block); lower.extend(np.zeros(count)); upper.extend(np.full(count, np.inf))
        if group['aggregation'] == 'sum':
            block = np.zeros((1, size))
            block[0, dimension+k+i] = 1.
            block[0, cursor:cursor+count] = -1.
            rows.append(block); lower.append(0.); upper.append(0.)
        else:
            block = np.zeros((count, size))
            block[:, dimension+k+i] = 1.
            block[:, cursor:cursor+count] = -np.eye(count)
            rows.append(block); lower.extend(np.zeros(count)); upper.extend(np.full(count, np.inf))
        cursor += count
    solver = osqp.OSQP()
    solver.setup(P=sparse.diags(np.r_[np.ones(dimension), np.zeros(k), np.ones(g)], format='csc'),
                 q=np.zeros(size), A=sparse.csc_matrix(np.vstack(rows)),
                 l=np.asarray(lower), u=np.asarray(upper), verbose=False,
                 eps_abs=1e-9, eps_rel=1e-9, max_iter=100000, polishing=True)
    result = solver.solve(raise_error=False)
    if result.info.status_val not in (1, 2):
        raise RuntimeError(f'Whitened composite subproblem: {result.info.status}')
    information.update(qp_status=result.info.status, qp_iterations=result.info.iter,
                       qp_seconds=result.info.run_time, qp_primal_residual=result.info.prim_res,
                       qp_dual_residual=result.info.dual_res)
    return finish(smooth_step + unit*(transform @ result.x[:dimension]) / scale, 'active_qp')
