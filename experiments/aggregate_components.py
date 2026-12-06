"""Controlled loss of component information with an unchanged squared merit."""
from __future__ import annotations

import numpy as np


class AggregateComponents:
    """Replace selected disjoint weighted residual groups by their norms.

    Keep every residual slot so equality/hinge/observation indices are unchanged.
    This is a deliberately compressed control, not a different optical merit.
    """

    def __init__(self, evaluator, groups):
        self.evaluator = evaluator
        self.groups = [np.asarray(group, dtype=int) for group in groups]
        indices = [int(i) for group in self.groups for i in group]
        if any(len(group) < 2 or group.ndim != 1 for group in self.groups):
            raise ValueError('Each component group needs at least two residuals')
        if len(set(indices)) != len(indices) or any(i < 0 for i in indices):
            raise ValueError('Component groups must be disjoint nonnegative indices')

    @property
    def n_variables(self):
        return self.evaluator.n_variables

    @property
    def bounds(self):
        return self.evaluator.bounds

    @property
    def work(self):
        return self.evaluator.work

    def residual(self, x):
        original = self.evaluator.residual(x)
        result = np.asarray(original, dtype=float).copy()
        for group in self.groups:
            norm = np.linalg.norm(result[group])
            result[group] = 0.
            result[group[0]] = norm
        return result


def original_opdx_groups(description, rows):
    """Map explicitly selected original positive-weight OPDX rows to slots."""
    active = [r for r in description['operands'] if r['active'] and r['weight'] != 0]
    positions = {r['row']: i for i, r in enumerate(active)}
    groups = []
    for group in rows:
        indices = []
        for number in group:
            if number not in positions:
                raise ValueError('An aggregation row is not an active original residual')
            index = positions[number]
            if active[index]['type'] != 'OPDX' or active[index]['weight'] <= 0:
                raise ValueError('This control aggregates positive-weight native OPDX rows')
            indices.append(index)
        groups.append(indices)
    return groups
