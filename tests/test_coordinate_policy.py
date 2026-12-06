"""Protect held-family exclusion and charged accepted-state interpretation."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from learn_coordinate_policy import accepted_prefix, leave_family_out


def test_prefix_does_not_use_an_unaffordable_later_result():
    result = {"initial_mf": 1., "final_mf": .01,
              "work": {"residual_evaluations": 100}, "elapsed_seconds": 12.}
    trajectory = [
        {"residual_evaluations": 80, "accepted_mf": .2,
         "elapsed_seconds": 8., "iteration": 1},
        {"residual_evaluations": 95, "accepted_mf": .05,
         "elapsed_seconds": 10., "iteration": 2},
    ]
    assert accepted_prefix(result, trajectory, 90)["mf"] == .2
    assert accepted_prefix(result, trajectory, 0)["mf"] == 1.
    assert accepted_prefix(result, trajectory, 100)["mf"] == .01


def test_held_family_outcomes_and_feature_scaling_do_not_enter_its_fit():
    rows = []
    for family in range(3):
        for start in range(3):
            y = (family-1) * .2 + start * .01
            rows.append({"task": f"{family}-{start}", "family": str(family),
                "features": [family*.3+start*.2, start-.5, family**2+start],
                "feature_forward_calls": 10, "initial_mf": 1.,
                "actions": {"physical": {"final_mf": .5, "charged_prefix": {"mf": .6, "calls": 1490}},
                            "focal": {"final_mf": .5*np.exp(-y), "charged_prefix": {"mf": .7, "calls": 1490}}}})
    original, folds = leave_family_out(rows)
    changed = deepcopy(rows)
    for row in changed:
        if row["family"] == "2":
            row["features"] = [1e6, -1e6, 1e8]
            row["actions"]["focal"]["final_mf"] = 1e-100
    _, changed_folds = leave_family_out(changed)
    assert folds[2]["model"] == changed_folds[2]["model"]
    assert folds[2]["training_selected_constant"] == changed_folds[2]["training_selected_constant"]
    assert all(not name.startswith("2-") for name in folds[2]["training_tasks"])
    assert all(row["learned_total_forward_calls"] == 1500 for row in original)
