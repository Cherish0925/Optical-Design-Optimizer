import copy

import numpy as np
import pytest

from experiments.export_operand_penalties import export_operand_penalties


def snapshot(tmp_path, rows, references=None, encoding="utf-8"):
    """Independent native-value fixture with a full MF export layout."""
    references = references or {}
    operands = []
    lines = ["VERS 1"]
    for row, (kind, value, target, weight) in enumerate(rows, 1):
        active = kind != "CONF"
        operands.append(dict(row=row, type=kind, active=active, value=value,
                             target=target, weight=weight))
        parameters = references.get(row, ())
        cells = [*parameters, *([0] * (8-len(parameters))), target, weight, value]
        lines.append(kind + " " + " ".join(format(v, ".12E") for v in cells))
    active = [o for o in operands if o["active"] and o["weight"]]
    merit = np.sqrt(sum(abs(o["weight"]) * (o["value"]-o["target"])**2 for o in active)
                    / sum(abs(o["weight"]) for o in active))
    description = dict(operands=operands, variables=[{"id": "x"}], merit=float(merit))
    path = tmp_path / "definition.mf"
    path.write_text("\n".join(lines) + "\n", encoding=encoding)
    return path, description


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_direct_and_max_graphs_preserve_weights_signs_shared_values_and_trial_switches(tmp_path, encoding):
    rows = [("TTHI", 5., 0., 2.), ("OPLT", 5., 3., 8.), ("OPGT", 5., 6., 4.),
            ("RAID", 2., 0., 0.), ("RAID", 4., 0., 0.), ("MAXX", 4., 0., 0.),
            ("OPLT", 4., 1., 5.)]
    path, description = snapshot(tmp_path, rows, {2: [1], 3: [1], 6: [4, 5], 7: [6]}, encoding)
    result = export_operand_penalties(path, description)
    assert result["observation_rows"] == [1, 4, 5]
    assert result["native_residual_count"] == 4
    assert [g["residual_index"] for g in result["groups"]] == [1, 2, 3]
    assert result["groups"][0]["feature_indices"] == result["groups"][1]["feature_indices"] == [4]
    assert result["groups"][-1]["aggregation"] == "max"
    assert result["retained_boundary_rows"] == []
    assert max(c["absolute_error"] for c in result["initial_consistency"]) < 1e-14
    # Independent expected values cover active, inactive and tied maxima, plus
    # primitive sharing by opposite bounds and a weighted primitive row.
    for length, first, second in [(5., 2., 4.), (2., 3., 3.), (8., -2., -1.)]:
        observed = np.r_[np.zeros(4), length, first, second]
        modeled = []
        for group in result["groups"]:
            violations = group["residual_sign"] * (observed[group["feature_indices"]] - group["threshold"])
            modeled.append(group["residual_sign"] * group["coefficient"] * max(0., *violations))
        expected = [np.sqrt(8/19)*max(length-3, 0), -np.sqrt(4/19)*max(6-length, 0),
                    np.sqrt(5/19)*max(0, first-1, second-1)]
        np.testing.assert_allclose(modeled, expected, atol=1e-14)


def test_weighted_primitive_remains_in_the_objective_and_observation_does_not(tmp_path):
    pytest.importorskip("osqp")
    from experiments.composite_step import HingePenalties
    path, description = snapshot(tmp_path, [("TTHI", 2., 5., 1.), ("OPLT", 2., 1., 1.)], {2: [1]})
    result = export_operand_penalties(path, description)
    penalties = HingePenalties(result["groups"], range(2, 3))
    r = np.r_[np.sqrt(.5)*np.array([-3., 1.]), 2.]
    J = np.array([[np.sqrt(.5)], [np.sqrt(.5)], [1.]])
    step, _ = penalties.step(np.array([2.]), r, J, np.array([], dtype=int), np.ones(1), 0.)
    # min ((x-5)^2 + max(x-1,0)^2)/4 has x=3. An extra raw
    # observation cost or dropping the original primitive changes this answer.
    np.testing.assert_allclose(2.+step, [3.], atol=1e-8)


def test_nonconvex_lower_maximum_and_other_unsupported_rows_keep_native_residuals(tmp_path):
    rows = [("RAID", 2., 0., 0.), ("RAID", 4., 0., 0.), ("MAXX", 4., 0., 0.),
            ("OPGT", 3., 3., 2.), ("OPLT", 4., 1., 3.), ("OPVA", 2., 1., 4.),
            ("FTGT", 2., 2., 0.), ("OPLT", 2., 1., 1.), ("OPGT", 2., 3., -2.)]
    path, description = snapshot(tmp_path, rows, {3: [1, 2], 4: [3], 5: [3], 6: [1], 8: [7], 9: [1]})
    result = export_operand_penalties(path, description)
    assert [g["source_operand_row"] for g in result["groups"]] == [5]
    retained = {r["source_operand_row"]: r["reason"] for r in result["retained_boundary_rows"]}
    assert "not a convex" in retained[4]
    assert "signed equality" in retained[6]
    assert "not supported as smooth" in retained[8]
    assert "negative boundary weight" in retained[9]
    assert result["native_residual_count"] == 5


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_static_configurations_preserve_global_references_and_upper_lower_max_semantics(tmp_path, encoding):
    rows = [("CONF", 0., 0., 0.), ("TTHI", 4., 0., 0.), ("OPLT", 4., 3., 2.),
            ("CONF", 0., 0., 0.), ("RAID", 2., 0., 0.), ("RAID", 5., 0., 0.),
            ("MAXX", 5., 0., 0.), ("OPLT", 5., 4., 3.), ("OPGT", 3., 3., 7.),
            ("CONF", 0., 0., 0.), ("OPGT", 4., 5., 5.), ("OPLT", 6., 6., 11.)]
    references = {1: [1], 3: [2], 4: [2], 7: [5, 6], 8: [7], 9: [7],
                  10: [1], 11: [2], 12: [7]}
    path, description = snapshot(tmp_path, rows, references, encoding)
    result = export_operand_penalties(path, description)
    assert result["configuration_blocks"] == [dict(row=1, configuration=1),
                                              dict(row=4, configuration=2),
                                              dict(row=10, configuration=1)]
    assert result["native_residual_count"] == 5
    assert result["observation_rows"] == [2, 5, 6]
    assert result["observation_configurations"] == [1, 2, 2]
    assert [group["source_operand_row"] for group in result["groups"]] == [3, 8, 11, 12]
    last = result["groups"][-1]
    assert last["source_configuration"] == 1
    assert last["source_maximum_row"] == 7 and last["source_maximum_configuration"] == 2
    assert last["source_primitive_rows"] == [5, 6]
    assert last["source_primitive_configurations"] == [2, 2]
    assert [r["source_operand_row"] for r in result["retained_boundary_rows"]] == [9]
    assert "not a convex" in result["retained_boundary_rows"][0]["reason"]
    # The lower bound applies to the maximum, not to every constituent.
    # A minimum of 2 below target 3 causes no native penalty when max=5.
    assert rows[8][1] == rows[8][2] and min(rows[4][1], rows[5][1]) < rows[8][2]
    # Trial points change both the maximizing branch and hinge activity.
    # Config 1's final upper bound still uses config 2's saved global rows.
    for length, first, second in [(4., 2., 5.), (2., 7., 1.), (6., -2., -1.), (5., 4., 4.)]:
        observed = np.r_[np.zeros(5), length, first, second]
        modeled = []
        for group in result["groups"]:
            values = observed[group["feature_indices"]]
            modeled.append(group["residual_sign"] * group["coefficient"]
                           * max(0., *(group["residual_sign"] * (values-group["threshold"]))))
        expected = [np.sqrt(2/28)*max(length-3, 0), np.sqrt(3/28)*max(0, max(first, second)-4),
                    -np.sqrt(5/28)*max(5-length, 0), np.sqrt(11/28)*max(0, max(first, second)-6)]
        np.testing.assert_allclose(modeled, expected, atol=1e-14)


def test_implicit_prefix_is_not_guessed_as_configuration_one(tmp_path):
    rows = [("TTHI", 4., 0., 0.), ("OPLT", 4., 1., 1.), ("CONF", 0., 0., 0.),
            ("RAID", 3., 0., 0.), ("OPLT", 3., 2., 1.), ("OPLT", 4., 1., 1.)]
    path, description = snapshot(tmp_path, rows, {2: [1], 3: [2], 5: [4], 6: [1]})
    result = export_operand_penalties(path, description)
    assert [group["source_operand_row"] for group in result["groups"]] == [5]
    assert result["observation_rows"] == [4] and result["observation_configurations"] == [2]
    retained = {row["source_operand_row"]: row["reason"] for row in result["retained_boundary_rows"]}
    assert "boundary precedes" in retained[2]
    assert "referenced operand precedes" in retained[6]
    assert result["native_residual_count"] == 3


@pytest.mark.parametrize("parameters", [[0], [-1], [1.5], [np.nan], [np.inf], [1, 2]])
def test_nonstatic_or_extended_configuration_constructs_remain_native(tmp_path, parameters):
    rows = [("CONF", 0., 0., 0.), ("TTHI", 4., 0., 0.), ("OPLT", 4., 1., 1.)]
    path, description = snapshot(tmp_path, rows, {1: parameters, 3: [2]})
    result = export_operand_penalties(path, description)
    assert result["groups"] == result["observation_rows"] == []
    assert "fixed positive integer" in result["retained_boundary_rows"][0]["reason"]
    assert result["native_residual_count"] == 1


@pytest.mark.parametrize("kind", ["ENDX", "GOTO", "SKIS", "SKIN", "OOFF", "USYM",
                                  "IMSF", "PRIM", "SVIG", "WLEN", "CVIG", "FDMO", "FDRE"])
def test_conditional_flow_and_other_system_state_changes_are_not_static_conf(tmp_path, kind):
    rows = [("CONF", 0., 0., 0.), ("TTHI", 4., 0., 0.), ("OPLT", 4., 1., 1.),
            (kind, 0., 0., 0.)]
    path, description = snapshot(tmp_path, rows, {1: [1], 3: [2]})
    result = export_operand_penalties(path, description)
    assert result["groups"] == result["observation_rows"] == []
    assert kind in result["retained_boundary_rows"][0]["reason"]


@pytest.mark.parametrize("reference", [0, 2, 99, 1.5])
def test_invalid_or_forward_references_are_not_mapped(tmp_path, reference):
    path, description = snapshot(tmp_path, [("TTHI", 4., 0., 0.), ("OPLT", 4., 1., 1.)], {2: [reference]})
    result = export_operand_penalties(path, description)
    assert not result["groups"]
    assert "earlier operand" in result["retained_boundary_rows"][0]["reason"]


def test_export_and_api_must_match_zero_weight_values_even_when_merit_is_unchanged(tmp_path):
    rows = [("RAID", 2., 0., 0.), ("RAID", 4., 0., 0.), ("MAXX", 4., 0., 0.), ("OPLT", 4., 1., 1.)]
    path, description = snapshot(tmp_path, rows, {3: [1, 2], 4: [3]})
    stale = copy.deepcopy(description)
    stale["operands"][0]["value"] = 3.
    with pytest.raises(ValueError, match="Initial operand value differs"):
        export_operand_penalties(path, stale)


def test_inactive_boundary_does_not_hide_a_wrong_maximum_range(tmp_path):
    rows = [("RAID", 2., 0., 0.), ("RAID", 4., 0., 0.), ("MAXX", 3., 0., 0.), ("OPLT", 5., 5., 1.)]
    path, description = snapshot(tmp_path, rows, {3: [1, 2], 4: [3]})
    with pytest.raises(ValueError, match="MAXX value differs"):
        export_operand_penalties(path, description)


def test_export_rounding_and_near_zero_reevaluation_noise_are_not_a_changed_state(tmp_path):
    rows = [("REAY", .012345678901234, 0., 2.), ("RAID", 42.345678901234, 0., 0.),
            ("OPLT", 42.345678901234, 41., 1.), ("FCGT", 1.25e-6, 0., 0.),
            ("OPLT", 1., 1., 3.)]
    path, description = snapshot(tmp_path, rows, {3: [2], 5: [4]})
    lines = path.read_text().splitlines()
    # Independent API evaluation and curvature round trips can add a few
    # femtounits before the MF export rounds to 13 significant digits.
    for row, delta in [(1, 8e-15), (4, 3e-15)]:
        fields = lines[row].split()
        fields[-1] = format(float(fields[-1]) + delta, ".12E")
        lines[row] = " ".join(fields)
    path.write_text("\n".join(lines) + "\n")
    result = export_operand_penalties(path, description)
    assert len(result["groups"]) == 2
    assert result["initial_value_consistency"]["weighted_residual_difference_norm"] > 0
    assert result["initial_observations"] == [rows[1][1], rows[3][1]]


def test_small_changed_zero_weight_observation_is_rejected_despite_identical_merit(tmp_path):
    rows = [("TTHI", 2., 0., 1.), ("FCGT", 1e-7, 0., 0.), ("OPLT", 1., 1., 1.)]
    path, description = snapshot(tmp_path, rows, {3: [2]})
    changed = copy.deepcopy(description)
    changed["operands"][1]["value"] += 1e-10
    # The boundary remains satisfied, so all native objective rows and the
    # merit agree exactly. The raw observation must still fail validation.
    with pytest.raises(ValueError, match="Initial operand value differs at row 2"):
        export_operand_penalties(path, changed)


def test_nested_difference_dag_preserves_cross_config_values_and_maximum_switches(tmp_path):
    rows = [("CONF", 0., 0., 0.), ("DISG", 5., 0., 0.), ("DISG", 2., 0., 0.),
            ("DIFF", 3., 0., 0.), ("CONF", 0., 0., 0.), ("DISG", 4., 0., 0.),
            ("DIFF", -1., 0., 0.), ("DIFF", 5., 0., 0.), ("MAXX", 5., 0., 0.),
            ("OPLT", 5., 3., 4.), ("OPGT", 2., 2., 9.)]
    refs = {1: [1], 4: [2, 3], 5: [2], 7: [4, 6], 8: [6, 7],
            9: [7, 8], 10: [9], 11: [9]}
    path, description = snapshot(tmp_path, rows, refs)
    result = export_operand_penalties(path, description)
    assert result["observation_rows"] == [7, 8]
    assert result["observation_configurations"] == [2, 2]
    assert result["native_residual_count"] == 2
    assert [r["source_operand_row"] for r in result["retained_boundary_rows"]] == [11]
    group, = result["groups"]
    dependencies = {node["row"]: node for node in group["source_primitive_dependencies"]}
    assert dependencies[4] == dict(row=4, type="DIFF", configuration=1, references=[2, 3])
    assert dependencies[7] == dict(row=7, type="DIFF", configuration=2, references=[4, 6])
    assert dependencies[8]["references"] == [6, 7]
    # Observe the native DIFF rows, without reinterpreting config-1 leaves
    # under config 2. Both branch switches and an inactive tie are covered.
    for a, b, c in [(5., 2., 4.), (10., 1., 1.), (3., 1., 1.), (10., 1., 6.)]:
        first = a-b-c
        second = c-first
        observed = np.r_[np.zeros(2), first, second]
        modeled = group["coefficient"] * max(0., *(observed[group["feature_indices"]]-3.))
        expected = np.sqrt(4/13)*max(0., max(a-b-c, 2*c-a+b)-3.)
        assert modeled == pytest.approx(expected, abs=1e-14)


def test_difference_maximum_qp_can_cross_the_current_maximizing_branch(tmp_path):
    pytest.importorskip("osqp")
    from experiments.composite_step import HingePenalties
    # At x=1, differences are (x+1, 1-x). The unchanged native objective
    # is ((x+2)^2 + max(0, x+1, 1-x)^2)/4, minimized at x=-1/2.
    rows = [("DISG", 2., 0., 0.), ("DISG", 0., 0., 0.), ("DISG", 0., 0., 0.),
            ("DIFF", 2., 0., 0.), ("DIFF", 0., 0., 0.), ("MAXX", 2., 0., 0.),
            ("OPLT", 2., 0., 1.), ("REAY", 3., 0., 1.)]
    path, description = snapshot(tmp_path, rows, {4: [1, 2], 5: [2, 3], 6: [4, 5], 7: [6]})
    graph = export_operand_penalties(path, description)
    assert graph["observation_rows"] == [4, 5]
    penalties = HingePenalties(graph["groups"], range(2, 4))
    weight = np.sqrt(.5)
    residual = np.array([2*weight, 3*weight, 2., 0.])
    jacobian = np.array([[weight], [weight], [1.], [-1.]])
    step, _ = penalties.step(np.array([1.]), residual, jacobian, np.array([], dtype=int), np.ones(1), 0.)
    np.testing.assert_allclose(1.+step, [-.5], atol=1e-8)
    predicted = penalties.model(np.array([1.]), residual, jacobian, step)
    np.testing.assert_allclose(predicted[:2], [1.5*weight, 1.5*weight], atol=1e-8)
    assert 1-(1+step[0]) > 1+(1+step[0])  # the second primitive now maximizes


@pytest.mark.parametrize("parameters", [[1, 3], [1, 99], [1, 1.5], [0, 2],
                                         [1, 2, 1], [1, 2, np.nan]])
def test_malformed_difference_references_and_extra_parameters_remain_native(tmp_path, parameters):
    rows = [("DISG", 3., 0., 0.), ("DISG", 1., 0., 0.),
            ("DIFF", 2., 0., 0.), ("OPLT", 2., 1., 1.)]
    path, description = snapshot(tmp_path, rows, {3: parameters, 4: [3]})
    result = export_operand_penalties(path, description)
    assert result["groups"] == result["observation_rows"] == []
    assert "DIFF row 3 requires" in result["retained_boundary_rows"][0]["reason"]


def test_difference_of_a_native_hinge_is_not_declared_smooth(tmp_path):
    rows = [("TTHI", 2., 0., 0.), ("OPLT", 2., 1., 0.), ("DISG", 1., 0., 0.),
            ("DIFF", 1., 0., 0.), ("OPLT", 2., 2., 1.)]
    path, description = snapshot(tmp_path, rows, {2: [1], 4: [2, 3], 5: [4]})
    result = export_operand_penalties(path, description)
    assert result["groups"] == []
    assert "row 2 (OPLT) is not supported as smooth" in result["retained_boundary_rows"][0]["reason"]


def test_inactive_boundary_does_not_hide_inconsistent_difference_values(tmp_path):
    rows = [("DISG", 3., 0., 0.), ("DISG", 1., 0., 0.),
            ("DIFF", 4., 0., 0.), ("OPLT", 5., 5., 1.)]
    path, description = snapshot(tmp_path, rows, {3: [1, 2], 4: [3]})
    with pytest.raises(ValueError, match="DIFF value differs from its references at row 3"):
        export_operand_penalties(path, description)
