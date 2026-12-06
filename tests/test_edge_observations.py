import numpy as np
import pytest

from experiments.observe_edge_thickness import edge_observation_groups
from test_operand_penalties import snapshot


def test_edge_modes_material_ranges_and_grouped_sum_are_preserved(tmp_path):
    # Air edges in Mode 1 are .7 and .8: the native lower-bound residual
    # contains their sum of deficits, not an independently squared pair.
    rows = [("MNEA", .5, 1., 4.), ("MXEG", 2.4, 2., 1.), ("MNET", .6, .6, 2.)]
    parameters = {1: [1, 3, 0, 1], 2: [1, 3, 0, 0], 3: [1, 3, 0, 1]}
    path, description = snapshot(tmp_path, rows, parameters)
    surfaces = [{"surface": 1, "material": ""}, {"surface": 2, "material": "glass"},
                {"surface": 3, "material": ""}]
    queries, groups = edge_observation_groups(path, description, surfaces, observation_offset=2)
    assert [(q["parameters"][0], q["parameters"][3]) for q in queries] == [(1, 1), (3, 1), (2, 0), (2, 1)]
    assert groups[0]["feature_indices"] == [5, 6]
    assert groups[1]["feature_indices"] == [7]
    assert groups[2]["feature_indices"] == [5, 8, 6]
    observed = np.r_[np.zeros(5), .7, .8, 2.4, 2.]
    actual = [g["residual_sign"] * g["coefficient"] * np.maximum(
        g["residual_sign"] * (observed[g["feature_indices"]]-g["threshold"]), 0.).sum() for g in groups]
    np.testing.assert_allclose(actual, [-.5*np.sqrt(4/7), .4*np.sqrt(1/7), 0.], atol=1e-15)
    assert all(g["aggregation"] == "sum" for g in groups)


@pytest.mark.parametrize("zone,mode", [(0.5, 1), (0, 2)])
def test_unsupported_edge_parameters_are_never_replaced_by_default_geometry(tmp_path, zone, mode):
    path, description = snapshot(tmp_path, [("MNEA", 1., 1., 1.)], {1: [1, 1, zone, mode]})
    with pytest.raises(NotImplementedError, match="Zone 0"):
        edge_observation_groups(path, description, [{"surface": 1, "material": ""}])


def test_configuration_edges_keep_producer_context_and_configuration_specific_materials(tmp_path):
    rows = [("CONF", 0., 0., 0.), ("MNEA", .5, 1., 4.),
            ("CONF", 0., 0., 0.), ("MNEA", 1., 1., 1.), ("MXEG", 2.4, 2., 2.),
            ("CONF", 0., 0., 0.), ("MNET", .1, .6, 3.)]
    parameters = {1: [2], 2: [1, 2, 0, 1], 3: [1], 4: [1, 2, 0, 1],
                  5: [1, 2, 0, 0], 6: [2], 7: [1, 2, 0, 1]}
    path, description = snapshot(tmp_path, rows, parameters)
    snapshots = {1: [{"surface": 1, "material": ""}, {"surface": 2, "material": "glass"}],
                 2: [{"surface": 1, "material": "glass"}, {"surface": 2, "material": ""}]}
    queries, groups = edge_observation_groups(path, description, configuration_surfaces=snapshots)
    assert [(q["configuration"], q["parameters"][0], q["parameters"][3]) for q in queries] == [
        (2, 2, 1), (1, 1, 1), (1, 2, 0), (2, 1, 1)]
    assert [g["source_configuration"] for g in groups] == [2, 1, 1, 2]
    observed = np.r_[np.zeros(4), .5, 1.2, 2.4, .2]
    modeled = [g["residual_sign"] * g["coefficient"] * np.maximum(
        g["residual_sign"] * (observed[g["feature_indices"]]-g["threshold"]), 0.).sum() for g in groups]
    np.testing.assert_allclose(modeled, [-.5*np.sqrt(.4), 0., .4*np.sqrt(.2), -.5*np.sqrt(.3)], atol=1e-15)


def test_configuration_edges_require_explicit_context_and_matching_surface_snapshot(tmp_path):
    surfaces = [{"surface": 1, "material": ""}]
    path, description = snapshot(tmp_path, [("MNEA", 1., 1., 1.)], {1: [1, 1, 0, 1]})
    with pytest.raises(NotImplementedError, match="preceding explicit CONF"):
        edge_observation_groups(path, description, configuration_surfaces={1: surfaces, 2: surfaces})
    path, description = snapshot(tmp_path, [("CONF", 0., 0., 0.), ("MNEA", 1., 1., 1.)],
                                 {1: [2], 2: [1, 1, 0, 1]})
    with pytest.raises(ValueError, match="configuration-tagged"):
        edge_observation_groups(path, description, surfaces)
    with pytest.raises(ValueError, match="Missing surface snapshot"):
        edge_observation_groups(path, description, configuration_surfaces={1: surfaces})


@pytest.mark.parametrize("kind", ["SKIS", "IMSF"])
def test_configuration_edges_reject_conditional_or_dynamic_state(tmp_path, kind):
    path, description = snapshot(tmp_path, [(kind, 0., 0., 0.), ("MNEA", 1., 1., 1.)],
                                 {2: [1, 1, 0, 1]})
    with pytest.raises(NotImplementedError, match="dynamic system state"):
        edge_observation_groups(path, description, [{"surface": 1, "material": ""}])
