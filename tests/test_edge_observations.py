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
