import numpy as np
import pytest

from experiments.export_center_penalties import conic_bound_groups


def example(tmp_path, encoding):
    rows = [("COGT", 4, -2., 4., -2.), ("COLT", 4, 1., 9., 1.),
            ("COGT", 8, -1., 1., -3.)]
    operands, lines = [], ["VERS 1"]
    for i, (kind, surface, target, weight, value) in enumerate(rows, 1):
        operands.append(dict(row=i, type=kind, active=True, target=target,
                             weight=weight, value=value))
        lines.append(f"{kind} {surface} 0 0 0 0 0 0 0 {target} {weight} {value}")
    definition = tmp_path/"definition.mf"
    definition.write_text("\n".join(lines)+"\n", encoding=encoding)
    description = {"variables": [{"id": "unrelated", "value": .03},
                                  {"id": "conic", "value": -.5}],
                   "operands": operands, "merit": 2./np.sqrt(14.)}
    conics = [{"surface": 4, "value": -.5, "solve": "Variable", "variable": 1},
              {"surface": 8, "value": -3., "solve": "Fixed", "variable": None}]
    return definition, description, conics


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_conic_soft_bounds_cross_both_limits_and_retain_fixed_cost(tmp_path, encoding):
    definition, description, conics = example(tmp_path, encoding)
    groups = conic_bound_groups(definition, description, conics)
    for conic, expected in [(-4., [-4., 0., -2.]), (-.5, [0., 0., -2.]),
                            (3., [0., 6., -2.])]:
        # Deliberately change the unrelated coordinate too. It cannot enter
        # the conic penalty, while the fixed violated conic remains in cost.
        x = np.array([123., conic])
        actual = [g["residual_sign"]*g["coefficient"]*np.maximum(
            np.asarray(g["matrix"])@x+g["offset"], 0.).sum() for g in groups]
        np.testing.assert_allclose(actual, np.array(expected)/np.sqrt(14.), atol=1e-15)


def test_pickup_conic_is_not_silently_treated_as_a_constant(tmp_path):
    definition, description, conics = example(tmp_path, "utf-8")
    conics[1]["solve"] = "SurfacePickup"
    with pytest.raises(NotImplementedError, match="actual variable dependence"):
        conic_bound_groups(definition, description, conics)
