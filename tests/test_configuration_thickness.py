import numpy as np
import pytest

from experiments.export_center_penalties import center_bound_groups


def example(tmp_path, encoding):
    rows = [('CONF', 1, 0, 0., 0., 0.),
            ('MNCA', 1, 3, 1., 1., .2), ('MXCG', 1, 3, 2., 4., 2.5),
            ('CONF', 2, 0, 0., 0., 0.),
            ('MNCA', 1, 3, 1., 9., .8), ('MXCG', 1, 3, 2., 16., 2.5)]
    lines, operands = ['VERS 1'], []
    for index, (kind, first, last, target, weight, value) in enumerate(rows, 1):
        operands.append(dict(row=index, type=kind, active=kind!='CONF',
                             target=target, weight=weight, value=value))
        lines.append(f'{kind} {first} {last} 0 0 0 0 0 0 {target} {weight} {value}')
    path = tmp_path/'definition.mf'
    path.write_text('\n'.join(lines)+'\n', encoding=encoding)
    variables = [dict(id='MCE:0:1', value=.4), dict(id='MCE:0:2', value=1.2),
                 dict(id='LDE:2:3', value=2.5)]
    description = dict(variables=variables, operands=operands)
    surfaces = {c: [dict(surface=1, material='', thickness=variables[c-1]['value'],
                        solve='Variable', variable=c-1),
                    dict(surface=2, material='glass', thickness=2.5,
                         solve='Variable', variable=2),
                    dict(surface=3, material='', thickness=.8,
                         solve='Fixed', variable=None)] for c in (1, 2)}
    return path, description, surfaces


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-16'])
def test_configurations_keep_independent_gaps_and_shared_glass_with_grouped_cost(tmp_path, encoding):
    path, description, surfaces = example(tmp_path, encoding)
    groups = center_bound_groups(path, description, surfaces, [1, 1, 1, 2, 2, 2])
    assert [g['source_configuration'] for g in groups] == [1, 1, 2, 2]
    for x in ([.4, 1.2, 2.5], [1.3, .2, 1.5], [.1, .3, 4.]):
        actual = [g['residual_sign']*g['coefficient']*np.maximum(
            np.asarray(g['matrix'])@x+g['offset'], 0.).sum() for g in groups]
        expected = [-(max(1-x[0], 0)+.2), 2*max(x[2]-2, 0),
                    -3*(max(1-x[1], 0)+.2), 4*max(x[2]-2, 0)]
        np.testing.assert_allclose(actual, np.asarray(expected)/np.sqrt(30), atol=1e-15)
        # The two air violations are summed before squaring. Shared glass
        # changes both configurations, while each MCE gap changes only one.
        assert np.asarray(groups[0]['matrix'])[0, 1] == 0
        assert np.asarray(groups[2]['matrix'])[0, 0] == 0


def test_unresolved_pickup_is_not_exported_as_a_fixed_gap(tmp_path):
    path, description, surfaces = example(tmp_path, 'utf-8')
    surfaces[2][2]['solve'] = 'SurfacePickup'
    with pytest.raises(NotImplementedError, match='actual variable dependence'):
        center_bound_groups(path, description, surfaces, [1, 1, 1, 2, 2, 2])
