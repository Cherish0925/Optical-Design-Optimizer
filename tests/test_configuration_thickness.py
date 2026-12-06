import numpy as np
import pytest
from pathlib import Path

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


def test_preparation_resolves_native_owners_and_retains_unmodeled_rows(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'experiments'))
    from experiments.prepare_native_problems import affine_center_penalties
    path, description, surfaces = example(tmp_path, 'utf-16')
    configured = {'initial_configuration': 1, 'mce': [
        {'row_index': 0, 'type': 'THIC', 'parameters': [1, 0, 0], 'configurations': [
            {'configuration': 1, 'solve': 'Variable'}, {'configuration': 2, 'solve': 'Variable'}]}],
        'configurations': [
            {'configuration': c, 'surfaces': [{}]+[
                {'surface': row['surface'], 'material': row['material'], 'thickness': row['thickness'],
                 'thickness_solve': 'Fixed' if row['surface'] == 1 else row['solve']}
                for row in surfaces[c]]+[{}]} for c in (1, 2)]}
    configured['configurations'][1]['surfaces'][3]['thickness_solve'] = 'SurfacePickup'
    definition = affine_center_penalties(path, description, configured)
    assert [g['source_operand_row'] for g in definition['groups']] == [2, 3, 6]
    assert definition['native_residual_rows'] == [5]
    assert definition['retained_native'][0]['source_operand_row'] == 5
    for x in ([.4, 1.2, 2.5], [1.3, .2, 1.5], [.1, .3, 4.]):
        modeled = [g['residual_sign']*g['coefficient']*np.maximum(
            np.asarray(g['matrix'])@x+g['offset'], 0.).sum() for g in definition['groups']]
        expected = [-(max(1-x[0], 0)+.2), 2*max(x[2]-2, 0), 4*max(x[2]-2, 0)]
        np.testing.assert_allclose(modeled, np.asarray(expected)/np.sqrt(30), atol=1e-15)
