"""Compare original RWCE operands with native wizard OPDX groups on a second system.

This is a Windows research measurement, not an evaluator replacement.  The
original merit editor stays on the primary system throughout the experiment.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def rows(editor):
    result = []
    for index in range(1, int(editor.NumberOfOperands) + 1):
        row = editor.GetOperandAt(index)
        parameters = []
        for column in range(2, 10):
            cell = row.GetCellAt(column)
            parameters.append((int(cell.IntegerValue) if column < 4 else float(cell.DoubleValue))
                              if cell.IsActive else 0)
        result.append({'row': index, 'type': str(row.Type), 'parameters': parameters,
                       'target': float(row.Target) if row.TargetCell.IsActive else None,
                       'weight': float(row.Weight) if row.WeightCell.IsActive else None})
    return result


def groups(definition, kind, initial_configuration):
    current = initial_configuration
    grouped = defaultdict(list)
    for row in definition:
        if row['type'] == 'CONF':
            current = int(row['parameters'][0])
        elif row['type'] == kind and row['weight']:
            p = row['parameters']
            grouped[(current, int(p[1]), float(p[2]), float(p[3]))].append(row)
    return grouped


def complete_trailing_template(editor, api, definition, initial_configuration):
    """Restore only a strict truncated suffix of an existing native template.

    This diagnostic uses another configuration's identical field/wavelength
    quadrature.  It neither infers weights from merit values nor changes the
    sampling rule.  The original RWCE comparison still decides equivalence.
    """
    grouped = groups(definition, 'OPDX', initial_configuration)
    last = definition[-1]['row']
    key, tail = next((k, v) for k, v in grouped.items() if v[-1]['row'] == last)
    templates = [v for k, v in grouped.items() if k[1:] == key[1:]]
    full = max(templates, key=len)
    signature = lambda row: (row['parameters'], row['target'], row['weight'])
    if [signature(r) for r in tail] != [signature(r) for r in full[:len(tail)]]:
        raise ValueError('The last group is not a strict prefix of a native quadrature template')
    added = []
    for source in full[len(tail):]:
        row = editor.AddOperand()
        row.ChangeType(api.Editors.MFE.MeritOperandType.OPDX)
        for column, value in enumerate(source['parameters'], 2):
            cell = row.GetCellAt(column)
            if not cell.IsActive:
                continue
            if column < 4:
                cell.IntegerValue = int(value)
            else:
                cell.DoubleValue = float(value)
        row.Target = source['target']
        row.Weight = source['weight']
        added.append(source)
    return {'key': list(key), 'copied_native_template_rows': added,
            'before': len(tail), 'after': len(full)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lens', type=Path, required=True)
    parser.add_argument('--points', type=Path, required=True,
                        help='JSON list of named original-variable vectors')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--install-dir', type=Path)
    parser.add_argument('--net-helper', type=Path)
    parser.add_argument('--complete-trailing-template', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'starting', 'source': str(args.lens), 'points': []}

    def save():
        temporary = args.output/'result.tmp'
        temporary.write_text(json.dumps(state, indent=2)+'\n')
        temporary.replace(args.output/'result.json')

    backend = None
    started = perf_counter()
    try:
        backend = ZOSAPIBackend(args.install_dir, args.net_helper)
        original_directory = args.output/'original'
        original_directory.mkdir()
        state['opened'] = backend.open(args.lens, original_directory)
        native = backend.system
        original_definition = rows(native.MFE)
        initial_configuration = int(native.MCE.CurrentConfiguration)
        original_groups = groups(original_definition, 'RWCE', initial_configuration)
        if not original_groups:
            raise ValueError('No active RWCE groups in the original definition')
        ring_counts = {int(r['parameters'][0]) for v in original_groups.values() for r in v}
        if len(ring_counts) != 1:
            raise NotImplementedError('This measurement requires one common native RWCE ring count')
        if any(r['target'] != 0 or r['weight'] <= 0 for v in original_groups.values() for r in v):
            raise NotImplementedError('Direct squared-norm comparison requires positive-weight, zero-target RWCE')
        if any(key[1] == 0 for key in original_groups):
            raise NotImplementedError('Polychromatic group expansion needs a separately verified wavelength convention')
        auxiliary = copy.copy(backend)
        auxiliary.trace = None
        auxiliary.system = backend.application.CreateNewSystem(backend.api.SystemType.Sequential)
        auxiliary.system.LoadFile(str(backend.initial), False)
        auxiliary.variables = auxiliary._discover_variables()
        assert [v.identifier for v in auxiliary.variables] == [v.identifier for v in backend.variables]
        mfe = auxiliary.system.MFE
        # Keep one blank row while replacing the copied merit definition.
        if int(mfe.NumberOfOperands) > 1:
            mfe.RemoveOperandsAt(2, int(mfe.NumberOfOperands) - 1)
        mfe.GetOperandAt(1).ChangeType(backend.api.Editors.MFE.MeritOperandType.BLNK)
        state['wizard_initial_operand_count'] = int(mfe.NumberOfOperands)
        wizard = mfe.SEQOptimizationWizard2
        wizard.ResetSettings()
        state['wizard_default_start_at'] = wizard.StartAt
        wizard.Criterion = backend.api.Wizards.CriterionTypes.Wavefront
        wizard.Type = backend.api.Wizards.OptimizationTypes.RMS
        wizard.Reference = backend.api.Wizards.ReferenceTypes.Centroid
        wizard.UseGaussianQuadrature = True
        wizard.Rings = next(iter(ring_counts))
        wizard.Arms = backend.api.Wizards.PupilArmsCount.Arms_6
        wizard.Obscuration = 0.
        wizard.UseAllFields = True
        wizard.UseAllConfigurations = True
        wizard.AssumeAxialSymmetry = True
        wizard.IgnoreLateralColor = False
        wizard.DeleteVignetted = False
        wizard.UseGlassBoundaryValues = False
        wizard.UseAirBoundaryValues = False
        wizard.UseMaximumDistortion = False
        wizard.AddFavoriteOperands = False
        wizard.OverallWeight = 1.
        # Keep the API's default insertion index (0), rather than the GUI's
        # displayed first-row number (1).
        wizard.Apply()
        state['wizard_generated_operand_count'] = int(mfe.NumberOfOperands)
        try:
            extra = mfe.GetOperandAt(int(mfe.NumberOfOperands) + 1)
            state['beyond_last_operand'] = None if extra is None else str(extra.Type)
        except Exception as error:
            state['beyond_last_operand'] = str(error)
        float(mfe.CalculateMeritFunction())
        mfe.SaveMeritFunction(str(args.output/'wizard-unmodified.mf'))
        expanded_definition = rows(mfe)
        if args.complete_trailing_template:
            state['trailing_template_completion'] = complete_trailing_template(
                mfe, backend.api, expanded_definition, initial_configuration)
            expanded_definition = rows(mfe)
        mfe.SaveMeritFunction(str(args.output/'wizard.mf'))
        expanded_groups = groups(expanded_definition, 'OPDX', initial_configuration)
        state.update(original_definition=original_definition,
                     expanded_definition=expanded_definition,
                     settings={'rings':wizard.Rings,'arms':6,'obscuration':0.,
                               'criterion':'Wavefront','reference':'Centroid',
                               'axial_symmetry':True,'all_fields':True,'all_configurations':True,
                               'start_at':wizard.StartAt},
                     original_group_keys=[list(k) for k in original_groups],
                     expanded_group_keys=[list(k) for k in expanded_groups])
        save()
        missing = set(original_groups)-set(expanded_groups)
        if missing:
            raise ValueError(f'Wizard does not expose matching native groups: {missing}')
        total_weight = sum(abs(r['weight']) for r in original_definition if r['weight'])
        for point in json.loads(args.points.read_text()):
            begin = perf_counter()
            x = np.asarray(point['x'], dtype=float)
            backend._apply(x)
            merit, residual, _ = backend._calculate('api')
            actual = backend._x()
            auxiliary._apply(actual)
            expanded_merit = float(mfe.CalculateMeritFunction())
            comparison = {'name': point['name'], 'x':actual, 'native_mf':merit,
                          'native_residuals':np.asarray(residual).tolist(),
                          'wizard_mf':expanded_merit,'groups':[]}
            original_rwce_squared = expanded_rwce_squared = 0.
            for key, native_rows in original_groups.items():
                component_rows = expanded_groups[key]
                weights = np.array([row['weight'] for row in component_rows])
                if np.any(weights <= 0) or any(row['target'] != 0 for row in component_rows):
                    raise ValueError('The wizard group is not a positive weighted squared norm')
                values = np.array([float(mfe.GetOperandAt(row['row']).Value) for row in component_rows])
                q = np.sqrt(weights/weights.sum())*values
                expanded_square = float(q@q)
                for row in native_rows:
                    rms = float(native.MFE.GetOperandAt(row['row']).Value)
                    original_rwce_squared += row['weight']*rms*rms/total_weight
                    expanded_rwce_squared += row['weight']*expanded_square/total_weight
                    comparison['groups'].append({'key':list(key),'original_row':row['row'],
                        'native_rwce':rms,'expanded_squared':expanded_square,
                        'absolute_squared_error':expanded_square-rms*rms,
                        'relative_squared_error':(expanded_square-rms*rms)/max(rms*rms,1e-300),
                        'weight_sum':float(weights.sum()),'q':q.tolist()})
            comparison.update(original_rwce_squared=original_rwce_squared,
                expanded_rwce_squared=expanded_rwce_squared,
                reconstructed_native_mf=float(np.sqrt(merit*merit-original_rwce_squared+expanded_rwce_squared)),
                seconds=perf_counter()-begin)
            state['points'].append(comparison)
            save()
        assert rows(native.MFE) == original_definition, 'Original merit definition changed'
        state.update(status='finished',original_merit_definition_unchanged=True)
    except Exception:
        state.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        if backend is not None:backend.close()
        state['wall_seconds']=perf_counter()-started
        save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
