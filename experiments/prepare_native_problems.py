"""Prepare copied sequential optical problems through the installed ZOS-API.

Run on Windows. Existing problems retain their merit and variables. The explicit
``spot_focal`` profile builds a new problem with normalized RMS spot and focal
length terms; it never claims to reproduce another ray tracer's residuals.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import traceback

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def geometry(system):
    result = []
    for number in range(int(system.LDE.NumberOfSurfaces)):
        surface = system.LDE.GetSurfaceAt(number)
        radius = float(surface.Radius)
        entry = {
            'surface': number, 'type': str(surface.Type), 'material': str(surface.Material),
            'radius': finite(radius), 'curvature': 0. if math.isinf(radius) else 1./radius,
            'thickness': finite(surface.Thickness), 'semi_diameter': finite(surface.SemiDiameter),
            'conic': finite(surface.Conic), 'radius_solve': str(surface.RadiusCell.Solve),
            'thickness_solve': str(surface.ThicknessCell.Solve),
        }
        if entry['type'] == 'Binary3':
            entry['phase_zones'] = {
                'boundary_radius': finite(surface.GetCellAt(14).DoubleValue),
                'outer_normalization_radius': finite(surface.GetCellAt(15).DoubleValue),
                'inner_diffraction_order': finite(surface.GetCellAt(16).DoubleValue),
                'outer_diffraction_order': finite(surface.GetCellAt(17).DoubleValue),
                'break_at_boundary': int(surface.GetCellAt(19).IntegerValue),
            }
        result.append(entry)
    return result


def configured_geometry(backend):
    """Read actual configuration ownership and aperture geometry, then restore it."""
    system = backend.system
    mce = system.MCE
    original = int(mce.CurrentConfiguration)
    owners = []
    def cell_description(cell, configuration):
        numeric = cell.IsActive and str(cell.DataType) == 'Double'
        return {'configuration': configuration,
                'value': finite(cell.DoubleValue) if numeric else None,
                'active': bool(cell.IsActive), 'data_type': str(cell.DataType),
                'solve': str(cell.Solve)}
    for number in range(int(mce.NumberOfRows)):
        row = mce.GetOperandAt(number+1)
        owners.append({'row_index': number, 'type': str(row.Type),
                       'parameters': [int(getattr(row, f'Param{k}')) for k in (1, 2, 3)],
                       'configurations': [cell_description(row.GetOperandCell(c), c)
                           for c in range(1, int(mce.NumberOfConfigurations)+1)]})
    snapshots = []
    try:
        for configuration in range(1, int(mce.NumberOfConfigurations)+1):
            mce.SetCurrentConfiguration(configuration)
            status = system.UpdateStatus()
            snapshots.append({'configuration': configuration,
                              'native_status': str(status) if status else None,
                              'system_aperture': {
                                  'type': str(system.SystemData.Aperture.ApertureType),
                                  'value': finite(system.SystemData.Aperture.ApertureValue)},
                              'surfaces': geometry(system)})
    finally:
        mce.SetCurrentConfiguration(original)
    return {'initial_configuration': original, 'mce': owners, 'configurations': snapshots}


def physical_scales(variables, surfaces, configured=None):
    """A unit-consistent edge sag/spacing scale for supported native columns."""
    scales = []
    for variable in variables:
        parts = variable['id'].split(':')
        if len(parts) != 3:
            raise NotImplementedError('Supply physical scales for '+variable['id'])
        if parts[0] == 'MCE' and configured is not None:
            owner = configured['mce'][int(parts[1])]
            snapshot = next(c for c in configured['configurations']
                            if c['configuration'] == int(parts[2]))
            if owner['type'] == 'THIC':
                aperture = snapshot['surfaces'][owner['parameters'][0]]['semi_diameter']
            elif owner['type'] == 'APER':
                system_aperture = snapshot['system_aperture']
                if system_aperture['type'] not in {'EntrancePupilDiameter', 'FloatByStopSize'}:
                    raise NotImplementedError('Supply physical scales for '+variable['id'])
                aperture = system_aperture['value']
            else:
                raise NotImplementedError('Supply physical scales for '+variable['id'])
            if aperture is None or not math.isfinite(aperture) or aperture <= 0:
                raise ValueError('A positive initial aperture is required for '+variable['id'])
            scales.append(aperture)
            continue
        if parts[0] != 'LDE':
            raise NotImplementedError('Supply physical scales for '+variable['id'])
        surface, column = surfaces[int(parts[1])], int(parts[2])
        apertures = ([c['surfaces'][int(parts[1])]['semi_diameter']
                      for c in configured['configurations']] if configured is not None
                     else [surface['semi_diameter']])
        aperture = max(apertures) if all(a is not None for a in apertures) else None
        if aperture is None or aperture <= 0:
            raise ValueError('A positive initial aperture is required for '+variable['id'])
        if variable['coordinate'] == 'curvature':
            scale = 1./aperture
        elif column == 3:
            scale = aperture
        elif column == 9:
            scale = 1.
        elif surface['type'] == 'EvenAspheric' and column >= 12:
            power = 2*(column-11)
            scale = aperture**(1-power)
        elif surface['type'] == 'Binary3':
            # R2 and both zone radii are lengths; k2 is dimensionless.
            # Polynomial groups are alpha1,beta1,alpha2,beta2. Alpha multiplies
            # r**(2k); beta is phase in normalized radius, independent of length units.
            if column in {12, 14, 15}:
                scale = aperture
            elif column == 13:
                scale = 1.
            elif column >= 25:
                power = 2*((column-25)//4+1)
                scale = aperture**(1-power) if (column-25) % 2 == 0 else 1.
            else:
                raise NotImplementedError('Supply physical scales for '+variable['id'])
        else:
            raise NotImplementedError('Supply physical scales for '+variable['id'])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError('Nonfinite physical scale for '+variable['id'])
        scales.append(scale)
    return scales


def affine_center_penalties(definition, description, configured):
    """Resolve native thickness ownership and reuse the aggregate hinge exporter."""
    from export_center_penalties import center_bound_groups
    from export_operand_penalties import configuration_context

    raw = definition.read_bytes()
    encoding = 'utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    fields = [line.split() for line in raw.decode(encoding).splitlines()[1:]]
    labels, _, context_error = configuration_context(description['operands'], fields)
    variable_ids = [v['id'] for v in description['variables']]
    result = {'variable_ids': variable_ids, 'groups': [], 'retained_native': [],
              'scope': 'affine center-thickness aggregates from original native geometry'}
    if context_error:
        result['retained_native'].append({'reason': context_error})
        return result
    labels = [configured['initial_configuration'] if c is None else c for c in labels]
    indices = {name: i for i, name in enumerate(variable_ids)}
    surfaces = {}
    for snapshot in configured['configurations']:
        configuration = snapshot['configuration']
        rows = []
        for surface in snapshot['surfaces'][1:-1]:
            number = surface['surface']
            owners = [row for row in configured['mce']
                      if row['type'] == 'THIC' and row['parameters'][0] == number]
            solve = surface['thickness_solve']
            variable = indices.get(f'LDE:{number}:3')
            if len(owners) == 1:
                owner = owners[0]
                cell = next(c for c in owner['configurations']
                            if c['configuration'] == configuration)
                solve = cell['solve']
                variable = indices.get(f'MCE:{owner["row_index"]}:{configuration}')
            elif len(owners) > 1:
                solve, variable = 'MultipleConfigurationOwners', None
            rows.append({'surface': number, 'material': surface['material'],
                         'thickness': surface['thickness'], 'solve': solve, 'variable': variable})
        surfaces[configuration] = rows
    result['groups'] = center_bound_groups(definition, description, surfaces, labels,
                                           retained=result['retained_native'])
    modeled = {g['source_operand_row'] for g in result['groups']}
    result['native_residual_rows'] = [row['row'] for row in description['operands']
                                    if row['active'] and row['weight'] != 0 and row['row'] not in modeled]
    return result


def spot_focal(backend):
    system, api = backend.system, backend.api
    if int(system.MCE.NumberOfConfigurations) != 1:
        raise NotImplementedError('This explicit profile defines one fixed focal target for one configuration')
    wavelengths = system.SystemData.Wavelengths
    primary = next(i for i in range(1, int(wavelengths.NumberOfWavelengths)+1)
                   if wavelengths.GetWavelength(i).IsPrimary)
    kind = api.Editors.MFE.MeritOperandType.EFFL
    focal = float(system.MFE.GetOperandValue(kind, primary, 0, 0., 0., 0., 0., 0., 0.))
    if not math.isfinite(focal) or focal == 0:
        raise ValueError('A finite nonzero nominal effective focal length is required')
    mfe = system.MFE
    mfe.RemoveOperandsAt(1, int(mfe.NumberOfOperands))
    wizard = mfe.SEQOptimizationWizard2
    wizard.ResetSettings()
    wizard.Criterion = api.Wizards.CriterionTypes.Spot
    wizard.Type = api.Wizards.OptimizationTypes.RMS
    wizard.Reference = api.Wizards.ReferenceTypes.Centroid
    wizard.UseGaussianQuadrature = True
    wizard.Rings = 3
    wizard.Arms = api.Wizards.PupilArmsCount.Arms_6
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
    wizard.StartAt = 1
    wizard.Apply()
    for index in range(1, int(mfe.NumberOfOperands)+1):
        row = mfe.GetOperandAt(index)
        if row.WeightCell.IsActive and float(row.Weight) != 0:
            row.Weight = float(row.Weight)/focal**2
    operand = mfe.AddOperand()
    operand.ChangeType(kind)
    operand.GetCellAt(2).IntegerValue = primary
    operand.Target = focal
    operand.Weight = 1./focal**2
    return {'profile': 'spot_focal', 'nominal_focal': focal,
            'length_scale': abs(focal), 'focal_wavelength': primary,
            'criterion': 'RMS spot', 'reference': 'native wizard centroid',
            'rings': 3, 'arms': 6, 'pupil_sampling': 'native Gaussian quadrature',
            'obscuration': 0., 'ignore_lateral_color': False, 'delete_vignetted': False,
            'all_fields': True, 'all_configurations': True, 'axial_symmetry': True,
            'boundary_terms_added': False,
            'meaning': 'Native spot terms and focal error both use the fixed nominal absolute focal length. Native MF also divides by the sum of active absolute weights. No equality with another engine is assumed.'}


def prepare(backend, task, folder):
    source = Path(task['source']).resolve(strict=True)
    folder.mkdir()
    copied = folder/('source'+source.suffix.lower())
    shutil.copyfile(source, copied)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    backend.system.LoadFile(str(copied), False)
    system = backend.system
    if str(system.Mode) != 'Sequential':
        raise NotImplementedError('This preparation command reads sequential examples')
    backend.variables = backend._discover_variables()
    original_variables = [v.describe() for v in backend.variables]
    system.MFE.SaveMeritFunction(str(folder/'original.mf'))
    original = {'variables': original_variables, 'geometry': geometry(system)}
    save(folder/'original.json', original)
    profile = task.get('profile', 'existing')
    if profile == 'spot_focal':
        definition = spot_focal(backend)
    elif profile == 'existing':
        definition = {'profile': 'existing', 'meaning': 'Original merit and variables retained'}
    else:
        raise ValueError('Unknown optical problem profile: '+profile)
    backend.variables = backend._discover_variables()
    variables = [v.describe() for v in backend.variables]
    if variables != original_variables:
        raise ValueError('Problem preparation changed the original variable definition')
    backend.expected_merit = None
    backend._merit_rows = None
    backend.directory = folder
    description = backend.describe()
    state = geometry(system)
    configured = configured_geometry(backend)
    save(folder/'configured-geometry.json', configured)
    save(folder/'geometry.json', state)
    save(folder/'problem.json', description)
    scales = task.get('physical_scales') or physical_scales(variables, state, configured)
    if len(scales) != len(variables) or not all(math.isfinite(s) and s>0 for s in scales):
        raise ValueError('Physical scales must match the original variables')
    save(folder/'physical-scales.json', scales)
    system.MFE.SaveMeritFunction(str(folder/'initial.mf'))
    penalties = affine_center_penalties(folder/'initial.mf', description, configured)
    save(folder/'center-penalties.json', penalties)
    lens = folder/'initial.zos'
    system.SaveAs(str(lens))
    wavelengths = system.SystemData.Wavelengths
    fields = system.SystemData.Fields
    definition['wavelengths'] = [
        {'micrometers': float(wavelengths.GetWavelength(i).Wavelength),
         'weight': float(wavelengths.GetWavelength(i).Weight),
         'primary': bool(wavelengths.GetWavelength(i).IsPrimary)}
        for i in range(1, int(wavelengths.NumberOfWavelengths)+1)]
    definition['fields'] = [
        {'x': float(fields.GetField(i).X), 'y': float(fields.GetField(i).Y),
         'weight': float(fields.GetField(i).Weight)}
        for i in range(1, int(fields.NumberOfFields)+1)]
    definition['field_type'] = str(fields.GetFieldType())
    definition['native_active_weight_sum'] = sum(abs(o['weight']) for o in description['operands']
                                                  if o['active'] and o['weight'] != 0)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Installed source changed during preparation')
    result = {**task, 'stage': 'finished', 'source_sha256': digest,
              'lens': str(lens), 'variable_count': len(variables),
              'residual_count': description['n_residuals'], 'initial_native_mf': description['merit'],
              'negative_weight_rows': description['lagrangian_operand_rows'],
              'physical_scales': str(folder/'physical-scales.json'),
              'center_penalties': str(folder/'center-penalties.json'),
              'affine_center_group_count': len(penalties['groups']),
              'problem': str(folder/'problem.json'), 'definition': definition,
              'surface_types': dict(Counter(s['type'] for s in state)), 'source_unchanged': True}
    save(folder/'task.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--install-dir', type=Path)
    parser.add_argument('--net-helper', type=Path)
    args = parser.parse_args()
    tasks = json.loads(args.manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'stage': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(), 'tasks': []}
    backend = None
    try:
        backend = ZOSAPIBackend(args.install_dir, args.net_helper)
        result['engine'] = backend.info()
        for task in tasks:
            name = task['id']
            if Path(name).name != name or name in {'', '.', '..'}:
                raise ValueError('Task id must be one directory name')
            try:
                record = prepare(backend, task, args.output/name)
            except Exception:
                record = {**task, 'stage': 'failed', 'error': traceback.format_exc()}
            result['tasks'].append(record)
            save(args.output/'result.json', result)
        result['stage'] = 'finished'
    finally:
        if backend is not None:
            backend.close()
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        save(args.output/'result.json', result)


if __name__ == '__main__':
    main()
