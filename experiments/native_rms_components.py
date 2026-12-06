"""Optional exact native RWCE components on a separate copied optical system.

Only positive-weight, zero-target, monochromatic RWCE groups with a complete
matching native Gaussian template are expanded.  The primary system retains
its original merit editor for scalar evaluation, reference DLS, and saving.
"""
from __future__ import annotations

import copy
import json
import math
from time import perf_counter

import numpy as np

from optical_design_optimizer.problem import EvaluationFailure
from inspect_native_rms_decomposition import groups, rows


def require_objective_equivalence(native_merit, pairs):
    """Bound total squared-cost error at the native evaluator's precision.

    A relative test on each tiny RMS is ill conditioned.  Sum absolute group
    cost differences in units of the complete original objective instead, so
    opposite group errors cannot cancel.  The existing native residual-norm
    contract uses rtol=1e-8; 2*rtol-rtol**2 bounds both sides of that norm test.
    Uniform residual-unit changes cancel before any squares are formed.
    """
    if native_merit == 0.:
        discrepancy = 0. if all(original==0. and not np.any(component)
                                 for original,component in pairs) else math.inf
    else:
        discrepancy = math.fsum(abs(float((component/native_merit)@(component/native_merit))
                                    -(original/native_merit)**2)
                                for original,component in pairs)
    relative_norm_tolerance = 1e-8
    if not math.isfinite(discrepancy) or discrepancy > 2*relative_norm_tolerance-relative_norm_tolerance**2:
        raise EvaluationFailure(f'Native component squared-cost discrepancy {discrepancy:.17g} exceeds the original objective precision')
    return discrepancy


def configure_wizard(backend):
    editor = backend.system.MFE
    if int(editor.NumberOfOperands) > 1:
        editor.RemoveOperandsAt(2, int(editor.NumberOfOperands)-1)
    editor.GetOperandAt(1).ChangeType(backend.api.Editors.MFE.MeritOperandType.BLNK)
    wizard = editor.SEQOptimizationWizard2
    wizard.ResetSettings()
    wizard.Criterion = backend.api.Wizards.CriterionTypes.Wavefront
    wizard.Type = backend.api.Wizards.OptimizationTypes.RMS
    wizard.Reference = backend.api.Wizards.ReferenceTypes.Centroid
    wizard.UseGaussianQuadrature = True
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
    return wizard


def append_operand(editor, api, kind, parameters, target=None, weight=None):
    operand = editor.AddOperand()
    operand.ChangeType(getattr(api.Editors.MFE.MeritOperandType, kind))
    for column, value in enumerate(parameters, 2):
        cell = operand.GetCellAt(column)
        if not cell.IsActive:
            continue
        if column < 4:
            cell.IntegerValue = int(value)
        else:
            cell.DoubleValue = float(value)
    if target is not None:
        operand.Target = target
    if weight is not None:
        operand.Weight = weight
    return int(editor.NumberOfOperands)


class NativeRWCEComponents:
    def __init__(self, primary, native_description):
        definition = rows(primary.system.MFE)
        self.original_definition = definition
        self.native_description = copy.deepcopy(native_description)
        configuration = int(primary.system.MCE.CurrentConfiguration)
        original_groups = groups(definition, 'RWCE', configuration)
        if not original_groups:
            raise ValueError('No active original RWCE groups')
        if any(r['target'] != 0 or r['weight'] <= 0
               for group in original_groups.values() for r in group):
            raise NotImplementedError('RWCE expansion currently requires positive weights and zero targets')
        if any(key[1] == 0 for key in original_groups):
            raise NotImplementedError('Polychromatic RWCE has not been validated')
        rings = {int(r['parameters'][0]) for group in original_groups.values() for r in group}
        if len(rings) != 1:
            raise NotImplementedError('This candidate requires one common Gaussian ring count')
        ring_count = rings.pop()
        auxiliary = copy.copy(primary)
        auxiliary.trace = None
        auxiliary.directory = primary.directory/'rwce-components'
        auxiliary.directory.mkdir()
        auxiliary.system = primary.application.CreateNewSystem(primary.api.SystemType.Sequential)
        auxiliary.system.LoadFile(str(primary.initial), False)
        auxiliary.variables = auxiliary._discover_variables()
        if [v.identifier for v in auxiliary.variables] != [v.identifier for v in primary.variables]:
            raise ValueError('Shadow system variable map differs from the original')
        wizard = configure_wizard(auxiliary)
        wizard.Rings = ring_count
        wizard.Apply()
        generated = rows(auxiliary.system.MFE)
        (auxiliary.directory/'wizard-definition.json').write_text(json.dumps(generated, indent=2)+'\n')
        generated_groups = groups(generated, 'OPDX', configuration)
        templates = {}
        for key in original_groups:
            candidates = [v for k, v in generated_groups.items() if k[1:] == key[1:]]
            if not candidates:
                raise NotImplementedError(f'No native wizard template for original field/wavelength {key[1:]}')
            expected = ring_count * (1 if key[2:] == (0., 0.) else 3)
            complete = [v for v in candidates if len(v) == expected]
            if not complete:
                raise NotImplementedError(f'No complete native Gaussian template for {key[1:]}')
            signature = lambda v: [(r['parameters'], r['target'], r['weight']) for r in v]
            template = complete[0]
            if any(signature(v) != signature(template[:len(v)]) for v in candidates):
                raise NotImplementedError('Native quadrature differs across configurations')
            templates[key] = template
        editor = auxiliary.system.MFE
        editor.RemoveOperandsAt(1, int(editor.NumberOfOperands))
        self.components = []
        active = [r for r in native_description['operands'] if r['active'] and r['weight'] != 0]
        positions = {r['row']: i for i, r in enumerate(active)}
        total_weight = sum(abs(r['weight']) for r in active)
        for key, originals in original_groups.items():
            append_operand(editor, primary.api, 'CONF', [key[0]])
            template = templates[key]
            component_rows = [append_operand(editor, primary.api, 'OPDX', r['parameters'], 0., r['weight'])
                              for r in template]
            weights = np.array([r['weight'] for r in template], dtype=float)
            fractions = weights/weights.sum()
            for original in originals:
                self.components.append({'native_row':original['row'], 'slot':positions[original['row']],
                    'key':list(key), 'native_weight':original['weight'], 'shadow_rows':component_rows,
                    'weight_fractions':fractions.tolist(), 'factor':np.sqrt(original['weight']/total_weight)*np.sqrt(fractions),
                    'parameters':[r['parameters'] for r in template]})
        auxiliary.expected_merit = None
        auxiliary._merit_rows = None
        self.auxiliary = auxiliary
        self.metadata = {'mode':'native_monochromatic_zero_target_rwce_components',
            'rings':ring_count, 'arms':6, 'reference':'Centroid', 'obscuration':0.,
            'primary_merit_editor_unchanged':True, 'native_residual_count':len(active),
            'component_residual_count':len(active)+sum(len(g['shadow_rows'])-1 for g in self.components),
            'groups':[{k:v for k,v in g.items() if k!='factor'} for g in self.components]}
        editor.SaveMeritFunction(str(auxiliary.directory/'components.mf'))
        (auxiliary.directory/'definition.json').write_text(json.dumps(self.metadata,indent=2)+'\n')

    def augment_original(self, primary):
        """Retain every original row and append separate native ray groups."""
        auxiliary=self.auxiliary
        auxiliary.system.LoadFile(str(primary.initial),False)
        auxiliary.variables=auxiliary._discover_variables()
        editor=auxiliary.system.MFE
        self.original_count=int(editor.NumberOfOperands)
        if rows(editor)!=self.original_definition:
            raise ValueError('The auxiliary original definition differs')
        for group in self.components:
            append_operand(editor,primary.api,'CONF',[group['key'][0]])
            group['shadow_rows']=[append_operand(editor,primary.api,'OPDX',p,0.,w)
                for p,w in zip(group['parameters'],group['weight_fractions'])]
        if rows(editor)[:self.original_count]!=self.original_definition:
            raise ValueError('Appending components changed the original definition')
        active=[o for o in self.native_description['operands'] if o['active'] and o['weight']!=0]
        weights=np.abs(np.array([o['weight'] for o in active]));weights/=weights.max();weights/=weights.sum()
        self.original_scales=np.sqrt(weights)
        self.original_targets=np.array([o['target'] for o in active])
        self.original_positions=np.array([o['row']-1 for o in active],dtype=int)
        expanded_slots={group['slot'] for group in self.components}
        self.retained_original_slots=np.array(
            [i for i in range(len(active)) if i not in expanded_slots],dtype=int)
        auxiliary.expected_merit=None;auxiliary._merit_rows=None
        self.metadata.update(evaluation_system='augmented_shadow',zero_component_weights=False,
            original_operand_rows=self.original_count,
            groups=[{k:v for k,v in g.items() if k!='factor'} for g in self.components])
        editor.SaveMeritFunction(str(auxiliary.directory/'augmented.mf'))
        (auxiliary.directory/'definition.json').write_text(json.dumps(self.metadata,indent=2)+'\n')

    def evaluate_augmented(self, x, value_source, *, original_value_source='api'):
        self.last_evaluation={'phase':'apply','merit_evaluations':0}
        self.auxiliary._apply(x)
        self.last_evaluation.update(phase='calculate',merit_evaluations=1)
        augmented_merit,_,operands=self.auxiliary._calculate(value_source)
        if original_value_source == 'api':
            values=np.array([float(self.auxiliary.system.MFE.GetOperandAt(int(i)+1).Value)
                             for i in self.original_positions])
        elif original_value_source in {'merit_file','retained_api'}:
            values=np.array([operands[i]['value'] for i in self.original_positions])
        else:
            raise ValueError('Original values must use api, merit_file or retained_api')
        original=self.original_scales*(values-self.original_targets)
        merit=float(np.linalg.norm(original))
        if original_value_source == 'retained_api':
            # Expanded rows are replaced entirely by OPDX values. Only the
            # unexpanded rows can affect the returned residual's precision.
            # Keep its values identical to api mode while reporting the
            # separately reconstructed bulk original-row scalar.
            slots=self.retained_original_slots
            values[slots]=[float(self.auxiliary.system.MFE.GetOperandAt(
                int(self.original_positions[i])+1).Value) for i in slots]
            original=self.original_scales*(values-self.original_targets)
        residual,raw=self.expand(original,merit,operands)
        return merit,residual,raw,augmented_merit,operands

    def evaluate(self, x, native_residual, native_merit, value_source):
        self.last_evaluation = {'phase':'apply', 'merit_evaluations':0}
        self.auxiliary._apply(x)
        self.last_evaluation.update(phase='calculate', merit_evaluations=1)
        _, _, operands = self.auxiliary._calculate(value_source)
        self.last_evaluation['phase'] = 'expand'
        return self.expand(native_residual, native_merit, operands)

    def expand(self, native_residual, native_merit, operands):
        by_row = {r['row']:r['value'] for r in operands}
        result = np.asarray(native_residual, dtype=float).copy()
        appended, raw_components, pairs = [], [], []
        for group in self.components:
            values = np.array([by_row[row] for row in group['shadow_rows']], dtype=float)
            components = group['factor']*values
            pairs.append((float(result[group['slot']]),components))
            result[group['slot']] = components[0]
            appended.extend(components[1:])
            raw_components.append(values)
        result = np.r_[result, appended]
        self.last_evaluation['relative_squared_cost_discrepancy'] = require_objective_equivalence(native_merit,pairs)
        if not np.isclose(np.linalg.norm(result), native_merit, rtol=1e-8, atol=1e-12):
            raise EvaluationFailure('Native component norm does not reproduce the original merit')
        self.last_evaluation['phase'] = 'finished'
        return result, raw_components

    def description(self, native, values):
        result = copy.deepcopy(native)
        positions = {row['row']:i for i,row in enumerate(result['operands'])}
        last_row = max(positions)
        for group, raw in zip(self.components, values):
            for j, (fraction, value) in enumerate(zip(group['weight_fractions'], raw)):
                row = {'row':group['native_row'] if j==0 else last_row+1,
                       'type':'OPDX', 'active':True, 'target':0.,
                       'weight':group['native_weight']*fraction, 'value':float(value),
                       'native_aggregate_row':group['native_row'], 'component_index':j}
                if j==0:
                    result['operands'][positions[group['native_row']]] = row
                else:
                    result['operands'].append(row)
                    last_row += 1
        result['native_operands'] = native['operands']
        result['n_residuals'] = self.metadata['component_residual_count']
        result['residual_expansion'] = self.metadata
        result['operand_semantics'] = 'Evaluation residual components; native_operands retains the original MFE'
        return result


def component_backend(base):
    """Wrap the installed backend without changing its setters or references."""
    class ComponentBackend(base):
        components = None

        def open(self, source, directory):
            self.components = None
            opened = super().open(source, directory)
            native = opened.get('description') or super().describe()
            self.components = NativeRWCEComponents(self, native)
            opened['description'] = self.describe()
            opened['n_residuals'] = opened['description']['n_residuals']
            self._record({'operation':'rwce_expansion', 'definition':self.components.metadata})
            return opened

        def describe(self):
            description = super().describe()
            if self.components is None:
                return description
            from optical_design_optimizer.zemax.merit import weighted_residual
            residual = weighted_residual(description['operands'], description['merit'])
            _, values = self.components.evaluate(self._x(), residual, description['merit'], 'api')
            return self.components.description(description, values)

        def evaluate(self, x, **kwargs):
            started = perf_counter()
            # Keep the installed native evaluator, variable write policy,
            # observations and original scalar merit unchanged.
            original = super().evaluate(x, **{**kwargs, 'want_residual':True})
            shadow_started = perf_counter()
            self.components.last_evaluation = {'phase':'primary_readback', 'merit_evaluations':0}
            residual, error = None, None
            try:
                actual_x = self._x()
                residual, _ = self.components.evaluate(actual_x, original['residual'], original['merit'],
                                                       kwargs.get('value_source', 'api'))
            except Exception as exception:
                error = str(exception)
                raise
            finally:
                shadow_seconds = perf_counter()-shadow_started
                self._record({'operation':'rwce_component_evaluation', 'x':list(x),
                              'merit':original['merit'],
                              'component_norm':float(np.linalg.norm(residual)) if residual is not None else None,
                              'seconds':shadow_seconds, 'error':error,
                              **self.components.last_evaluation})
            original['residual'] = residual.tolist() if kwargs.get('want_residual', True) else None
            original['objective'] = float(.5*(residual@residual))
            original['timing']['original_total_seconds'] = original['timing']['total_seconds']
            original['timing']['component_seconds'] = shadow_seconds
            original['timing']['total_seconds'] = perf_counter()-started
            original['timing']['residual_seconds'] += shadow_seconds
            original['work']['residual_evaluations'] += 1
            original['work']['native_merit_evaluations'] = 2
            original['work']['component_merit_evaluations'] = 1
            return original

    return ComponentBackend
