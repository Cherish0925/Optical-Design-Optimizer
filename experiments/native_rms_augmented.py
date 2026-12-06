"""One augmented native calculation per component residual request."""
from __future__ import annotations
from time import perf_counter
import numpy as np
from native_rms_components import component_backend


def augmented_component_backend(base, *, original_value_source='api'):
    wrapped=component_backend(base)
    merit_source={
        'api':'original_operand_values_in_augmented_system',
        'merit_file':'original_operand_values_in_augmented_system_bulk_export',
        'retained_api':'original_operand_values_in_augmented_system_bulk_export_retained_residual_api',
    }[original_value_source]
    class AugmentedBackend(wrapped):
        last_owner='primary'

        def open(self, source, directory):
            self.last_owner='primary'
            opened=super().open(source,directory)
            self.components.augment_original(self)
            opened['description']=self.describe()
            opened['n_residuals']=opened['description']['n_residuals']
            self._record({'operation':'augmented_rwce_expansion','definition':self.components.metadata})
            return opened

        def reset(self):
            result=super().reset()
            if self.components is not None:
                self.components.auxiliary._apply(result['x'])
            self.last_owner='primary'
            return result

        def describe(self):
            if self.last_owner=='auxiliary':
                self._apply(self.components.auxiliary._x())
            result=super().describe()
            if self.components is not None:
                result['iterative_merit_source']=merit_source
            return result

        def run_reference(self,cores=None):
            result=super().run_reference(cores)
            self.last_owner='primary'
            return result

        def save(self,name):
            if self.last_owner=='auxiliary':
                self._apply(self.components.auxiliary._x())
            return super().save(name)

        def evaluate(self,x,**kwargs):
            if kwargs.get('value_source','api')=='api':
                # The unchanged paired runner makes this explicit final check
                # after optimization, using the untouched primary merit editor.
                result=super().evaluate(x,**kwargs)
                result['merit_source']='untouched_primary_native_scalar'
                self.last_owner='primary'
                return result
            if kwargs.get('want_jacobian',False):
                raise NotImplementedError('Use the existing numerical Jacobian evaluator')
            started=perf_counter();auxiliary=self.components.auxiliary
            previous=auxiliary._x();self.components.last_evaluation={'phase':'apply','merit_evaluations':0}
            error=None;result=None
            try:
                merit,residual,_,augmented_merit,operands=self.components.evaluate_augmented(
                    x,kwargs.get('value_source','api'),
                    original_value_source=original_value_source)
                observations=None
                if kwargs.get('observation_rows') is not None or kwargs.get('observation_operands') is not None:
                    observations=[operands[index-1]['value'] for index in kwargs.get('observation_rows') or []]
                    observations.extend(auxiliary._observe_operands(kwargs.get('observation_operands') or []))
                self.last_owner='auxiliary'
                elapsed=perf_counter()-started
                result={'merit':merit,'merit_source':merit_source,
                        'augmented_native_merit':augmented_merit,'objective':float(.5*(residual@residual)),
                        'value_source':kwargs.get('value_source','api'),
                        'residual':residual.tolist() if kwargs.get('want_residual',True) else None,'jacobian':None,
                        'timing':{'total_seconds':elapsed,'residual_seconds':elapsed,'jacobian_seconds':0.},
                        'work':{'residual_evaluations':1,'native_jacobian_evaluations':0,
                                'primary_merit_evaluations':0,'component_merit_evaluations':1,
                                'native_merit_evaluations':1}}
                if observations is not None:result['observations']=observations
                return result
            except Exception as exception:
                error=str(exception)
                auxiliary._apply(previous)
                raise
            finally:
                self._record({'operation':'evaluate','x':list(x),'error':error,
                              **self.components.last_evaluation,
                              **({k:v for k,v in result.items() if k not in {'residual','jacobian'}}
                                 if result is not None else {'timing':{'total_seconds':perf_counter()-started}})})
    return AugmentedBackend
