"""Measure original operands and RWCE components in one augmented shadow MFE."""
from __future__ import annotations
import argparse,json,traceback
from pathlib import Path
from time import perf_counter
import numpy as np
from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend
from native_rms_components import NativeRWCEComponents,append_operand,rows


def augment_original(components, primary):
    auxiliary=components.auxiliary
    auxiliary.system.LoadFile(str(primary.initial),False)
    auxiliary.variables=auxiliary._discover_variables()
    editor=auxiliary.system.MFE
    original_count=int(editor.NumberOfOperands)
    if rows(editor)!=components.original_definition:
        raise ValueError('The auxiliary original definition differs')
    for group in components.components:
        append_operand(editor,primary.api,'CONF',[group['key'][0]])
        group['shadow_rows']=[append_operand(editor,primary.api,'OPDX',p,0.,w)
            for p,w in zip(group['parameters'],group['weight_fractions'])]
    if rows(editor)[:original_count]!=components.original_definition:
        raise ValueError('Appending components changed the original definition')
    auxiliary.expected_merit=None;auxiliary._merit_rows=None
    return original_count


def raw_expansion(components, primary_residual, operands):
    by_row={row['row']:row['value'] for row in operands}
    residual=np.asarray(primary_residual,dtype=float).copy();appended=[];groups=[]
    for g in components.components:
        raw=np.array([by_row[row] for row in g['shadow_rows']]);q=g['factor']*raw
        original=float(residual[g['slot']]);residual[g['slot']]=q[0];appended.extend(q[1:])
        groups.append({'original_row':g['native_row'],'key':g['key'],'native_residual':original,
            'component_norm':float(np.linalg.norm(q)),'squared_difference':float(q@q-original**2),
            'native_weighted_square':original**2,'component_weighted_square':float(q@q),
            'absolute_norm_difference':float(np.linalg.norm(q)-abs(original)),
            'raw_opdx':raw.tolist(),'q':q.tolist()})
    return np.r_[residual,appended],groups


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('lens','points','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--install-dir',type=Path);p.add_argument('--net-helper',type=Path)
    p.add_argument('--zero-component-weights',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    state={'status':'starting','points':[]};backend=None;started=perf_counter()
    def save():
        tmp=a.output/'result.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(a.output/'result.json')
    try:
        backend=ZOSAPIBackend(a.install_dir,a.net_helper);d=a.output/'primary';d.mkdir()
        state['opened']=backend.open(a.lens,d);desc=state['opened'].get('description') or backend.describe()
        components=NativeRWCEComponents(backend,desc)
        points=json.loads(a.points.read_text())
        state['separate_points']=[]
        for point in ([] if a.zero_component_weights else points):
            if point['name']!='original_start' and not point['name'].startswith('norm_failure_'):
                continue
            for repeat in range(2):
                backend._apply(point['x']);mf,r,_=backend._calculate('api');x=backend._x()
                components.auxiliary._apply(x)
                _,_,operands=components.auxiliary._calculate('api')
                expanded,group_data=raw_expansion(components,r,operands)
                state['separate_points'].append({'name':point['name'],'repeat':repeat,'x':x,
                    'primary_native_mf':mf,'component_mf':float(np.linalg.norm(expanded)),
                    'group_squared_absolute_sum':sum(abs(g['squared_difference']) for g in group_data),
                    'groups':group_data})
                save()
        count=augment_original(components,backend)
        if a.zero_component_weights:
            for group in components.components:
                for index in group['shadow_rows']:
                    components.auxiliary.system.MFE.GetOperandAt(index).Weight=0.
        state['zero_component_weights']=a.zero_component_weights
        state['original_rows']=count
        state['original_definition']=components.original_definition
        state['augmented_definition']=rows(components.auxiliary.system.MFE)
        components.auxiliary.system.MFE.SaveMeritFunction(str(a.output/'augmented.mf'))
        active=[o for o in desc['operands'] if o['active'] and o['weight']!=0]
        weight=np.array([abs(o['weight']) for o in active]);weight/=weight.max();weight/=weight.sum()
        scale=np.sqrt(weight);targets=np.array([o['target'] for o in active]);indices=np.array([o['row']-1 for o in active])
        for point in points:
            begin=perf_counter();backend._apply(point['x']);mf,r,original=backend._calculate('api');x=backend._x()
            aux=components.auxiliary;aux._apply(x);inner,_,operands=aux._calculate('api')
            native_values=np.array([o['value'] for o in original if o['active'] and o['weight']!=0])
            aux_values=np.array([operands[i]['value'] for i in indices]);rr=scale*(aux_values-targets)
            expanded,group_data=raw_expansion(components,rr,operands)
            item={'name':point['name'],'x':x,'primary_native_mf':mf,'augmented_native_mf':inner,
                'original_operand_mf':float(np.linalg.norm(rr)),'component_mf':float(np.linalg.norm(expanded)),
                'original_operand_max_absolute_change':float(np.max(abs(native_values-aux_values))),
                'original_residual_max_absolute_change':float(np.max(abs(r-rr))),
                'group_squared_absolute_sum':sum(abs(g['squared_difference']) for g in group_data),
                'groups':group_data,'original_residual':rr.tolist(),'seconds':perf_counter()-begin}
            state['points'].append(item);save()
        state['status']='finished'
    except Exception:
        state.update(status='failed',error=traceback.format_exc());raise
    finally:
        if backend is not None:backend.close()
        state['wall_seconds']=perf_counter()-started;save()

if __name__=='__main__':main()
