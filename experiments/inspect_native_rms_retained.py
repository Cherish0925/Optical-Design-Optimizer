"""Compare exact-original and retained-row component residuals at saved states."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from optical_design_optimizer.zemax.zosapi import ZOSAPIBackend
from native_rms_components import NativeRWCEComponents


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('lens','points','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--install-dir',type=Path)
    parser.add_argument('--net-helper',type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    result={'stage':'opening','points':[],'measured_mfe_calculations':0}
    backend=None

    def save():
        temporary=args.output/'result.tmp'
        temporary.write_text(json.dumps(result,indent=2)+'\n')
        temporary.replace(args.output/'result.json')

    try:
        backend=ZOSAPIBackend(args.install_dir,args.net_helper)
        directory=args.output/'primary';directory.mkdir()
        opened=backend.open(args.lens,directory)
        description=opened.get('description') or backend.describe()
        components=NativeRWCEComponents(backend,description)
        components.augment_original(backend)
        components.auxiliary._calculate('api')
        result.update(stage='comparing',opened=opened,auxiliary_setup_mfe_calculations=1,
            original_api_rows=len(components.original_positions),
            retained_api_rows=len(components.retained_original_slots))
        save()
        for index,point in enumerate(json.loads(args.points.read_text())):
            backend._apply(point['x'])
            result['measured_mfe_calculations']+=1
            native,_,_=backend._calculate('api')
            actual=backend._x()
            values={};times={}
            for mode in ('api','retained_api'):
                started=perf_counter()
                result['measured_mfe_calculations']+=1
                values[mode]=components.evaluate_augmented(actual,'merit_file',
                    original_value_source=mode)
                times[mode]=perf_counter()-started
            exact,retained=values['api'],values['retained_api']
            np.savez(args.output/f'point-{index}.npz',x=actual,
                     api_residual=exact[1],retained_residual=retained[1])
            result['points'].append({'name':point['name'],
                'native_merit':native,'api_original_row_merit':exact[0],
                'bulk_original_row_merit':retained[0],
                'residuals_bitwise_equal':bool(np.array_equal(exact[1],retained[1])),
                'max_residual_absolute_difference':float(np.max(abs(exact[1]-retained[1]))),
                'bulk_vs_native_merit_absolute_difference':abs(retained[0]-native),
                'seconds':times})
            save()
        result.update(stage='finished',all_residuals_bitwise_equal=all(
            point['residuals_bitwise_equal'] for point in result['points']))
    except Exception:
        result.update(stage='failed',error=traceback.format_exc())
        raise
    finally:
        if backend is not None:backend.close()
        save()


if __name__=='__main__':
    main()
