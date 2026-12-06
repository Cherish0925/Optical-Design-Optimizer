"""Declare aspheric design freedoms on three public optical prescriptions."""
from pathlib import Path
import argparse
import json

import numpy as np

from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator


def shape_definition(task):
    nominal=OptilandResidualEvaluator(task)
    nominal.residual(nominal.x0)
    existing=[i for i,s in enumerate(nominal.lens.surfaces)
              if type(s.geometry).__name__=='EvenAsphere']
    curved=[v['surface'] for v in nominal.variables if v['kind']=='curvature']
    selected=existing or sorted(set([curved[0],curved[-1]]))
    radii={i:0. for i in selected}
    for wave in nominal._waves:
        nominal.lens.trace_generic(nominal._hx,nominal._hy,nominal._px,nominal._py,wave)
        for i in selected:
            s=nominal.lens.surfaces[i]
            radii[i]=max(radii[i],float(np.max(np.hypot(s.x,s.y))))
    return [{'surface':i,'conic':True,'asphere_powers':[4,6,8,10,12],
             'reference_radius':radii[i],
             'reference_radius_definition':'Largest nominal sampled ray height across fields and wavelengths'}
            for i in selected]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--starts',type=int,default=3)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for family,sample in [('aspheric_singlet','AsphericSinglet'),
                          ('aspheric_double_gauss','DoubleGauss'),('aspheric_tessar','TessarLens')]:
        task={'family':family,'sample':sample,'variables':'curvature_and_spacing',
              'pupil_rings':12,'verification_pupil_rings':24,'focal_definition':'vertex_curvature',
              'focal_weight':1.,'spacing_weight':1.,
              'spacing_lower_fraction':.2,'spacing_upper_fraction':3.}
        task['surface_parameters']=shape_definition(task)
        for seed in range(args.starts):
            task['perturbation']={'seed':seed,'bending':0. if seed==0 else .02,
                                  'spacing':0. if seed==0 else .02}
            (args.output/f'{family}-{seed:03d}.json').write_text(json.dumps(task,indent=2)+'\n')
    print(json.dumps({'tasks':3*args.starts,'directory':str(args.output)}))


if __name__=='__main__':
    main()
