"""Write deterministic public optical starts from distinct bundled designs."""
from pathlib import Path
import argparse
import json


FAMILIES = {
    'achromat': 'CementedAchromat',
    'triplet': 'CookeTriplet',
    'double_gauss': 'DoubleGauss',
    'tessar': 'TessarLens',
    'petzval': 'PetzvalLens',
    'telephoto': 'Telephoto',
    'retrofocus': 'ReverseTelephoto',
    'aspheric_singlet': 'AsphericSinglet',
}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--starts',type=int,default=3)
    parser.add_argument('--pupil-rings',type=int,default=3)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    for family,sample in FAMILIES.items():
        for seed in range(args.starts):
            task={'family':family,'sample':sample,'variables':'curvature_and_spacing',
                  'pupil_rings':args.pupil_rings,'focal_weight':1.,'spacing_weight':1.,
                  'spacing_lower_fraction':.2,'spacing_upper_fraction':3.,
                  'perturbation':{'seed':seed,'bending':0. if seed==0 else .02,
                                  'spacing':0. if seed==0 else .02}}
            (args.output/f'{family}-{seed:03d}.json').write_text(json.dumps(task,indent=2)+'\n')
    print(json.dumps({'families':len(FAMILIES),'tasks':len(FAMILIES)*args.starts,'directory':str(args.output)}))


if __name__=='__main__':
    main()
