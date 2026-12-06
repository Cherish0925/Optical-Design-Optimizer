"""Plot every fixed-budget public comparison, retaining losses and near ties."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    rows = data['records']; y = np.arange(len(rows))
    names = [row['task'].replace('aspheric_', 'Shape ').replace('hubble_two_mirror','Hubble')
             .replace('_',' ') for row in rows]
    fig, axes = plt.subplots(1,2,figsize=(10.5,8.2),sharey=True,
                             gridspec_kw={'width_ratios':[1.6,1.]})
    coarse = np.array([row['ratio'] for row in rows])
    axes[0].scatter(coarse,y,c='#205493',s=34,label='Optimization pupil')
    fine = [(i,row['fine_ratio']) for i,row in enumerate(rows) if row['fine_ratio'] is not None]
    axes[0].scatter([r for i,r in fine],[i for i,r in fine],facecolors='none',edgecolors='#bf6c14',
                    marker='s',s=65,label='Separate 24-ring check')
    axes[0].axvline(1.,color='.3',ls='--',lw=1.)
    axes[0].set_xlabel('Final MF / original structured MF\nLower is better')
    axes[0].set_yticks(y,names); axes[0].invert_yaxis()
    axes[0].legend(loc='lower left',frameon=False,fontsize=9)
    for i,row in enumerate(rows):
        before = row['control']['work']['residual_evaluations']
        after = row['candidate']['work']['residual_evaluations']
        axes[1].plot([before,after],[i,i],color='.7',lw=1)
    axes[1].scatter([r['control']['work']['residual_evaluations'] for r in rows],y,
                    c='.55',s=28,label='Original')
    axes[1].scatter([r['candidate']['work']['residual_evaluations'] for r in rows],y,
                    c='#205493',s=34,label='Inactive LS')
    axes[1].set_xlabel('Actual optimization forwards\nAllowance: 1500 per run')
    axes[1].legend(loc='lower left',frameon=False,fontsize=9)
    for ax in axes:
        ax.grid(axis='y',alpha=.18); ax.spines[['top','right']].set_visible(False)
    score = data['coarse']
    fig.suptitle(f"Inactive-penalty least squares: {score['wins']} wins, {score['ties']} ties, {score['losses']} losses\n"
                 'Same mathematical subproblem; unchanged optical acceptance and damping',fontsize=13)
    fig.text(.02,.018,'Relative tie tolerance 1e−6. Singlet absolute RMS errors remain below one nanometre.\n'
             'Public generated starts from known prescriptions; no Zemax or unseen-topology superiority claim.',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.94])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.svg'):
        fig.savefig(args.output.with_suffix(suffix),dpi=180)


if __name__=='__main__':
    main()
