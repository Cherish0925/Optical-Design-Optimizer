"""Plot native-merit prefixes for selected original multi-configuration cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = {row['id']: row for row in json.loads(args.data.read_text())['rows']}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout='constrained',
                               gridspec_kw={'width_ratios': [1.35, 1]})
    selection = [('mirror_zoom', 'Mirror zoom', '#bb3e3e'),
                 ('zoom2', 'sc_zoom2', '#256aa5'), ('zoom3', 'sc_zoom3', '#258064')]
    for identity, label, color in selection:
        row = rows[identity]
        x = [p['time_multiple'] for p in row['prefixes']]
        y = [p['ratio_to_native'] for p in row['prefixes']]
        axes[0].plot(x, y, marker='o', color=color, label=label, linewidth=1.8)
        if identity != 'mirror_zoom':
            axes[1].plot(x, y, marker='o', color=color, label=label, linewidth=1.8)
    for axis in axes:
        axis.axhline(1., color='#666666', linewidth=1., linestyle='--')
        axis.set_xscale('log')
        axis.set_xticks([1, 2, 5, 10])
        axis.xaxis.set_major_formatter(ScalarFormatter())
        axis.set_xlabel('Independent time allowance / native DLS time')
        axis.grid(axis='y', color='#dddddd', linewidth=.6)
    axes[0].set_title('Original multi-configuration problems')
    axes[0].set_ylabel('Accepted MF / native DLS endpoint MF')
    axes[0].set_ylim(.9, 3.6)
    axes[0].legend(frameon=False)
    axes[1].set_title('Zoom detail near the native endpoint')
    axes[1].set_ylim(.96, 1.08)
    axes[1].set_ylabel('Accepted MF ratio')
    figure.suptitle('Same original lens, variables and native merit; fixed candidate', fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output.with_suffix('.png'), dpi=180)
    vector = args.output.with_suffix('.svg')
    figure.savefig(vector)
    vector.write_text('\n'.join(line.rstrip() for line in vector.read_text().splitlines())+'\n')
    plt.close(figure)


if __name__ == '__main__':
    main()
