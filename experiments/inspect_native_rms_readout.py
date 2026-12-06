"""Measure full-precision original-row read cost and bulk-export MF error."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lens', 'points', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--install-dir', type=Path)
    parser.add_argument('--net-helper', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'stage': 'opening', 'points': [], 'timed_mfe_calculations': 0}
    backend = None

    def save():
        temporary = args.output/'result.tmp'
        temporary.write_text(json.dumps(result, indent=2)+'\n')
        temporary.replace(args.output/'result.json')

    try:
        backend = ZOSAPIBackend(args.install_dir, args.net_helper)
        directory = args.output/'primary'
        directory.mkdir()
        opened = backend.open(args.lens, directory)
        description = opened.get('description') or backend.describe()
        components = NativeRWCEComponents(backend, description)
        components.augment_original(backend)
        auxiliary = components.auxiliary
        auxiliary._calculate('api')
        result.update(opened=opened, stage='measuring', auxiliary_setup_mfe_calculations=1)
        save()
        for point in json.loads(args.points.read_text()):
            backend._apply(point['x'])
            result['timed_mfe_calculations'] += 1
            native_merit, _, _ = backend._calculate('api')
            actual = backend._x()
            apply_started = perf_counter()
            auxiliary._apply(actual)
            apply_seconds = perf_counter()-apply_started
            calculation_started = perf_counter()
            result['timed_mfe_calculations'] += 1
            _, _, operands = auxiliary._calculate('merit_file')
            calculation_seconds = perf_counter()-calculation_started
            reads = []
            for _ in range(20):
                started = perf_counter()
                exact_values = np.array([
                    float(auxiliary.system.MFE.GetOperandAt(int(index)+1).Value)
                    for index in components.original_positions])
                reads.append(perf_counter()-started)
            bulk_values = np.array([operands[index]['value']
                                    for index in components.original_positions])
            exact_residual = components.original_scales*(exact_values-components.original_targets)
            bulk_residual = components.original_scales*(bulk_values-components.original_targets)
            exact_merit = float(np.linalg.norm(exact_residual))
            bulk_merit = float(np.linalg.norm(bulk_residual))
            result['points'].append({
                'name': point['name'], 'x': actual,
                'native_merit': native_merit, 'exact_original_row_merit': exact_merit,
                'bulk_original_row_merit': bulk_merit,
                'exact_vs_native_absolute_error': abs(exact_merit-native_merit),
                'bulk_vs_native_absolute_error': abs(bulk_merit-native_merit),
                'max_original_residual_absolute_error': float(np.max(abs(exact_residual-bulk_residual))),
                'auxiliary_apply_seconds': apply_seconds,
                'auxiliary_calculate_and_export_seconds': calculation_seconds,
                'original_row_read_seconds': reads,
                'median_original_row_read_seconds': float(np.median(reads)),
            })
            save()
        result['stage'] = 'finished'
    except Exception:
        result.update(stage='failed', error=traceback.format_exc())
        raise
    finally:
        if backend is not None:
            backend.close()
        save()


if __name__ == '__main__':
    main()
