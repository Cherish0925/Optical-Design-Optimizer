"""Measure actual optical forward/Jacobian work on one CPU or CUDA backend."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import traceback

import numpy as np

from optical_design_optimizer.evaluators.optiland import OptilandResidualEvaluator
from optical_design_optimizer.evaluators.finite_difference import (
    FiniteDifferenceLeastSquares, FiniteDifferenceOptions,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['numpy', 'torch'], default='numpy')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--pupil-rings', type=int)
    parser.add_argument('--jacobian', choices=['none', 'fd', 'forward-mode', 'reverse-mode'], default='none')
    parser.add_argument('--fd-method', choices=['central', 'forward-first'], default='central')
    parser.add_argument('--fd-relative-step', type=float, default=1e-5)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--load-note', default='Uncontrolled shared host load')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.backend == 'numpy' and args.device != 'cpu':
        parser.error('NumPy uses the CPU')
    args.output.mkdir(parents=True, exist_ok=False)
    task = json.loads(args.task.read_text())
    task.update(backend=args.backend, device=args.device)
    if args.pupil_rings is not None:
        task['pupil_rings'] = args.pupil_rings
    result = {'status': 'failed', 'task': task, 'jacobian': args.jacobian,
              'load_note': args.load_note, 'architecture': platform.machine()}
    if args.jacobian == 'fd':
        result['finite_difference'] = {'method': args.fd_method,
                                      'relative_step': args.fd_relative_step}
    synchronize = lambda: None
    if args.backend == 'torch':
        import torch
        torch.set_num_threads(1)
        result['torch_version'] = torch.__version__
        if args.device == 'cuda':
            synchronize = torch.cuda.synchronize
            result['gpu'] = torch.cuda.get_device_name()
            result['cuda_version'] = torch.version.cuda
            torch.cuda.reset_peak_memory_stats()
    setup = perf_counter()
    try:
        evaluator = OptilandResidualEvaluator(task)
        result['setup_seconds'] = perf_counter()-setup
        result['problem'] = evaluator.describe()
        # Warm kernels and material caches; preserve the cost in the record.
        warm = perf_counter()
        initial = evaluator.residual(evaluator.x0)
        evaluator.residual(evaluator.x0)
        synchronize()
        result['warmup'] = {'forward_calls': 2, 'seconds': perf_counter()-warm}
        timings = []
        for _ in range(args.repeats):
            synchronize(); started = perf_counter()
            residual = evaluator.residual(evaluator.x0)
            synchronize(); timings.append(perf_counter()-started)
            np.testing.assert_array_equal(residual, initial)
        result['forward_seconds'] = timings
        result['forward_median_seconds'] = float(np.median(timings))
        result['mf'] = float(np.linalg.norm(initial))
        if args.jacobian != 'none':
            before = evaluator.work.residual_evaluations
            synchronize(); started = perf_counter()
            if args.jacobian == 'fd':
                difference = FiniteDifferenceLeastSquares(evaluator,
                    FiniteDifferenceOptions(method=args.fd_method,
                                            relative_step=args.fd_relative_step),
                    evaluator.step_scale)
                derivative = difference.jacobian(evaluator.x0)
                result['finite_difference_work'] = asdict(difference.work)
            else:
                derivative = evaluator.jacobian(evaluator.x0, strategy=args.jacobian)
            synchronize()
            result['derivative_seconds'] = perf_counter()-started
            result['derivative_forward_calls'] = evaluator.work.residual_evaluations-before
            result['derivative_shape'] = list(derivative.shape)
            result['scaled_derivative_norm'] = float(np.linalg.norm(derivative*evaluator.step_scale))
            np.save(args.output/'jacobian.npy', derivative)
        result['work'] = asdict(evaluator.work)
        result['status'] = 'complete'
    except Exception:
        result['failure'] = traceback.format_exc()
    if args.backend == 'torch' and args.device == 'cuda':
        result['peak_cuda_memory_bytes'] = torch.cuda.max_memory_allocated()
    source = subprocess.run(['git', 'rev-parse', 'HEAD'],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    result['source_revision'] = source.stdout.strip() if source.returncode == 0 else None
    (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in {'problem', 'task'}}))


if __name__ == '__main__':
    main()
