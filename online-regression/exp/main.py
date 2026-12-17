#!/usr/bin/env python3
"""main.py — Entry point: runs all real-world experiments end to end.

    python main.py                     # everything, all five datasets
    python main.py --dataset gaze      # everything, one dataset
    python main.py --experiment kernels          # only classical KRR/IKRR rows
    python main.py --experiment quantum_ikrr     # only IKRR (quantum kernel) rows
    python main.py --experiment real_accuracy    # only QKRR + neural baselines
"""

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiments import (
    exp_real_accuracy,
    exp_real_quantum_ikrr,
    ensure_reproducibility,
)
from run_kernels import exp_real_kernels


DATASETS = ['household', 'nslkdd', 'gaze', 'no2', 'ise']
EXPERIMENTS = ['real_accuracy', 'kernels', 'quantum_ikrr']


def _run_one(experiment, dataset, results_dir, max_samples, n_epochs, seed):
    """Run a single experiment on a single dataset, isolating failures."""
    print(f"\n{'#'*70}\n# {experiment} — {dataset}\n{'#'*70}")
    try:
        if experiment == 'real_accuracy':
            exp_real_accuracy(dataset, results_dir, max_samples=max_samples,
                              n_epochs=n_epochs, seed=seed)
        elif experiment == 'kernels':
            exp_real_kernels(dataset, results_dir, max_samples=max_samples,
                             seed=seed)
        elif experiment == 'quantum_ikrr':
            exp_real_quantum_ikrr(dataset, results_dir,
                                  max_samples=max_samples, seed=seed)
    except Exception:
        print(f"!! {experiment} on {dataset} FAILED — continuing with the rest.")
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description='QKRR vs neural and kernel baselines on real-world data')
    parser.add_argument('--experiment',
                        choices=['all'] + EXPERIMENTS,
                        default='all',
                        help='Which experiment to run (default: all three)')
    parser.add_argument('--dataset',
                        choices=DATASETS + ['all'],
                        default='all',
                        help='Real-world dataset (default: all five benchmarks)')
    parser.add_argument('--results-dir',
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             'results'),
                        help='Output directory')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--max-samples', type=int, default=1000,
                        help='Max real-data samples (1000 matches the paper tables)')
    parser.add_argument('--n-epochs', type=int, default=100,
                        help='Training epochs for neural baselines')
    args = parser.parse_args()

    results_dir = os.path.abspath(args.results_dir)
    os.makedirs(results_dir, exist_ok=True)
    datasets = DATASETS if args.dataset == 'all' else [args.dataset]
    experiments = EXPERIMENTS if args.experiment == 'all' else [args.experiment]

    print(f"\n{'#'*80}")
    print(f"# Real-world regression — full pipeline")
    print(f"# Experiments: {', '.join(experiments)}")
    print(f"# Datasets:    {', '.join(datasets)}")
    print(f"# Max samples: {args.max_samples} | Epochs: {args.n_epochs} | Seed: {args.seed}")
    print(f"# Results:     {results_dir}")
    print(f"{'#'*80}")

    ensure_reproducibility(args.seed)
    t0 = time.time()

    for dataset in datasets:
        for experiment in experiments:
            _run_one(experiment, dataset, results_dir,
                     args.max_samples, args.n_epochs, args.seed)

    elapsed = time.time() - t0
    print(f"\n{'='*70}")
    print(f"Done: {len(experiments)} experiment(s) x {len(datasets)} dataset(s) "
          f"in {elapsed/60:.1f} minutes.")
    print(f"Results: {results_dir}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()