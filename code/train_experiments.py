"""Run the predeclared data preparation, training, and final held-out evaluation."""
from pathlib import Path
import argparse
import json
import sys
import torch
from src.coursework import (METHODS, RUN_SEEDS, prepare_data, train_one,
                            evaluate_completed, save_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, default=Path('.'))
    parser.add_argument('--stage', choices=['prepare', 'train', 'evaluate', 'all'], default='all')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage in ('prepare', 'all'):
        _, info = prepare_data(args.data_root, args.output_root / 'results')
        print(json.dumps(info, indent=2), flush=True)
    if args.stage in ('train', 'all'):
        protocol = {'methods': METHODS, 'run_seeds': RUN_SEEDS, 'split_seed': 2470669,
                    'epochs_each': args.epochs, 'batch_size': args.batch_size,
                    'selection': 'minimum validation cross-entropy',
                    'primary_comparison_seed': 42, 'audit_seed': 2470669,
                    'paired_bootstrap_seed': 2470669, 'bootstrap_resamples': 10000,
                    'primary_comparison': 'frozen minus scratch',
                    'representation_control': 'frozen minus frozen_random',
                    'secondary_comparison': 'finetune minus frozen',
                    'test_policy': 'Train all twelve systems before examining held-out results.'}
        save_json(args.output_root / 'results/protocol.json', protocol)
        for method in METHODS:
            for seed in RUN_SEEDS:
                train_one(method, seed, args.data_root, args.output_root,
                          args.epochs, args.batch_size, args.workers)
    if args.stage in ('evaluate', 'all'):
        evaluate_completed(args.data_root, args.output_root, args.workers)


if __name__ == '__main__':
    main()
