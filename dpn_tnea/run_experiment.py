import argparse
import yaml
import torch
import json
import os

from .data import get_cifar10_loaders, get_imagenet_loaders
from .calibrate import calibrate_threshold
from .evaluate import (load_checkpoint, build_detector, build_standard_attack,
                         evaluate_detector, run_adaptive_attacks)
from .train import build_backbone

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        exp_cfg = yaml.safe_load(f)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    print(f'Experiment: {exp_cfg["title"]}')

    output_dir = exp_cfg.get('output', 'outputs/experiment')
    os.makedirs(output_dir, exist_ok=True)

    backbone_name = exp_cfg['backends'][0] if isinstance(exp_cfg['backends'], list) else exp_cfg['backends']
    dataset = exp_cfg.get('dataset', 'cifar10')

    if dataset == 'imagenet':
        _, test_loader = get_imagenet_loaders(batch_size=exp_cfg.get('batch_size', 64))
    else:
        _, _, test_loader = get_cifar10_loaders(
            batch_size=exp_cfg.get('batch_size', 128),
            eval_samples=exp_cfg.get('eval_samples', 1000))

    backbone = build_backbone(backbone_name, dataset, device)

    print('[INFO] Backbone built. Provide --checkpoint path to a trained detector for full evaluation.')
    print(f'[INFO] Experiment config loaded from {args.config}')
    print('[INFO] To run this experiment, first train a detector with train.py, then provide checkpoint path.')

    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f'Loading checkpoint: {args.checkpoint}')
        ckpt = load_checkpoint(args.checkpoint, device)

        probe_keys = ckpt.get('probe_keys', ckpt.get('probe_layer_names', []))
        def probe_getter(model, key):
            backend = ckpt.get('backend', backbone_name)
            if backend == 'vgg16':
                return model.features[int(key.split('.')[-1])]
            else:
                return getattr(model, key, None)

        detector = build_detector(backbone, probe_keys, probe_getter, ckpt, device)
        threshold = calibrate_threshold(detector, test_loader, device, target_fpr=0.01)
        print(f'Threshold (1% FPR): {threshold:.6f}')

        all_results = {}
        if 'attacks' in exp_cfg:
            print('Evaluating standard attacks...')
            from .evaluate import run_standard_attacks
            results = run_standard_attacks(backbone, detector, test_loader, device, threshold,
                                           exp_cfg['attacks'], None)
            all_results.update(results)

        if 'adaptive' in exp_cfg:
            print('Evaluating adaptive attacks...')
            from .evaluate import run_adaptive_attacks
            adaptive_results, gamma_star = run_adaptive_attacks(
                backbone, detector, test_loader, device, threshold,
                exp_cfg['adaptive'], None)
            all_results['adaptive'] = adaptive_results
            all_results['gamma_star'] = gamma_star

        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f'Results saved to {output_dir}/results.json')

        detector._remove_hooks()

if __name__ == '__main__':
    main()

