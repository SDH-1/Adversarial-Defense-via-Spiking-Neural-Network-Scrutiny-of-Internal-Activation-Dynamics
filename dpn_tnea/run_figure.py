import argparse
import yaml
import json
import os
import torch
import numpy as np

from . import visualization as viz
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
    print(f'Figure {exp_cfg["figure"]}: {exp_cfg["title"]}')

    output_dir = exp_cfg.get('output', 'outputs/fig')
    os.makedirs(output_dir, exist_ok=True)

    task = exp_cfg.get('task', '')

    if task == 'visualize_dsr_comparison':
        data = viz.fig6_dsr_comparison(exp_cfg)
    elif task == 'visualize_loss_landscape':
        data = viz.fig7_loss_landscape(exp_cfg)
    elif task == 'visualize_accuracy_gap':
        data = viz.fig8_accuracy_gap(exp_cfg)
    elif task == 'visualize_bland_altman':
        data = viz.fig9_bland_altman(exp_cfg)
    elif task == 'visualize_cifar10c_samples':
        data = viz.fig10_cifar10c_samples(exp_cfg)
    elif task == 'visualize_detection_comparison':
        data = viz.fig11_detection_comparison(exp_cfg)
    elif task == 'visualize_weight_space':
        data = viz.fig12_weight_space(exp_cfg)
    elif task == 'visualize_probe_weight_violin':
        data = viz.fig13_probe_weight_violin(exp_cfg)
    elif task == 'visualize_tnea_separation':
        data = viz.fig14_tnea_separation(exp_cfg)
    elif task == 'visualize_neuron_dynamics':
        data = viz.fig15_neuron_dynamics(exp_cfg)
    else:
        data = {'note': 'Figure data generator called with no matching task. '
                        'Provide a trained detector checkpoint with --checkpoint.'}

    data_path = os.path.join(output_dir, 'figure_data.json')
    with open(data_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=float_converter)
    print(f'Figure data saved to {data_path}')

def float_converter(obj):
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'Object of type {type(obj)} is not JSON serializable')

if __name__ == '__main__':
    main()

