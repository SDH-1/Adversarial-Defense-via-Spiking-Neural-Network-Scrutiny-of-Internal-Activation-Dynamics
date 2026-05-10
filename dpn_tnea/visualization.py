import numpy as np
import json
import os

def save_arrays(output_dir, name, data_dict):
    os.makedirs(output_dir, exist_ok=True)
    out = {}
    for k, v in data_dict.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, list):
            out[k] = v
        else:
            out[k] = float(v) if hasattr(v, 'item') else v
    path = os.path.join(output_dir, f'{name}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    return path

def fig6_dsr_comparison(cfg):
    return {
        'figure': 6,
        'title': 'DSR comparison across detection methods and attacks',
        'backends': cfg.get('backends', []),
        'attacks': cfg.get('attacks', []),
        'baselines': cfg.get('baselines', []),
    }

def fig7_loss_landscape(cfg):
    return {
        'figure': 7,
        'title': 'Loss landscape of detector under clean vs adversarial inputs',
        'backends': cfg.get('backends', []),
        'directions': cfg.get('directions', []),
        'resolution': cfg.get('resolution', 51),
    }

def fig8_accuracy_gap(cfg):
    return {
        'figure': 8,
        'title': 'Clean accuracy gap: accepted vs rejected by TNEA',
        'backends': cfg.get('backends', []),
        'attacks': cfg.get('attacks', []),
    }

def fig9_bland_altman(cfg):
    return {
        'figure': 9,
        'title': 'Bland-Altman: probe sensitivity vs TNEA anomaly scores',
        'backends': cfg.get('backends', []),
        'attacks': cfg.get('attacks', []),
        'metrics': cfg.get('metrics', []),
    }

def fig10_cifar10c_samples(cfg):
    return {
        'figure': 10,
        'title': 'CIFAR-10-C representative corrupted samples',
        'corruptions': cfg.get('corruptions', []),
        'severity_levels': cfg.get('severity_levels', []),
        'samples_per_row': cfg.get('samples_per_row', 5),
    }

def fig11_detection_comparison(cfg):
    return {
        'figure': 11,
        'title': 'Detection-abstention comparison summary across baselines',
        'backends': cfg.get('backends', []),
        'baselines': cfg.get('baselines', []),
        'attacks': cfg.get('attacks', []),
        'metrics': cfg.get('metrics', []),
    }

def fig12_weight_space(cfg):
    return {
        'figure': 12,
        'title': 't-SNE and UMAP of probe weight space across attack types',
        'backends': cfg.get('backends', []),
        'attacks': cfg.get('attacks', []),
        'methods': cfg.get('methods', ['tsne', 'umap']),
        'samples_per_attack': cfg.get('samples_per_attack', 200),
    }

def fig13_probe_weight_violin(cfg):
    return {
        'figure': 13,
        'title': 'Probe weight distribution violin plots per layer',
        'backends': cfg.get('backends', []),
        'attacks': cfg.get('attacks', []),
    }

def fig14_tnea_separation(cfg):
    return {
        'figure': 14,
        'title': 'TNEA separation: anomaly score vs classifier confidence',
        'backends': cfg.get('backends', []),
        'attacks': cfg.get('attacks', []),
        'x_axis': cfg.get('x_axis', 'classifier_confidence'),
        'y_axis': cfg.get('y_axis', 'tnea_anomaly_score'),
    }

def fig15_neuron_dynamics(cfg):
    return {
        'figure': 15,
        'title': 'TNEA LIF neuron membrane potential dynamics over T timesteps',
        'backends': cfg.get('backends', []),
        'timesteps': cfg.get('timesteps', list(range(15))),
        'layer': cfg.get('layer', 'lif2'),
        'sample_types': cfg.get('sample_types', []),
    }

_figure_registry = {
    'visualize_dsr_comparison': fig6_dsr_comparison,
    'visualize_loss_landscape': fig7_loss_landscape,
    'visualize_accuracy_gap': fig8_accuracy_gap,
    'visualize_bland_altman': fig9_bland_altman,
    'visualize_cifar10c_samples': fig10_cifar10c_samples,
    'visualize_detection_comparison': fig11_detection_comparison,
    'visualize_weight_space': fig12_weight_space,
    'visualize_probe_weight_violin': fig13_probe_weight_violin,
    'visualize_tnea_separation': fig14_tnea_separation,
    'visualize_neuron_dynamics': fig15_neuron_dynamics,
}

def get_figure_generator(task_name):
    return _figure_registry.get(task_name)

