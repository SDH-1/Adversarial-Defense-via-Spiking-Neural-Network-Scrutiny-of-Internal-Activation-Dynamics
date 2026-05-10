import torch
import torch.nn as nn
import torchattacks
import foolbox as fb
import numpy as np
import yaml
import os
import json
import logging
from datetime import datetime
from tqdm import tqdm

from .detector import DPNTNEADetector
from .attacks import (AdaptiveAttack_SSPGD, EOT_SS_Attack, ThresholdTargetedAttack,
                       DTMI_Attack, get_cw_attack)
from .calibrate import calibrate_threshold
from .metrics import compute_all_metrics
from .data import get_cifar10_loaders, CIFAR10_MEAN, CIFAR10_EVAL_STD
from . import config as cfg

def setup_logger(name, log_dir='logs'):
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler(os.path.join(log_dir, f'{name}_{timestamp}.log'), encoding='utf-8')
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt

def build_detector(backbone, probe_keys, probe_getter, ckpt, device):
    detector = DPNTNEADetector(
        backbone=backbone, probe_keys=probe_keys, probe_getter=probe_getter,
        proj_dim=cfg.TNEA['proj_dim'],
        hidden1=cfg.TNEA['hidden1'], hidden2=cfg.TNEA['hidden2'],
        output_dim=cfg.TNEA['output_dim'], num_steps=cfg.TNEA['num_steps'],
        lif_threshold=cfg.TNEA['lif_threshold'], lif_decay=cfg.TNEA['lif_decay'],
        surrogate_beta=cfg.TNEA['surrogate_beta'],
        dpn_temperature=cfg.TNEA['dpn_tau'],
        contrastive_weight=cfg.LOSS['contrastive_weight'],
        contrastive_margin=cfg.LOSS['contrastive_margin'],
        entropy_lambda=cfg.LOSS['entropy_lambda'],
        device=device
    ).to(device)
    if 'dpn_frontend_state_dict' in ckpt:
        detector.dpn.weight_mlp.load_state_dict(ckpt['dpn_frontend_state_dict']['echo_weight_mlp'])
    if 'snn_audit_state_dict' in ckpt:
        detector.tnea.load_state_dict(ckpt['snn_audit_state_dict'])
    detector._register_hooks()
    return detector

def build_standard_attack(backbone, attack_spec, device):
    name = attack_spec['name'].lower()
    if 'fgsm' in name:
        eps_val = attack_spec.get('eps', 8/255)
        if isinstance(eps_val, list):
            eps_val = eps_val[0]
        return torchattacks.FGSM(backbone, eps=eps_val)
    elif 'pgd' in name:
        eps_val = attack_spec.get('eps', 8/255)
        if isinstance(eps_val, list):
            eps_val = eps_val[0]
        alpha_map = attack_spec.get('alpha_map', {})
        alpha_val = alpha_map.get(eps_val, eps_val / 4) if alpha_map else attack_spec.get('alpha', eps_val / 4)
        steps = attack_spec.get('steps', 20)
        return torchattacks.PGD(backbone, eps=eps_val, alpha=alpha_val, steps=steps)
    elif 'cw' in name:
        return get_cw_attack(backbone, c=attack_spec.get('c', 1.0),
                            kappa=attack_spec.get('kappa', 0),
                            steps=attack_spec.get('steps', 1000),
                            lr=attack_spec.get('lr', 0.01),
                            binary_search_steps=attack_spec.get('binary_search_steps', 9))
    elif 'deepfool' in name:
        return torchattacks.DeepFool(backbone, steps=attack_spec.get('steps', 50),
                                     overshoot=attack_spec.get('overshoot', 0.02))
    elif 'square' in name:
        return torchattacks.Square(backbone, norm=attack_spec.get('norm', 'Linf'),
                                   eps=attack_spec.get('eps', 8/255),
                                   n_queries=attack_spec.get('n_queries', 2000),
                                   n_restarts=attack_spec.get('n_restarts', 1))
    elif 'dtmi' in name:
        return DTMI_Attack(backbone, eps=attack_spec.get('eps', 8/255),
                          alpha=attack_spec.get('alpha', 2/255),
                          steps=attack_spec.get('steps', 7),
                          DI=True, TI=True)
    elif 'autoattack' in name:
        from autoattack import AutoAttack
        eps_val = attack_spec.get('eps', 8/255)
        if isinstance(eps_val, list):
            eps_val = eps_val[0]
        return AutoAttack(backbone, norm=attack_spec.get('norm', 'Linf'),
                         eps=eps_val, version=attack_spec.get('version', 'standard'),
                         verbose=False)
    elif 'hopskipjump' in name:
        import foolbox as fb
        fmodel = fb.PyTorchModel(backbone, bounds=(0, 1),
                                 preprocessing=dict(mean=CIFAR10_MEAN, std=CIFAR10_EVAL_STD, axis=-3),
                                 device=device)
        return fb.attacks.HopSkipJumpAttack(
            steps=attack_spec.get('steps', 20),
            initial_gradient_eval_steps=attack_spec.get('initial_gradient_eval_steps', 100))
    else:
        raise ValueError(f'Unknown attack: {name}')

@torch.no_grad()
def evaluate_detector(detector, backbone, dataloader, device, threshold,
                       attack_obj=None, attack_name='clean'):
    detector.eval()
    backbone.eval()
    all_det_probs = []
    all_det_labels = []
    all_cls_preds = []
    all_true_labels = []

    desc = f'Evaluating {attack_name}'
    for images, labels in tqdm(dataloader, desc=desc):
        images, labels = images.to(device), labels.to(device)
        is_adv = attack_obj is not None

        if is_adv:
            if 'foolbox' in str(type(attack_obj)):
                mean_t = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
                std_t = torch.tensor(CIFAR10_EVAL_STD, device=device).view(1, 3, 1, 1)
                unnorm = torch.clamp(images * std_t + mean_t, 0, 1)
                fmodel = fb.PyTorchModel(backbone, bounds=(0, 1),
                                         preprocessing=dict(mean=CIFAR10_MEAN, std=CIFAR10_EVAL_STD, axis=-3),
                                         device=device)
                _, adv_unnorm, _ = attack_obj(fmodel, unnorm, labels, epsilons=None)
                eval_images = (adv_unnorm - mean_t) / std_t
            elif hasattr(attack_obj, 'run_standard_evaluation'):
                eval_images = attack_obj.run_standard_evaluation(images, labels, bs=images.size(0))
            else:
                eval_images = attack_obj(images, labels)
        else:
            eval_images = images

        probs, _ = detector.predict(eval_images, labels)
        cls_out = backbone(eval_images)
        cls_preds = cls_out.argmax(dim=1)

        all_det_probs.extend(probs[:, 1].cpu().tolist())
        all_det_labels.extend([1 if is_adv else 0] * labels.size(0))
        all_cls_preds.extend(cls_preds.cpu().tolist())
        all_true_labels.extend(labels.cpu().tolist())

    return compute_all_metrics(all_det_probs, all_det_labels,
                                all_cls_preds, all_true_labels, threshold)

@torch.no_grad()
def evaluate_adaptive_attack(detector, backbone, dataloader, device, threshold,
                              attack_obj, attack_name):
    detector.eval()
    backbone.eval()
    total = 0
    detected_total = 0
    evaded_misclassified_total = 0
    accepted_correct_total = 0

    desc = f'Adaptive eval {attack_name}'
    for images, labels in tqdm(dataloader, desc=desc):
        images, labels = images.to(device), labels.to(device)
        adv_images = attack_obj(images, labels)
        with torch.no_grad():
            cls_preds = backbone(adv_images).argmax(dim=1)
        probs, _ = detector.predict(adv_images, labels)
        det_probs = probs[:, 1]
        detected = det_probs >= threshold
        evaded = ~detected
        misclassified = cls_preds != labels
        accepted_correct = evaded & (~misclassified)

        n = labels.size(0)
        total += n
        detected_total += detected.sum().item()
        evaded_misclassified_total += (evaded & misclassified).sum().item()
        accepted_correct_total += accepted_correct.sum().item()

    tpr = detected_total / total if total > 0 else 0.0
    aamr = evaded_misclassified_total / total if total > 0 else 0.0
    ra = (detected_total + accepted_correct_total) / total if total > 0 else 0.0
    return {'RA': ra, 'TPR': tpr, 'AAMR': aamr}

def run_experiment_from_config(config_path, device=None):
    with open(config_path, 'r', encoding='utf-8') as f:
        exp_cfg = yaml.safe_load(f)

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger = setup_logger('evaluate', exp_cfg.get('output_dir', 'outputs'))
    logger.info(f'Running experiment: {exp_cfg.get("title", config_path)}')
    logger.info(f'Device: {device}')

    _, _, test_loader = get_cifar10_loaders(
        batch_size=exp_cfg.get('batch_size', 128),
        eval_samples=exp_cfg.get('eval_samples', 1000))

    return device, test_loader, logger

def run_standard_attacks(backbone, detector, test_loader, device, threshold,
                          attacks_config, logger):
    results = {}
    for attack_group in ['white_box', 'black_box']:
        if attack_group not in attacks_config:
            continue
        for attack_spec in attacks_config[attack_group]:
            name = attack_spec['name']
            logger.info(f'Running {name}...')
            try:
                attack_obj = build_standard_attack(backbone, attack_spec, device)
                metrics = evaluate_detector(
                    detector, backbone, test_loader, device, threshold,
                    attack_obj=attack_obj, attack_name=name)
                results[name] = metrics
                logger.info(f'  {name}: FPR={metrics["FPR"]:.4f} ADR={metrics["ADR"]:.4f} '
                           f'AAMR={metrics["AAMR"]:.4f} DSR={metrics["DSR"]:.4f}')
            except Exception as e:
                logger.error(f'  {name} failed: {e}')
    return results

def run_adaptive_attacks(backbone, detector, test_loader, device, threshold,
                          adaptive_cfg, logger):
    gamma_values = adaptive_cfg.get('gamma_values', [0.1, 0.5, 1.0, 2.0, 5.0])
    restarts = adaptive_cfg.get('restarts', 20)
    steps = adaptive_cfg.get('steps', 100)
    alpha = adaptive_cfg.get('alpha', (8/255)/4)
    beta = adaptive_cfg.get('surrogate_beta', 25.0)

    results = []
    bpda_rows = []

    for gamma in gamma_values:
        logger.info(f'SS-PGD gamma={gamma}...')
        attacker = AdaptiveAttack_SSPGD(
            classifier=backbone, detector=detector,
            eps=8/255, alpha=alpha, steps=steps, gamma=gamma,
            n_restarts=restarts, surrogate_mode='smooth_surrogate',
            beta=beta, device=device)
        metrics = evaluate_adaptive_attack(
            detector, backbone, test_loader, device, threshold,
            attacker, f'SS-PGD gamma={gamma}')
        row = {'Attack': 'SS-PGD', 'gamma': gamma, **metrics}
        results.append(row)
        bpda_rows.append(row)
        logger.info(f'  RA={metrics["RA"]:.4f} TPR={metrics["TPR"]:.4f} AAMR={metrics["AAMR"]:.4f}')

    if bpda_rows:
        gamma_star = min(bpda_rows, key=lambda x: x['RA'])['gamma']
        logger.info(f'gamma* = {gamma_star}')

        logger.info(f'Threshold-Targeted gamma*={gamma_star}...')
        th_attacker = ThresholdTargetedAttack(
            classifier=backbone, detector=detector, threshold=threshold,
            eps=8/255, alpha=alpha, steps=steps,
            lambda_det=adaptive_cfg.get('lambda_det', 5.0),
            margin=adaptive_cfg.get('margin', 0.1),
            n_restarts=restarts, beta=beta, device=device)
        th_metrics = evaluate_adaptive_attack(
            detector, backbone, test_loader, device, threshold,
            th_attacker, f'Threshold-Targeted gamma*={gamma_star}')
        results.append({'Attack': 'Threshold-Targeted', 'gamma': gamma_star, **th_metrics})

        logger.info(f'EOT+SS gamma*={gamma_star}...')
        eot_attacker = EOT_SS_Attack(
            classifier=backbone, detector=detector,
            eps=8/255, alpha=alpha, steps=steps, gamma=gamma_star,
            n_restarts=restarts, eot_samples=adaptive_cfg.get('eot_samples', 30),
            beta=beta, device=device)
        eot_metrics = evaluate_adaptive_attack(
            detector, backbone, test_loader, device, threshold,
            eot_attacker, f'EOT+SS gamma*={gamma_star}')
        results.append({'Attack': 'EOT+SS', 'gamma': gamma_star, **eot_metrics})

    return results, gamma_star if bpda_rows else None

