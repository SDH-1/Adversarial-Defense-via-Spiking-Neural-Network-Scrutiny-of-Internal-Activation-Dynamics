import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
import os
import random
import logging
from datetime import datetime
from tqdm import tqdm

import torchattacks

from .detector import DPNTNEADetector
from .attacks import DTMI_Attack, get_cw_attack
from .data import get_cifar10_loaders
from . import config as cfg

def setup_logger(name='train', log_dir='logs'):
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

def build_attack_pool(backbone, attack_weights, device):
    attacks = {}
    if 'pgd' in attack_weights:
        attacks['pgd'] = torchattacks.PGD(backbone, eps=cfg.TRAIN_ATTACK['eps'],
                                           alpha=cfg.TRAIN_ATTACK['alpha'],
                                           steps=cfg.TRAIN_ATTACK['steps'])
    if 'dtmi' in attack_weights:
        attacks['dtmi'] = DTMI_Attack(backbone, eps=cfg.TRAIN_ATTACK['eps'],
                                       alpha=cfg.TRAIN_ATTACK['alpha'],
                                       steps=cfg.TRAIN_ATTACK['steps'],
                                       DI=True, TI=True,
                                       image_width=32, image_height=32)
    if 'cw' in attack_weights:
        attacks['cw'] = get_cw_attack(backbone)
    return attacks

def train_from_config(config_path, device=None):
    with open(config_path, 'r', encoding='utf-8') as f:
        exp_cfg = yaml.safe_load(f)

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger = setup_logger('train', exp_cfg.get('output_dir', 'outputs'))
    logger.info(f'Training DPN-TNEA from config: {config_path}')
    logger.info(f'Device: {device}')
    logger.info(f'Backend: {exp_cfg["backend"]}, Dataset: {exp_cfg["dataset"]}')

    batch_size = exp_cfg.get('training', {}).get('batch_size', 32)
    epochs = exp_cfg.get('training', {}).get('epochs', 50)
    lr = exp_cfg.get('training', {}).get('lr', 0.001)
    weight_decay = exp_cfg.get('training', {}).get('weight_decay', 0.01)
    train_samples = exp_cfg.get('training', {}).get('train_samples', 30000)

    train_loader, _, _ = get_cifar10_loaders(
        batch_size=batch_size, train_samples=train_samples)

    probes = exp_cfg['probes']
    probe_keys = probes['layer_names']

    backbone = build_backbone(exp_cfg['backend'], exp_cfg['dataset'], device)
    pretrained_path = exp_cfg.get('pretrained_backbone', '')
    if pretrained_path and os.path.exists(pretrained_path):
        logger.info(f'Loading pretrained backbone from {pretrained_path}')
        backbone.load_state_dict(torch.load(pretrained_path, map_location=device))

    def probe_getter(model, key):
        backend = exp_cfg['backend']
        if backend == 'vgg16':
            return model.features[int(key.split('.')[-1])]
        elif backend == 'resnet50':
            return getattr(model, key)
        elif backend == 'wrn3410':
            return getattr(model, key)
        elif backend == 'vit_b16':
            layer_idx = int(key.split('.')[-1])
            return model.encoder.layers[layer_idx]
        else:
            return getattr(model, key)

    detector = DPNTNEADetector(
        backbone=backbone, probe_keys=probe_keys, probe_getter=probe_getter,
        proj_dim=exp_cfg.get('model', {}).get('proj_dim', cfg.TNEA['proj_dim']),
        hidden1=exp_cfg.get('model', {}).get('hidden1', cfg.TNEA['hidden1']),
        hidden2=exp_cfg.get('model', {}).get('hidden2', cfg.TNEA['hidden2']),
        output_dim=exp_cfg.get('model', {}).get('output_dim', cfg.TNEA['output_dim']),
        num_steps=exp_cfg.get('model', {}).get('num_steps', cfg.TNEA['num_steps']),
        lif_threshold=exp_cfg.get('model', {}).get('lif_threshold', cfg.TNEA['lif_threshold']),
        lif_decay=exp_cfg.get('model', {}).get('lif_decay', cfg.TNEA['lif_decay']),
        surrogate_beta=exp_cfg.get('model', {}).get('surrogate_beta', cfg.TNEA['surrogate_beta']),
        dpn_temperature=exp_cfg.get('model', {}).get('dpn_temperature', cfg.TNEA['dpn_tau']),
        contrastive_weight=exp_cfg.get('loss', {}).get('contrastive_weight', cfg.LOSS['contrastive_weight']),
        contrastive_margin=exp_cfg.get('loss', {}).get('contrastive_margin', cfg.LOSS['contrastive_margin']),
        entropy_lambda=exp_cfg.get('loss', {}).get('entropy_lambda', cfg.LOSS['entropy_lambda']),
        device=device
    ).to(device)

    attack_weights = exp_cfg.get('attack_pool', cfg.ATTACK_POOL)
    attack_pool = build_attack_pool(backbone, attack_weights, device)
    attack_names = list(attack_weights.keys())
    attack_probs = list(attack_weights.values())

    optimizer = optim.AdamW(
        list(detector.dpn.parameters()) + list(detector.tnea.parameters()),
        lr=lr, weight_decay=weight_decay)

    total_steps = epochs * len(train_loader)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=total_steps,
        pct_start=0.1, anneal_strategy='cos',
        div_factor=25.0, final_div_factor=1000.0)

    criterion = nn.CrossEntropyLoss()

    best_loss = float('inf')
    patience = 10
    no_improve = 0
    epoch_weights_history = []

    logger.info('Starting training...')
    for epoch in range(epochs):
        detector.train()
        backbone.train()
        for param in backbone.parameters():
            param.requires_grad = True

        running_loss = 0.0
        correct = 0
        total = 0
        all_weights = []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for images, ann_labels in pbar:
            images, ann_labels = images.to(device), ann_labels.to(device)

            split_idx = images.size(0) // 2
            clean_images = images[:split_idx]
            clean_labels = ann_labels[:split_idx]
            adv_source = images[split_idx:]
            adv_source_labels = ann_labels[split_idx:]

            attack_name = np.random.choice(attack_names, p=attack_probs)
            attack_obj = attack_pool[attack_name]

            backbone.eval()
            adv_images = attack_obj(adv_source.clone().requires_grad_(True), adv_source_labels)
            backbone.train()

            use_true = random.random() < cfg.SENSITIVITY['use_true_label_prob']
            if use_true:
                clean_sens_labels = clean_labels
                adv_sens_labels = adv_source_labels
            else:
                with torch.no_grad():
                    clean_sens_labels = backbone(clean_images).max(1)[1]
                    adv_sens_labels = backbone(adv_images).max(1)[1]

            logits_clean, weights_clean, loss_clean = detector(
                clean_images, labels=clean_sens_labels)

            logits_adv, weights_adv, loss_adv = detector(
                adv_images, labels=adv_sens_labels)

            contrastive_loss = detector._compute_contrastive_loss(weights_clean, weights_adv)

            snn_labels = torch.cat([
                torch.zeros(clean_images.size(0), dtype=torch.long, device=device),
                torch.ones(adv_images.size(0), dtype=torch.long, device=device)])

            snn_logits = torch.cat([logits_clean, logits_adv], dim=0)
            cls_loss = criterion(snn_logits, snn_labels)
            total_loss = (loss_clean + loss_adv) / 2.0 + cls_loss + detector.contrastive_weight * contrastive_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            scheduler.step()

            n = snn_labels.size(0)
            running_loss += total_loss.item() * n
            correct += (snn_logits.argmax(1) == snn_labels).sum().item()
            total += n

            if weights_clean is not None:
                all_weights.append(weights_clean.detach().cpu().numpy())

            pbar.set_postfix(loss=f'{total_loss.item():.4f}',
                           acc=f'{100*correct/total:.1f}%',
                           attack=attack_name)

        epoch_loss = running_loss / total
        epoch_acc = 100.0 * correct / total
        avg_weights = np.mean(np.concatenate(all_weights, axis=0), axis=0) if all_weights else None
        weights_str = ', '.join([f'{w:.3f}' for w in avg_weights]) if avg_weights is not None else 'N/A'

        logger.info(f'Epoch {epoch+1}: loss={epoch_loss:.4f} acc={epoch_acc:.2f}% weights=[{weights_str}]')

        if epoch_loss + 1e-4 > best_loss:
            no_improve += 1
            if no_improve >= patience:
                logger.info(f'Early stopping at epoch {epoch+1}')
                break
        else:
            best_loss = epoch_loss
            no_improve = 0

    checkpoint_path = exp_cfg.get('checkpoint_output', 'checkpoints/dpn_tnea_checkpoint.pth')
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    save_dict = {
        'probe_keys': probe_keys,
        'proj_dim': cfg.TNEA['proj_dim'],
        'hidden1': cfg.TNEA['hidden1'],
        'hidden2': cfg.TNEA['hidden2'],
        'output_dim': cfg.TNEA['output_dim'],
        'num_steps': cfg.TNEA['num_steps'],
        'dpn_tau': cfg.TNEA['dpn_tau'],
        'dpn_frontend_state_dict': {'echo_weight_mlp': detector.dpn.weight_mlp.state_dict()},
        'snn_audit_state_dict': detector.tnea.state_dict(),
        'entropy_lambda': detector.entropy_lambda,
        'final_weights': avg_weights.tolist() if avg_weights is not None else None,
        'weights_history': epoch_weights_history,
        'best_loss': best_loss,
        'final_acc': epoch_acc,
        'backend': exp_cfg['backend'],
        'dataset': exp_cfg['dataset']
    }
    torch.save(save_dict, checkpoint_path)
    logger.info(f'Checkpoint saved to {checkpoint_path}')

    detector._remove_hooks()
    return checkpoint_path

def build_backbone(backend, dataset, device):
    import torchvision.models as models

    num_classes = 10 if dataset == 'cifar10' else 1000

    if backend == 'vgg16':
        model = models.vgg16_bn(num_classes=num_classes)
        if dataset == 'cifar10':
            model.features[0] = nn.Conv2d(3, 64, kernel_size=3, padding=1)
    elif backend == 'resnet50':
        model = models.resnet50(num_classes=num_classes)
        if dataset == 'cifar10':
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
    elif backend == 'wrn3410':
        import sys, os
        _backends_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'backends', 'wrn3410')
        if _backends_dir not in sys.path:
            sys.path.insert(0, _backends_dir)
        from original_wide_model import WideResNet
        model = WideResNet(depth=34, num_classes=num_classes, widen_factor=10, dropRate=0.0)
    elif backend == 'vit_b16':
        model = models.vit_b_16(num_classes=num_classes)
        if dataset == 'cifar10':
            model.conv_proj = nn.Conv2d(3, 768, kernel_size=16, stride=16)
    else:
        raise ValueError(f'Unknown backend: {backend}')

    return model.to(device)

