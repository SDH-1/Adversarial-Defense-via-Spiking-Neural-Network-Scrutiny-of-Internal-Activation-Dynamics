import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import os
import numpy as np
import csv
import json
import logging
from datetime import datetime
import foolbox as fb
import torchattacks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from original_res_model import get_original_resnet50_cifar10
from dpn_tnea_res_architecture_advanced import DPN_TNEA_ResNet_Advanced
from train_dpn_tnea_advanced import get_transforms_cifar10

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]
QUERY_BUDGETS = [250, 500, 1000, 1500, 2000]
EPS = 8 / 255
TEST_SIZE = 500
BATCH_SIZE = 50

def setup_logger():
    if not os.path.exists('logs'):
        os.makedirs('logs')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'logs/query_budget_sweep_v2_{timestamp}.log'
    logger = logging.getLogger('query_budget_sweep_v2')
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(log_filename, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

logger = setup_logger()

def linf_clamp(adv_images, clean_images, eps):
    return torch.min(torch.max(adv_images, clean_images - eps), clean_images + eps)

def evaluate_attack_with_detector(original_model, dpn_tnea_detector, test_loader, device,
                                   attack_obj, attack_name, detection_threshold, is_foolbox_attack):
    original_model.eval()
    dpn_tnea_detector.eval()

    total = 0
    detected_total = 0
    evaded_misclassified_total = 0
    accepted_correct_total = 0
    cls_correct_on_adv = 0
    total_l2 = 0.0
    total_linf = 0.0

    desc = f"Q-sweep {attack_name}"
    progress_bar = tqdm(test_loader, desc=desc)

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        if is_foolbox_attack:
            mean_t = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
            std_t = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
            unnorm = torch.clamp(images * std_t + mean_t, 0, 1)
            fmodel = fb.PyTorchModel(
                original_model, bounds=(0, 1),
                preprocessing=dict(mean=CIFAR10_MEAN, std=CIFAR10_STD, axis=-3),
                device=device
            )
            _, adv_unnorm, success = attack_obj(fmodel, unnorm, labels, epsilons=None)
            adv_raw = (adv_unnorm - mean_t) / std_t
            adv_images = linf_clamp(adv_raw, images, EPS)
        else:
            adv_images = attack_obj(images, labels)

        with torch.no_grad():
            cls_preds = original_model(adv_images).argmax(dim=1)
            cls_correct_on_adv += (cls_preds == labels).sum().item()

        diff = adv_images - images
        l2_norm = diff.view(images.size(0), -1).norm(p=2, dim=1)
        linf_norm = diff.view(images.size(0), -1).abs().max(dim=1)[0]
        total_l2 += l2_norm.sum().item()
        total_linf += linf_norm.sum().item()

        with torch.enable_grad():
            adv_g = adv_images.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(adv_g, ann_labels_for_sensitivity_calc=labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1].detach()

        with torch.no_grad():
            detected = det_probs >= detection_threshold
            evaded = ~detected
            misclassified = cls_preds != labels
            accepted_correct = evaded & (~misclassified)

        batch_size = labels.size(0)
        total += batch_size
        detected_total += detected.sum().item()
        evaded_misclassified_total += (evaded & misclassified).sum().item()
        accepted_correct_total += accepted_correct.sum().item()

        ra = (detected_total + accepted_correct_total) / total
        tpr = detected_total / total
        aamr = evaded_misclassified_total / total
        progress_bar.set_postfix_str(
            f"RA:{ra*100:.1f}% TPR:{tpr*100:.1f}% AAMR:{aamr*100:.1f}% Cls:{100*cls_correct_on_adv/total:.1f}%"
        )

    n = total
    ra = (detected_total + accepted_correct_total) / n if n > 0 else 0.0
    tpr = detected_total / n if n > 0 else 0.0
    aamr = evaded_misclassified_total / n if n > 0 else 0.0
    cls_acc = cls_correct_on_adv / n if n > 0 else 0.0
    avg_l2 = total_l2 / n if n > 0 else 0.0
    avg_linf = total_linf / n if n > 0 else 0.0
    return ra, tpr, aamr, cls_acc, avg_l2, avg_linf

def calibrate_threshold(original_model, dpn_tnea_detector, test_loader, device, target_fpr=0.01):
    probs = []
    for images, labels in tqdm(test_loader, desc="Threshold Calibration"):
        images = images.to(device)
        labels = labels.to(device)
        with torch.enable_grad():
            images_g = images.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(images_g, ann_labels_for_sensitivity_calc=labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1]
            probs.extend(det_probs.detach().cpu().tolist())
    if len(probs) == 0:
        return 0.5
    q = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(np.array(probs, dtype=np.float64), q))

def get_hsj_config(budget):
    if budget <= 250:
        return {'steps': 5, 'initial_gradient_eval_steps': 30}
    elif budget <= 500:
        return {'steps': 8, 'initial_gradient_eval_steps': 40}
    elif budget <= 1000:
        return {'steps': 12, 'initial_gradient_eval_steps': 60}
    elif budget <= 1500:
        return {'steps': 15, 'initial_gradient_eval_steps': 80}
    else:
        return {'steps': 20, 'initial_gradient_eval_steps': 80}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    print(f"Device: {device}")

    _, transform_test = get_transforms_cifar10()
    test_dataset_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    test_indices = list(range(min(TEST_SIZE, len(test_dataset_full))))
    test_dataset = Subset(test_dataset_full, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    logger.info(f"Test samples: {len(test_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    original_resnet = get_original_resnet50_cifar10(num_classes=10).to(device)
    weights_path = "../../checkpoints/original_resnet50_cifar10_pretrained.pth"
    original_resnet.load_state_dict(torch.load(weights_path, map_location=device))
    original_resnet.eval()
    logger.info("ResNet50 loaded")
    print("ResNet50 loaded")

    detector_path = "../../checkpoints/resnet50_dpn_tnea_detector_advanced_trained_lambda_0.005.pth"
    checkpoint = torch.load(detector_path, map_location=device, weights_only=False)
    dpn_tnea_detector = DPN_TNEA_ResNet_Advanced(
        original_resnet_model=original_resnet,
        probe_layer_names=checkpoint['probe_layer_names'],
        probe_output_dims_at_names=checkpoint['probe_output_dims_at_names'],
        common_projection_dim=checkpoint['common_projection_dim'],
        snn_hidden_dim1=checkpoint['snn_hidden_dim1'],
        snn_hidden_dim2=checkpoint['snn_hidden_dim2'],
        snn_output_dim=checkpoint['snn_output_dim'],
        snn_num_steps=checkpoint['snn_num_steps'],
        dpn_tau=checkpoint['dpn_tau'],
        device=device
    ).to(device)
    dpn_tnea_detector.dpn_frontend.load_state_dict(checkpoint['dpn_frontend_state_dict'])
    dpn_tnea_detector.snn_audit.load_state_dict(checkpoint['snn_audit_state_dict'])
    dpn_tnea_detector.entropy_lambda = checkpoint['entropy_lambda']
    dpn_tnea_detector.eval()
    logger.info("DPN-TNEA detector loaded")
    print("DPN-TNEA detector loaded")

    threshold = calibrate_threshold(original_resnet, dpn_tnea_detector, test_loader, device, target_fpr=0.01)
    logger.info(f"Detection threshold (1% FPR): {threshold:.6f}")
    print(f"Detection threshold (1% FPR): {threshold:.6f}")

    results = {
        'query_budgets': QUERY_BUDGETS,
        'square_attack': {'ra': [], 'tpr': [], 'aamr': [], 'cls_acc': [], 'avg_l2': [], 'avg_linf': []},
        'hopskipjump': {'ra': [], 'tpr': [], 'aamr': [], 'cls_acc': [], 'avg_l2': [], 'avg_linf': []}
    }

    csv_rows = []

    for budget in QUERY_BUDGETS:
        sep = "=" * 60
        logger.info(f"\n{sep}\nQuery Budget: {budget}\n{sep}")
        print(f"\n{sep}\nQuery Budget: {budget}\n{sep}")

        square_attacker = torchattacks.Square(
            original_resnet, norm='Linf', eps=EPS, n_queries=budget, n_restarts=1
        )
        ra_sq, tpr_sq, aamr_sq, cls_sq, l2_sq, li_sq = evaluate_attack_with_detector(
            original_resnet, dpn_tnea_detector, test_loader, device,
            square_attacker, f"Square(q={budget})", threshold, is_foolbox_attack=False
        )
        results['square_attack']['ra'].append(ra_sq * 100)
        results['square_attack']['tpr'].append(tpr_sq * 100)
        results['square_attack']['aamr'].append(aamr_sq * 100)
        results['square_attack']['cls_acc'].append(cls_sq * 100)
        results['square_attack']['avg_l2'].append(l2_sq)
        results['square_attack']['avg_linf'].append(li_sq)

        logger.info(f"Square(q={budget}): RA={ra_sq*100:.2f}% TPR={tpr_sq*100:.2f}% AAMR={aamr_sq*100:.2f}% Cls={cls_sq*100:.1f}% L2={l2_sq:.3f} Linf={li_sq:.4f}")
        print(f"Square(q={budget}): RA={ra_sq*100:.2f}% TPR={tpr_sq*100:.2f}% AAMR={aamr_sq*100:.2f}% Cls={cls_sq*100:.1f}%")
        csv_rows.append({
            'Attack': 'Square', 'Query Budget': budget,
            'RA (%)': round(ra_sq * 100, 3), 'TPR (%)': round(tpr_sq * 100, 3),
            'AAMR (%)': round(aamr_sq * 100, 3), 'Cls Acc on Adv (%)': round(cls_sq * 100, 3),
            'Avg L2': round(l2_sq, 4), 'Avg Linf': round(li_sq, 6)
        })

        hsj_cfg = get_hsj_config(budget)
        hsj_attacker = fb.attacks.HopSkipJumpAttack(
            steps=hsj_cfg['steps'],
            initial_gradient_eval_steps=hsj_cfg['initial_gradient_eval_steps']
        )
        ra_hsj, tpr_hsj, aamr_hsj, cls_hsj, l2_hsj, li_hsj = evaluate_attack_with_detector(
            original_resnet, dpn_tnea_detector, test_loader, device,
            hsj_attacker, f"HSJ+LinfClip(s={hsj_cfg['steps']},q~{budget})", threshold, is_foolbox_attack=True
        )
        results['hopskipjump']['ra'].append(ra_hsj * 100)
        results['hopskipjump']['tpr'].append(tpr_hsj * 100)
        results['hopskipjump']['aamr'].append(aamr_hsj * 100)
        results['hopskipjump']['cls_acc'].append(cls_hsj * 100)
        results['hopskipjump']['avg_l2'].append(l2_hsj)
        results['hopskipjump']['avg_linf'].append(li_hsj)

        logger.info(f"HSJ+LinfClip(q~{budget}): RA={ra_hsj*100:.2f}% TPR={tpr_hsj*100:.2f}% AAMR={aamr_hsj*100:.2f}% Cls={cls_hsj*100:.1f}% L2={l2_hsj:.3f} Linf={li_hsj:.4f}")
        print(f"HSJ+LinfClip(q~{budget}): RA={ra_hsj*100:.2f}% TPR={tpr_hsj*100:.2f}% AAMR={aamr_hsj*100:.2f}% Cls={cls_hsj*100:.1f}%")
        csv_rows.append({
            'Attack': 'HopSkipJump+LinfClip', 'Query Budget': budget,
            'RA (%)': round(ra_hsj * 100, 3), 'TPR (%)': round(tpr_hsj * 100, 3),
            'AAMR (%)': round(aamr_hsj * 100, 3), 'Cls Acc on Adv (%)': round(cls_hsj * 100, 3),
            'Avg L2': round(l2_hsj, 4), 'Avg Linf': round(li_hsj, 6)
        })

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs('logs', exist_ok=True)

    csv_path = f'logs/query_budget_sweep_v2_{timestamp}.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'Attack', 'Query Budget', 'RA (%)', 'TPR (%)', 'AAMR (%)',
            'Cls Acc on Adv (%)', 'Avg L2', 'Avg Linf'
        ])
        writer.writeheader()
        writer.writerows(csv_rows)

    json_path = f'logs/query_budget_sweep_v2_{timestamp}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"Data saved to {csv_path} and {json_path}")
    print(f"Data saved to {csv_path} and {json_path}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.plot(QUERY_BUDGETS, results['square_attack']['ra'], 'o-', color='#D62728', linewidth=2, markersize=8, label='Square Attack')
    ax.plot(QUERY_BUDGETS, results['hopskipjump']['ra'], 's--', color='#1F77B4', linewidth=2, markersize=8, label='HopSkipJump+LinfClip')
    ax.set_xlabel('Query Budget', fontsize=12)
    ax.set_ylabel('RA (%)', fontsize=12)
    ax.set_title('Robust accuracy vs Query Budget (eps=8/255)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(QUERY_BUDGETS)

    ax = axes[1]
    ax.plot(QUERY_BUDGETS, results['square_attack']['tpr'], 'o-', color='#D62728', linewidth=2, markersize=8, label='Square Attack')
    ax.plot(QUERY_BUDGETS, results['hopskipjump']['tpr'], 's--', color='#1F77B4', linewidth=2, markersize=8, label='HopSkipJump+LinfClip')
    ax.set_xlabel('Query Budget', fontsize=12)
    ax.set_ylabel('TPR (%)', fontsize=12)
    ax.set_title('True Positive Rate vs Query Budget', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(QUERY_BUDGETS)

    ax = axes[2]
    ax.plot(QUERY_BUDGETS, results['square_attack']['aamr'], 'o-', color='#D62728', linewidth=2, markersize=8, label='Square Attack')
    ax.plot(QUERY_BUDGETS, results['hopskipjump']['aamr'], 's--', color='#1F77B4', linewidth=2, markersize=8, label='HopSkipJump+LinfClip')
    ax.set_xlabel('Query Budget', fontsize=12)
    ax.set_ylabel('AAMR (%)', fontsize=12)
    ax.set_title('Adversarial Attack Miss Rate vs Query Budget', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(QUERY_BUDGETS)

    plt.tight_layout()
    fig_path = f'logs/query_budget_sweep_v2_{timestamp}.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    fig.savefig(f'logs/query_budget_sweep_v2_{timestamp}.pdf', bbox_inches='tight')
    logger.info(f"Figure saved to {fig_path}")
    print(f"Figure saved to {fig_path}")
    plt.close()

    logger.info("\n" + "=" * 80)
    logger.info("FINAL SUMMARY - Query Budget Sweep V2 (HSJ unconstrained + Linf clip)")
    logger.info("=" * 80)
    print("\n" + "=" * 80)
    print("FINAL SUMMARY - Query Budget Sweep V2 (HSJ unconstrained + Linf clip)")
    print("=" * 80)
    header = f"{'Budget':<10} {'Sq RA':>8} {'Sq TPR':>8} {'Sq AAMR':>8} {'HSJ RA':>8} {'HSJ TPR':>8} {'HSJ AAMR':>8}"
    print(header)
    print("-" * 80)
    for i, budget in enumerate(QUERY_BUDGETS):
        line = (f"{budget:<10} {results['square_attack']['ra'][i]:>8.2f} "
                f"{results['square_attack']['tpr'][i]:>8.2f} {results['square_attack']['aamr'][i]:>8.2f} "
                f"{results['hopskipjump']['ra'][i]:>8.2f} {results['hopskipjump']['tpr'][i]:>8.2f} "
                f"{results['hopskipjump']['aamr'][i]:>8.2f}")
        logger.info(line)
        print(line)
    print("=" * 80)

    dpn_tnea_detector._remove_hooks()
    logger.info("\nQuery Budget Sweep V2 completed.")
    print("\nQuery Budget Sweep V2 completed.")

if __name__ == '__main__':
    main()

