import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset, Dataset
from tqdm import tqdm
import os
import numpy as np
import csv
import json
import logging
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from original_res_model import get_original_resnet50_cifar10
from dpn_tnea_res_architecture_advanced import DPN_TNEA_ResNet_Advanced
from train_dpn_tnea_advanced import get_transforms_cifar10
from detector_aware_square import DetectorAwareSquare

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]
QUERY_BUDGETS = [1000, 2000]
GAMMA_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]
SANITY_CHECK = False
SANITY_PAIRS = []
EPS = 8 / 255
CALIB_SIZE = 1000
TEST_SIZE = 500
BATCH_SIZE = 10

norm_transform = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)

class PixelDataset(Dataset):
    def __init__(self, subset):
        self.data = []
        self.targets = []
        to_tensor = transforms.ToTensor()
        for i in range(len(subset)):
            img, tgt = subset[i]
            self.data.append(to_tensor(img))
            self.targets.append(tgt)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i], self.targets[i]

def setup_logger(name):
    if not os.path.exists('logs'):
        os.makedirs('logs')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'logs/{name}_{timestamp}.log'
    logger = logging.getLogger(name)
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
    return logger, timestamp

logger, TIMESTAMP = setup_logger('detector_aware_square')

def calibrate_threshold(original_model, dpn_tnea_detector, calib_loader_pixel, device, target_fpr=0.01):
    probs = []
    for images_pixel, labels in tqdm(calib_loader_pixel, desc="Threshold Calibration"):
        images_pixel = images_pixel.to(device)
        labels = labels.to(device)
        images_norm = norm_transform(images_pixel)

        with torch.no_grad():
            cls_logits = original_model(images_norm)
            pseudo_labels = cls_logits.argmax(dim=1).detach()

        with torch.enable_grad():
            images_g = images_norm.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(images_g, ann_labels_for_sensitivity_calc=pseudo_labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1]
            probs.extend(det_probs.detach().cpu().tolist())
    if len(probs) == 0:
        return 0.5, 0.1
    probs_array = np.array(probs, dtype=np.float64)
    q = 100.0 * (1.0 - target_fpr)
    threshold = float(np.percentile(probs_array, q))
    sigma_s = float(np.std(probs_array))
    return threshold, sigma_s

def evaluate_detector_aware_square(original_model, dpn_tnea_detector, test_loader_pixel, device,
                                    n_queries, gamma, threshold, sigma_s):
    original_model.eval()
    dpn_tnea_detector.eval()

    attacker = DetectorAwareSquare(
        classifier=original_model,
        detector=dpn_tnea_detector,
        norm_transform=norm_transform,
        eps=EPS,
        n_queries=n_queries,
        threshold=threshold,
        sigma_s=sigma_s,
        gamma=gamma,
        device=device
    )

    total = 0
    detected_total = 0
    evaded_misclassified_total = 0
    accepted_correct_total = 0
    cls_correct = 0
    total_l2 = 0.0
    total_linf = 0.0

    desc = f"DetAwareSq Q={n_queries} gamma={gamma}"
    progress_bar = tqdm(test_loader_pixel, desc=desc)

    for images_pixel, labels in progress_bar:
        images_pixel = images_pixel.to(device)
        labels = labels.to(device)

        adv_pixel = attacker(images_pixel, labels)
        adv_pixel = torch.clamp(adv_pixel, 0, 1)

        diff_pixel = adv_pixel - images_pixel
        l2_norm = diff_pixel.view(images_pixel.size(0), -1).norm(p=2, dim=1)
        linf_norm = diff_pixel.view(images_pixel.size(0), -1).abs().max(dim=1)[0]
        total_l2 += l2_norm.sum().item()
        total_linf += linf_norm.sum().item()

        adv_norm = norm_transform(adv_pixel)

        with torch.no_grad():
            cls_preds = original_model(adv_norm).argmax(dim=1)
            cls_correct += (cls_preds == labels).sum().item()
            pseudo_labels = cls_preds.clone().detach()

        with torch.enable_grad():
            adv_g = adv_norm.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(adv_g, ann_labels_for_sensitivity_calc=pseudo_labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1].detach()

        with torch.no_grad():
            detected = det_probs >= threshold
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
            f"RA:{ra*100:.1f}% TPR:{tpr*100:.1f}% AAMR:{aamr*100:.1f}% Cls:{100*cls_correct/total:.1f}%"
        )

    n = total
    ra = (detected_total + accepted_correct_total) / n if n > 0 else 0.0
    tpr = detected_total / n if n > 0 else 0.0
    aamr = evaded_misclassified_total / n if n > 0 else 0.0
    dsr = (1.0 - aamr) * 100 if n > 0 else 0.0
    adr = tpr * 100 if n > 0 else 0.0
    aamr_pct = aamr * 100 if n > 0 else 0.0
    cls_acc = cls_correct / n if n > 0 else 0.0
    avg_l2 = total_l2 / n if n > 0 else 0.0
    avg_linf = total_linf / n if n > 0 else 0.0

    return ra, tpr, aamr, dsr, adr, aamr_pct, cls_acc, avg_l2, avg_linf

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    print(f"Device: {device}")

    test_full = datasets.CIFAR10(root='./data', train=False, download=True)
    all_indices = list(range(min(CALIB_SIZE + TEST_SIZE, len(test_full))))
    calib_indices = all_indices[:CALIB_SIZE]
    test_indices = all_indices[CALIB_SIZE:CALIB_SIZE + TEST_SIZE]

    calib_subset = Subset(test_full, calib_indices)
    calib_pixel = PixelDataset(calib_subset)
    calib_loader_pixel = DataLoader(calib_pixel, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    logger.info(f"Calibration samples: {len(calib_pixel)}")

    test_subset = Subset(test_full, test_indices)
    test_pixel = PixelDataset(test_subset)
    test_loader_pixel = DataLoader(test_pixel, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    logger.info(f"Test samples: {len(test_pixel)}")
    print(f"Calibration samples: {len(calib_pixel)}, Test samples: {len(test_pixel)}")

    original_resnet = get_original_resnet50_cifar10(num_classes=10).to(device)
    original_resnet.load_state_dict(torch.load("../../checkpoints/original_resnet50_cifar10_pretrained.pth", map_location=device))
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

    threshold, sigma_s = calibrate_threshold(original_resnet, dpn_tnea_detector, calib_loader_pixel, device, target_fpr=0.01)
    logger.info(f"Detection threshold (1% FPR): {threshold:.6f}")
    logger.info(f"Sigma_S (clean anomaly score std): {sigma_s:.6f}")
    print(f"Detection threshold (1% FPR): {threshold:.6f}")
    print(f"Sigma_S (clean anomaly score std): {sigma_s:.6f}")

    results = {}
    csv_rows = []

    if SANITY_CHECK:
        exp_pairs = SANITY_PAIRS
    else:
        exp_pairs = [(b, g) for b in QUERY_BUDGETS for g in GAMMA_VALUES]
    total_exp = len(exp_pairs)
    exp_idx = 0

    for budget, gamma in exp_pairs:
        if budget not in results:
            results[budget] = {}
        exp_idx += 1
        logger.info(f"\n{'='*60}\n[{exp_idx}/{total_exp}] Q={budget}, gamma={gamma}\n{'='*60}")
        print(f"\n{'='*60}\n[{exp_idx}/{total_exp}] Detector-Aware Square: Q={budget}, gamma={gamma}\n{'='*60}")

        ra, tpr, aamr, dsr, adr, aamr_pct, cls_acc, avg_l2, avg_linf = evaluate_detector_aware_square(
            original_resnet, dpn_tnea_detector, test_loader_pixel, device,
            budget, gamma, threshold, sigma_s
        )

        results[budget][gamma] = {
            'RA': ra * 100, 'TPR': tpr * 100, 'AAMR': aamr_pct,
            'DSR': dsr, 'ADR': adr,
            'ClsAcc': cls_acc * 100, 'AvgL2': avg_l2, 'AvgLinf': avg_linf
        }

        logger.info(f"Q={budget} gamma={gamma}: DSR={dsr:.2f}% ADR={adr:.2f}% AAMR={aamr_pct:.2f}% RA={ra*100:.2f}% TPR={tpr*100:.2f}% Cls={cls_acc*100:.1f}%")
        print(f"Q={budget} gamma={gamma}: DSR={dsr:.2f}% ADR={adr:.2f}% AAMR={aamr_pct:.2f}% RA={ra*100:.2f}% TPR={tpr*100:.2f}% Cls={cls_acc*100:.1f}% L2(pixel)={avg_l2:.4f} Linf(pixel)={avg_linf:.6f}")

        csv_rows.append({
            'Attack': 'Detector-Aware Square',
            'Query Budget': budget,
            'Gamma': gamma,
            'DSR (%)': round(dsr, 3),
            'ADR (%)': round(adr, 3),
            'AAMR (%)': round(aamr_pct, 3),
            'RA (%)': round(ra * 100, 3),
            'TPR (%)': round(tpr * 100, 3),
            'Cls Acc on Adv (%)': round(cls_acc * 100, 3),
            'Avg L2 (pixel)': round(avg_l2, 4),
            'Avg Linf (pixel)': round(avg_linf, 6)
        })

    os.makedirs('logs', exist_ok=True)

    logger.info("\n" + "=" * 100)
    logger.info("FINAL SUMMARY - Detector-Aware Square Attack")
    logger.info("=" * 100)
    print("\n" + "=" * 100)
    print("FINAL SUMMARY - Detector-Aware Square Attack")
    print("=" * 100)

    header = f"{'Budget':<10} {'Gamma':<8} {'DSR%':>8} {'ADR%':>8} {'AAMR%':>8} {'RA%':>8} {'TPR%':>8} {'Cls%':>8}"
    print(header)
    print("-" * 90)

    for budget in sorted(results.keys()):
        for gamma in sorted(results[budget].keys()):
            r = results[budget][gamma]
            line = f"{budget:<10} {gamma:<8} {r['DSR']:>8.2f} {r['ADR']:>8.2f} {r['AAMR']:>8.2f} {r['RA']:>8.2f} {r['TPR']:>8.2f} {r['ClsAcc']:>8.1f}"
            logger.info(line)
            print(line)

    print("\n--- Gamma=0 baseline (should match standard Square) ---")
    for budget in sorted(results.keys()):
        if 0.0 in results[budget]:
            r = results[budget][0.0]
            print(f"Q={budget} gamma=0.0: DSR={r['DSR']:.2f}% ADR={r['ADR']:.2f}% AAMR={r['AAMR']:.2f}% Cls={r['ClsAcc']:.1f}%")

    if not SANITY_CHECK:
        print("\n--- Worst-over-gamma Results (excluding gamma=0) ---")
        print(f"{'Budget':<10} {'Worst gamma':<10} {'DSR%':>8} {'ADR%':>8} {'AAMR%':>8}")
        print("-" * 55)
        worst_rows = []
        for budget in sorted(results.keys()):
            nonzero_gammas = [g for g in results[budget].keys() if g > 0]
            if nonzero_gammas:
                worst_gamma = min(nonzero_gammas, key=lambda g: results[budget][g]['DSR'])
                r = results[budget][worst_gamma]
                line = f"{budget:<10} {worst_gamma:<10} {r['DSR']:>8.2f} {r['ADR']:>8.2f} {r['AAMR']:>8.2f}"
                logger.info(f"Worst: {line}")
                print(line)
                worst_rows.append({
                    'Attack': 'Detector-Aware Square (worst gamma)',
                    'Query Budget': budget,
                    'Worst Gamma': worst_gamma,
                    'DSR (%)': round(r['DSR'], 3),
                    'ADR (%)': round(r['ADR'], 3),
                    'AAMR (%)': round(r['AAMR'], 3),
                    'RA (%)': round(r['RA'], 3),
                    'TPR (%)': round(r['TPR'], 3),
                    'Cls Acc on Adv (%)': round(r['ClsAcc'], 3),
                    'Avg L2 (pixel)': round(r['AvgL2'], 4),
                    'Avg Linf (pixel)': round(r['AvgLinf'], 6)
                })

    csv_path = f'logs/detector_aware_square_{TIMESTAMP}.csv'
    json_path = f'logs/detector_aware_square_{TIMESTAMP}.json'

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'Attack', 'Query Budget', 'Gamma',
            'DSR (%)', 'ADR (%)', 'AAMR (%)', 'RA (%)', 'TPR (%)',
            'Cls Acc on Adv (%)', 'Avg L2 (pixel)', 'Avg Linf (pixel)'
        ])
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"Data saved to {csv_path}")
    print(f"Data saved to {csv_path}")

    if not SANITY_CHECK:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for idx, budget in enumerate(sorted(results.keys())):
            gammas = sorted(results[budget].keys())
            dsr_vals = [results[budget][g]['DSR'] for g in gammas]
            aamr_vals = [results[budget][g]['AAMR'] for g in gammas]

            axes[0].plot(gammas, dsr_vals, 'o-', linewidth=2, markersize=8, label=f'Q={budget}')
            axes[1].plot(gammas, aamr_vals, 's--', linewidth=2, markersize=8, label=f'Q={budget}')

        axes[0].set_xlabel('Gamma', fontsize=26, fontname='Times New Roman', fontweight='bold')
        axes[0].set_ylabel('DSR (%)', fontsize=26, fontname='Times New Roman', fontweight='bold')
        axes[0].legend(fontsize=16)
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis='both', which='major', labelsize=22)

        axes[1].set_xlabel('Gamma', fontsize=26, fontname='Times New Roman', fontweight='bold')
        axes[1].set_ylabel('AAMR (%)', fontsize=26, fontname='Times New Roman', fontweight='bold')
        axes[1].legend(fontsize=16)
        axes[1].grid(True, alpha=0.3)
        axes[1].tick_params(axis='both', which='major', labelsize=22)

        plt.tight_layout()
        fig_path = f'logs/detector_aware_square_{TIMESTAMP}.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        fig.savefig(f'logs/detector_aware_square_{TIMESTAMP}.pdf', bbox_inches='tight')
        logger.info(f"Figure saved to {fig_path}")
        print(f"Figure saved to {fig_path}")
        plt.close()

    dpn_tnea_detector._remove_hooks()
    logger.info("\nDetector-Aware Square Attack experiment completed.")
    print("\nDetector-Aware Square Attack experiment completed.")

if __name__ == '__main__':
    main()

