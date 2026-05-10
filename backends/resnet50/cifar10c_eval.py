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
from collections import defaultdict

from original_res_model import get_original_resnet50_cifar10
from dpn_tnea_res_architecture_advanced import DPN_TNEA_ResNet_Advanced

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]

CORRUPTIONS = [
    'gaussian_noise', 'impulse_noise', 'defocus_blur',
    'motion_blur', 'frost', 'fog', 'contrast'
]
CORRUPTION_DISPLAY = {
    'gaussian_noise': 'Gaussian', 'impulse_noise': 'Impulse',
    'defocus_blur': 'Defocus', 'motion_blur': 'Motion',
    'frost': 'Frost', 'fog': 'Fog', 'contrast': 'Contrast'
}
CATEGORY = {
    'gaussian_noise': 'Noise', 'impulse_noise': 'Noise',
    'defocus_blur': 'Blur', 'motion_blur': 'Blur',
    'frost': 'Weather', 'fog': 'Weather', 'contrast': 'Digital'
}
SEVERITIES = [1, 2, 3, 4, 5]

norm_transform = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)

class CIFAR10CDataset(Dataset):
    def __init__(self, data_dir, corruption, severity):
        file_path = os.path.join(data_dir, f'{corruption}.npy')
        labels_path = os.path.join(data_dir, 'labels.npy')
        all_data = np.load(file_path)
        all_labels = np.load(labels_path)
        n_per_severity = 10000
        start = (severity - 1) * n_per_severity
        end = severity * n_per_severity
        raw = torch.from_numpy(all_data[start:end]).float() / 255.0
        self.data = raw.permute(0, 3, 1, 2)
        self.labels = torch.from_numpy(all_labels[start:end]).long()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i], self.labels[i]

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

logger, TIMESTAMP = setup_logger('cifar10c_eval')

def get_resnet_features(model, loader, device):
    model.eval()
    features = []
    labels_all = []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Extracting features', leave=False):
            images = norm_transform(images.to(device))
            x = model.conv1(images)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            x = torch.flatten(x, 1)
            features.append(x.cpu())
            labels_all.append(labels)
    return torch.cat(features, dim=0), torch.cat(labels_all, dim=0)

class MahalanobisDetector:
    def __init__(self, model, train_loader, device, num_classes=10):
        model.eval()
        feats, labels = get_resnet_features(model, train_loader, device)
        self.means = []
        self.inv_covs = []
        feat_dim = feats.shape[1]
        for c in range(num_classes):
            class_feats = feats[labels == c]
            mean = class_feats.mean(dim=0)
            centered = class_feats - mean
            cov = (centered.T @ centered) / (len(class_feats) - 1)
            cov_diag = torch.diag(cov)
            reg = 0.01 * cov_diag.mean()
            cov_reg = torch.diag(cov_diag + reg)
            try:
                inv_cov = torch.linalg.inv(cov_reg)
            except Exception:
                inv_cov = torch.diag(1.0 / (cov_diag + reg))
            self.means.append(mean.to(device))
            self.inv_covs.append(inv_cov.to(device))
        self.num_classes = num_classes

    def compute_scores(self, model, loader, device):
        model.eval()
        scores = []
        with torch.no_grad():
            for images, _ in tqdm(loader, desc='Mahalanobis scores', leave=False):
                images = norm_transform(images.to(device))
                x = model.conv1(images)
                x = model.bn1(x)
                x = model.relu(x)
                x = model.maxpool(x)
                x = model.layer1(x)
                x = model.layer2(x)
                x = model.layer3(x)
                x = model.layer4(x)
                x = model.avgpool(x)
                x = torch.flatten(x, 1)
                batch_scores = []
                for c in range(self.num_classes):
                    diff = x - self.means[c]
                    m_dist_sq = (diff @ self.inv_covs[c]) * diff
                    m_dist_sq = m_dist_sq.sum(dim=1)
                    batch_scores.append(m_dist_sq)
                batch_scores = torch.stack(batch_scores, dim=1)
                min_dist = batch_scores.min(dim=1)[0]
                scores.append(min_dist.cpu())
        return torch.cat(scores, dim=0)

class MSPDetector:
    def __init__(self, model):
        self.model = model

    def compute_scores(self, loader, device):
        self.model.eval()
        scores = []
        with torch.no_grad():
            for images, _ in tqdm(loader, desc='MSP scores', leave=False):
                images = norm_transform(images.to(device))
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                msp = probs.max(dim=1)[0]
                scores.append(1.0 - msp.cpu())
        return torch.cat(scores, dim=0)

def compute_fpr(scores, threshold):
    return (scores > threshold).float().mean().item() * 100

def calibrate_maha_threshold(maha_detector, model, test_loader, device, target_fpr=0.01):
    scores = maha_detector.compute_scores(model, test_loader, device)
    q = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(scores.numpy(), q))

def calibrate_msp_threshold(msp_detector, test_loader, device, target_fpr=0.01):
    scores = msp_detector.compute_scores(test_loader, device)
    q = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(scores.numpy(), q))

def calibrate_dpn_threshold(original_model, dpn_tnea_detector, test_loader, device, target_fpr=0.01):
    probs = []
    for images, labels in tqdm(test_loader, desc='DPN threshold', leave=False):
        images = norm_transform(images.to(device))
        labels = labels.to(device)
        with torch.no_grad():
            pred_labels = original_model(images).argmax(dim=1)
        with torch.enable_grad():
            images_g = images.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(images_g, ann_labels_for_sensitivity_calc=pred_labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1]
            probs.extend(det_probs.detach().cpu().tolist())
    if len(probs) == 0:
        return 0.5
    q = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(np.array(probs, dtype=np.float64), q))

def dpn_fpr(original_model, dpn_tnea_detector, loader, device, threshold):
    original_model.eval()
    dpn_tnea_detector.eval()
    all_probs = []
    for images, labels in tqdm(loader, desc='DPN-TNEA FPR', leave=False):
        images = norm_transform(images.to(device))
        labels = labels.to(device)
        with torch.no_grad():
            pred_labels = original_model(images).argmax(dim=1)
        with torch.enable_grad():
            images_g = images.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(images_g, ann_labels_for_sensitivity_calc=pred_labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1].detach().cpu()
            all_probs.append(det_probs)
        torch.cuda.empty_cache()
    all_probs = torch.cat(all_probs)
    return (all_probs > threshold).float().mean().item() * 100

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    print(f"Device: {device}")

    cifar10c_dir = './data/CIFAR-10-C'
    if not os.path.exists(cifar10c_dir):
        logger.error(f"CIFAR-10-C data not found at {cifar10c_dir}")
        print(f"ERROR: CIFAR-10-C data not found at {cifar10c_dir}")
        return

    transform_no_norm = transforms.ToTensor()
    train_full = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_no_norm)
    train_loader = DataLoader(train_full, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    test_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_no_norm)
    test_loader_calib = DataLoader(test_full, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    original_resnet = get_original_resnet50_cifar10(num_classes=10).to(device)
    original_resnet.load_state_dict(torch.load("../../checkpoints/original_resnet50_cifar10_pretrained.pth", map_location=device))
    original_resnet.eval()
    logger.info("ResNet50 loaded")
    print("ResNet50 loaded")

    logger.info("Calibrating Mahalanobis detector on train set...")
    print("Calibrating Mahalanobis detector on train set...")
    maha_detector = MahalanobisDetector(original_resnet, train_loader, device, num_classes=10)
    tau_maha = calibrate_maha_threshold(maha_detector, original_resnet, test_loader_calib, device, target_fpr=0.01)
    logger.info(f"Mahalanobis threshold (1% FPR): {tau_maha:.6f}")
    print(f"Mahalanobis threshold (1% FPR): {tau_maha:.6f}")

    logger.info("Calibrating MSP detector on clean test set...")
    print("Calibrating MSP detector on clean test set...")
    msp_detector = MSPDetector(original_resnet)
    tau_msp = calibrate_msp_threshold(msp_detector, test_loader_calib, device, target_fpr=0.01)
    logger.info(f"MSP threshold (1% FPR): {tau_msp:.6f}")
    print(f"MSP threshold (1% FPR): {tau_msp:.6f}")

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
    tau_dpn = calibrate_dpn_threshold(original_resnet, dpn_tnea_detector, test_loader_calib, device, target_fpr=0.01)
    logger.info(f"DPN-TNEA threshold (1% FPR): {tau_dpn:.6f}")
    print(f"DPN-TNEA threshold (1% FPR): {tau_dpn:.6f}")
    logger.info("DPN-TNEA detector loaded")
    print("DPN-TNEA detector loaded")

    total_exp = len(CORRUPTIONS) * len(SEVERITIES)
    exp_idx = 0

    csv_rows = []
    results_by_severity = defaultdict(lambda: defaultdict(dict))

    for sev in SEVERITIES:
        for corr in CORRUPTIONS:
            exp_idx += 1
            logger.info(f"\n[{exp_idx}/{total_exp}] {CORRUPTION_DISPLAY[corr]} Severity {sev}")
            print(f"\n[{exp_idx}/{total_exp}] {CORRUPTION_DISPLAY[corr]} Severity {sev} ({CATEGORY[corr]})")

            ds = CIFAR10CDataset(cifar10c_dir, corr, sev)
            loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

            msp_scores = msp_detector.compute_scores(loader, device)
            fpr_msp = compute_fpr(msp_scores, tau_msp)
            logger.info(f"  ResNet50 MSP FPR: {fpr_msp:.2f}%")
            print(f"  ResNet50 MSP FPR: {fpr_msp:.2f}%")

            maha_scores = maha_detector.compute_scores(original_resnet, loader, device)
            fpr_maha = compute_fpr(maha_scores, tau_maha)
            logger.info(f"  Mahalanobis FPR: {fpr_maha:.2f}%")
            print(f"  Mahalanobis FPR: {fpr_maha:.2f}%")

            fpr_dpn = dpn_fpr(original_resnet, dpn_tnea_detector, loader, device, tau_dpn)
            logger.info(f"  DPN-TNEA FPR: {fpr_dpn:.2f}%")
            print(f"  DPN-TNEA FPR: {fpr_dpn:.2f}%")

            csv_rows.append({
                'Severity': sev,
                'Corruption': CORRUPTION_DISPLAY[corr],
                'Category': CATEGORY[corr],
                'ResNet50 MSP FPR (%)': round(fpr_msp, 2),
                'Mahalanobis FPR (%)': round(fpr_maha, 2),
                'DPN-TNEA FPR (%)': round(fpr_dpn, 2),
            })
            results_by_severity[sev][corr] = {
                'msp': round(fpr_msp, 2),
                'maha': round(fpr_maha, 2),
                'dpn': round(fpr_dpn, 2),
            }

    os.makedirs('logs', exist_ok=True)
    csv_path = f'logs/cifar10c_eval_{TIMESTAMP}.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'Severity', 'Corruption', 'Category',
            'ResNet50 MSP FPR (%)', 'Mahalanobis FPR (%)', 'DPN-TNEA FPR (%)'
        ])
        writer.writeheader()
        writer.writerows(csv_rows)

    json_path = f'logs/cifar10c_eval_{TIMESTAMP}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'thresholds': {
                'msp': tau_msp,
                'mahalanobis': tau_maha,
                'dpn_tnea': tau_dpn
            },
            'results_by_severity': {str(s): v for s, v in results_by_severity.items()},
            'csv_rows': csv_rows
        }, f, ensure_ascii=False, indent=2)

    logger.info(f"\nData saved to {csv_path}")
    print(f"\nData saved to {csv_path}")

    logger.info("\n" + "=" * 100)
    logger.info("FINAL SUMMARY - CIFAR-10-C FPR Evaluation")
    logger.info("=" * 100)
    print("\n" + "=" * 100)
    print("FINAL SUMMARY - CIFAR-10-C FPR Evaluation")
    print("=" * 100)

    for sev in SEVERITIES:
        print(f"\n--- Severity {sev} ---")
        print(f"{'Corruption':<16} {'Category':<10} {'ResNet50':>10} {'Mahalanobis':>12} {'DPN-TNEA':>10}")
        print("-" * 60)
        sev_avgs = {'msp': [], 'maha': [], 'dpn': []}
        for corr in CORRUPTIONS:
            r = results_by_severity[sev][corr]
            print(f"{CORRUPTION_DISPLAY[corr]:<16} {CATEGORY[corr]:<10} {r['msp']:>10.2f} {r['maha']:>12.2f} {r['dpn']:>10.2f}")
            sev_avgs['msp'].append(r['msp'])
            sev_avgs['maha'].append(r['maha'])
            sev_avgs['dpn'].append(r['dpn'])
        print("-" * 60)
        avg_msp = np.mean(sev_avgs['msp'])
        avg_maha = np.mean(sev_avgs['maha'])
        avg_dpn = np.mean(sev_avgs['dpn'])
        print(f"{'Average':<16} {'':<10} {avg_msp:>10.2f} {avg_maha:>12.2f} {avg_dpn:>10.2f}")
        logger.info(f"Severity {sev} Average: MSP={avg_msp:.2f}%, Maha={avg_maha:.2f}%, DPN={avg_dpn:.2f}%")

    print("=" * 100)
    dpn_tnea_detector._remove_hooks()
    logger.info("\nCIFAR-10-C evaluation completed.")
    print("\nCIFAR-10-C evaluation completed.")

if __name__ == '__main__':
    main()

