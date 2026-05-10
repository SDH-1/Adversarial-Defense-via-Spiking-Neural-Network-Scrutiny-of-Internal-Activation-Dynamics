import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset, Dataset
from torchvision import models
from tqdm import tqdm
import os
import numpy as np
import csv
import json
import logging
from datetime import datetime
import torchattacks

from original_res_model import get_original_resnet50_cifar10
from dpn_tnea_res_architecture_advanced import DPN_TNEA_ResNet_Advanced
from train_dpn_tnea_advanced import get_transforms_cifar10

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]
EPS = 8 / 255
TEST_SIZE = 500

SURROGATE_CHECKPOINTS = {
    'resnet18': '../../checkpoints/surrogate_resnet18_cifar10_fixed.pth',
    'mobilenetv2': '../../checkpoints/surrogate_mobilenetv2_cifar10_fixed.pth',
}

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

class NormWrapper(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.norm = transforms.Normalize(mean, std)

    def forward(self, x):
        return self.model(self.norm(x))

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

logger, TIMESTAMP = setup_logger('transfer_attack_fixed')

def build_surrogate_resnet18(num_classes=10):
    model = models.resnet18(weights='IMAGENET1K_V1')
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def build_surrogate_mobilenetv2(num_classes=10):
    model = models.mobilenet_v2(weights='IMAGENET1K_V1')
    model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False)
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model

def train_surrogate(model, train_loader, device, epochs=15, lr=0.01, model_name='surrogate'):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_acc = 0.0
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0
        progress_bar = tqdm(train_loader, desc=f'{model_name} Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
            progress_bar.set_postfix_str(f'Loss:{loss.item():.4f} Acc:{100*correct/total:.2f}%')
        scheduler.step()
        acc = 100 * correct / total
        logger.info(f'{model_name} Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, Acc={acc:.2f}%')
        print(f'{model_name} Epoch {epoch+1}/{epochs}: Acc={acc:.2f}%')
        if acc > best_acc:
            best_acc = acc
    return best_acc

def evaluate_accuracy(model, test_loader, device, model_name='model'):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc=f'{model_name} clean acc', leave=False):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)
    acc = 100 * correct / total
    logger.info(f'{model_name} clean accuracy: {acc:.2f}%')
    print(f'{model_name} clean accuracy: {acc:.2f}%')
    return acc

def calibrate_threshold(original_model, dpn_tnea_detector, test_loader_pixel, device, target_fpr=0.01):
    probs = []
    for images_pixel, labels in tqdm(test_loader_pixel, desc="Threshold Calibration", leave=False):
        images_pixel = images_pixel.to(device)
        labels = labels.to(device)
        images_norm = norm_transform(images_pixel)
        with torch.enable_grad():
            images_g = images_norm.detach().requires_grad_(True)
            det_logits, _, _ = dpn_tnea_detector(images_g, ann_labels_for_sensitivity_calc=labels)
            det_probs = torch.softmax(det_logits, dim=1)[:, 1]
            probs.extend(det_probs.detach().cpu().tolist())
    if len(probs) == 0:
        return 0.5
    q = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(np.array(probs, dtype=np.float64), q))

def evaluate_transfer(target_model, dpn_tnea_detector, test_loader_pixel, device,
                       surrogate_model, surrogate_wrapper, detection_threshold, surrogate_name):
    target_model.eval()
    dpn_tnea_detector.eval()
    surrogate_model.eval()

    pgd_attacker = torchattacks.PGD(
        surrogate_wrapper, eps=EPS, alpha=EPS/4, steps=100
    )

    total = 0
    detected_total = 0
    evaded_misclassified_total = 0
    accepted_correct_total = 0
    cls_correct = 0
    total_l2 = 0.0
    total_linf = 0.0

    progress_bar = tqdm(test_loader_pixel, desc=f"Transfer: {surrogate_name} -> ResNet50+DPN")

    for images_pixel, labels in progress_bar:
        images_pixel = images_pixel.to(device)
        labels = labels.to(device)

        adv_pixel = pgd_attacker(images_pixel, labels)
        adv_pixel = torch.clamp(adv_pixel, 0, 1)

        diff_pixel = adv_pixel - images_pixel
        l2_norm = diff_pixel.view(images_pixel.size(0), -1).norm(p=2, dim=1)
        linf_norm = diff_pixel.view(images_pixel.size(0), -1).abs().max(dim=1)[0]
        total_l2 += l2_norm.sum().item()
        total_linf += linf_norm.sum().item()

        adv_norm = norm_transform(adv_pixel)

        with torch.no_grad():
            cls_preds = target_model(adv_norm).argmax(dim=1)
            cls_correct += (cls_preds == labels).sum().item()

        with torch.enable_grad():
            adv_g = adv_norm.detach().requires_grad_(True)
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
            f"RA:{ra*100:.1f}% TPR:{tpr*100:.1f}% AAMR:{aamr*100:.1f}% Cls:{100*cls_correct/total:.1f}%"
        )

    n = total
    ra = (detected_total + accepted_correct_total) / n if n > 0 else 0.0
    tpr = detected_total / n if n > 0 else 0.0
    aamr = evaded_misclassified_total / n if n > 0 else 0.0
    cls_acc = cls_correct / n if n > 0 else 0.0
    avg_l2 = total_l2 / n if n > 0 else 0.0
    avg_linf = total_linf / n if n > 0 else 0.0
    return ra, tpr, aamr, cls_acc, avg_l2, avg_linf

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    print(f"Device: {device}")

    transform_train_surr = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])
    transform_test_surr = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_full = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train_surr)
    train_subset = Subset(train_full, list(range(min(20000, len(train_full)))))
    train_loader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)

    test_full = datasets.CIFAR10(root='./data', train=False, download=True)
    test_subset = Subset(test_full, list(range(min(TEST_SIZE, len(test_full)))))
    test_pixel = PixelDataset(test_subset)
    test_loader_pixel = DataLoader(test_pixel, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    test_surr_subset = Subset(datasets.CIFAR10(root='./data', train=False, download=False, transform=transform_test_surr),
                               list(range(min(TEST_SIZE, len(test_full)))))
    test_loader_surr = DataLoader(test_surr_subset, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

    logger.info(f"Test samples: {len(test_pixel)}")
    print(f"Test samples: {len(test_pixel)}")

    surrogate_configs = [
        ('ResNet-18', build_surrogate_resnet18, SURROGATE_CHECKPOINTS['resnet18']),
        ('MobileNetV2', build_surrogate_mobilenetv2, SURROGATE_CHECKPOINTS['mobilenetv2']),
    ]

    surrogate_models = {}
    for name, build_fn, ckpt_path in surrogate_configs:
        model = build_fn(num_classes=10).to(device)
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            logger.info(f"{name} loaded from {ckpt_path}")
            print(f"{name} loaded from {ckpt_path}")
        else:
            logger.info(f"Training {name} from scratch (pretrained + fine-tune)...")
            print(f"Training {name} ...")
            train_surrogate(model, train_loader, device, epochs=15, lr=0.01, model_name=name)
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"{name} saved to {ckpt_path}")
            print(f"{name} saved to {ckpt_path}")
        acc = evaluate_accuracy(model, test_loader_surr, device, name)
        surrogate_models[name] = model
        surrogate_models[name + '_acc'] = acc

    original_resnet = get_original_resnet50_cifar10(num_classes=10).to(device)
    original_resnet.load_state_dict(torch.load("../../checkpoints/original_resnet50_cifar10_pretrained.pth", map_location=device))
    original_resnet.eval()
    target_acc = evaluate_accuracy(original_resnet, test_loader_surr, device, 'Target ResNet50')
    logger.info(f"Target ResNet50 clean accuracy: {target_acc:.2f}%")
    print(f"Target ResNet50 clean accuracy: {target_acc:.2f}%")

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

    threshold = calibrate_threshold(original_resnet, dpn_tnea_detector, test_loader_pixel, device, target_fpr=0.01)
    logger.info(f"Detection threshold (1% FPR): {threshold:.6f}")
    print(f"Detection threshold (1% FPR): {threshold:.6f}")

    results = []
    for name, _, ckpt_path in surrogate_configs:
        surrogate_model = surrogate_models[name]
        surrogate_acc = surrogate_models[name + '_acc']
        surrogate_wrapper = NormWrapper(surrogate_model, CIFAR10_MEAN, CIFAR10_STD).to(device)

        logger.info(f"\n{'='*60}\nTransfer: {name} -> ResNet50+DPN-TNEA\n{'='*60}")
        print(f"\n{'='*60}\nTransfer: {name} -> ResNet50+DPN-TNEA\n{'='*60}")

        ra, tpr, aamr, cls_acc, avg_l2, avg_linf = evaluate_transfer(
            original_resnet, dpn_tnea_detector, test_loader_pixel, device,
            surrogate_model, surrogate_wrapper, threshold, name
        )

        logger.info(f"Transfer {name}: RA={ra*100:.2f}% TPR={tpr*100:.2f}% AAMR={aamr*100:.2f}% ClsAcc={cls_acc*100:.1f}% L2={avg_l2:.4f} Linf={avg_linf:.6f}")
        print(f"Transfer {name}: RA={ra*100:.2f}% TPR={tpr*100:.2f}% AAMR={aamr*100:.2f}% ClsAcc={cls_acc*100:.1f}% L2(pixel)={avg_l2:.4f} Linf(pixel)={avg_linf:.6f}")

        results.append({
            'Surrogate Model': name,
            'Surrogate Clean Acc (%)': round(surrogate_acc, 2),
            'Target Model': 'ResNet50+DPN-TNEA',
            'Attack': 'PGD-100 (eps=8/255)',
            'RA (%)': round(ra * 100, 3),
            'TPR (%)': round(tpr * 100, 3),
            'AAMR (%)': round(aamr * 100, 3),
            'Cls Acc on Adv (%)': round(cls_acc * 100, 2),
            'Avg L2 (pixel)': round(avg_l2, 4),
            'Avg Linf (pixel)': round(avg_linf, 6),
        })

    logger.info("\n" + "=" * 80)
    logger.info("TRANSFER ATTACK RESULTS (FIXED)")
    logger.info("=" * 80)
    print("\n" + "=" * 80)
    print("TRANSFER ATTACK RESULTS (FIXED)")
    print("=" * 80)
    header = f"{'Surrogate':<16} {'SurrAcc':>8} {'RA(%)':>8} {'TPR(%)':>8} {'AAMR(%)':>8} {'ClsAcc(%)':>10} {'L2':>8} {'Linf':>10}"
    print(header)
    print("-" * 80)
    for r in results:
        line = f"{r['Surrogate Model']:<16} {r['Surrogate Clean Acc (%)']:>8.2f} {r['RA (%)']:>8.2f} {r['TPR (%)']:>8.2f} {r['AAMR (%)']:>8.2f} {r['Cls Acc on Adv (%)']:>10.2f} {r['Avg L2 (pixel)']:>8.4f} {r['Avg Linf (pixel)']:>10.6f}"
        logger.info(line)
        print(line)
    print("=" * 80)

    os.makedirs('logs', exist_ok=True)
    csv_path = f'logs/transfer_attack_fixed_{TIMESTAMP}.csv'
    json_path = f'logs/transfer_attack_fixed_{TIMESTAMP}.json'

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'Surrogate Model', 'Surrogate Clean Acc (%)', 'Target Model',
            'Attack', 'RA (%)', 'TPR (%)', 'AAMR (%)', 'Cls Acc on Adv (%)',
            'Avg L2 (pixel)', 'Avg Linf (pixel)'
        ])
        writer.writeheader()
        writer.writerows(results)

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'target_model': 'ResNet50+DPN-TNEA',
            'target_clean_accuracy': round(target_acc, 2),
            'detection_threshold_fpr_0.01': threshold,
            'attack': 'PGD-100 (eps=8/255)',
            'results': results
        }, f, ensure_ascii=False, indent=2)

    logger.info(f"Results saved to {csv_path}")
    print(f"Results saved to {csv_path}")

    dpn_tnea_detector._remove_hooks()
    logger.info("\nTransfer Attack FIXED completed.")
    print("\nTransfer Attack FIXED completed.")

if __name__ == '__main__':
    main()

