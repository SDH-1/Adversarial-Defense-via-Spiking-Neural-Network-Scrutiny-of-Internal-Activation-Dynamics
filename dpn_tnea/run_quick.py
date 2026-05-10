import argparse
import torch
import torchvision.models as models

from .detector import DPNTNEADetector
from .calibrate import calibrate_threshold
from .metrics import compute_all_metrics
from .data import get_cifar10_loaders
from . import config as cfg
import torchattacks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    backbone = models.vgg16_bn(num_classes=10).to(device)
    backbone.features[0] = torch.nn.Conv2d(3, 64, kernel_size=3, padding=1)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    probe_keys = cfg.PROBE_CONFIGS['vgg16']['layer_names']

    def probe_getter(model, key):
        idx = int(key.split('.')[-1])
        return model.features[idx]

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

    detector.dpn.weight_mlp.load_state_dict(ckpt['dpn_frontend_state_dict']['echo_weight_mlp'])
    detector.tnea.load_state_dict(ckpt['snn_audit_state_dict'])
    detector._register_hooks()

    _, _, test_loader = get_cifar10_loaders(batch_size=args.batch_size)

    threshold = calibrate_threshold(detector, test_loader, device, target_fpr=0.01)
    print(f'Calibrated threshold (1% FPR): {threshold:.6f}')

    all_probs, all_preds, all_labels = [], [], []
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        probs, _ = detector.predict(images, labels)
        with torch.no_grad():
            cls_preds = backbone(images).argmax(dim=1)
        all_probs.extend(probs[:, 1].cpu().tolist())
        all_preds.extend(cls_preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    det_labels_clean = [0] * len(all_labels)
    metrics_clean = compute_all_metrics(all_probs, det_labels_clean, all_preds, all_labels, threshold)
    print(f'Clean - FPR: {metrics_clean["FPR"]:.4f}, StdRA: {metrics_clean["StdRA"]:.4f}')

    pgd = torchattacks.PGD(backbone, eps=8/255, alpha=2/255, steps=20)
    all_probs_adv, all_preds_adv, all_labels_adv = [], [], []
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        adv_images = pgd(images, labels)
        probs, _ = detector.predict(adv_images, labels)
        with torch.no_grad():
            cls_preds = backbone(adv_images).argmax(dim=1)
        all_probs_adv.extend(probs[:, 1].cpu().tolist())
        all_preds_adv.extend(cls_preds.cpu().tolist())
        all_labels_adv.extend(labels.cpu().tolist())

    det_labels_adv = [1] * len(all_labels_adv)
    all_probs_all = all_probs + all_probs_adv
    all_labels_all = det_labels_clean + det_labels_adv
    all_preds_all = all_preds + all_preds_adv
    all_true_all = all_labels + all_labels_adv

    metrics = compute_all_metrics(all_probs_all, all_labels_all, all_preds_all, all_true_all, threshold)
    print(f'PGD(eps=8/255) - FPR: {metrics["FPR"]:.4f}, ADR: {metrics["ADR"]:.4f}, '
          f'AAMR: {metrics["AAMR"]:.4f}, DSR: {metrics["DSR"]:.4f}, AUROC: {metrics["AUROC"]:.4f}')
    print()
    print('Evaluation completed successfully.')

if __name__ == '__main__':
    main()

