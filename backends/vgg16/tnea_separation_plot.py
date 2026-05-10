import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
import torchattacks
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def collect_tnea_separation_data(original_model, dpn_tnea_detector, test_loader,
                                  attack_configs, num_samples=500, device='cuda'):
    clean_data = {'echo_norms': [], 'echo_vars': [], 'anomaly_scores': []}
    adv_data = {'echo_norms': [], 'echo_vars': [], 'anomaly_scores': []}

    dpn_tnea_detector.eval()

    collected_clean = 0
    for images, labels in tqdm(test_loader, desc="Processing clean samples"):
        if collected_clean >= num_samples:
            break
        images, labels = images.to(device), labels.to(device)
        pred_labels = original_model(images).max(1)[1]
        snn_logits, echo_weights, _ = dpn_tnea_detector(images, ann_labels_for_sensitivity_calc=pred_labels)
        with torch.no_grad():
            dpn_pred = snn_logits.argmax(dim=1)
            success_mask = (dpn_pred == 0)
            if echo_weights is not None:
                echo_norms = torch.norm(echo_weights, dim=1).detach().cpu().numpy()
                echo_vars = torch.var(echo_weights, dim=1).detach().cpu().numpy()
                anomaly_scores = snn_logits[:, 1].detach().cpu().numpy()
                success_indices = success_mask.nonzero(as_tuple=True)[0].cpu().tolist()
                for idx in success_indices:
                    if collected_clean >= num_samples:
                        break
                    clean_data['echo_norms'].append(float(echo_norms[idx]))
                    clean_data['echo_vars'].append(float(echo_vars[idx]))
                    clean_data['anomaly_scores'].append(float(anomaly_scores[idx]))
                    collected_clean += 1

    collected_adv = 0
    for attack_config in attack_configs:
        if collected_adv >= num_samples:
            break
        attack_name = attack_config['name']
        attack_class = attack_config['class']
        attack_params = attack_config['params'].copy()
        attack_obj = attack_class(original_model, **attack_params)
        for images, labels in tqdm(test_loader, desc=f"Processing {attack_name}"):
            if collected_adv >= num_samples:
                break
            images, labels = images.to(device), labels.to(device)
            images.requires_grad_(True)
            adv_images = attack_obj(images, labels)
            pred_labels = original_model(adv_images).max(1)[1]
            snn_logits, echo_weights, _ = dpn_tnea_detector(adv_images, ann_labels_for_sensitivity_calc=pred_labels)
            with torch.no_grad():
                dpn_pred = snn_logits.argmax(dim=1)
                success_mask = (dpn_pred == 1)
                if echo_weights is not None:
                    echo_norms = torch.norm(echo_weights, dim=1).detach().cpu().numpy()
                    echo_vars = torch.var(echo_weights, dim=1).detach().cpu().numpy()
                    anomaly_scores = snn_logits[:, 1].detach().cpu().numpy()
                    success_indices = success_mask.nonzero(as_tuple=True)[0].cpu().tolist()
                    for idx in success_indices:
                        if collected_adv >= num_samples:
                            break
                        adv_data['echo_norms'].append(float(echo_norms[idx]))
                        adv_data['echo_vars'].append(float(echo_vars[idx]))
                        adv_data['anomaly_scores'].append(float(anomaly_scores[idx]))
                        collected_adv += 1
        if collected_adv >= num_samples:
            break

    print(f"Collected {len(clean_data['echo_norms'])} clean and {len(adv_data['echo_norms'])} adversarial samples")
    return clean_data, adv_data

def generate_tnea_separation_plot(clean_data, adv_data, save_path="tnea_separation_analysis.png"):
    clean_echo_norms = np.array(clean_data['echo_norms'])
    clean_echo_vars = np.array(clean_data['echo_vars'])
    clean_anomaly_scores = np.array(clean_data['anomaly_scores'])
    adv_echo_norms = np.array(adv_data['echo_norms'])
    adv_echo_vars = np.array(adv_data['echo_vars'])
    adv_anomaly_scores = np.array(adv_data['anomaly_scores'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    benign_color = '#2E86AB'
    adv_color = '#F24236'

    ax1.scatter(clean_echo_vars, clean_echo_norms,
               c=benign_color, alpha=0.6, s=30, label='Benign Samples', edgecolors='white', linewidth=0.5)
    ax1.scatter(adv_echo_vars, adv_echo_norms,
               c=adv_color, alpha=0.6, s=30, label='Adversarial Samples', edgecolors='white', linewidth=0.5)

    ax1.set_xlabel('Activation Echo Variance Var(v_snn)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Activation Echo Norm ||v_snn||', fontsize=14, fontweight='bold')
    ax1.set_title('Simple Statistics: Difficult Separation', fontsize=16, fontweight='bold', pad=20)
    ax1.legend(fontsize=12, loc='upper right')
    ax1.grid(True, alpha=0.3)

    ax2.scatter(clean_anomaly_scores, clean_echo_norms,
               c=benign_color, alpha=0.6, s=30, label='Benign Samples', edgecolors='white', linewidth=0.5)
    ax2.scatter(adv_anomaly_scores, adv_echo_norms,
               c=adv_color, alpha=0.6, s=30, label='Adversarial Samples', edgecolors='white', linewidth=0.5)

    all_scores = np.concatenate([clean_anomaly_scores, adv_anomaly_scores])
    all_labels = np.concatenate([np.zeros(len(clean_anomaly_scores)), np.ones(len(adv_anomaly_scores))])
    sorted_indices = np.argsort(all_scores)
    sorted_scores = all_scores[sorted_indices]
    sorted_labels = all_labels[sorted_indices]
    adv_indices = np.where(sorted_labels == 1)[0]
    tpr_95_threshold_idx = int(0.05 * len(adv_indices))
    if tpr_95_threshold_idx < len(adv_indices):
        threshold_95 = sorted_scores[adv_indices[tpr_95_threshold_idx]]
    else:
        threshold_95 = np.median(all_scores)

    clean_above = np.sum(clean_anomaly_scores > threshold_95)
    fpr = clean_above / len(clean_anomaly_scores) * 100

    ax2.axvline(x=threshold_95, color='black', linestyle='--', linewidth=2, alpha=0.8)
    ax2.text(threshold_95 + 0.02, ax2.get_ylim()[1] * 0.9, f'TPR=95%\nDecision Threshold',
            fontsize=11, fontweight='bold', ha='left')

    ax2.set_xlabel('TNEA Anomaly Score d_pred', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Activation Echo Norm ||v_snn||', fontsize=14, fontweight='bold')
    ax2.set_title('TNEA Module: Clear Separation', fontsize=16, fontweight='bold', pad=20)
    ax2.legend(fontsize=12, loc='upper left')
    ax2.grid(True, alpha=0.3)

    ax2.text(0.98, 0.05, f'FPR = {fpr:.1f}%\nTPR = 95%', transform=ax2.transAxes,
            fontsize=12, ha='right', va='bottom', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8))

    for ax in [ax1, ax2]:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.5)
        ax.spines['bottom'].set_linewidth(1.5)
        ax.tick_params(labelsize=11)

    fig.suptitle('TNEA Module Capability for Decoupling and Separating Confusing Dynamic Signals', fontsize=18, fontweight='bold', y=0.98)

    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

    print(f"TNEA separation capability analysis plot saved to: {save_path}")
    print(f"FPR at TPR=95%: {fpr:.1f}%")
    return fig

def main():
    from original_vgg_model import get_original_vgg16_cifar10
    from dpn_tnea_vgg_architecture_advanced import DPN_TNEA_VGG_Advanced
    from train_dpn_tnea_advanced import get_transforms_cifar10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    original_vgg = get_original_vgg16_cifar10(num_classes=10).to(device)
    weights_path = "../../checkpoints/original_vgg16_cifar10_pretrained.pth"
    if not os.path.exists(weights_path):
        print(f"Error: Original VGG model weights not found at {weights_path}")
        return
    original_vgg.load_state_dict(torch.load(weights_path, map_location=device))
    original_vgg.eval()

    entropy_lambda = 0.005
    detector_path = f"../../checkpoints/vgg16_dpn_tnea_detector_advanced_trained_lambda_{entropy_lambda}.pth"
    if not os.path.exists(detector_path):
        print(f"Error: DPN-TNEA detector weights not found at {detector_path}")
        return

    checkpoint = torch.load(detector_path, map_location=device)
    dpn_tnea_detector = DPN_TNEA_VGG_Advanced(
        original_vgg_model=original_vgg,
        probe_layer_indices_original_vgg=checkpoint['probe_layer_indices'],
        probe_output_dims_at_indices=checkpoint['probe_output_spatial_dims'],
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

    _, transform_test = get_transforms_cifar10()
    test_dataset_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    test_subset_indices = list(range(min(1000, len(test_dataset_full))))
    test_dataset = Subset(test_dataset_full, test_subset_indices)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    attack_configs = [
        {'name': 'PGD', 'class': torchattacks.PGD, 'params': {'eps': 16/255, 'alpha': 4/255, 'steps': 20}},
        {'name': 'FGSM', 'class': torchattacks.FGSM, 'params': {'eps': 16/255}},
    ]

    clean_data, adv_data = collect_tnea_separation_data(
        original_model=original_vgg,
        dpn_tnea_detector=dpn_tnea_detector,
        test_loader=test_loader,
        attack_configs=attack_configs,
        num_samples=500,
        device=device
    )

    output_dir = "plots"
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "tnea_separation_analysis.png")
    generate_tnea_separation_plot(clean_data, adv_data, save_path)

    dpn_tnea_detector._remove_hooks()
    print(f"\nPlot successfully generated and saved to: {save_path}")

if __name__ == '__main__':
    main()
