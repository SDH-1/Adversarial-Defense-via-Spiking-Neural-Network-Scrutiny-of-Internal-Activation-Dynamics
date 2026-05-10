import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import random
import os
import sys
import numpy as np
import torchattacks
from custom_attacks import DTMI_Attack
import logging
from datetime import datetime
from torch.backends.cuda import SDPBackend

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from original_vit_model import get_original_vit_b_16_cifar10
from dpn_tnea_vit_architecture_advanced import DPN_TNEA_ViT_Advanced

def setup_logger():

    if not os.path.exists('logs'):
        os.makedirs('logs')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'logs/train_dpn_tnea_{timestamp}.log'

    logger = logging.getLogger('train_dpn_tnea')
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

def get_transforms_cifar10():
    cifar10_mean = (0.4914, 0.4822, 0.4465)
    cifar10_std = (0.2023, 0.1994, 0.2010)

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar10_mean, cifar10_std)
    ])
    return transform_train, transform_test

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_message = f"Using device: {device}"
    logger.info(log_message)
    print(log_message)

    batch_size = 32
    learning_rate_dpn_snn = 0.001
    num_epochs_dpn_snn = 50
    original_vit_weights_path = "../../checkpoints/original_vit_b_16_cifar10_pretrained.pth"

    candidate_probe_indices = [3, 7, 11]

    probe_output_spatial_dims = [(197, 768), (197, 768), (197, 768)]
    common_proj_dim = 256
    snn_hidden1 = 1024
    snn_hidden2 = 512
    snn_out_dim = 2
    snn_steps = 15
    dpn_tau_temperature = 0.5
    entropy_lambda_values = [0.005]
    contrastive_loss_weight = 0.1
    contrastive_margin = 0.3

    log_message = "\n=== TrainingConfig ==="
    logger.info(log_message)
    print(log_message)

    config_info = f"""
    BatchSize: {batch_size}
    Learning Rate: {learning_rate_dpn_snn}
    Training epochs: {num_epochs_dpn_snn}
    Probe layer indices: {candidate_probe_indices}
    Probe output dims: {probe_output_spatial_dims}
    Common projection dim: {common_proj_dim}
    SNN hidden layer dims: [{snn_hidden1}, {snn_hidden2}]
    SNN output dim: {snn_out_dim}
    SNN time steps: {snn_steps}
    DPN temperature: {dpn_tau_temperature}
    Contrastive loss weight: {contrastive_loss_weight}
    Contrastive loss margin: {contrastive_margin}
    """
    logger.info(config_info)
    print(config_info)

    attack_params_dtmi = {
        "eps": 8/255,
        "alpha": 2/255,
        "steps": 7,
        "decay": 1.0,
        "DI": True,
        "TI": True,
        "image_width": 32,
        "image_height": 32
    }

    attack_params_mifgsm_only = {
        "eps": 8/255,
        "alpha": 2/255,
        "steps": 7,
        "decay": 1.0,
        "DI": False,
        "TI": False,
        "image_width": 32,
        "image_height": 32
    }

    attack_params_pgd = {"eps": 8/255, "alpha": 2/255, "steps": 7}

    attack_weights = {
        "pgd": 0.4,
        "dtmi": 0.3,
        "mifgsm_only": 0.3
    }

    best_results = {}

    transform_train, _ = get_transforms_cifar10()
    full_train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)

    subset_indices_snn_train = list(range(min(30000, len(full_train_dataset))))
    train_subset_for_dpn = Subset(full_train_dataset, subset_indices_snn_train)
    train_loader_for_dpn = DataLoader(train_subset_for_dpn, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    print(f"DPN-SNN training samples: {len(train_subset_for_dpn)}")

    original_vit = get_original_vit_b_16_cifar10(num_classes=10).to(device)
    if not os.path.exists(original_vit_weights_path):
        log_message = f"Warning: Original ViT model weights not found at {original_vit_weights_path}. Please ensure this file exists. DPN training may perform poorly."
        logger.warning(log_message)
        print(log_message)
    else:
        log_message = f"Loading original ViT model weights from {original_vit_weights_path}."
        logger.info(log_message)
        print(log_message)
        original_vit.load_state_dict(torch.load(original_vit_weights_path, map_location=device))

    dpn_tnea_detector = DPN_TNEA_ViT_Advanced(
        original_vit_model=original_vit,
        probe_layer_indices_original_vit=candidate_probe_indices,
        probe_output_dims_at_indices=probe_output_spatial_dims,
        common_projection_dim=common_proj_dim,
        snn_hidden_dim1=snn_hidden1,
        snn_hidden_dim2=snn_hidden2,
        snn_output_dim=snn_out_dim,
        snn_num_steps=snn_steps,
        dpn_tau=dpn_tau_temperature,
        device=device,
        contrastive_loss_weight=contrastive_loss_weight,
        contrastive_margin=contrastive_margin
    ).to(device)

    dpn_tnea_detector.entropy_lambda = entropy_lambda_values[0]

    optimizer_dpn_snn = optim.AdamW(
        list(dpn_tnea_detector.dpn_frontend.parameters()) +
        list(dpn_tnea_detector.snn_audit.parameters()),
        lr=learning_rate_dpn_snn,
        weight_decay=0.01
    )
    criterion_snn = nn.CrossEntropyLoss()

    num_warmup_steps = 5 * len(train_loader_for_dpn)
    num_training_steps = num_epochs_dpn_snn * len(train_loader_for_dpn)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer_dpn_snn,
        max_lr=learning_rate_dpn_snn,
        total_steps=num_training_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1000.0
    )

    attacks_for_training = {
        "dtmi": DTMI_Attack(original_vit, **attack_params_dtmi),
        "mifgsm_only": DTMI_Attack(original_vit, **attack_params_mifgsm_only),
        "pgd": torchattacks.PGD(original_vit, **attack_params_pgd)
    }

    print("Starting DPN-TNEA detector training (with contrastive loss and enhanced PGD training)...")

    patience = 10
    min_delta = 0.0001
    best_loss = float('inf')
    epochs_without_improvement = 0

    epoch_weights_history = []

    for epoch in range(num_epochs_dpn_snn):
        dpn_tnea_detector.train()
        original_vit.train()
        for param in original_vit.parameters():
            param.requires_grad = True

        running_loss = 0.0
        running_contrastive_loss = 0.0
        running_entropy_loss = 0.0
        correct_detections = 0
        total_samples = 0
        all_echo_weights_epoch = []

        progress_bar = tqdm(train_loader_for_dpn, desc=f"Epoch {epoch+1}/{num_epochs_dpn_snn}")
        for i, (images, ann_labels) in enumerate(progress_bar):
            images, ann_labels = images.to(device), ann_labels.to(device)

            split_idx = images.size(0) // 2
            clean_images = images[:split_idx]
            clean_ann_labels = ann_labels[:split_idx]

            adv_images_source = images[split_idx:]
            adv_ann_labels_source = ann_labels[split_idx:]

            chosen_attack_name = np.random.choice(
                list(attack_weights.keys()),
                p=list(attack_weights.values())
            )
            attack_obj = attacks_for_training[chosen_attack_name]

            original_vit.eval()
            if isinstance(attack_obj, DTMI_Attack):
                adv_images_source_clone = adv_images_source.clone()
                adv_images_source_clone.requires_grad_(True)
                original_vit.train()
                adv_images = attack_obj.perturb(adv_images_source_clone, adv_ann_labels_source)
                original_vit.eval()
            else:
                adv_images_source_clone = adv_images_source.clone()
                adv_images_source_clone.requires_grad_(True)
                adv_images = attack_obj(adv_images_source_clone, adv_ann_labels_source)

            original_vit.train()

            use_true_labels = random.random() < 0.5

            if use_true_labels:
                clean_labels_for_sensitivity = clean_ann_labels
                adv_labels_for_sensitivity = adv_ann_labels_source
            else:
                with torch.no_grad():
                    clean_preds = original_vit(clean_images).max(1)[1]
                    adv_preds = original_vit(adv_images).max(1)[1]
                clean_labels_for_sensitivity = clean_preds
                adv_labels_for_sensitivity = adv_preds

            snn_logits_clean, echo_weights_clean, entropy_loss_clean = dpn_tnea_detector(
                clean_images,
                ann_labels_for_sensitivity_calc=clean_labels_for_sensitivity
            )

            snn_logits_adv, echo_weights_adv, entropy_loss_adv = dpn_tnea_detector(
                adv_images,
                ann_labels_for_sensitivity_calc=adv_labels_for_sensitivity
            )

            contrastive_loss = dpn_tnea_detector._compute_contrastive_loss(echo_weights_clean, echo_weights_adv)

            snn_labels = torch.cat([
                torch.zeros(clean_images.size(0), dtype=torch.long, device=device),
                torch.ones(adv_images.size(0), dtype=torch.long, device=device)
            ], dim=0)

            snn_logits = torch.cat([snn_logits_clean, snn_logits_adv], dim=0)

            classification_loss = criterion_snn(snn_logits, snn_labels)

            total_loss = (entropy_loss_clean + entropy_loss_adv) / 2 + classification_loss + dpn_tnea_detector.contrastive_loss_weight * contrastive_loss

            optimizer_dpn_snn.zero_grad()
            total_loss.backward()
            optimizer_dpn_snn.step()
            scheduler.step()

            running_loss += total_loss.item() * snn_labels.size(0)
            running_contrastive_loss += contrastive_loss.item() * snn_labels.size(0)
            running_entropy_loss += (entropy_loss_clean.item() + entropy_loss_adv.item()) / 2 * snn_labels.size(0)

            _, predicted_snn_labels = torch.max(snn_logits, 1)
            correct_detections += (predicted_snn_labels == snn_labels).sum().item()
            total_samples += snn_labels.size(0)

            if echo_weights_clean is not None and echo_weights_clean.numel() > 0:
                all_echo_weights_epoch.append(echo_weights_clean.detach().cpu().numpy())
            if echo_weights_adv is not None and echo_weights_adv.numel() > 0:
                all_echo_weights_epoch.append(echo_weights_adv.detach().cpu().numpy())

            progress_bar.set_postfix(
                loss=total_loss.item(),
                cls_loss=classification_loss.item(),
                contrastive_loss=(total_loss_clean.item() + total_loss_adv.item()) / 2,
                acc=f"{(100*correct_detections/total_samples):.2f}%",
                attack=chosen_attack_name,
                use_true_labels=use_true_labels
            )

        epoch_loss = running_loss / total_samples
        epoch_contrastive_loss = running_contrastive_loss / total_samples
        epoch_entropy_loss = running_entropy_loss / total_samples
        epoch_acc = 100 * correct_detections / total_samples

        if all_echo_weights_epoch:
            avg_echo_weights = np.mean(np.concatenate(all_echo_weights_epoch, axis=0), axis=0)
            weights_str = ", ".join([f"{w:.3f}" for w in avg_echo_weights])
            log_message = f"Epoch {epoch+1} - Overall Loss: {epoch_loss:.4f}, Contrastive Loss: {epoch_contrastive_loss:.4f}, " \
                        f"Entropy Loss: {epoch_entropy_loss:.4f}, Detection Acc: {epoch_acc:.2f}%, " \
                        f"Average Probe Weight: [{weights_str}]"
        else:
            log_message = f"Epoch {epoch+1} - Overall Loss: {epoch_loss:.4f}, Contrastive Loss: {epoch_contrastive_loss:.4f}, " \
                        f"Entropy Loss: {epoch_entropy_loss:.4f}, Detection Acc: {epoch_acc:.2f}%, " \
                        f"Average Probe Weight: [N/A - no weights collected]"

        logger.info(log_message)
        print(log_message)

        if epoch_loss + min_delta > best_loss:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                log_message = f"Early stopping triggered, training stopped."
                logger.info(log_message)
                print(log_message)
                break
        else:
            best_loss = epoch_loss
            epochs_without_improvement = 0

        log_message = f"\n=== entropy_lambda = {dpn_tnea_detector.entropy_lambda}  Training Completed ==="
        logger.info(log_message)
        print(log_message)

        save_path = f"../../checkpoints/dpn_tnea_vit_detector_advanced_trained_lambda_{dpn_tnea_detector.entropy_lambda}.pth"
        log_message = f"Trained DPN-TNEA-ViT detector parameters saved to {save_path}"
        logger.info(log_message)
        print(log_message)

        checkpoint = {
            'probe_layer_indices': dpn_tnea_detector.probe_layer_indices,
            'probe_output_spatial_dims': probe_output_spatial_dims,
            'common_projection_dim': dpn_tnea_detector.common_projection_dim,
            'snn_hidden_dim1': dpn_tnea_detector.snn_audit.fc1.out_features,
            'snn_hidden_dim2': dpn_tnea_detector.snn_audit.fc2.out_features,
            'snn_output_dim': dpn_tnea_detector.snn_audit.fc3.out_features,
            'snn_num_steps': dpn_tnea_detector.snn_audit.num_steps,
            'dpn_tau': dpn_tnea_detector.snn_audit.tau,
            'dpn_frontend_state_dict': dpn_tnea_detector.dpn_frontend.state_dict(),
            'snn_audit_state_dict': dpn_tnea_detector.snn_audit.state_dict(),
            'entropy_lambda': dpn_tnea_detector.entropy_lambda,
            'final_weights': avg_echo_weights if 'avg_echo_weights' in locals() else None,
            'weights_history': epoch_weights_history,
            'best_loss': best_loss,
            'final_acc': epoch_acc
        }

        torch.save(checkpoint, f"../../checkpoints/dpn_tnea_vit_detector_advanced_trained_lambda_{dpn_tnea_detector.entropy_lambda}.pth")

        dpn_tnea_detector._remove_hooks()

        best_results[dpn_tnea_detector.entropy_lambda] = {
            'final_weights': avg_echo_weights if 'avg_echo_weights' in locals() else None,
            'weights_history': epoch_weights_history,
            'best_loss': best_loss,
            'final_acc': epoch_acc
        }

    log_message = "\n=== Training Results Comparison Across entropy_lambda Values ==="
    logger.info(log_message)
    print(log_message)

    for lambda_val, results in best_results.items():
        result_info = f"""
        entropy_lambda = {lambda_val}:
        Final Probe Weights: {results['final_weights']}
        Best Loss: {results['best_loss']:.4f}
        Final Accuracy: {results['final_acc']:.2f}%
        """
        logger.info(result_info)
        print(result_info)

if __name__ == '__main__':
    if not os.path.exists("../../checkpoints/original_vit_b_16_cifar10_pretrained.pth"):
        log_message = "Error: Please ensure `original_vit_b_16_cifar10_pretrained.pth` exists in the current directory, or modify the code path.\nThis file should contain pretrained CIFAR-10 ViT-B/16 model weights."
        logger.error(log_message)
        print(log_message)
    else:
        main()

