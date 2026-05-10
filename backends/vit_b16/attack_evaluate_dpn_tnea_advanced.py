import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import os
import numpy as np
import torchattacks
from autoattack import AutoAttack
from collections import defaultdict
import logging
from datetime import datetime
import foolbox as fb

from original_vit_model import get_original_vit_b_16_cifar10
from dpn_tnea_vit_architecture_advanced import DPN_TNEA_ViT_Advanced
from train_dpn_tnea_advanced import get_transforms_cifar10

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.2470, 0.2435, 0.2616]

def setup_logger():

    if not os.path.exists('logs'):
        os.makedirs('logs')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'logs/attack_evaluate_{timestamp}.log'

    logger = logging.getLogger('attack_evaluate')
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

def evaluate_original_model_detailed(model, test_loader, device, attack_obj=None, attack_name=""):
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    desc = f"EvaluationOriginalModel {attack_name if attack_name else 'Clean'}"
    progress_bar = tqdm(test_loader, desc=desc)
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)

        if attack_obj:
            if isinstance(attack_obj, AutoAttack):
                adv_images = attack_obj.run_standard_evaluation(images, labels, bs=images.size(0))
                images_to_eval = adv_images
            elif 'foolbox' in str(type(attack_obj)):

                mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
                std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

                unnormalized_images = images * std + mean
                unnormalized_images = torch.clamp(unnormalized_images, 0, 1)

                fmodel = fb.PyTorchModel(
                    model,
                    bounds=(0, 1),
                    preprocessing=dict(mean=CIFAR10_MEAN, std=CIFAR10_STD, axis=-3),
                    device=device
                )

                _, adv_images_unnormalized, success = attack_obj(fmodel, unnormalized_images, labels, epsilons=None)

                images_to_eval = (adv_images_unnormalized - mean) / std

            else:
                images_to_eval = attack_obj(images, labels)
        else:
            images_to_eval = images

        with torch.no_grad():
            outputs = model(images_to_eval)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        progress_bar.set_postfix(acc=f"{(100 * correct / total):.2f}%")

    accuracy = 100 * correct / total
    log_message = f"OriginalViT on {attack_name if attack_name else 'Clean'} test set accuracy: {accuracy:.2f}% ({correct}/{total})"
    logger.info(log_message)
    print(log_message)
    return accuracy, np.array(all_preds), np.array(all_labels)

def analyze_probe_weights(weights_by_attack_type):
    """Analysis of Probe Weight Distribution across Different Attack Types"""
    logger.info("\n=== Probe Weight Distribution Analysis ===")
    print("\n=== Probe Weight Distribution Analysis ===")

    avg_weights = {}
    for attack_type, weights_list in weights_by_attack_type.items():
        if weights_list:
            weights_array = np.array(weights_list)
            avg_weights[attack_type] = np.mean(weights_array, axis=0)
            std_weights = np.std(weights_array, axis=0)

            log_message = f"\n{attack_type} Attack Weight Distribution:\nAverage weight: [{', '.join([f'{w:.3f}' for w in avg_weights[attack_type]])}]\nStd dev: [{', '.join([f'{s:.3f}' for s in std_weights])}]"
            logger.info(log_message)
            print(log_message)

    if len(avg_weights) > 1:
        log_message = "\nWeight differences across attack types:"
        logger.info(log_message)
        print(log_message)

        attack_types = list(avg_weights.keys())
        for i in range(len(attack_types)):
            for j in range(i+1, len(attack_types)):
                type1, type2 = attack_types[i], attack_types[j]
                diff = np.abs(avg_weights[type1] - avg_weights[type2])
                log_message = f"\n{type1} vs {type2} weight diff:\nDiff values: [{', '.join([f'{d:.3f}' for d in diff])}]\nMean diff: {np.mean(diff):.3f}\nMax diff: {np.max(diff):.3f} (Probe {np.argmax(diff)})"
                logger.info(log_message)
                print(log_message)

def evaluate_with_dpn_tnea_detailed(original_model, dpn_tnea_detector, test_loader, device,
                                     attack_obj=None, attack_name="",
                                     use_true_labels_for_sensitivity_eval=False):
    original_model.eval()
    dpn_tnea_detector.eval()

    total_samples = 0
    ann_correct_on_tnea_benign = 0
    tnea_identified_benign_count = 0
    tnea_correctly_detected_attacks_if_adv = 0
    tnea_false_alarms_on_clean = 0
    adv_samples_evaluated_count = 0
    clean_samples_evaluated_count = 0

    all_ann_preds_if_tnea_benign = []
    all_ann_labels_if_tnea_benign = []
    all_tnea_preds = []
    all_is_actually_adv = []
    echo_weights_accumulator = []

    desc = f"Evaluation TNEA {attack_name if attack_name else 'Clean'}"
    progress_bar = tqdm(test_loader, desc=desc)

    for images, ann_labels in progress_bar:
        images, ann_labels = images.to(device), ann_labels.to(device)
        current_batch_size = images.size(0)
        total_samples += current_batch_size

        is_attack_run = bool(attack_obj)
        images_for_ann_and_tnea = images.clone()

        if is_attack_run:
            adv_samples_evaluated_count += current_batch_size
            all_is_actually_adv.extend([1] * current_batch_size)
            if isinstance(attack_obj, AutoAttack):
                 images_for_ann_and_tnea = attack_obj.run_standard_evaluation(images, ann_labels, bs=images.size(0))
            elif 'foolbox' in str(type(attack_obj)):

                mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
                std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

                unnormalized_images = images * std + mean
                unnormalized_images = torch.clamp(unnormalized_images, 0, 1)

                fmodel = fb.PyTorchModel(
                    original_model,
                    bounds=(0, 1),
                    preprocessing=dict(mean=CIFAR10_MEAN, std=CIFAR10_STD, axis=-3),
                    device=device
                )

                _, adv_images_unnormalized, success = attack_obj(fmodel, unnormalized_images, ann_labels, epsilons=None)

                images_for_ann_and_tnea = (adv_images_unnormalized - mean) / std

            else:
                images_for_ann_and_tnea = attack_obj(images, ann_labels)
        else:
            clean_samples_evaluated_count += current_batch_size
            all_is_actually_adv.extend([0] * current_batch_size)

        images_for_ann_and_tnea.requires_grad_(True)

        if use_true_labels_for_sensitivity_eval:
            labels_for_sens = ann_labels
        else:
            with torch.no_grad():
                labels_for_sens = original_model(images_for_ann_and_tnea).max(1)[1]

        snn_logits, echo_weights, _ = dpn_tnea_detector(images_for_ann_and_tnea, ann_labels_for_sensitivity_calc=labels_for_sens)
        _, tnea_predictions = torch.max(snn_logits, 1)
        all_tnea_preds.extend(tnea_predictions.cpu().numpy())
        if echo_weights is not None:
            echo_weights_accumulator.append(echo_weights.detach().cpu().numpy())

        with torch.no_grad():
            ann_outputs = original_model(images_for_ann_and_tnea)
            _, ann_predicted_labels = torch.max(ann_outputs.data, 1)

        for i in range(current_batch_size):
            if tnea_predictions[i] == 0:
                tnea_identified_benign_count += 1
                all_ann_preds_if_tnea_benign.append(ann_predicted_labels[i].item())
                all_ann_labels_if_tnea_benign.append(ann_labels[i].item())
                if ann_predicted_labels[i] == ann_labels[i]:
                    ann_correct_on_tnea_benign += 1
            else:
                if is_attack_run:
                    tnea_correctly_detected_attacks_if_adv += 1
                else:
                    tnea_false_alarms_on_clean += 1

        fp_disp = f"{(100 * tnea_false_alarms_on_clean / clean_samples_evaluated_count if clean_samples_evaluated_count > 0 else 0):.1f}"
        tp_disp = f"{(100 * tnea_correctly_detected_attacks_if_adv / adv_samples_evaluated_count if adv_samples_evaluated_count > 0 else 0):.1f}"
        acc_pass_disp = f"{(100 * ann_correct_on_tnea_benign / tnea_identified_benign_count if tnea_identified_benign_count > 0 else 0):.1f}"
        progress_bar.set_postfix_str(f"FP:{fp_disp}%, TP:{tp_disp}%, AccPass:{acc_pass_disp}%")

    log_message = f"\n--- DPN-TNEA Detailed Evaluation Results ({attack_name if attack_name else 'Clean'}) ---"
    logger.info(log_message)
    print(log_message)

    log_message = f"Total samples: {total_samples}"
    logger.info(log_message)
    print(log_message)

    avg_echo_weights_eval = np.mean(np.concatenate(echo_weights_accumulator, axis=0), axis=0) if echo_weights_accumulator else [0]*dpn_tnea_detector.dpn_frontend['echo_weight_mlp'][-1].out_features
    num_probes = len(dpn_tnea_detector.probe_layer_indices)
    avg_echo_weights_eval_str = "N/A"
    if len(avg_echo_weights_eval) == num_probes:
         avg_echo_weights_eval_str = ", ".join([f"{w:.3f}" for w in avg_echo_weights_eval])

    log_message = f"Average probe weight: [{avg_echo_weights_eval_str}]"
    logger.info(log_message)
    print(log_message)

    if clean_samples_evaluated_count > 0:
        fp_rate = 100 * tnea_false_alarms_on_clean / clean_samples_evaluated_count
        log_message = f"TNEA on clean samples - False positive rate (FP Rate): {fp_rate:.2f}% ({tnea_false_alarms_on_clean}/{clean_samples_evaluated_count})"
        logger.info(log_message)
        print(log_message)

    acc_ann_on_tnea_pass = 100 * ann_correct_on_tnea_benign / tnea_identified_benign_count if tnea_identified_benign_count > 0 else 0
    if is_attack_run:
        log_message = f"OriginalViT under {attack_name} attack, TNEA classified as benign accuracy: {acc_ann_on_tnea_pass:.2f}% ({ann_correct_on_tnea_benign}/{tnea_identified_benign_count})"
    else:
        log_message = f"OriginalViT on clean samples, TNEA classified as benign accuracy: {acc_ann_on_tnea_pass:.2f}% ({ann_correct_on_tnea_benign}/{tnea_identified_benign_count})"
    logger.info(log_message)
    print(log_message)

    if adv_samples_evaluated_count > 0:
        attack_detection_accuracy = 100 * tnea_correctly_detected_attacks_if_adv / adv_samples_evaluated_count
        log_message = f"TNEA on {attack_name} attack - Detection accuracy (TPR): {attack_detection_accuracy:.2f}% ({tnea_correctly_detected_attacks_if_adv}/{adv_samples_evaluated_count})"
        logger.info(log_message)
        print(log_message)

        num_adv_passed_by_tnea = 0
        for idx_sample in range(len(all_tnea_preds)):
            if all_is_actually_adv[idx_sample] == 1 and all_tnea_preds[idx_sample] == 0:
                num_adv_passed_by_tnea += 1

        if num_adv_passed_by_tnea > 0:
            log_message = f"TNEA incorrectly passed {num_adv_passed_by_tnea} adversarial samples, ViT correctly classified {ann_correct_on_tnea_benign}."
            logger.info(log_message)
            print(log_message)

    if clean_samples_evaluated_count > 0:
        sys_acc_clean = 100 * (clean_samples_evaluated_count - tnea_false_alarms_on_clean) / clean_samples_evaluated_count
        log_message = f"Defense system on clean data - system accuracy (100 - FP rate): {sys_acc_clean:.2f}%"
        logger.info(log_message)
        print(log_message)

    if adv_samples_evaluated_count > 0:
        robust_system_accuracy = 100 * (ann_correct_on_tnea_benign + tnea_correctly_detected_attacks_if_adv) / adv_samples_evaluated_count
        log_message = f"Defense system under {attack_name} attack - robust accuracy: {robust_system_accuracy:.2f}%"
        logger.info(log_message)
        print(log_message)

    return avg_echo_weights_eval if echo_weights_accumulator else None

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_message = f"Using device: {device}"
    logger.info(log_message)
    print(log_message)

    batch_size = 32
    original_vit_weights_path = "../../checkpoints/original_vit_b_16_cifar10_pretrained.pth"

    entropy_lambda_values = [0.005]

    _, transform_test = get_transforms_cifar10()
    test_dataset_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    test_subset_indices = list(range(min(1000, len(test_dataset_full))))
    test_dataset = Subset(test_dataset_full, test_subset_indices)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    print(f"Test samples: {len(test_dataset)}")

    original_vit = get_original_vit_b_16_cifar10(num_classes=10).to(device)
    if not os.path.exists(original_vit_weights_path):
        log_message = f"Error: OriginalViT model weights not found: {original_vit_weights_path}."
        logger.error(log_message)
        print(log_message)
        return
    original_vit.load_state_dict(torch.load(original_vit_weights_path, map_location=device))
    original_vit.eval()

    black_box_attacks_to_run = [
        {
            'name': 'Square (Score-based, eps=8/255)',
            'class': torchattacks.Square,
            'params': {'norm': 'Linf', 'eps': 8/255, 'n_queries': 1000, 'n_restarts': 1}
        },
        {
            'name': 'HopSkipJump (Decision-based, Foolbox)',
            'class': fb.attacks.HopSkipJumpAttack,
            'params': {'steps': 50, 'initial_gradient_eval_steps': 100}
        },
    ]

    white_box_attacks_to_run = [
        {'name': 'PGD (eps=8/255)', 'class': torchattacks.PGD, 'params': {'eps': 8/255, 'alpha': 2/255, 'steps': 20}},
        {'name': 'FGSM (eps=8/255)', 'class': torchattacks.FGSM, 'params': {'eps': 8/255}},
        {'name': 'AutoAttack-Linf (eps=8/255)', 'class': AutoAttack, 'params': {'norm': 'Linf', 'eps': 8/255, 'version': 'standard', 'verbose': False}},
        {'name': 'PGD (eps=16/255)', 'class': torchattacks.PGD, 'params': {'eps': 16/255, 'alpha': 4/255, 'steps': 20}},
        {'name': 'FGSM (eps=16/255)', 'class': torchattacks.FGSM, 'params': {'eps': 16/255}},
        {'name': 'AutoAttack-Linf (eps=16/255)', 'class': AutoAttack, 'params': {'norm': 'Linf', 'eps': 16/255, 'version': 'standard', 'verbose': False}},
        {'name': 'DeepFool', 'class': torchattacks.DeepFool, 'params': {'steps': 50, 'overshoot': 0.02}},
        {'name': 'CW', 'class': torchattacks.CW, 'params': {'c': 1.0, 'steps': 50, 'lr': 0.01}},
    ]

    all_attack_configs = [
        ("Black-box attacks", black_box_attacks_to_run),
        ("White-box attacks", white_box_attacks_to_run)
    ]

    log_message = "\n=== OriginalViT Model Performance Evaluation ==="
    logger.info(log_message)
    print(log_message)

    evaluate_original_model_detailed(original_vit, test_loader, device, attack_name="Clean")

    log_message = f"\n--- Evaluating OriginalViT under [White-box attacks] ---"
    logger.info(log_message)
    print(log_message)
    for attack_config in white_box_attacks_to_run:
        attack_params = attack_config['params'].copy()
        attack_class = attack_config['class']

        if 'foolbox' in str(attack_class):
            attack_obj = attack_class(**attack_params)
        elif 'AutoAttack' in attack_class.__name__:
            attack_params['device'] = device
            attack_obj = attack_class(original_vit, **attack_params)
        else:
            attack_obj = attack_class(original_vit, **attack_params)

        evaluate_original_model_detailed(original_vit, test_loader, device,
                                         attack_obj=attack_obj,
                                         attack_name=attack_config['name'])

    log_message = f"\n--- Evaluating OriginalViT under [Black-box attacks] ---"
    logger.info(log_message)
    print(log_message)
    for attack_config in black_box_attacks_to_run:
        attack_params = attack_config['params'].copy()
        attack_class = attack_config['class']

        if 'foolbox' in str(attack_class):
            attack_obj = attack_class(**attack_params)
        elif 'AutoAttack' in attack_class.__name__:
            attack_params['device'] = device
            attack_obj = attack_class(original_vit, **attack_params)
        else:
            attack_obj = attack_class(original_vit, **attack_params)

        evaluate_original_model_detailed(original_vit, test_loader, device,
                                         attack_obj=attack_obj,
                                         attack_name=attack_config['name'])

    for entropy_lambda in entropy_lambda_values:

        log_message = f"\n\n=== DPN-TNEA Defense System Performance Evaluation (entropy_lambda = {entropy_lambda}) ==="
        logger.info(log_message)
        print(log_message)

        dpn_tnea_detector_weights_path = f"../../checkpoints/dpn_tnea_vit_detector_advanced_trained_lambda_{entropy_lambda}.pth"

        if not os.path.exists(dpn_tnea_detector_weights_path):
            log_message = f"\nError: Trained DPN-TNEA detector weights not found: {dpn_tnea_detector_weights_path}. Skipping evaluation for this lambda value."
            logger.error(log_message)
            print(log_message)
            continue

        try:

            checkpoint = torch.load(dpn_tnea_detector_weights_path, map_location=device)

            required_keys = [
                'probe_layer_indices', 'probe_output_spatial_dims', 'common_projection_dim',
                'snn_hidden_dim1', 'snn_hidden_dim2', 'snn_output_dim', 'snn_num_steps', 'dpn_tau',
                'dpn_frontend_state_dict', 'snn_audit_state_dict', 'entropy_lambda'
            ]

            missing_keys = [key for key in required_keys if key not in checkpoint]
            if missing_keys:
                error_message = f"Error: Model weights file missing required parameters: {', '.join(missing_keys)}. Skipping evaluation for this lambda value."
                logger.error(error_message)
                print(error_message)
                continue

            dpn_tnea_detector = DPN_TNEA_ViT_Advanced(
                original_vit_model=original_vit,
                probe_layer_indices_original_vit=checkpoint['probe_layer_indices'],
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

            print(f"Successfully loaded model weights from: {dpn_tnea_detector_weights_path}")
            logger.info(f"Successfully loaded model weights from: {dpn_tnea_detector_weights_path}")
        except KeyError as ke:
            error_message = f"Error: Model weights file missing required parameters: {str(ke)}. Skipping evaluation for this lambda value."
            logger.error(error_message)
            print(error_message)
            continue
        except Exception as e:
            print(f"Warning: Error loading model weights: {str(e)}")
            logger.warning(f"Error loading model weights: {str(e)}")
            print("Skipping evaluation for this lambda value")
            logger.warning("Skipping evaluation for this lambda value")
            continue
        dpn_tnea_detector.eval()

        weights_by_attack_type = defaultdict(list)

        log_message = "\n--- EvaluationCleanData ---"
        logger.info(log_message)
        print(log_message)
        clean_weights = evaluate_with_dpn_tnea_detailed(original_vit, dpn_tnea_detector, test_loader, device,
                                                         attack_name="Clean", use_true_labels_for_sensitivity_eval=False)
        if clean_weights is not None:
            weights_by_attack_type["Clean(Modelpredict)"].append(clean_weights)
        clean_weights_true = evaluate_with_dpn_tnea_detailed(original_vit, dpn_tnea_detector, test_loader, device,
                                                               attack_name="Clean", use_true_labels_for_sensitivity_eval=True)
        if clean_weights_true is not None:
            weights_by_attack_type["Clean(true labels)"].append(clean_weights_true)

        log_message = f"\n--- Evaluating Defense System under [White-box attacks] ---"
        logger.info(log_message)
        print(log_message)

        for attack_config in white_box_attacks_to_run:
            log_message = f"\n>>> CurrentAttack: [{attack_config['name']}] <<<"
            logger.info(log_message)
            print(log_message)

            attack_params = attack_config['params'].copy()
            attack_class = attack_config['class']

            if 'foolbox' in str(attack_class):
                attack_obj = attack_class(**attack_params)
            elif 'AutoAttack' in attack_class.__name__:
                attack_params['device'] = device
                attack_obj = attack_class(original_vit, **attack_params)
            else:
                attack_obj = attack_class(original_vit, **attack_params)

            weights = evaluate_with_dpn_tnea_detailed(original_vit, dpn_tnea_detector, test_loader, device,
                                                     attack_obj=attack_obj,
                                                     attack_name=attack_config['name'],
                                                     use_true_labels_for_sensitivity_eval=False)
            if weights is not None:
                weights_by_attack_type[f"{attack_config['name']}(Modelpredict)"].append(weights)

            weights_true = evaluate_with_dpn_tnea_detailed(original_vit, dpn_tnea_detector, test_loader, device,
                                                          attack_obj=attack_obj,
                                                          attack_name=attack_config['name'],
                                                          use_true_labels_for_sensitivity_eval=True)
            if weights_true is not None:
                weights_by_attack_type[f"{attack_config['name']}(true labels)"].append(weights_true)

        log_message = f"\n--- Evaluating Defense System under [Black-box attacks] ---"
        logger.info(log_message)
        print(log_message)

        for attack_config in black_box_attacks_to_run:
            log_message = f"\n>>> CurrentAttack: [{attack_config['name']}] <<<"
            logger.info(log_message)
            print(log_message)

            attack_params = attack_config['params'].copy()
            attack_class = attack_config['class']

            if 'foolbox' in str(attack_class):
                attack_obj = attack_class(**attack_params)
            elif 'AutoAttack' in attack_class.__name__:
                attack_params['device'] = device
                attack_obj = attack_class(original_vit, **attack_params)
            else:
                attack_obj = attack_class(original_vit, **attack_params)

            weights = evaluate_with_dpn_tnea_detailed(original_vit, dpn_tnea_detector, test_loader, device,
                                                     attack_obj=attack_obj,
                                                     attack_name=attack_config['name'],
                                                     use_true_labels_for_sensitivity_eval=False)
            if weights is not None:
                weights_by_attack_type[f"{attack_config['name']}(Modelpredict)"].append(weights)

            weights_true = evaluate_with_dpn_tnea_detailed(original_vit, dpn_tnea_detector, test_loader, device,
                                                          attack_obj=attack_obj,
                                                          attack_name=attack_config['name'],
                                                          use_true_labels_for_sensitivity_eval=True)
            if weights_true is not None:
                weights_by_attack_type[f"{attack_config['name']}(true labels)"].append(weights_true)

        analyze_probe_weights(weights_by_attack_type)

        dpn_tnea_detector._remove_hooks()

    log_message = "\nEvaluation completed."
    logger.info(log_message)
    print(log_message)

if __name__ == '__main__':
    try:
        import foolbox
    except ImportError:
        print("Error: `foolbox` library not found. Please run `pip install foolbox` to install.")
        exit()

    if not os.path.exists("../../checkpoints/original_vit_b_16_cifar10_pretrained.pth"):
        print("Error: Please ensure `original_vit_b_16_cifar10_pretrained.pth` file exists.")
    elif not all(os.path.exists(f) for f in ["original_vit_model.py", "dpn_tnea_vit_architecture_advanced.py", "train_dpn_tnea_advanced.py"]):
        print("Error: Please ensure the required .py files (original_vit_model.py, dpn_tnea_vit_architecture_advanced.py, train_dpn_tnea_advanced.py) exist in the current directory.")
    else:
        main()

