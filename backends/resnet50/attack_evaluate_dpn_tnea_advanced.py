import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import os
import glob
import numpy as np
import csv
import json
import sys
import argparse
import subprocess
import time
import gc
import torchattacks
from autoattack import AutoAttack
from collections import defaultdict
import logging
from datetime import datetime
import foolbox as fb

from original_res_model import get_original_resnet50_cifar10
from dpn_tnea_res_architecture_advanced import DPN_TNEA_ResNet_Advanced
from train_dpn_tnea_advanced import get_transforms_cifar10
from custom_attacks import AdaptiveAttack_BPDA, EOT_BPDA_Attack, ThresholdTargetedAttack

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

def _save_summary_files(rows, csv_path, json_path, gamma_star_value=None):
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["Attack Variant", "gamma", "restarts", "RA (%)", "TPR (%)", "AAMR (%)"])
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"gamma_star": gamma_star_value, "rows": rows}, f, ensure_ascii=False, indent=2)

def _adaptive_row_file(session_id, task_tag):
    return os.path.join("logs", f"adaptive_row_{session_id}_{task_tag}.json")

def _read_row_if_exists(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _write_single_row(session_id, task_tag, row):
    os.makedirs("logs", exist_ok=True)
    with open(_adaptive_row_file(session_id, task_tag), "w", encoding="utf-8") as f:
        json.dump(row, f, ensure_ascii=False, indent=2)

def _release_parent_gpu_for_subprocess_workers(original_resnet, dpn_tnea_detector):
    if original_resnet is not None:
        original_resnet.cpu()
    if dpn_tnea_detector is not None:
        dpn_tnea_detector.cpu()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    gc.collect()

def _run_single_adaptive_task(task, original_model, dpn_tnea_detector, test_loader, device, detection_threshold):
    restarts = 20
    steps = 100
    alpha = (8 / 255) / 4
    if task.startswith("bpda:"):
        gamma = float(task.split(":")[1])
        attacker = AdaptiveAttack_BPDA(
            classifier=original_model,
            detector=dpn_tnea_detector,
            eps=8/255,
            alpha=alpha,
            steps=steps,
            gamma=gamma,
            n_restarts=restarts,
            surrogate_mode='smooth_surrogate',
            beta=25.0,
            device=device
        )
        ra, tpr, aamr = evaluate_adaptive_attack_metrics(
            original_model, dpn_tnea_detector, test_loader, device, attacker, f"SS-PGD gamma={gamma}", detection_threshold
        )
        return {
            "Attack Variant": "SS-PGD",
            "gamma": gamma,
            "restarts": restarts,
            "RA (%)": round(ra * 100, 3),
            "TPR (%)": round(tpr * 100, 3),
            "AAMR (%)": round(aamr * 100, 3)
        }
    if task.startswith("ss:"):
        gamma = float(task.split(":")[1])
        attacker = AdaptiveAttack_BPDA(
            classifier=original_model,
            detector=dpn_tnea_detector,
            eps=8/255,
            alpha=alpha,
            steps=steps,
            gamma=gamma,
            n_restarts=restarts,
            surrogate_mode='smooth_surrogate',
            beta=25.0,
            device=device
        )
        ra, tpr, aamr = evaluate_adaptive_attack_metrics(
            original_model, dpn_tnea_detector, test_loader, device, attacker, f"SS-PGD gamma={gamma}", detection_threshold
        )
        return {
            "Attack Variant": "SS-PGD",
            "gamma": gamma,
            "restarts": restarts,
            "RA (%)": round(ra * 100, 3),
            "TPR (%)": round(tpr * 100, 3),
            "AAMR (%)": round(aamr * 100, 3)
        }
    if task.startswith("threshold:"):
        gamma = float(task.split(":")[1])
        attacker = ThresholdTargetedAttack(
            classifier=original_model,
            detector=dpn_tnea_detector,
            threshold=detection_threshold,
            eps=8/255,
            alpha=alpha,
            steps=steps,
            lambda_det=5.0,
            margin=0.1,
            n_restarts=restarts,
            surrogate_mode='smooth_surrogate',
            beta=25.0,
            device=device
        )
        ra, tpr, aamr = evaluate_adaptive_attack_metrics(
            original_model, dpn_tnea_detector, test_loader, device, attacker, f"Threshold-Targeted gamma*={gamma}", detection_threshold
        )
        return {
            "Attack Variant": "Threshold-Targeted",
            "gamma": gamma,
            "restarts": restarts,
            "RA (%)": round(ra * 100, 3),
            "TPR (%)": round(tpr * 100, 3),
            "AAMR (%)": round(aamr * 100, 3)
        }
    if task.startswith("eot:"):
        gamma = float(task.split(":")[1])
        attacker = EOT_BPDA_Attack(
            classifier=original_model,
            detector=dpn_tnea_detector,
            eps=8/255,
            alpha=alpha,
            steps=steps,
            gamma=gamma,
            n_restarts=restarts,
            eot_samples=30,
            beta=25.0,
            device=device
        )
        ra, tpr, aamr = evaluate_adaptive_attack_metrics(
            original_model, dpn_tnea_detector, test_loader, device, attacker, f"EOT+BPDA gamma={gamma}", detection_threshold
        )
        return {
            "Attack Variant": "EOT+BPDA",
            "gamma": gamma,
            "restarts": restarts,
            "RA (%)": round(ra * 100, 3),
            "TPR (%)": round(tpr * 100, 3),
            "AAMR (%)": round(aamr * 100, 3)
        }
    raise ValueError(f"Unknown adaptive task: {task}")

def _run_tasks_parallel(script_path, session_id, tasks, gpu_count, raise_on_failure=True):
    queue = list(tasks)
    running = []
    failed = []
    while queue or running:
        while queue and len(running) < gpu_count:
            task = queue.pop(0)
            gpu_id = len(running) % gpu_count
            env = os.environ.copy()
            env["RUN_ONLY_ADAPTIVE"] = "1"
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            cmd = [
                sys.executable,
                script_path,
                "--adaptive-task", task,
                "--adaptive-session", session_id
            ]
            p = subprocess.Popen(cmd, env=env)
            running.append((p, task, gpu_id))
        time.sleep(2)
        still_running = []
        for p, task, gpu_id in running:
            code = p.poll()
            if code is None:
                still_running.append((p, task, gpu_id))
            else:
                if code != 0:
                    msg = f"Task failed: {task}, gpu={gpu_id}, exit_code={code}"
                    logger.error(msg)
                    print(msg)
                    failed.append((task, gpu_id, code))
                    if raise_on_failure:
                        raise RuntimeError(msg)
        running = still_running
    return failed

def _parse_adaptive_tasks_csv(s):
    if not s or not str(s).strip():
        return []
    return [x.strip() for x in str(s).split(",") if x.strip()]

def _filter_valid_adaptive_tasks(lst):
    out = []
    prefixes = ("bpda:", "ss:", "threshold:", "eot:")
    for t in lst:
        ts = str(t).strip()
        if any(ts.startswith(p) for p in prefixes):
            out.append(ts)
        else:
            print(f"Ignoring invalid task: {t}")
    return out

def _interactive_pick_adaptive_tasks():
    rows = [
        ("bpda:0.1", "SS-PGD γ=0.1"),
        ("bpda:0.5", "SS-PGD γ=0.5"),
        ("bpda:1.0", "SS-PGD γ=1.0"),
        ("bpda:2.0", "SS-PGD γ=2.0"),
        ("bpda:5.0", "SS-PGD γ=5.0"),
        ("ss:auto", "SS-PGD (gamma* from lowest RA among SS-PGD)"),
        ("threshold:auto", "Threshold-Targeted (same gamma*)"),
        ("eot:auto", "EOT+BPDA (same gamma*)"),
    ]
    print("Enter numbers separated by commas, e.g. 1 or 1,2,3")
    print("  0) All tasks (full pipeline)")
    for i, (tid, lab) in enumerate(rows, 1):
        print(f"  {i}) {lab}")
    line = input("Please select: ").strip()
    if not line:
        return []
    parts = [x.strip() for x in line.split(",") if x.strip()]
    if parts == ["0"]:
        return ["__preset_full__"]
    if "0" in parts:
        print("Please enter only 0 for full pipeline")
        return []
    out = []
    for part in parts:
        if not part.isdigit():
            print(f"Ignoring: {part}")
            continue
        k = int(part)
        if 1 <= k <= len(rows):
            out.append(rows[k - 1][0])
        else:
            print(f"Ignoring invalid number: {part}")
    return out

def _collect_rows_for_session(session_id, tasks):
    rows = []
    for t in tasks:
        task_tag = t.replace(":", "_")
        row = _read_row_if_exists(_adaptive_row_file(session_id, task_tag))
        if row is not None:
            rows.append(row)
    return rows

def _expand_auto_gamma_tasks(tail_tasks, gamma_star):
    out = []
    for t in tail_tasks:
        if t == "ss:auto":
            out.append(f"ss:{gamma_star}")
        elif t == "threshold:auto":
            out.append(f"threshold:{gamma_star}")
        elif t == "eot:auto":
            out.append(f"eot:{gamma_star}")
        else:
            out.append(t)
    return out

def _gamma_star_from_bpda_rows(bpda_rows):
    if not bpda_rows:
        return 1.0
    return min(bpda_rows, key=lambda x: x["RA (%)"])["gamma"]

def _canonical_bpda_gammas():
    return [0.1, 0.5, 1.0, 2.0, 5.0]

def _task_tag_from_bpda_gamma(g):
    return f"bpda:{g}".replace(":", "_")

def _load_latest_bpda_rows_from_logs():
    rows = []
    logs_dir = "logs"
    if not os.path.isdir(logs_dir):
        return rows
    for g in _canonical_bpda_gammas():
        tag = _task_tag_from_bpda_gamma(g)
        pattern = os.path.join(logs_dir, f"adaptive_row_*_{tag}.json")
        matches = glob.glob(pattern)
        if not matches:
            continue
        matches.sort(key=os.path.getmtime, reverse=True)
        row = _read_row_if_exists(matches[0])
        if row is not None and row.get("Attack Variant") == "SS-PGD":
            rows.append(row)
    return rows

def _merge_bpda_rows_for_gamma_star(disk_rows, phase1_tasks, session_id):
    by_gamma = {}
    for r in disk_rows:
        by_gamma[float(r["gamma"])] = r
    for t in phase1_tasks:
        if not t.startswith("bpda:"):
            continue
        task_tag = t.replace(":", "_")
        row = _read_row_if_exists(_adaptive_row_file(session_id, task_tag))
        if row is not None and row.get("Attack Variant") == "SS-PGD":
            by_gamma[float(row["gamma"])] = row
    return list(by_gamma.values())

def _run_task_batch(script_path, session_id, task_list, use_multi_gpu, raise_on_failure):
    if not task_list:
        return
    gpu_n = torch.cuda.device_count()
    if use_multi_gpu and gpu_n >= 2:
        _run_tasks_parallel(script_path, session_id, task_list, gpu_n, raise_on_failure=raise_on_failure)
    else:
        for t in task_list:
            env = os.environ.copy()
            env["RUN_ONLY_ADAPTIVE"] = "1"
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["CUDA_VISIBLE_DEVICES"] = "0"
            cmd = [sys.executable, script_path, "--adaptive-task", t, "--adaptive-session", session_id]
            p = subprocess.run(cmd, env=env)
            if p.returncode != 0:
                msg = f"Task failed: {t}, exit_code={p.returncode}"
                logger.error(msg)
                print(msg)
                if raise_on_failure:
                    raise RuntimeError(msg)

def run_selected_adaptive_tasks(script_path, tasks, use_multi_gpu, session_id=None, raise_on_failure=False):
    if session_id is None:
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if not tasks:
        return [], session_id, None, None
    phase1 = [t for t in tasks if t.startswith("bpda:")]
    phase2_raw = [t for t in tasks if not t.startswith("bpda:")]
    _run_task_batch(script_path, session_id, phase1, use_multi_gpu, raise_on_failure)
    disk_bpda = _load_latest_bpda_rows_from_logs()
    bpda_rows = _merge_bpda_rows_for_gamma_star(disk_bpda, phase1, session_id)
    gamma_star_val = _gamma_star_from_bpda_rows(bpda_rows)
    phase2 = _expand_auto_gamma_tasks(phase2_raw, gamma_star_val)
    _run_task_batch(script_path, session_id, phase2, use_multi_gpu, raise_on_failure)
    final_task_list = phase1 + phase2
    rows = _collect_rows_for_session(session_id, final_task_list)
    os.makedirs("logs", exist_ok=True)
    csv_path = os.path.join("logs", f"adaptive_attack_summary_{session_id}_selected.csv")
    json_path = os.path.join("logs", f"adaptive_attack_summary_{session_id}_selected.json")
    _save_summary_files(rows, csv_path, json_path, gamma_star_val)
    logger.info(f"Selected tasks summary saved: {csv_path}")
    print(f"Selected tasks summary saved: {csv_path}")
    return rows, session_id, csv_path, json_path

def calibrate_detection_threshold(original_model, dpn_tnea_detector, test_loader, device, target_fpr=0.01):
    probs = []
    for images, labels in tqdm(test_loader, desc="Calibrating detection threshold (1% FPR)"):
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

def evaluate_adaptive_attack_metrics(original_model, dpn_tnea_detector, test_loader, device, attack_obj, attack_name, detection_threshold):
    total = 0
    detected_total = 0
    evaded_misclassified_total = 0
    accepted_correct_total = 0
    progress_bar = tqdm(test_loader, desc=f"Adaptive evaluation {attack_name}")
    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)
        adv_images = attack_obj(images, labels)
        with torch.no_grad():
            cls_preds = original_model(adv_images).argmax(dim=1)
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
        progress_bar.set_postfix_str(f"RA:{ra*100:.2f}% TPR:{tpr*100:.2f}% AAMR:{aamr*100:.2f}%")
    ra = (detected_total + accepted_correct_total) / total if total > 0 else 0.0
    tpr = detected_total / total if total > 0 else 0.0
    aamr = evaded_misclassified_total / total if total > 0 else 0.0
    return ra, tpr, aamr

def run_adaptive_suite(original_model, dpn_tnea_detector, test_loader, device, detection_threshold):
    gamma_values = [0.1, 0.5, 1.0, 2.0, 5.0]
    restarts = 20
    steps = 100
    alpha = (8 / 255) / 4
    rows = []
    bpda_rows = []
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join("logs", f"adaptive_attack_summary_{timestamp}.csv")
    json_path = os.path.join("logs", f"adaptive_attack_summary_{timestamp}.json")
    def persist_rows(current_rows, gamma_star_value=None):
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["Attack Variant", "gamma", "restarts", "RA (%)", "TPR (%)", "AAMR (%)"])
            writer.writeheader()
            writer.writerows(current_rows)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"gamma_star": gamma_star_value, "rows": current_rows}, f, ensure_ascii=False, indent=2)
    logger.info("Starting adaptive attack experiment")
    print("Starting adaptive attack experiment")
    for gamma in tqdm(gamma_values, desc="SS-PGD γ sweep"):
        attack_name = f"SS-PGD gamma={gamma}"
        try:
            attacker = AdaptiveAttack_BPDA(
                classifier=original_model,
                detector=dpn_tnea_detector,
                eps=8/255,
                alpha=alpha,
                steps=steps,
                gamma=gamma,
                n_restarts=restarts,
                surrogate_mode='smooth_surrogate',
                beta=25.0,
                device=device
            )
            ra, tpr, aamr = evaluate_adaptive_attack_metrics(
                original_model, dpn_tnea_detector, test_loader, device, attacker, attack_name, detection_threshold
            )
            row = {
                "Attack Variant": "SS-PGD",
                "gamma": gamma,
                "restarts": restarts,
                "RA (%)": round(ra * 100, 3),
                "TPR (%)": round(tpr * 100, 3),
                "AAMR (%)": round(aamr * 100, 3)
            }
            rows.append(row)
            bpda_rows.append(row)
            logger.info(f"{attack_name} -> RA={row['RA (%)']:.3f} TPR={row['TPR (%)']:.3f} AAMR={row['AAMR (%)']:.3f}")
            print(f"{attack_name} -> RA={row['RA (%)']:.3f} TPR={row['TPR (%)']:.3f} AAMR={row['AAMR (%)']:.3f}")
        except Exception as e:
            logger.error(f"{attack_name} execution failed: {str(e)}")
            print(f"{attack_name} execution failed: {str(e)}")
        persist_rows(rows, None)
    if len(bpda_rows) == 0:
        logger.error("SS-PGD gamma sweep all failed, cannot continue with subsequent adaptive attacks")
        print("SS-PGD gamma sweep all failed, cannot continue with subsequent adaptive attacks")
        persist_rows(rows, None)
        return rows, None, csv_path, json_path
    gamma_star_row = min(bpda_rows, key=lambda x: x["RA (%)"])
    gamma_star = gamma_star_row["gamma"]
    persist_rows(rows, gamma_star)
    try:
        threshold_attacker = ThresholdTargetedAttack(
            classifier=original_model,
            detector=dpn_tnea_detector,
            threshold=detection_threshold,
            eps=8/255,
            alpha=alpha,
            steps=steps,
            lambda_det=5.0,
            margin=0.1,
            n_restarts=restarts,
            surrogate_mode='smooth_surrogate',
            beta=25.0,
            device=device
        )
        th_ra, th_tpr, th_aamr = evaluate_adaptive_attack_metrics(
            original_model, dpn_tnea_detector, test_loader, device, threshold_attacker, f"Threshold-Targeted gamma*={gamma_star}", detection_threshold
        )
        rows.append({
            "Attack Variant": "Threshold-Targeted",
            "gamma": gamma_star,
            "restarts": restarts,
            "RA (%)": round(th_ra * 100, 3),
            "TPR (%)": round(th_tpr * 100, 3),
            "AAMR (%)": round(th_aamr * 100, 3)
        })
    except Exception as e:
        logger.error(f"Threshold-Targeted execution failed: {str(e)}")
        print(f"Threshold-Targeted execution failed: {str(e)}")
    persist_rows(rows, gamma_star)
    try:
        eot_attacker = EOT_BPDA_Attack(
            classifier=original_model,
            detector=dpn_tnea_detector,
            eps=8/255,
            alpha=alpha,
            steps=steps,
            gamma=gamma_star,
            n_restarts=restarts,
            eot_samples=30,
            beta=25.0,
            device=device
        )
        eot_ra, eot_tpr, eot_aamr = evaluate_adaptive_attack_metrics(
            original_model, dpn_tnea_detector, test_loader, device, eot_attacker, f"EOT+BPDA gamma={gamma_star}", detection_threshold
        )
        rows.append({
            "Attack Variant": "EOT+BPDA",
            "gamma": gamma_star,
            "restarts": restarts,
            "RA (%)": round(eot_ra * 100, 3),
            "TPR (%)": round(eot_tpr * 100, 3),
            "AAMR (%)": round(eot_aamr * 100, 3)
        })
    except Exception as e:
        logger.error(f"EOT+BPDA execution failed: {str(e)}")
        print(f"EOT+BPDA execution failed: {str(e)}")
    persist_rows(rows, gamma_star)
    logger.info(f"Adaptive attack results saved: {csv_path}")
    logger.info(f"Adaptive attack results saved: {json_path}")
    print(f"Adaptive attack results saved: {csv_path}")
    print(f"Adaptive attack results saved: {json_path}")
    return rows, gamma_star, csv_path, json_path

def run_adaptive_suite_parallel(script_path):
    gpu_count = torch.cuda.device_count()
    if gpu_count <= 1:
        raise RuntimeError("Parallel mode requires at least 2 GPUs")
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    bpda_tasks = [f"bpda:{g}" for g in [0.1, 0.5, 1.0, 2.0, 5.0]]
    _run_tasks_parallel(script_path, session_id, bpda_tasks, gpu_count, raise_on_failure=False)
    bpda_rows = []
    for t in bpda_tasks:
        task_tag = t.replace(":", "_")
        row = _read_row_if_exists(_adaptive_row_file(session_id, task_tag))
        if row is not None:
            bpda_rows.append(row)
    if len(bpda_rows) == 0:
        raise RuntimeError("BPDA parallel tasks produced no results")
    gamma_star = min(bpda_rows, key=lambda x: x["RA (%)"])["gamma"]
    tail_tasks = [f"ss:{gamma_star}", f"threshold:{gamma_star}", f"eot:{gamma_star}"]
    _run_tasks_parallel(script_path, session_id, tail_tasks, gpu_count, raise_on_failure=False)
    all_rows = list(bpda_rows)
    for t in tail_tasks:
        task_tag = t.replace(":", "_")
        row = _read_row_if_exists(_adaptive_row_file(session_id, task_tag))
        if row is not None:
            all_rows.append(row)
    os.makedirs("logs", exist_ok=True)
    csv_path = os.path.join("logs", f"adaptive_attack_summary_{session_id}.csv")
    json_path = os.path.join("logs", f"adaptive_attack_summary_{session_id}.json")
    _save_summary_files(all_rows, csv_path, json_path, gamma_star)
    logger.info(f"Parallel adaptive attack completed, results saved: {csv_path}")
    logger.info(f"Parallel adaptive attack completed, results saved: {json_path}")
    print(f"Parallel adaptive attack completed, results saved: {csv_path}")
    print(f"Parallel adaptive attack completed, results saved: {json_path}")
    return all_rows, gamma_star, csv_path, json_path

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
    log_message = f"OriginalResNet on {attack_name if attack_name else 'Clean'} test set accuracy: {accuracy:.2f}% ({correct}/{total})"
    logger.info(log_message)
    print(log_message)
    return accuracy, np.array(all_preds), np.array(all_labels)

def analyze_probe_weights(weights_by_attack_type):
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
    aamr_evaded_misclassified_count = 0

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
                elif is_attack_run:
                    aamr_evaded_misclassified_count += 1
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
    num_probes = len(dpn_tnea_detector.probe_layer_names)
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
        log_message = f"OriginalResNet under {attack_name} attack, TNEA classified as benign accuracy: {acc_ann_on_tnea_pass:.2f}% ({ann_correct_on_tnea_benign}/{tnea_identified_benign_count})"
    else:
        log_message = f"OriginalResNet on clean samples, TNEA classified as benign accuracy: {acc_ann_on_tnea_pass:.2f}% ({ann_correct_on_tnea_benign}/{tnea_identified_benign_count})"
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
            log_message = f"TNEA incorrectly passed {num_adv_passed_by_tnea} adversarial samples, ResNet correctly classified {ann_correct_on_tnea_benign}."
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
        aamr = aamr_evaded_misclassified_count / adv_samples_evaluated_count
        log_message = f"AAMR ({attack_name}): {aamr*100:.2f}% ({aamr_evaded_misclassified_count}/{adv_samples_evaluated_count})"
        logger.info(log_message)
        print(log_message)

    return avg_echo_weights_eval if echo_weights_accumulator else None

def main(adaptive_task=None, adaptive_session=None, parallel_adaptive=False, script_path=None, adaptive_tasks_str=None, no_multi_gpu=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_message = f"Using device: {device}"
    logger.info(log_message)
    print(log_message)

    batch_size = 128
    original_resnet_weights_path = "../../checkpoints/original_resnet50_cifar10_pretrained.pth"
    run_only_adaptive = os.getenv("RUN_ONLY_ADAPTIVE", "0") == "1" or adaptive_task is not None
    selected_tasks_list = None
    selected_preset_full = False
    selected_use_multi = False
    if adaptive_task is None and not parallel_adaptive:
        tst = (adaptive_tasks_str or "").strip() or (os.getenv("ADAPTIVE_TASKS") or "").strip()
        if tst:
            selected_tasks_list = _filter_valid_adaptive_tasks(_parse_adaptive_tasks_csv(tst))
            if not selected_tasks_list:
                print("No valid adaptive tasks selected or configured, exiting.")
                return
            selected_use_multi = (not no_multi_gpu) and torch.cuda.is_available() and torch.cuda.device_count() >= 2
        elif sys.stdin.isatty() and os.getenv("RUN_FULL_EVAL", "0") != "1":
            picked = _interactive_pick_adaptive_tasks()
            if picked == ["__preset_full__"]:
                selected_preset_full = True
            elif picked:
                selected_tasks_list = _filter_valid_adaptive_tasks(picked)
                if not selected_tasks_list:
                    print("No valid adaptive tasks selected or configured, exiting.")
                    return
                selected_use_multi = (not no_multi_gpu) and torch.cuda.is_available() and torch.cuda.device_count() >= 2
            else:
                print("No valid adaptive tasks selected or configured, exiting.")
                return
    skip_standard_pipeline = (
        run_only_adaptive
        or parallel_adaptive
        or adaptive_task is not None
        or selected_preset_full
        or (selected_tasks_list is not None)
    )

    entropy_lambda_values = [0.005]

    _, transform_test = get_transforms_cifar10()
    test_dataset_full = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

    test_subset_indices = list(range(min(50, len(test_dataset_full))))
    test_dataset = Subset(test_dataset_full, test_subset_indices)
    _dl_workers = 0 if (os.getenv("RUN_ONLY_ADAPTIVE", "0") == "1" or adaptive_task is not None) else 2
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=_dl_workers, pin_memory=torch.cuda.is_available())
    print(f"Test samples: {len(test_dataset)}")

    original_resnet = get_original_resnet50_cifar10(num_classes=10).to(device)
    if not os.path.exists(original_resnet_weights_path):
        log_message = f"Error: OriginalResNet model weights not found: {original_resnet_weights_path}."
        logger.error(log_message)
        print(log_message)
        return
    original_resnet.load_state_dict(torch.load(original_resnet_weights_path, map_location=device))
    original_resnet.eval()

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

    black_box_attacks_to_run = [
        {
            'name': 'HopSkipJump (Decision-based, Foolbox)',
            'class': fb.attacks.HopSkipJumpAttack,
            'params': {'steps': 20, 'initial_gradient_eval_steps': 100}
        },
        {
            'name': 'Square (Score-based, eps=8/255)',
            'class': torchattacks.Square,
            'params': {'norm': 'Linf', 'eps': 8/255, 'n_queries': 1000, 'n_restarts': 1}
        },
    ]

    all_attack_configs = [
        ("White-box attacks", white_box_attacks_to_run),
        ("Black-box attacks", black_box_attacks_to_run)
    ]

    if not skip_standard_pipeline:
        log_message = "\n=== OriginalResNet Model Performance Evaluation ==="
        logger.info(log_message)
        print(log_message)

        evaluate_original_model_detailed(original_resnet, test_loader, device, attack_name="Clean")

        for attack_group_name, attack_list in all_attack_configs:
            log_message = f"\n--- Evaluating OriginalResNet under [{attack_group_name}] ---"
            logger.info(log_message)
            print(log_message)
            for attack_config in attack_list:
                attack_params = attack_config['params'].copy()
                attack_class = attack_config['class']

                if 'foolbox' in str(attack_class):
                    attack_obj = attack_class(**attack_params)
                elif 'AutoAttack' in attack_class.__name__:
                    attack_params['device'] = device
                    attack_obj = attack_class(original_resnet, **attack_params)
                else:
                    attack_obj = attack_class(original_resnet, **attack_params)

                evaluate_original_model_detailed(original_resnet, test_loader, device,
                                                 attack_obj=attack_obj,
                                                 attack_name=attack_config['name'])

    _adaptive_dispatch_done = False
    for entropy_lambda in entropy_lambda_values:

        log_message = f"\n\n=== DPN-TNEA Defense System Performance Evaluation (entropy_lambda = {entropy_lambda}) ==="
        logger.info(log_message)
        print(log_message)

        dpn_tnea_detector_weights_path = f"../../checkpoints/resnet50_dpn_tnea_detector_advanced_trained_lambda_{entropy_lambda}.pth"

        if not os.path.exists(dpn_tnea_detector_weights_path):
            log_message = f"\nError: Trained DPN-TNEA detector weights not found: {dpn_tnea_detector_weights_path}. Skipping evaluation for this lambda value."
            logger.error(log_message)
            print(log_message)
            continue

        try:
            checkpoint = torch.load(dpn_tnea_detector_weights_path, map_location=device, weights_only=False)

            required_keys = [
                'probe_layer_names', 'probe_output_dims_at_names', 'common_projection_dim',
                'snn_hidden_dim1', 'snn_hidden_dim2', 'snn_output_dim', 'snn_num_steps', 'dpn_tau',
                'dpn_frontend_state_dict', 'snn_audit_state_dict', 'entropy_lambda'
            ]

            missing_keys = [key for key in required_keys if key not in checkpoint]
            if missing_keys:
                error_message = f"Error: Model weights file missing required parameters: {', '.join(missing_keys)}. Skipping evaluation for this lambda value."
                logger.error(error_message)
                print(error_message)
                continue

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
        detection_threshold = calibrate_detection_threshold(original_resnet, dpn_tnea_detector, test_loader, device, target_fpr=0.01)
        logger.info(f"Adaptive evaluation threshold (1% FPR): {detection_threshold:.6f}")
        print(f"Adaptive evaluation threshold (1% FPR): {detection_threshold:.6f}")

        if not skip_standard_pipeline:
            weights_by_attack_type = defaultdict(list)
            log_message = "\n--- EvaluationCleanData ---"
            logger.info(log_message)
            print(log_message)
            clean_weights = evaluate_with_dpn_tnea_detailed(original_resnet, dpn_tnea_detector, test_loader, device,
                                                             attack_name="Clean", use_true_labels_for_sensitivity_eval=False)
            if clean_weights is not None:
                weights_by_attack_type["Clean(Modelpredict)"].append(clean_weights)
            clean_weights_true = evaluate_with_dpn_tnea_detailed(original_resnet, dpn_tnea_detector, test_loader, device,
                                                                   attack_name="Clean", use_true_labels_for_sensitivity_eval=True)
            if clean_weights_true is not None:
                weights_by_attack_type["Clean(true labels)"].append(clean_weights_true)
            for attack_group_name, attack_list in all_attack_configs:
                log_message = f"\n--- Evaluating Defense System under [{attack_group_name}] ---"
                logger.info(log_message)
                print(log_message)
                for attack_config in attack_list:
                    log_message = f"\n>>> CurrentAttack: [{attack_config['name']}] <<<"
                    logger.info(log_message)
                    print(log_message)
                    attack_params = attack_config['params'].copy()
                    attack_class = attack_config['class']
                    if 'foolbox' in str(attack_class):
                        attack_obj = attack_class(**attack_params)
                    elif 'AutoAttack' in attack_class.__name__:
                        attack_params['device'] = device
                        attack_obj = attack_class(original_resnet, **attack_params)
                    else:
                        attack_obj = attack_class(original_resnet, **attack_params)
                    weights = evaluate_with_dpn_tnea_detailed(
                        original_resnet, dpn_tnea_detector, test_loader, device,
                        attack_obj=attack_obj,
                        attack_name=attack_config['name'],
                        use_true_labels_for_sensitivity_eval=False
                    )
                    if weights is not None:
                        weights_by_attack_type[f"{attack_config['name']}(Modelpredict)"].append(weights)
                    weights_true = evaluate_with_dpn_tnea_detailed(
                        original_resnet, dpn_tnea_detector, test_loader, device,
                        attack_obj=attack_obj,
                        attack_name=attack_config['name'],
                        use_true_labels_for_sensitivity_eval=True
                    )
                    if weights_true is not None:
                        weights_by_attack_type[f"{attack_config['name']}(true labels)"].append(weights_true)
        if adaptive_task is not None:
            row = _run_single_adaptive_task(adaptive_task, original_resnet, dpn_tnea_detector, test_loader, device, detection_threshold)
            task_tag = adaptive_task.replace(":", "_")
            if adaptive_session is None:
                adaptive_session = datetime.now().strftime("%Y%m%d_%H%M%S")
            _write_single_row(adaptive_session, task_tag, row)
            print(f"Single task result saved: {_adaptive_row_file(adaptive_session, task_tag)}")
            logger.info(f"Single task result saved: {_adaptive_row_file(adaptive_session, task_tag)}")
        elif parallel_adaptive:
            if not _adaptive_dispatch_done:
                _release_parent_gpu_for_subprocess_workers(original_resnet, dpn_tnea_detector)
                run_adaptive_suite_parallel(script_path)
                _adaptive_dispatch_done = True
        elif selected_preset_full:
            if not _adaptive_dispatch_done:
                _release_parent_gpu_for_subprocess_workers(original_resnet, dpn_tnea_detector)
                run_adaptive_suite_parallel(script_path)
                _adaptive_dispatch_done = True
        elif selected_tasks_list is not None:
            if not _adaptive_dispatch_done:
                _release_parent_gpu_for_subprocess_workers(original_resnet, dpn_tnea_detector)
                run_selected_adaptive_tasks(script_path, selected_tasks_list, selected_use_multi, raise_on_failure=False)
                _adaptive_dispatch_done = True
        else:
            run_adaptive_suite(original_resnet, dpn_tnea_detector, test_loader, device, detection_threshold)
        if not skip_standard_pipeline:
            analyze_probe_weights(weights_by_attack_type)

        dpn_tnea_detector._remove_hooks()

    log_message = "\nEvaluation completed."
    logger.info(log_message)
    print(log_message)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptive-task", type=str, default=None)
    parser.add_argument("--adaptive-session", type=str, default=None)
    parser.add_argument("--parallel-adaptive", action="store_true")
    parser.add_argument("--adaptive-tasks", type=str, default=None)
    parser.add_argument("--no-multi-gpu", action="store_true")
    args = parser.parse_args()
    try:
        import foolbox
    except ImportError:
        print("Error: `foolbox` library not found. Please run `pip install foolbox` to install.")
        exit()

    if not os.path.exists("../../checkpoints/original_resnet50_cifar10_pretrained.pth"):
        print("Error: Please ensure `original_resnet50_cifar10_pretrained.pth` file exists.")
    elif not all(os.path.exists(f) for f in ["original_res_model.py", "dpn_tnea_res_architecture_advanced.py", "train_dpn_tnea_advanced.py"]):
        print("Error: Please ensure the required .py files (original_res_model.py, dpn_tnea_res_architecture_advanced.py, train_dpn_tnea_advanced.py) exist in the current directory.")
    else:
        main(
            adaptive_task=args.adaptive_task,
            adaptive_session=args.adaptive_session,
            parallel_adaptive=args.parallel_adaptive,
            script_path=os.path.abspath(__file__),
            adaptive_tasks_str=args.adaptive_tasks,
            no_multi_gpu=args.no_multi_gpu,
        )

