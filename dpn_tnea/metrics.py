import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

def compute_all_metrics(det_probs, det_labels, cls_preds, true_labels, threshold=None):
    det_probs = np.asarray(det_probs, dtype=np.float64)
    det_labels = np.asarray(det_labels, dtype=np.int64)
    cls_preds = np.asarray(cls_preds, dtype=np.int64)
    true_labels = np.asarray(true_labels, dtype=np.int64)

    if threshold is not None:
        detected = det_probs >= threshold
    else:
        detected = det_labels == 1

    evaded = ~detected
    misclassified = cls_preds != true_labels
    correct = cls_preds == true_labels

    is_adv = det_labels == 1
    is_clean = det_labels == 0

    n_clean = is_clean.sum()
    n_adv = is_adv.sum()
    n_total = len(det_probs)

    fpr = (detected & is_clean).sum() / n_clean if n_clean > 0 else 0.0

    tpr = (detected & is_adv).sum() / n_adv if n_adv > 0 else 0.0

    aamr = (evaded & is_adv & misclassified).sum() / n_adv if n_adv > 0 else 0.0

    accepted_correct = (evaded & correct).sum()
    ra = (detected.sum() + accepted_correct) / n_total if n_total > 0 else 0.0

    aar = evaded.sum() / n_total if n_total > 0 else 0.0

    aacr = (evaded & is_adv & correct).sum() / n_adv if n_adv > 0 else 0.0

    dsr = tpr + aacr

    clf_asr = (evaded & is_adv & misclassified).sum() / (evaded & is_adv).sum() if (evaded & is_adv).sum() > 0 else 0.0

    std_ra = correct.sum() / n_total if n_total > 0 else 0.0

    try:
        auroc = roc_auc_score(det_labels, det_probs)
    except ValueError:
        auroc = 0.5

    return {
        'FPR': fpr,
        'TPR': tpr,
        'ADR': tpr,
        'AAR': aar,
        'AACR': aacr,
        'AAMR': aamr,
        'DSR': dsr,
        'RA': ra,
        'AUROC': auroc,
        'Clf-ASR': clf_asr,
        'StdRA': std_ra
    }

def find_threshold_at_fpr(det_probs_clean, target_fpr=0.01):
    probs = np.asarray(det_probs_clean, dtype=np.float64)
    percentile = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(probs, percentile))

def compute_fpr_at_thresholds(det_probs_clean, det_probs_adv, thresholds):
    results = []
    for t in thresholds:
        fpr = (np.asarray(det_probs_clean) >= t).mean()
        tpr = (np.asarray(det_probs_adv) >= t).mean()
        results.append({'threshold': t, 'FPR': fpr, 'TPR': tpr})
    return results

