import torch
import numpy as np
from tqdm import tqdm

@torch.no_grad()
def calibrate_threshold(detector, dataloader, device, target_fpr=0.01):
    detector.eval()
    all_probs = []
    for images, labels in tqdm(dataloader, desc='Calibrating threshold (1% FPR)'):
        images = images.to(device)
        labels = labels.to(device)
        probs, _ = detector.predict(images, labels)
        all_probs.extend(probs[:, 1].cpu().tolist())

    if len(all_probs) == 0:
        return 0.5

    percentile = 100.0 * (1.0 - target_fpr)
    threshold = float(np.percentile(np.array(all_probs, dtype=np.float64), percentile))
    return threshold

def calibrate_thresholds_multi_seed(detector_builder, dataloader_builder, seeds, device, target_fpr=0.01):
    thresholds = {}
    for seed in seeds:
        torch.manual_seed(seed)
        detector = detector_builder(seed)
        dataloader = dataloader_builder(seed)
        thresholds[seed] = calibrate_threshold(detector, dataloader, device, target_fpr)
    return thresholds

