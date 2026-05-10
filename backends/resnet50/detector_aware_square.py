import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DetectorAwareSquare:
    def __init__(self, classifier, detector, norm_transform, eps=8/255, n_queries=1000,
                 threshold=0.5, sigma_s=0.1, gamma=1.0, device=None):
        self.classifier = classifier
        self.detector = detector
        self.norm_transform = norm_transform
        self.eps = eps
        self.n_queries = n_queries
        self.threshold = threshold
        self.sigma_s = sigma_s
        self.gamma = gamma
        self.device = device

    def _query_full_pipeline(self, x_adv, labels):
        x_norm = self.norm_transform(x_adv)
        with torch.no_grad():
            cls_logits = self.classifier(x_norm)
            pseudo_labels = cls_logits.argmax(dim=1).detach()

        x_g = x_norm.detach().requires_grad_(True)
        det_logits, _, _ = self.detector(x_g, ann_labels_for_sensitivity_calc=pseudo_labels)
        det_probs = torch.softmax(det_logits, dim=1)[:, 1].detach()

        return cls_logits.detach(), det_probs

    def _compute_joint_objective(self, cls_logits, det_probs, labels):
        ce_loss = F.cross_entropy(cls_logits, labels, reduction='none')
        return (ce_loss - self.gamma * det_probs).mean().item()

    def _generate_square_proposal(self, x_adv, x_orig):
        batch_size, c, h, w = x_adv.shape
        p = self._p_selection()
        s = max(1, int(round(p * min(h, w))))
        x_candidate = x_adv.clone()

        for b in range(batch_size):
            r = np.random.randint(0, h - s + 1)
            c_start = np.random.randint(0, w - s + 1)
            sign = 2 * torch.randint(0, 2, (c, s, s), device=self.device).float() - 1
            perturbation = sign * self.eps
            x_candidate[b, :, r:r+s, c_start:c_start+s] = torch.clamp(
                x_orig[b, :, r:r+s, c_start:c_start+s] + perturbation,
                0, 1
            )

        return x_candidate

    def _p_selection(self):
        q = self._current_query + 1
        if q <= 10:
            return 0.5
        elif q <= 50:
            return 0.1
        elif q <= 200:
            return 0.05
        elif q <= 500:
            return 0.02
        elif q <= 1000:
            return 0.01
        else:
            return 0.005

    def __call__(self, images, labels):
        batch_size = images.size(0)
        x_orig = images.clone()
        x_adv = torch.clamp(x_orig + (2 * torch.rand_like(x_orig) - 1) * self.eps, 0, 1)

        cls_logits, det_probs = self._query_full_pipeline(x_adv, labels)
        best_score = [self._compute_joint_objective(cls_logits[i:i+1], det_probs[i:i+1], labels[i:i+1])
                      for i in range(batch_size)]
        best_x_adv = x_adv.clone()
        success = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        for b in range(batch_size):
            cls_pred = cls_logits[b].argmax().item()
            if cls_pred != labels[b].item() and det_probs[b].item() < self.threshold:
                success[b] = True

        for self._current_query in range(self.n_queries):
            if success.all():
                break

            x_candidate = self._generate_square_proposal(best_x_adv, x_orig)
            x_candidate = torch.clamp(x_candidate, 0, 1)
            x_candidate = torch.min(torch.max(x_candidate, x_orig - self.eps), x_orig + self.eps)

            cls_logits, det_probs = self._query_full_pipeline(x_candidate, labels)

            if self._current_query % 50 == 0:
                torch.cuda.empty_cache()

            for b in range(batch_size):
                if success[b]:
                    continue

                cls_pred = cls_logits[b].argmax().item()
                is_success = (cls_pred != labels[b].item()) and (det_probs[b].item() < self.threshold)

                if is_success:
                    best_x_adv[b:b+1] = x_candidate[b:b+1].clone()
                    success[b] = True
                    continue

                score = self._compute_joint_objective(cls_logits[b:b+1], det_probs[b:b+1], labels[b:b+1])
                if score > best_score[b]:
                    best_score[b] = score
                    best_x_adv[b:b+1] = x_candidate[b:b+1].clone()

        x_adv = best_x_adv
        self._current_query = 0
        return x_adv.detach()

