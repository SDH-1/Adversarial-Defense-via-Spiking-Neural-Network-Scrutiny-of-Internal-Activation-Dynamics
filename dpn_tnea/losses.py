import torch
import torch.nn as nn
import torch.nn.functional as F

def detection_loss(snn_logits, targets):
    return F.cross_entropy(snn_logits, targets)

def entropy_regularization(echo_weights, num_probes, lambda_val=0.005):
    eps = 1e-8
    entropy = -torch.sum(echo_weights * torch.log(echo_weights + eps), dim=1).mean()
    ideal = torch.log(torch.tensor(num_probes, dtype=torch.float, device=echo_weights.device))
    entropy_gap = torch.abs(ideal - entropy)
    loss = lambda_val * (entropy_gap + torch.exp(-entropy))

    uniform = torch.ones_like(echo_weights) / echo_weights.size(1)
    kl = F.kl_div((echo_weights + eps).log(), uniform, reduction='batchmean')
    loss = loss + lambda_val * kl
    return loss

def contrastive_loss(clean_weights, adv_weights, margin=0.3):
    diff = torch.mean(torch.abs(clean_weights - adv_weights), dim=1)
    return torch.clamp(margin - diff, min=0).mean()

def total_loss(snn_logits_clean, snn_logits_adv, echo_weights_clean, echo_weights_adv,
               num_probes, contrastive_weight=0.1, contrastive_margin=0.3, entropy_lambda=0.005):
    targets = torch.cat([
        torch.zeros(snn_logits_clean.size(0), dtype=torch.long, device=snn_logits_clean.device),
        torch.ones(snn_logits_adv.size(0), dtype=torch.long, device=snn_logits_adv.device)
    ])
    snn_all = torch.cat([snn_logits_clean, snn_logits_adv], dim=0)
    cls_loss = detection_loss(snn_all, targets)

    ent_clean = entropy_regularization(echo_weights_clean, num_probes, entropy_lambda)
    ent_adv = entropy_regularization(echo_weights_adv, num_probes, entropy_lambda)
    ent_loss = (ent_clean + ent_adv) / 2.0

    cont_loss = contrastive_loss(echo_weights_clean, echo_weights_adv, contrastive_margin)

    return cls_loss + ent_loss + contrastive_weight * cont_loss

