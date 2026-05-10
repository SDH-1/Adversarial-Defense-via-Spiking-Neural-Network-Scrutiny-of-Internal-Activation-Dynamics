import torch
import torch.nn as nn
import torch.nn.functional as F

class DPNFrontend(nn.Module):
    def __init__(self, num_probes, proj_dim, temperature=0.5):
        super().__init__()
        self.num_probes = num_probes
        self.proj_dim = proj_dim
        self.temperature = temperature

        self.weight_mlp = nn.Sequential(
            nn.Linear(num_probes, 64),
            nn.ReLU(),
            nn.Linear(64, num_probes)
        )
        self._init_weights()

        self.bypass_weight = nn.Parameter(torch.tensor(0.1))
        self.alpha_raw = nn.Parameter(torch.tensor(0.2))

    def _init_weights(self):
        nn.init.xavier_uniform_(self.weight_mlp[0].weight)
        nn.init.zeros_(self.weight_mlp[0].bias)
        nn.init.xavier_uniform_(self.weight_mlp[2].weight)
        nn.init.zeros_(self.weight_mlp[2].bias)

    def compute_sensitivity(self, logits, labels, feature_maps, probe_keys):
        loss = F.cross_entropy(logits, labels, reduction='mean')
        scores = []
        for key in probe_keys:
            feat = feature_maps.get(key)
            if feat is None or not isinstance(feat, torch.Tensor):
                scores.append(torch.zeros(logits.size(0), device=logits.device))
                continue
            if not feat.requires_grad and feat.grad_fn is None:
                scores.append(torch.zeros(logits.size(0), device=logits.device))
                continue
            try:
                grad = torch.autograd.grad(
                    outputs=loss, inputs=feat,
                    grad_outputs=torch.ones_like(loss),
                    retain_graph=True, create_graph=True,
                    allow_unused=False
                )[0]
                if grad is not None:
                    score = torch.norm(grad.view(grad.size(0), -1), p=2, dim=1)
                    scores.append(score)
                else:
                    scores.append(torch.zeros(logits.size(0), device=logits.device))
            except RuntimeError:
                scores.append(torch.zeros(logits.size(0), device=logits.device))

        if not scores:
            return torch.zeros(logits.size(0), self.num_probes, device=logits.device, requires_grad=True)
        return torch.stack(scores, dim=1)

    def compute_weights(self, sensitivity_scores):
        logits = self.weight_mlp(sensitivity_scores)
        return F.softmax(logits / self.temperature, dim=-1)

    def project_features(self, feature_maps, probe_keys, batch_size, device):
        projected = []
        for key in probe_keys:
            feat = feature_maps.get(key)
            if feat is None:
                proj = torch.zeros(batch_size, self.proj_dim, device=device)
            else:
                pooled = F.adaptive_avg_pool2d(feat, (1, 1)).view(feat.size(0), -1)
                dim = pooled.size(1)
                if dim < self.proj_dim:
                    padding = torch.zeros(pooled.size(0), self.proj_dim - dim, device=device)
                    proj = torch.cat([pooled, padding], dim=1)
                elif dim > self.proj_dim:
                    proj = pooled[:, :self.proj_dim]
                else:
                    proj = pooled
            projected.append(proj)
        return projected

    def fuse(self, projected_features, echo_weights):
        alpha = torch.sigmoid(self.alpha_raw)
        v_dyn_parts = []
        v_bypass_parts = []
        for i, feat in enumerate(projected_features):
            v_dyn_parts.append(feat * echo_weights[:, i].unsqueeze(1))
            v_bypass_parts.append(feat * self.bypass_weight)

        v_dyn = torch.cat(v_dyn_parts, dim=1)
        v_bypass = torch.cat(v_bypass_parts, dim=1)
        v_snn = (1.0 - alpha) * v_dyn + alpha * v_bypass

        echo_input = torch.cat([v_snn, echo_weights], dim=1)
        return echo_input

