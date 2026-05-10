import torch
import torch.nn as nn
import torch.nn.functional as F

from .dpn import DPNFrontend
from .tnea import TNEA

class DPNTNEADetector(nn.Module):
    def __init__(self, backbone, probe_keys, probe_getter, proj_dim=256,
                 hidden1=1024, hidden2=512, output_dim=2, num_steps=15,
                 lif_threshold=1.0, lif_decay=0.25, surrogate_beta=25.0,
                 dpn_temperature=0.5, contrastive_weight=0.1, contrastive_margin=0.3,
                 entropy_lambda=0.005, device=None):
        super().__init__()
        self.backbone = backbone
        self.probe_keys = probe_keys
        self.probe_getter = probe_getter
        self.num_probes = len(probe_keys)
        self.device = device or next(backbone.parameters()).device

        self.dpn = DPNFrontend(self.num_probes, proj_dim, dpn_temperature)

        self.snn_input_dim = self.num_probes * proj_dim + self.num_probes
        self.tnea = TNEA(self.snn_input_dim, hidden1, hidden2, output_dim, num_steps,
                          lif_threshold, lif_decay, surrogate_beta)

        self.contrastive_weight = contrastive_weight
        self.contrastive_margin = contrastive_margin
        self.entropy_lambda = entropy_lambda

        self._hooks = []
        self._feature_maps = {}

    def _register_hooks(self):
        self._remove_hooks()
        for key in self.probe_keys:
            module = self.probe_getter(self.backbone, key)
            handle = module.register_forward_hook(self._make_hook(key))
            self._hooks.append(handle)

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _make_hook(self, key):
        def hook(module, inp, out):
            if isinstance(out, torch.Tensor):
                self._feature_maps[key] = out
        return hook

    def _compute_entropy_loss(self, echo_weights):
        eps = 1e-8
        entropy = -torch.sum(echo_weights * torch.log(echo_weights + eps), dim=1).mean()
        ideal = torch.log(torch.tensor(self.num_probes, dtype=torch.float, device=echo_weights.device))
        entropy_gap = torch.abs(ideal - entropy)
        ent_loss = self.entropy_lambda * (entropy_gap + torch.exp(-entropy))

        uniform = torch.ones_like(echo_weights) / echo_weights.size(1)
        kl = F.kl_div((echo_weights + eps).log(), uniform, reduction='batchmean')
        ent_loss = ent_loss + self.entropy_lambda * kl
        return ent_loss

    def _compute_contrastive_loss(self, weights_a, weights_b):
        diff = torch.mean(torch.abs(weights_a - weights_b), dim=1)
        return torch.clamp(self.contrastive_margin - diff, min=0).mean()

    def forward(self, x, labels):
        if not x.requires_grad:
            x.requires_grad_(True)

        self._feature_maps.clear()

        logits = self.backbone(x)
        sensitivity = self.dpn.compute_sensitivity(
            logits, labels, self._feature_maps, self.probe_keys
        )
        echo_weights = self.dpn.compute_weights(sensitivity)

        projected = self.dpn.project_features(
            self._feature_maps, self.probe_keys, x.size(0), x.device
        )
        snn_input = self.dpn.fuse(projected, echo_weights)
        snn_logits = self.tnea(snn_input)

        entropy_loss = self._compute_entropy_loss(echo_weights)

        return snn_logits, echo_weights, entropy_loss

    def predict(self, x, labels):
        self._feature_maps.clear()
        x = x.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.backbone(x)
            sensitivity = self.dpn.compute_sensitivity(
                logits, labels, self._feature_maps, self.probe_keys
            )
        echo_weights = self.dpn.compute_weights(sensitivity)
        with torch.no_grad():
            projected = self.dpn.project_features(
                self._feature_maps, self.probe_keys, x.size(0), x.device
            )
            snn_input = self.dpn.fuse(projected, echo_weights)
            snn_logits = self.tnea(snn_input)
            probs = torch.softmax(snn_logits, dim=1)
        return probs, echo_weights

    def __del__(self):
        self._remove_hooks()

