import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate

class SNN(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, output_dim, num_steps, tau=0.5):
        super().__init__()
        self.num_steps = num_steps
        self.tau = tau

        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.lif1 = snn.Leaky(beta=tau, spike_grad=surrogate.fast_sigmoid(slope=25))

        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.lif2 = snn.Leaky(beta=tau, spike_grad=surrogate.fast_sigmoid(slope=25))

        self.fc3 = nn.Linear(hidden_dim2, output_dim)

    def forward(self, x):

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        out_rec = []

        for step in range(self.num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            out_t = self.fc3(mem2)
            out_rec.append(out_t)

        out_rec = torch.stack(out_rec, dim=0)
        out = out_rec.mean(0)
        return out

class DPN_TNEA_ResNet_Advanced(nn.Module):
    def __init__(self, original_resnet_model,
                 probe_layer_names,
                 probe_output_dims_at_names,
                 common_projection_dim,
                 snn_hidden_dim1,
                 snn_hidden_dim2,
                 snn_output_dim,
                 snn_num_steps,
                 dpn_tau,
                 device,
                 contrastive_loss_weight=0.1,
                 contrastive_margin=0.5):
        super(DPN_TNEA_ResNet_Advanced, self).__init__()
        self.original_resnet = original_resnet_model
        self.device = device

        self.probe_layer_names = probe_layer_names
        self.hooks = []
        self.feature_maps = {}
        self.common_projection_dim = common_projection_dim

        self.snn_input_dim = len(probe_layer_names) * common_projection_dim

        self.dpn_frontend = nn.ModuleDict()
        self.dpn_frontend['echo_weight_mlp'] = nn.Sequential(
            nn.Linear(len(probe_layer_names), 64),
            nn.ReLU(),
            nn.Linear(64, len(probe_layer_names))
        ).to(device)

        nn.init.xavier_uniform_(self.dpn_frontend['echo_weight_mlp'][0].weight)
        nn.init.zeros_(self.dpn_frontend['echo_weight_mlp'][0].bias)
        nn.init.xavier_uniform_(self.dpn_frontend['echo_weight_mlp'][-1].weight)
        nn.init.zeros_(self.dpn_frontend['echo_weight_mlp'][-1].bias)

        self.bypass_weight = nn.Parameter(torch.tensor(0.1, device=device))

        self.alpha = nn.Parameter(torch.tensor(0.2, device=device))

        self.alpha_sigmoid = nn.Sigmoid()

        self.entropy_lambda = 0.01

        self.contrastive_loss_weight = contrastive_loss_weight
        self.contrastive_margin = contrastive_margin

        self.snn_audit = SNN(input_dim=self.snn_input_dim + len(probe_layer_names),
                            hidden_dim1=snn_hidden_dim1,
                            hidden_dim2=snn_hidden_dim2,
                            output_dim=snn_output_dim,
                            num_steps=snn_num_steps,
                            tau=dpn_tau).to(device)

        self._register_hooks()

    def _register_hooks(self):
        self._remove_hooks()

        def save_feature_map(layer_name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    self.feature_maps[layer_name] = output
                else:
                    print(f"Warning: Output from layer {layer_name} is not a Tensor: {type(output)}")
                    self.feature_maps[layer_name] = None
            return hook

        for layer_name in self.probe_layer_names:
            try:
                if layer_name == 'layer1':
                    module_to_hook = self.original_resnet.layer1
                elif layer_name == 'layer2':
                    module_to_hook = self.original_resnet.layer2
                elif layer_name == 'layer3':
                    module_to_hook = self.original_resnet.layer3
                elif layer_name == 'layer4':
                    module_to_hook = self.original_resnet.layer4
                else:
                    raise ValueError(f"Unknown layer name: {layer_name}")

                hook_handle = module_to_hook.register_forward_hook(save_feature_map(layer_name))
                self.hooks.append(hook_handle)
            except Exception as e:
                print(f"Error: Failed to register hook for {layer_name}: {e}")
                raise

    def _remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def _get_sensitivity_scores(self, original_resnet_logits, target_labels):

        if not original_resnet_logits.requires_grad:

            original_resnet_logits.requires_grad_(True)

        try:
            loss = F.cross_entropy(original_resnet_logits, target_labels, reduction='mean')
        except Exception as e:
            print(f"Error calculating loss for sensitivity: {e}")
            return torch.zeros(original_resnet_logits.size(0), len(self.probe_layer_names),
                             device=self.device, requires_grad=True)

        sensitivity_scores = []
        for i, layer_name in enumerate(self.probe_layer_names):
            probe_output = self.feature_maps.get(layer_name)

            if probe_output is None or not isinstance(probe_output, torch.Tensor):
                sensitivity_scores.append(torch.zeros(original_resnet_logits.size(0), device=self.device))
                continue

            if not probe_output.requires_grad and probe_output.grad_fn is None:
                sensitivity_scores.append(torch.zeros(original_resnet_logits.size(0), device=self.device))
                continue

            try:
                grad_output = torch.autograd.grad(outputs=loss,
                                                inputs=probe_output,
                                                grad_outputs=torch.ones_like(loss),
                                                retain_graph=True,
                                                create_graph=True,
                                                allow_unused=False)[0]

                if grad_output is not None:
                    score_per_sample = torch.norm(grad_output.view(grad_output.size(0), -1), p=2, dim=1)
                    sensitivity_scores.append(score_per_sample)
                else:
                    sensitivity_scores.append(torch.zeros(original_resnet_logits.size(0), device=self.device))
            except RuntimeError as e:
                sensitivity_scores.append(torch.zeros(original_resnet_logits.size(0), device=self.device))

        if not sensitivity_scores:
            return torch.zeros(original_resnet_logits.size(0), len(self.probe_layer_names),
                             device=self.device, requires_grad=True)

        sensitivity_scores_tensor = torch.stack(sensitivity_scores, dim=1)
        return sensitivity_scores_tensor

    def _compute_contrastive_loss(self, clean_weights, adv_weights):
        """Compute contrastive loss with margin.

        Args:
            clean_weights: Clean sample weight distribution
            adv_weights: Adversarial sample weight distribution

        Returns:
            contrastive_loss: Contrastive loss value
        """

        weight_diff = torch.mean(torch.abs(clean_weights - adv_weights), dim=1)

        contrastive_loss = torch.clamp(self.contrastive_margin - weight_diff, min=0).mean()

        return contrastive_loss

    def forward(self, x, ann_labels_for_sensitivity_calc=None):
        if ann_labels_for_sensitivity_calc is None:
            raise ValueError("ann_labels_for_sensitivity_calc must be provided for DPN sensitivity calculation.")

        if not x.requires_grad:
            x.requires_grad_(True)

        self.feature_maps.clear()

        original_resnet_logits = self.original_resnet(x)
        sensitivity_scores = self._get_sensitivity_scores(original_resnet_logits, ann_labels_for_sensitivity_calc)

        echo_weight_logits = self.dpn_frontend['echo_weight_mlp'](sensitivity_scores)
        echo_weights = F.softmax(echo_weight_logits / 0.5, dim=-1)

        epsilon = 1e-8
        entropy = -torch.sum(echo_weights * torch.log(echo_weights + epsilon), dim=1).mean()

        ideal_entropy = torch.log(torch.tensor(len(self.probe_layer_names), dtype=torch.float, device=self.device))

        entropy_gap = torch.abs(ideal_entropy - entropy)

        entropy_loss = self.entropy_lambda * (entropy_gap + torch.exp(-entropy))

        uniform_dist = torch.ones_like(echo_weights) / echo_weights.size(1)
        kl_div = F.kl_div((echo_weights + epsilon).log(), uniform_dist, reduction='batchmean')
        entropy_loss += self.entropy_lambda * kl_div

        weighted_features_list = []
        bypass_features_list = []

        for i, layer_name in enumerate(self.probe_layer_names):
            feature_map = self.feature_maps.get(layer_name)

            if feature_map is None:
                pooled_feature_proj = torch.zeros(x.size(0), self.common_projection_dim, device=self.device)
            else:
                pooled_feature = F.adaptive_avg_pool2d(feature_map, (1, 1)).view(feature_map.size(0), -1)

                current_dim = pooled_feature.size(1)
                if current_dim < self.common_projection_dim:
                    padding = torch.zeros(pooled_feature.size(0), self.common_projection_dim - current_dim, device=self.device)
                    pooled_feature_proj = torch.cat([pooled_feature, padding], dim=1)
                elif current_dim > self.common_projection_dim:
                    pooled_feature_proj = pooled_feature[:, :self.common_projection_dim]
                else:
                    pooled_feature_proj = pooled_feature

            weighted_feature = pooled_feature_proj * echo_weights[:, i].unsqueeze(1)
            weighted_features_list.append(weighted_feature)

            bypass_feature = pooled_feature_proj * self.bypass_weight
            bypass_features_list.append(bypass_feature)

        weighted_features = torch.cat(weighted_features_list, dim=1)
        bypass_features = torch.cat(bypass_features_list, dim=1)

        alpha = self.alpha_sigmoid(self.alpha)
        snn_input_features = (1 - alpha) * weighted_features + alpha * bypass_features

        snn_input = torch.cat([snn_input_features, echo_weights], dim=1)

        snn_logits = self.snn_audit(snn_input)

        return snn_logits, echo_weights, entropy_loss

    def __del__(self):
        self._remove_hooks()

