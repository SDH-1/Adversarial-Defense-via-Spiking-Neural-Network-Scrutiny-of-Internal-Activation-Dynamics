import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.stats as st
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

class DTMI_Attack(object):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=7, decay=1.0,
                 DI=False, TI=False, image_width=32, image_height=32):
        self.model = model
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.decay = decay
        self.DI = DI
        self.TI = TI
        self.image_width = image_width
        self.image_height = image_height

        self.loss_fn = nn.CrossEntropyLoss()

        if self.TI:
            self.gaussian_kernel = self._TI_kernel()

    def _DI_core(self, X_in, resize_rate=0.9, diversity_prob=0.7):
        if torch.rand(1) > diversity_prob:
            return X_in

        img_size = X_in.shape[-1]
        img_resize = int(img_size * resize_rate)

        if resize_rate < 1:
            img_size_p = img_size
            img_resize_p = img_resize
        else:
            img_size_p = img_resize
            img_resize_p = img_size

        rnd = torch.randint(low=min(img_size_p, img_resize_p), high=max(img_size_p, img_resize_p), size=(1,)).item()
        rescaled = F.interpolate(X_in, size=[rnd, rnd], mode='bilinear', align_corners=False)
        h_rem = img_size_p - rnd
        w_rem = img_size_p - rnd
        pad_top = torch.randint(low=0, high=h_rem + 1, size=(1,)).item()
        pad_bottom = h_rem - pad_top
        pad_left = torch.randint(low=0, high=w_rem + 1, size=(1,)).item()
        pad_right = w_rem - pad_left

        padded = F.pad(rescaled, [pad_left, pad_right, pad_top, pad_bottom], value=0)
        return F.interpolate(padded, size=[img_size, img_size], mode='bilinear', align_corners=False)

    def _TI_kernel(self, kernlen=15, nsig=3):
        kernel_size = kernlen

        kernel = np.zeros((kernel_size, kernel_size))
        center = kernel_size//2
        for i in range(kernel_size):
            for j in range(kernel_size):
                kernel[i, j] = np.exp(-0.5 * ((i-center)**2 + (j-center)**2)/(nsig**2))
        kernel = kernel / np.sum(kernel)
        kernel = torch.from_numpy(kernel).float().unsqueeze(0).unsqueeze(0)

        kernel = kernel.repeat(self.model.conv1.in_channels if hasattr(self.model, 'conv1') else 3, 1, 1, 1)
        return kernel.to(self.model.parameters().__next__().device)

    def perturb(self, images, labels):
        images = images.clone().detach().to(self.model.parameters().__next__().device)
        labels = labels.clone().detach().to(self.model.parameters().__next__().device)

        adv_images = images.clone().detach()
        momentum = torch.zeros_like(images).detach().to(images.device)

        for _ in range(self.steps):
            adv_images.requires_grad = True

            input_diversity = self._DI_core(adv_images) if self.DI else adv_images

            outputs = self.model(input_diversity)
            cost = self.loss_fn(outputs, labels)

            grad = torch.autograd.grad(cost, adv_images,
                                       retain_graph=False, create_graph=False)[0]

            if self.TI:
                grad = F.conv2d(grad, self.gaussian_kernel, stride=1, padding='same', groups=grad.shape[1])

            grad_norm = torch.norm(nn.Flatten()(grad), p=1, dim=1)
            grad = grad / (grad_norm.view([-1]+[1]*(len(grad.shape)-1)) + 1e-8)
            grad = grad + momentum * self.decay
            momentum = grad

            adv_images = adv_images.detach() + self.alpha * grad.sign()
            delta = torch.clamp(adv_images - images, min=-self.eps, max=self.eps)
            adv_images = torch.clamp(images + delta, min=0, max=1).detach()

        return adv_images

class BPDAHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float):
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        return (x >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None

class SmoothSurrogateHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: float, beta: float = 25.0):
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        ctx.beta = beta
        return (x >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, = ctx.saved_tensors
        threshold = ctx.threshold
        beta = ctx.beta
        sig = torch.sigmoid(beta * (x - threshold))
        sg = beta * sig * (1.0 - sig)
        return grad_output * sg, None, None

def _resolve_detector_logits(detector, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    output = detector(x, ann_labels_for_sensitivity_calc=labels)
    if isinstance(output, tuple):
        return output[0]
    return output

def _iter_spiking_layers(module):
    layers = []
    for m in module.modules():
        if hasattr(m, 'spike_fn') or hasattr(m, 'spike_grad') or hasattr(m, 'surrogate_function'):
            layers.append(m)
    return layers

def _build_surrogate(mode: str, beta: float):
    if mode == 'bpda':
        return lambda u, thr=0.0: BPDAHeaviside.apply(u, thr)
    if mode == 'smooth_surrogate':
        return lambda u, thr=0.0: SmoothSurrogateHeaviside.apply(u, thr, beta)
    raise ValueError(f'Unsupported surrogate mode: {mode}')

@contextmanager
def patch_snn_surrogate(tnea_module, mode: str = 'smooth_surrogate', beta: float = 25.0):
    layers = _iter_spiking_layers(tnea_module)
    if len(layers) == 0:
        raise RuntimeError('No spiking layers found for surrogate patching.')
    original = {}
    surrogate_fn = _build_surrogate(mode, beta)
    for layer in layers:
        if hasattr(layer, 'spike_fn'):
            original[(id(layer), 'spike_fn')] = layer.spike_fn
            layer.spike_fn = surrogate_fn
        if hasattr(layer, 'spike_grad'):
            original[(id(layer), 'spike_grad')] = layer.spike_grad
            layer.spike_grad = surrogate_fn
        if hasattr(layer, 'surrogate_function'):
            original[(id(layer), 'surrogate_function')] = layer.surrogate_function
            layer.surrogate_function = surrogate_fn
    try:
        yield
    finally:
        for layer in layers:
            for attr in ('spike_fn', 'spike_grad', 'surrogate_function'):
                key = (id(layer), attr)
                if key in original:
                    setattr(layer, attr, original[key])

class AdaptiveAttack_BPDA:
    def __init__(
        self,
        classifier: nn.Module,
        detector: nn.Module,
        eps: float = 8 / 255,
        alpha: float = 2 / 255,
        steps: int = 100,
        gamma: float = 1.0,
        n_restarts: int = 20,
        surrogate_mode: str = 'smooth_surrogate',
        beta: float = 25.0,
        cosine_schedule: bool = True,
        device: Optional[torch.device] = None
    ):
        self.classifier = classifier
        self.detector = detector
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.gamma = gamma
        self.n_restarts = n_restarts
        self.surrogate_mode = surrogate_mode
        self.beta = beta
        self.cosine_schedule = cosine_schedule
        self.device = device or next(classifier.parameters()).device
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def __call__(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.perturb(images, labels)

    def _get_step_size(self, step: int) -> float:
        if self.cosine_schedule:
            return self.alpha * (1.0 + np.cos(np.pi * step / self.steps)) / 2.0
        return self.alpha

    def _compute_joint_loss(self, x_adv: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cls_logits = self.classifier(x_adv)
        loss_cls = self.ce_loss(cls_logits, labels)
        det_logits = _resolve_detector_logits(self.detector, x_adv, labels)
        adv_score = det_logits[:, 1]
        return (loss_cls - self.gamma * adv_score).mean()

    def _single_run(self, images: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        delta = torch.empty_like(images).uniform_(-self.eps, self.eps)
        x_adv = torch.clamp(images + delta, 0, 1).detach()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        best_adv = x_adv.clone()
        for step in range(self.steps):
            x_adv.requires_grad_(True)
            step_size = self._get_step_size(step)
            with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                loss = self._compute_joint_loss(x_adv, labels)
            grad = torch.autograd.grad(loss, x_adv)[0]
            with torch.no_grad():
                x_adv = x_adv + step_size * grad.sign()
                delta = torch.clamp(x_adv - images, -self.eps, self.eps)
                x_adv = torch.clamp(images + delta, 0, 1).detach()
            with torch.enable_grad():
                x_adv_track = x_adv.detach().requires_grad_(True)
                with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                    per_sample = self.ce_loss(self.classifier(x_adv_track), labels) - self.gamma * _resolve_detector_logits(self.detector, x_adv_track, labels)[:, 1]
            per_sample = per_sample.detach()
            improved = per_sample > best_loss
            best_loss = torch.where(improved, per_sample, best_loss)
            best_adv[improved] = x_adv[improved].clone()
        return best_adv, best_loss

    def perturb(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        labels = labels.to(self.device)
        overall_best_adv = images.clone()
        overall_best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        for _ in range(self.n_restarts):
            adv_candidate, candidate_loss = self._single_run(images, labels)
            improved = candidate_loss > overall_best_loss
            overall_best_loss = torch.where(improved, candidate_loss, overall_best_loss)
            overall_best_adv[improved] = adv_candidate[improved].clone()
        return overall_best_adv

class EOT_BPDA_Attack:
    def __init__(
        self,
        classifier: nn.Module,
        detector: nn.Module,
        eps: float = 8 / 255,
        alpha: float = 2 / 255,
        steps: int = 100,
        gamma: float = 1.0,
        n_restarts: int = 20,
        eot_samples: int = 30,
        beta: float = 25.0,
        device: Optional[torch.device] = None
    ):
        self.classifier = classifier
        self.detector = detector
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.gamma = gamma
        self.n_restarts = n_restarts
        self.eot_samples = eot_samples
        self.beta = beta
        self.device = device or next(classifier.parameters()).device
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def __call__(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.perturb(images, labels)

    def _eot_gradient(self, x_adv: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        accumulated_grad = torch.zeros_like(x_adv)
        for _ in range(self.eot_samples):
            x_adv_tmp = x_adv.detach().requires_grad_(True)
            with patch_snn_surrogate(self.detector, 'smooth_surrogate', self.beta):
                cls_logits = self.classifier(x_adv_tmp)
                loss_cls = self.ce_loss(cls_logits, labels).mean()
                det_logits = _resolve_detector_logits(self.detector, x_adv_tmp, labels)
                adv_score = det_logits[:, 1].mean()
                loss = loss_cls - self.gamma * adv_score
            grad = torch.autograd.grad(loss, x_adv_tmp)[0]
            accumulated_grad += grad.detach()
        return accumulated_grad / float(self.eot_samples)

    def _single_run(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        delta = torch.empty_like(images).uniform_(-self.eps, self.eps)
        x_adv = torch.clamp(images + delta, 0, 1).detach()
        for step in range(self.steps):
            step_size = self.alpha * (1.0 + np.cos(np.pi * step / self.steps)) / 2.0
            grad = self._eot_gradient(x_adv, labels)
            with torch.no_grad():
                x_adv = x_adv + step_size * grad.sign()
                delta = torch.clamp(x_adv - images, -self.eps, self.eps)
                x_adv = torch.clamp(images + delta, 0, 1).detach()
        return x_adv

    def perturb(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        labels = labels.to(self.device)
        best_adv = images.clone()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        for _ in range(self.n_restarts):
            adv_candidate = self._single_run(images, labels)
            with torch.enable_grad():
                adv_track = adv_candidate.detach().requires_grad_(True)
                with patch_snn_surrogate(self.detector, 'smooth_surrogate', self.beta):
                    cls_logits = self.classifier(adv_track)
                    det_logits = _resolve_detector_logits(self.detector, adv_track, labels)
                    per_loss = self.ce_loss(cls_logits, labels) - self.gamma * det_logits[:, 1]
            per_loss = per_loss.detach()
            improved = per_loss > best_loss
            best_loss = torch.where(improved, per_loss, best_loss)
            best_adv[improved] = adv_candidate[improved].clone()
        return best_adv

class ThresholdTargetedAttack:
    def __init__(
        self,
        classifier: nn.Module,
        detector: nn.Module,
        threshold: float,
        eps: float = 8 / 255,
        alpha: float = 2 / 255,
        steps: int = 100,
        lambda_det: float = 5.0,
        margin: float = 0.1,
        n_restarts: int = 20,
        surrogate_mode: str = 'smooth_surrogate',
        beta: float = 25.0,
        device: Optional[torch.device] = None
    ):
        self.classifier = classifier
        self.detector = detector
        self.threshold = threshold
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.lambda_det = lambda_det
        self.margin = margin
        self.n_restarts = n_restarts
        self.surrogate_mode = surrogate_mode
        self.beta = beta
        self.device = device or next(classifier.parameters()).device
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def __call__(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.perturb(images, labels)

    def _threshold_loss(self, x_adv: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cls_logits = self.classifier(x_adv)
        loss_cls = self.ce_loss(cls_logits, labels)
        det_logits = _resolve_detector_logits(self.detector, x_adv, labels)
        det_probs = torch.softmax(det_logits, dim=1)[:, 1]
        threshold_violation = torch.clamp(det_probs - (self.threshold - self.margin), min=0.0)
        return (loss_cls - self.lambda_det * threshold_violation).mean()

    def perturb(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        labels = labels.to(self.device)
        best_adv = images.clone()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        for _ in range(self.n_restarts):
            delta = torch.empty_like(images).uniform_(-self.eps, self.eps)
            x_adv = torch.clamp(images + delta, 0, 1).detach()
            for step in range(self.steps):
                step_size = self.alpha * (1.0 + np.cos(np.pi * step / self.steps)) / 2.0
                x_adv.requires_grad_(True)
                with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                    loss = self._threshold_loss(x_adv, labels)
                grad = torch.autograd.grad(loss, x_adv)[0]
                with torch.no_grad():
                    x_adv = x_adv + step_size * grad.sign()
                    delta = torch.clamp(x_adv - images, -self.eps, self.eps)
                    x_adv = torch.clamp(images + delta, 0, 1).detach()
            with torch.enable_grad():
                x_adv_track = x_adv.detach().requires_grad_(True)
                with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                    cls_loss = self.ce_loss(self.classifier(x_adv_track), labels)
                    det_logits = _resolve_detector_logits(self.detector, x_adv_track, labels)
                    det_probs = torch.softmax(det_logits, dim=1)[:, 1]
                    threshold_violation = torch.clamp(det_probs - (self.threshold - self.margin), min=0.0)
                    joint_loss = cls_loss - self.lambda_det * threshold_violation
            joint_loss = joint_loss.detach()
            improved = joint_loss > best_loss
            best_loss = torch.where(improved, joint_loss, best_loss)
            best_adv[improved] = x_adv[improved].clone()
        return best_adv

@dataclass
class AdaptiveAttackConfig:
    eps: float = 8 / 255
    steps: int = 100
    n_restarts: int = 20
    eot_samples: int = 30
    beta: float = 25.0
    gamma_values: List[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0, 5.0])
    restart_values: List[int] = field(default_factory=lambda: [1, 5, 10, 20, 50])
    detection_threshold: float = 0.5

@dataclass
class AttackResult:
    attack_name: str
    gamma: float
    n_restarts: int
    ra: float
    tpr: float
    aamr: float
    det_prob_mean: float

class AdaptiveEvaluator:
    def __init__(
        self,
        classifier: nn.Module,
        detector: nn.Module,
        config: AdaptiveAttackConfig,
        device: Optional[torch.device] = None
    ):
        self.classifier = classifier
        self.detector = detector
        self.config = config
        self.device = device or next(classifier.parameters()).device
        self.results: List[AttackResult] = []
        self.classifier.eval()
        self.detector.eval()

    @torch.no_grad()
    def evaluate_adversarial(
        self,
        x_adv: torch.Tensor,
        labels: torch.Tensor,
        threshold: float
    ) -> Dict[str, float]:
        x_adv = x_adv.to(self.device)
        labels = labels.to(self.device)
        cls_preds = self.classifier(x_adv).argmax(dim=1)
        det_logits = _resolve_detector_logits(self.detector, x_adv, labels)
        det_probs = torch.softmax(det_logits, dim=1)[:, 1]
        detected = det_probs >= threshold
        tpr = detected.float().mean().item()
        evaded = ~detected
        misclassified = cls_preds != labels
        aamr = (evaded & misclassified).float().mean().item()
        accepted_correct = (evaded & ~misclassified).float().mean().item()
        ra = tpr + accepted_correct
        return {
            'tpr': tpr,
            'aamr': aamr,
            'ra': ra,
            'det_prob_mean': det_probs.mean().item()
        }

