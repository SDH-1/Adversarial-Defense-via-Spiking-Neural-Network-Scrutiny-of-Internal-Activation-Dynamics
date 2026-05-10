import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from contextlib import contextmanager

import torchattacks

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
            self.gaussian_kernel = self._build_ti_kernel()

    def _build_ti_kernel(self, kernlen=15, nsig=3):
        kernel = np.zeros((kernlen, kernlen))
        center = kernlen // 2
        for i in range(kernlen):
            for j in range(kernlen):
                kernel[i, j] = np.exp(-0.5 * ((i - center) ** 2 + (j - center) ** 2) / (nsig ** 2))
        kernel = kernel / np.sum(kernel)
        kernel = torch.from_numpy(kernel).float().unsqueeze(0).unsqueeze(0)
        first_conv = None
        for m in self.model.modules():
            if isinstance(m, nn.Conv2d):
                first_conv = m
                break
        in_ch = first_conv.in_channels if first_conv else 3
        kernel = kernel.repeat(in_ch, 1, 1, 1)
        return kernel.to(next(self.model.parameters()).device)

    def _di_core(self, x, resize_rate=0.9, diversity_prob=0.7):
        if torch.rand(1).item() > diversity_prob:
            return x
        img_size = x.shape[-1]
        img_resize = int(img_size * resize_rate)
        if resize_rate < 1:
            img_size_p, img_resize_p = img_size, img_resize
        else:
            img_size_p, img_resize_p = img_resize, img_size
        rnd = torch.randint(low=min(img_size_p, img_resize_p), high=max(img_size_p, img_resize_p), size=(1,)).item()
        rescaled = F.interpolate(x, size=[rnd, rnd], mode='bilinear', align_corners=False)
        h_rem = img_size_p - rnd
        w_rem = img_size_p - rnd
        pad_top = torch.randint(low=0, high=h_rem + 1, size=(1,)).item()
        pad_bottom = h_rem - pad_top
        pad_left = torch.randint(low=0, high=w_rem + 1, size=(1,)).item()
        pad_right = w_rem - pad_left
        padded = F.pad(rescaled, [pad_left, pad_right, pad_top, pad_bottom], value=0)
        return F.interpolate(padded, size=[img_size, img_size], mode='bilinear', align_corners=False)

    def perturb(self, images, labels):
        device = next(self.model.parameters()).device
        images = images.clone().detach().to(device)
        labels = labels.clone().detach().to(device)
        adv_images = images.clone().detach()
        momentum = torch.zeros_like(images).detach().to(device)
        for _ in range(self.steps):
            adv_images.requires_grad = True
            inp = self._di_core(adv_images) if self.DI else adv_images
            outputs = self.model(inp)
            cost = self.loss_fn(outputs, labels)
            grad = torch.autograd.grad(cost, adv_images, retain_graph=False, create_graph=False)[0]
            if self.TI:
                grad = F.conv2d(grad, self.gaussian_kernel, stride=1, padding='same', groups=grad.shape[1])
            grad_norm = torch.norm(nn.Flatten()(grad), p=1, dim=1)
            grad = grad / (grad_norm.view([-1] + [1] * (len(grad.shape) - 1)) + 1e-8)
            grad = grad + momentum * self.decay
            momentum = grad
            adv_images = adv_images.detach() + self.alpha * grad.sign()
            delta = torch.clamp(adv_images - images, min=-self.eps, max=self.eps)
            adv_images = torch.clamp(images + delta, min=0, max=1).detach()
        return adv_images

class BPDAHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold):
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        return (x >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None

class SmoothSurrogateHeaviside(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, beta):
        ctx.save_for_backward(x)
        ctx.threshold = threshold
        ctx.beta = beta
        return (x >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        threshold = ctx.threshold
        beta = ctx.beta
        sig = torch.sigmoid(beta * (x - threshold))
        sg = beta * sig * (1.0 - sig)
        return grad_output * sg, None, None

def _iter_spiking_layers(module):
    layers = []
    for m in module.modules():
        if hasattr(m, 'spike_fn') or hasattr(m, 'spike_grad') or hasattr(m, 'surrogate_function'):
            layers.append(m)
    return layers

def _build_surrogate_fn(mode, beta):
    if mode == 'bpda':
        return lambda u, thr=0.0: BPDAHeaviside.apply(u, thr)
    if mode == 'smooth_surrogate':
        return lambda u, thr=0.0: SmoothSurrogateHeaviside.apply(u, thr, beta)
    raise ValueError(f'Unsupported surrogate mode: {mode}')

@contextmanager
def patch_snn_surrogate(tnea_module, mode='smooth_surrogate', beta=25.0):
    layers = _iter_spiking_layers(tnea_module)
    if len(layers) == 0:
        raise RuntimeError('No spiking layers found for surrogate patching.')
    original = {}
    surrogate_fn = _build_surrogate_fn(mode, beta)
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

def _resolve_detector_logits(detector, x, labels):
    output = detector(x, labels=labels)
    if isinstance(output, tuple):
        return output[0]
    return output

class AdaptiveAttack_SSPGD:
    def __init__(self, classifier, detector, eps=8/255, alpha=2/255/4, steps=100,
                 gamma=1.0, n_restarts=20, surrogate_mode='smooth_surrogate',
                 beta=25.0, cosine_schedule=True, device=None):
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

    def __call__(self, images, labels):
        return self.perturb(images, labels)

    def _step_size(self, step):
        if self.cosine_schedule:
            return self.alpha * (1.0 + np.cos(np.pi * step / self.steps)) / 2.0
        return self.alpha

    def _joint_loss(self, x_adv, labels):
        cls_logits = self.classifier(x_adv)
        loss_cls = self.ce_loss(cls_logits, labels)
        det_logits = _resolve_detector_logits(self.detector, x_adv, labels)
        adv_score = det_logits[:, 1]
        return (loss_cls - self.gamma * adv_score).mean()

    def _single_run(self, images, labels):
        delta = torch.empty_like(images).uniform_(-self.eps, self.eps)
        x_adv = torch.clamp(images + delta, 0, 1).detach()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        best_adv = x_adv.clone()
        for step in range(self.steps):
            x_adv.requires_grad_(True)
            ss = self._step_size(step)
            with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                loss = self._joint_loss(x_adv, labels)
            grad = torch.autograd.grad(loss, x_adv)[0]
            with torch.no_grad():
                x_adv = x_adv + ss * grad.sign()
                delta = torch.clamp(x_adv - images, -self.eps, self.eps)
                x_adv = torch.clamp(images + delta, 0, 1).detach()
            with torch.enable_grad():
                xt = x_adv.detach().requires_grad_(True)
                with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                    per_sample = self.ce_loss(self.classifier(xt), labels) - self.gamma * _resolve_detector_logits(self.detector, xt, labels)[:, 1]
            per_sample = per_sample.detach()
            improved = per_sample > best_loss
            best_loss = torch.where(improved, per_sample, best_loss)
            best_adv[improved] = x_adv[improved].clone()
        return best_adv, best_loss

    def perturb(self, images, labels):
        images = images.to(self.device)
        labels = labels.to(self.device)
        best_adv = images.clone()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        for _ in range(self.n_restarts):
            cand_adv, cand_loss = self._single_run(images, labels)
            improved = cand_loss > best_loss
            best_loss = torch.where(improved, cand_loss, best_loss)
            best_adv[improved] = cand_adv[improved].clone()
        return best_adv

class EOT_SS_Attack:
    def __init__(self, classifier, detector, eps=8/255, alpha=2/255/4, steps=100,
                 gamma=1.0, n_restarts=20, eot_samples=30, beta=25.0, device=None):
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

    def __call__(self, images, labels):
        return self.perturb(images, labels)

    def _eot_gradient(self, x_adv, labels):
        grad_sum = torch.zeros_like(x_adv)
        for _ in range(self.eot_samples):
            xt = x_adv.detach().requires_grad_(True)
            with patch_snn_surrogate(self.detector, 'smooth_surrogate', self.beta):
                cls_logits = self.classifier(xt)
                loss_cls = self.ce_loss(cls_logits, labels).mean()
                det_logits = _resolve_detector_logits(self.detector, xt, labels)
                adv_score = det_logits[:, 1].mean()
                loss = loss_cls - self.gamma * adv_score
            grad = torch.autograd.grad(loss, xt)[0]
            grad_sum += grad.detach()
        return grad_sum / float(self.eot_samples)

    def _single_run(self, images, labels):
        delta = torch.empty_like(images).uniform_(-self.eps, self.eps)
        x_adv = torch.clamp(images + delta, 0, 1).detach()
        for step in range(self.steps):
            ss = self.alpha * (1.0 + np.cos(np.pi * step / self.steps)) / 2.0
            grad = self._eot_gradient(x_adv, labels)
            with torch.no_grad():
                x_adv = x_adv + ss * grad.sign()
                delta = torch.clamp(x_adv - images, -self.eps, self.eps)
                x_adv = torch.clamp(images + delta, 0, 1).detach()
        return x_adv

    def perturb(self, images, labels):
        images = images.to(self.device)
        labels = labels.to(self.device)
        best_adv = images.clone()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        for _ in range(self.n_restarts):
            cand = self._single_run(images, labels)
            with torch.enable_grad():
                ct = cand.detach().requires_grad_(True)
                with patch_snn_surrogate(self.detector, 'smooth_surrogate', self.beta):
                    cls_logits = self.classifier(ct)
                    det_logits = _resolve_detector_logits(self.detector, ct, labels)
                    per_loss = self.ce_loss(cls_logits, labels) - self.gamma * det_logits[:, 1]
            per_loss = per_loss.detach()
            improved = per_loss > best_loss
            best_loss = torch.where(improved, per_loss, best_loss)
            best_adv[improved] = cand[improved].clone()
        return best_adv

class ThresholdTargetedAttack:
    def __init__(self, classifier, detector, threshold, eps=8/255, alpha=2/255/4,
                 steps=100, lambda_det=5.0, margin=0.1, n_restarts=20,
                 surrogate_mode='smooth_surrogate', beta=25.0, device=None):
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

    def __call__(self, images, labels):
        return self.perturb(images, labels)

    def _threshold_loss(self, x_adv, labels):
        cls_logits = self.classifier(x_adv)
        loss_cls = self.ce_loss(cls_logits, labels)
        det_logits = _resolve_detector_logits(self.detector, x_adv, labels)
        det_probs = torch.softmax(det_logits, dim=1)[:, 1]
        violation = torch.clamp(det_probs - (self.threshold - self.margin), min=0.0)
        return (loss_cls - self.lambda_det * violation).mean()

    def perturb(self, images, labels):
        images = images.to(self.device)
        labels = labels.to(self.device)
        best_adv = images.clone()
        best_loss = torch.full((images.shape[0],), -1e9, device=self.device)
        for _ in range(self.n_restarts):
            delta = torch.empty_like(images).uniform_(-self.eps, self.eps)
            x_adv = torch.clamp(images + delta, 0, 1).detach()
            for step in range(self.steps):
                ss = self.alpha * (1.0 + np.cos(np.pi * step / self.steps)) / 2.0
                x_adv.requires_grad_(True)
                with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                    loss = self._threshold_loss(x_adv, labels)
                grad = torch.autograd.grad(loss, x_adv)[0]
                with torch.no_grad():
                    x_adv = x_adv + ss * grad.sign()
                    delta = torch.clamp(x_adv - images, -self.eps, self.eps)
                    x_adv = torch.clamp(images + delta, 0, 1).detach()
            with torch.enable_grad():
                xt = x_adv.detach().requires_grad_(True)
                with patch_snn_surrogate(self.detector, self.surrogate_mode, self.beta):
                    cls_loss = self.ce_loss(self.classifier(xt), labels)
                    det_logits = _resolve_detector_logits(self.detector, xt, labels)
                    det_probs = torch.softmax(det_logits, dim=1)[:, 1]
                    violation = torch.clamp(det_probs - (self.threshold - self.margin), min=0.0)
                    joint = cls_loss - self.lambda_det * violation
            joint = joint.detach()
            improved = joint > best_loss
            best_loss = torch.where(improved, joint, best_loss)
            best_adv[improved] = x_adv[improved].clone()
        return best_adv

def get_cw_attack(model, c=1.0, kappa=0, steps=1000, lr=0.01, binary_search_steps=9):
    return torchattacks.CW(model, c=c, kappa=kappa, steps=steps, lr=lr,
                           binary_search_steps=binary_search_steps)

def get_pgd_attack(model, eps=8/255, alpha=2/255, steps=20):
    return torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps)

def get_attack_by_name(model, name, eps=8/255, **kwargs):
    name_lower = name.lower()
    if name_lower == 'fgsm':
        return torchattacks.FGSM(model, eps=eps)
    elif name_lower == 'pgd':
        alpha = kwargs.get('alpha', eps / 4)
        steps = kwargs.get('steps', 20)
        return torchattacks.PGD(model, eps=eps, alpha=alpha, steps=steps)
    elif name_lower == 'cw':
        return get_cw_attack(model, **kwargs)
    elif name_lower == 'deepfool':
        return torchattacks.DeepFool(model, steps=kwargs.get('steps', 50),
                                     overshoot=kwargs.get('overshoot', 0.02))
    elif name_lower == 'square':
        return torchattacks.Square(model, norm=kwargs.get('norm', 'Linf'), eps=eps,
                                   n_queries=kwargs.get('n_queries', 2000),
                                   n_restarts=kwargs.get('n_restarts', 1))
    elif name_lower == 'dtmi':
        return DTMI_Attack(model, eps=eps, **kwargs)
    else:
        raise ValueError(f'Unknown attack: {name}')

AdaptiveAttack_BPDA = AdaptiveAttack_SSPGD
EOT_BPDA_Attack = EOT_SS_Attack

