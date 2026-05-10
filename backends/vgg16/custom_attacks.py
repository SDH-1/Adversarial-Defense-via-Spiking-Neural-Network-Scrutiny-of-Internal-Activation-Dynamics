import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.stats as st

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

