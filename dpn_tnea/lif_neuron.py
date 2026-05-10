import torch
import torch.nn as nn

class LIFSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, threshold, beta):
        ctx.save_for_backward(v)
        ctx.threshold = threshold
        ctx.beta = beta
        return (v >= threshold).float()

    @staticmethod
    def backward(ctx, grad_output):
        v, = ctx.saved_tensors
        threshold = ctx.threshold
        beta = ctx.beta
        sig = torch.sigmoid(beta * (v - threshold))
        sg = beta * sig * (1.0 - sig)
        return grad_output * sg, None, None

def heaviside_surrogate(v, threshold, beta):
    return LIFSpike.apply(v, threshold, beta)

class LIFLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, threshold=1.0, decay=0.25, surrogate_beta=25.0):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.threshold = threshold
        self.decay = decay
        self.surrogate_beta = surrogate_beta

    def forward(self, x, mem):
        cur = self.fc(x)
        mem = self.decay * mem + cur
        spk = heaviside_surrogate(mem, self.threshold, self.surrogate_beta)
        mem = mem - self.threshold * spk
        return spk, mem

    def init_membrane(self, batch_size, device):
        return torch.zeros(batch_size, self.fc.out_features, device=device)

