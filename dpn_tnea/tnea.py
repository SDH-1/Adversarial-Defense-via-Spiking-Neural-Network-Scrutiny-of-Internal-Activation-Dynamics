import torch
import torch.nn as nn

from .lif_neuron import LIFLayer

class TNEA(nn.Module):
    def __init__(self, input_dim, hidden1, hidden2, output_dim, num_steps,
                 lif_threshold=1.0, lif_decay=0.25, surrogate_beta=25.0):
        super().__init__()
        self.num_steps = num_steps

        self.lif1 = LIFLayer(input_dim, hidden1, lif_threshold, lif_decay, surrogate_beta)
        self.lif2 = LIFLayer(hidden1, hidden2, lif_threshold, lif_decay, surrogate_beta)
        self.fc_out = nn.Linear(hidden2, output_dim)

    def forward(self, x):
        batch_size = x.size(0)
        device = x.device
        mem1 = self.lif1.init_membrane(batch_size, device)
        mem2 = self.lif2.init_membrane(batch_size, device)

        mem2_rec = []

        for _ in range(self.num_steps):
            spk1, mem1 = self.lif1(x, mem1)
            spk2, mem2 = self.lif2(spk1, mem2)
            mem2_rec.append(mem2)

        mem2_stack = torch.stack(mem2_rec, dim=0)
        mem2_mean = mem2_stack.mean(0)
        out = self.fc_out(mem2_mean)
        return out

