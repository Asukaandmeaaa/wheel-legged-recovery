import torch
from torch import nn


class ResidualActor(nn.Module):
    """A frozen nominal policy plus a bounded correction from four sensor frames."""
    def __init__(self, nominal):
        super().__init__()
        self.nominal = nominal
        for parameter in self.nominal.parameters():
            parameter.requires_grad_(False)
        self.encoder = nn.Sequential(nn.Linear(4 * 52, 64), nn.ELU(), nn.Linear(64, 16), nn.Tanh())
        self.correction = nn.Sequential(nn.Linear(52 + 16, 128), nn.ELU(), nn.Linear(128, 16), nn.Tanh())
        nn.init.zeros_(self.correction[-2].weight)
        nn.init.zeros_(self.correction[-2].bias)

    def forward(self, history):
        frame = history[:, -52:]
        latent = self.encoder(history)
        return self.nominal(frame).clamp(-1, 1) + 0.35 * self.correction(torch.cat((frame, latent), dim=-1))
