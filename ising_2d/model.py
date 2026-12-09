import torch.nn as nn


class IsingMLP(nn.Module):
    """36 spins -> 3 tanh neurons -> 2 classes (ordered / disordered)."""

    def __init__(self, input_dim=36, hidden_dim=3, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.Tanh()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h = self.fc1(x)
        a = self.activation(h)
        out = self.fc2(a)
        return out, h, a
