"""Convolutional neural network for Q-learning on Connect Four."""

import torch
import torch.nn as nn
from .q_network import QNetwork


class ConvolutionalQNetwork(QNetwork):
    """
    CNN Q-network for Connect Four.

    Architecture:
    - Split board into 2 binary channels (own pieces, opponent pieces)
    - Three 3x3 conv layers (no pooling — 6x7 is too small to lose resolution)
    - FC head producing 7 Q-values

    Inductive bias: 3x3 kernels span local threats (3-in-a-row, blocking).
    Stacked layers compose them into complex multi-step patterns.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 64),
        head_hidden: int = 128,
    ):
        """
        Args:
            channels: Feature maps for each conv layer (all use 3x3 kernels, padding=1)
            head_hidden: Hidden units in FC head
        """
        super().__init__()

        conv_layers = []
        in_ch = 2  # own + opponent binary channels
        for out_ch in channels:
            conv_layers += [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.ReLU()]
            in_ch = out_ch

        self.conv = nn.Sequential(*conv_layers)

        flat_size = in_ch * 6 * 7
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, head_hidden),
            nn.ReLU(),
            nn.Linear(head_hidden, 7),
        )

    def _compute(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass on a batch (B, 6, 7) → (B, 7)."""
        own = (state == 1).float()
        opp = (state == 2).float()
        x = torch.stack([own, opp], dim=1)  # (B, 2, 6, 7)
        return self.head(self.conv(x))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.dim() == 2:
            return self._compute(state.unsqueeze(0)).squeeze(0)
        return self._compute(state)
