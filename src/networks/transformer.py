"""Transformer neural network for Q-learning on Connect Four."""

import torch
import torch.nn as nn
from .q_network import QNetwork


class TransformerQNetwork(QNetwork):
    """
    Transformer Q-network for Connect Four.

    Architecture:
    - Treat the 6x7 board as a sequence of 42 cell tokens
    - Embed each cell value {0, 1, 2} + learned position embedding
    - Transformer encoder (self-attention over all 42 positions)
    - Global average pool → FC → 7 Q-values

    Self-attention models non-local dependencies: e.g. a diagonal threat spanning
    rows 2-5 in different columns is visible in one attention pass.
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
    ):
        """
        Args:
            d_model: Token embedding dimension
            nhead: Number of attention heads
            num_layers: Number of TransformerEncoderLayers
            dim_feedforward: Hidden size inside each encoder FFN
        """
        super().__init__()

        self.cell_embed = nn.Embedding(3, d_model)          # {0,1,2} → d_model
        self.pos_embed = nn.Embedding(42, d_model)          # 42 board positions
        self._pos_ids = torch.arange(42)                    # cached; moved to device lazily

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,    # dropout hurts Q-value stability in off-policy RL
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 7)

    def _compute(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass on a batch (B, 6, 7) → (B, 7)."""
        B = state.shape[0]
        # (B, 6, 7) → (B, 42) integer cell IDs
        tokens = state.flatten(start_dim=1).long()

        pos_ids = self._pos_ids.to(state.device)
        x = self.cell_embed(tokens) + self.pos_embed(pos_ids)  # (B, 42, d_model)

        x = self.encoder(x)                  # (B, 42, d_model)
        x = x.mean(dim=1)                    # (B, d_model)  global average pool
        return self.head(x)                  # (B, 7)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        if state.dim() == 2:
            return self._compute(state.unsqueeze(0)).squeeze(0)
        return self._compute(state)
