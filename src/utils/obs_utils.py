"""Observation utilities for Connect Four training."""

import numpy as np
from numpy.typing import NDArray


def normalize_obs(obs: NDArray[np.int8], player_id: int) -> NDArray[np.float32]:
    """
    Remap board so the current player's tokens are always 1 and opponent's are 2.

    The raw board uses absolute player IDs (1=player_1, 2=player_2). This
    creates an asymmetric representation when a single network plays both sides.
    Normalization gives the network a unified "me vs opponent" perspective.

    Args:
        obs: Raw 6x7 board (0=empty, 1=player_1 token, 2=player_2 token)
        player_id: Current player's token value (1 or 2)

    Returns:
        6x7 float32 array (0=empty, 1=my token, 2=opponent token)
    """
    normalized = np.zeros((6, 7), dtype=np.float32)
    normalized[obs == player_id] = 1.0
    normalized[(obs != 0) & (obs != player_id)] = 2.0
    return normalized
