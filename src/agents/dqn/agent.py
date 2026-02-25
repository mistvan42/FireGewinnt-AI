"""DQN agent for Connect Four."""

from typing import Optional
import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ..base_agent import BaseAgent
from src.networks import QNetwork
from .replay_buffer import ReplayBuffer


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent with experience replay and target network.

    Implements epsilon-greedy exploration and off-policy learning via
    experience replay. Supports any Q-network architecture.
    """

    def __init__(
        self,
        q_network: QNetwork,
        name: str = "dqn",
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.9992,
        buffer_capacity: int = 10000,
        batch_size: int = 128,
        train_freq: int = 8,
        gradient_steps: int = 1,
        target_update_freq: int = 1000,
        device: Optional[str] = None,
        arch: str = "feedforward",
    ):
        """
        Initialize DQN agent.

        Args:
            q_network: Q-network architecture to use
            name: Agent identifier
            learning_rate: Optimizer learning rate
            gamma: Discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Epsilon decay rate per episode
            buffer_capacity: Replay buffer size
            batch_size: Transitions sampled per training call
            train_freq: Environment steps between training calls
            gradient_steps: Gradient updates per training call (splits the batch)
            target_update_freq: Steps between target network updates
            device: Device for training ("cpu" or "cuda"), auto-detects if None
            arch: Network architecture name stored in checkpoints for reconstruction
        """
        assert batch_size % gradient_steps == 0, (
            f"batch_size ({batch_size}) must be divisible by gradient_steps ({gradient_steps})"
        )
        super().__init__(name)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pin_memory = self.device == "cuda"

        self.q_network = q_network.to(self.device)

        # Create target network as deep copy of q_network
        import copy
        self.target_network = copy.deepcopy(q_network).to(self.device)
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)

        self.replay_buffer = ReplayBuffer(buffer_capacity)

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.target_update_freq = target_update_freq

        self.arch = arch
        self.steps = 0
        self.rng = np.random.default_rng()

    def select_action(
        self,
        observation: NDArray[np.int8],
        action_mask: NDArray[np.int8]
    ) -> int:
        """
        Select action using epsilon-greedy policy.

        Args:
            observation: Board state (6, 7)
            action_mask: Valid actions (7,)

        Returns:
            Selected column index (0-6)
        """
        valid_actions = np.where(action_mask == 1)[0]

        if self.rng.random() < self.epsilon:
            return self.rng.choice(valid_actions)

        self.q_network.eval()
        with torch.no_grad():
            state = torch.tensor(observation, dtype=torch.float32, device=self.device)
            q_values = self.q_network(state).cpu().numpy()

            # Mask invalid actions
            q_values_masked = np.full(7, -np.inf)
            q_values_masked[valid_actions] = q_values[valid_actions]

            return int(np.argmax(q_values_masked))

    def update(
        self,
        state: NDArray[np.int8],
        action: int,
        reward: float,
        next_state: NDArray[np.int8],
        done: bool
    ) -> dict:
        """
        Store transition and perform learning update.

        Args:
            state: Previous board state (6, 7)
            action: Action taken (0-6)
            reward: Reward received
            next_state: Resulting board state (6, 7)
            done: Whether episode terminated

        Returns:
            Dictionary with training metrics (loss, etc.)
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
        self.steps += 1

        metrics = {}

        if len(self.replay_buffer) >= self.batch_size and self.steps % self.train_freq == 0:
            metrics['loss'] = self._train_step()

        if self.steps % self.target_update_freq == 0:
            self._update_target_network()

        return metrics

    def _train_step(self) -> float:
        """
        Sample one batch, transfer to GPU once, then run gradient_steps updates
        on equal-sized sub-batches. Keeps total data-per-call fixed while
        sustaining more GPU work per CPU→GPU transfer.

        Returns:
            Mean loss across all gradient steps
        """
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        if self._pin_memory:
            states      = states.pin_memory()
            actions     = actions.pin_memory()
            rewards     = rewards.pin_memory()
            next_states = next_states.pin_memory()
            dones       = dones.pin_memory()

        states      = states.to(self.device, non_blocking=self._pin_memory)
        actions     = actions.to(self.device, non_blocking=self._pin_memory)
        rewards     = rewards.to(self.device, non_blocking=self._pin_memory)
        next_states = next_states.to(self.device, non_blocking=self._pin_memory)
        dones       = dones.to(self.device, non_blocking=self._pin_memory)

        chunk = self.batch_size // self.gradient_steps
        total_loss = 0.0

        self.q_network.train()
        for i in range(self.gradient_steps):
            s  = states[i*chunk : (i+1)*chunk]
            a  = actions[i*chunk : (i+1)*chunk]
            r  = rewards[i*chunk : (i+1)*chunk]
            ns = next_states[i*chunk : (i+1)*chunk]
            d  = dones[i*chunk : (i+1)*chunk]

            current_q = self.q_network(s).gather(1, a.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                # Double DQN: online net selects action, target net evaluates it
                best_actions = self.q_network(ns).argmax(1)
                next_q = self.target_network(ns).gather(1, best_actions.unsqueeze(1)).squeeze(1)
                target_q = (r + self.gamma * next_q * (1 - d)).clamp(-1.5, 1.5)

            loss = F.smooth_l1_loss(current_q, target_q)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
            self.optimizer.step()
            total_loss += loss.item()

        return total_loss / self.gradient_steps

    def _update_target_network(self) -> None:
        """Synchronize target network weights with online network."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path: str) -> None:
        """
        Save agent state to disk.

        Args:
            path: File path to save agent state
        """
        torch.save({
            'arch': self.arch,
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
        }, path)

    def load(self, path: str) -> None:
        """
        Load agent state from disk.

        Args:
            path: File path to load agent state from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
