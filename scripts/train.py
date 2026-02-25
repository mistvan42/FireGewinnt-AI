"""Training script for DQN self-play."""

import argparse
import ctypes
import os
from datetime import datetime

import torch

from src.agents.dqn.agent import DQNAgent
from src.envs.connect_four import ConnectFourEnv
from src.networks import FeedforwardQNetwork, ConvolutionalQNetwork, TransformerQNetwork
from src.training import SelfPlayTrainer

NETWORKS = {
    "feedforward": FeedforwardQNetwork,
    "cnn":         ConvolutionalQNetwork,
    "transformer": TransformerQNetwork,
}


def _ensure_cudnn() -> None:
    """
    Disable cuDNN if the shared library can't load at runtime.

    PyTorch's compile-time cuDNN check can return True even when the runtime
    library (libcudnn_cnn_infer.so.8) is absent (e.g. some WSL2 setups). In
    that case Conv2d on CUDA will SIGABRT. We probe the lib before training
    starts and fall back to the slower CUDA path (no cuDNN) if it fails.
    """
    if not torch.cuda.is_available():
        return
    try:
        ctypes.CDLL("libcudnn_cnn_infer.so.8")
    except OSError:
        torch.backends.cudnn.enabled = False
        print("cuDNN runtime library unavailable — disabling cuDNN (CUDA still active)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DQN agent via self-play")
    parser.add_argument("--network", choices=NETWORKS.keys(), default="feedforward")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--eval-freq", type=int, default=100)
    parser.add_argument("--checkpoint-freq", type=int, default=500)
    parser.add_argument("--n-eval", type=int, default=50, help="Games per eval opponent")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epsilon-decay", type=float, default=0.9992)
    parser.add_argument("--buffer-capacity", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-freq", type=int, default=8)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--target-update-freq", type=int, default=1000)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    _ensure_cudnn()
    args = parse_args()

    checkpoint_dir = args.checkpoint_dir or os.path.join(
        "experiments", "runs", datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    network = NETWORKS[args.network]()
    agent = DQNAgent(
        network,
        name=args.network,
        learning_rate=args.lr,
        epsilon_decay=args.epsilon_decay,
        buffer_capacity=args.buffer_capacity,
        batch_size=args.batch_size,
        train_freq=args.train_freq,
        gradient_steps=args.gradient_steps,
        target_update_freq=args.target_update_freq,
        arch=args.network,
    )
    env = ConnectFourEnv()

    trainer = SelfPlayTrainer(
        agent,
        env,
        checkpoint_dir,
        eval_freq=args.eval_freq,
        checkpoint_freq=args.checkpoint_freq,
        n_eval=args.n_eval,
    )
    trainer.train(args.episodes)
    print("Training complete.")


if __name__ == "__main__":
    main()
