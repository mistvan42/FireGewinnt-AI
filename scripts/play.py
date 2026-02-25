"""Interactive Connect Four gameplay against AI agents."""

import argparse

import torch

from src.agents import RandomAgent, HeuristicAgent
from src.agents.dqn.agent import DQNAgent
from src.networks import FeedforwardQNetwork, ConvolutionalQNetwork, TransformerQNetwork
from src.ui.console import ConsoleGame, HumanAgent
from src.utils.obs_utils import normalize_obs

_NETWORK_CLASSES = {
    "feedforward": FeedforwardQNetwork,
    "cnn":         ConvolutionalQNetwork,
    "transformer": TransformerQNetwork,
}


class _DQNPlayer:
    """
    Thin wrapper around DQNAgent that normalizes observations before acting.

    During training the agent always saw the board from its own perspective
    (own pieces = 1, opponent = 2). When playing as player_2 in a live game
    the raw observation has its pieces as 2, so we apply normalize_obs first.
    """

    def __init__(self, agent: DQNAgent, player_id: int):
        self.name = agent.name
        self._agent = agent
        self._player_id = player_id

    def select_action(self, observation, action_mask):
        return self._agent.select_action(normalize_obs(observation, self._player_id), action_mask)


def _load_dqn(checkpoint_path: str, player_id: int) -> _DQNPlayer:
    meta = torch.load(checkpoint_path, map_location="cpu")
    arch = meta.get("arch", "feedforward")
    network = _NETWORK_CLASSES[arch]()
    agent = DQNAgent(network, name=arch, arch=arch)
    agent.load(checkpoint_path)
    agent.epsilon = 0.0  # greedy
    return _DQNPlayer(agent, player_id)


def _pick_order() -> bool:
    """Ask whether the human plays first. Returns True if yes."""
    while True:
        choice = input("Do you want to play first? (y/n): ").strip().lower()
        if choice in ("y", "yes"):
            return True
        if choice in ("n", "no"):
            return False
        print("Enter 'y' or 'n'.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play Connect Four against an AI agent")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a DQN .pt checkpoint file")
    args = parser.parse_args()

    print("=" * 40)
    print("Welcome to Connect Four!")
    print("=" * 40)

    if args.checkpoint:
        print(f"\nOpponent: DQN ({args.checkpoint})")
        def make_ai(human_first):
            return _load_dqn(args.checkpoint, player_id=2 if human_first else 1)
    else:
        print("\nSelect opponent:")
        print("1. Random Agent")
        print("2. Heuristic Agent")
        while True:
            choice = input("Enter choice (1-2): ").strip()
            if choice == "1":
                _ai = RandomAgent(name="Random")
                break
            elif choice == "2":
                _ai = HeuristicAgent(name="Heuristic")
                break
            else:
                print("Invalid choice!")
        def make_ai(_human_first):
            return _ai

    human = HumanAgent(name="Human")
    wins = losses = draws = 0
    print("\nTip: Enter 'q' or 'quit' at any move prompt to exit.\n")

    while True:
        try:
            human_first = _pick_order()
            ai = make_ai(human_first)
            winner = ConsoleGame(human, ai, human_plays_first=human_first).play_game()

            wins   += winner == "human"
            losses += winner == "ai"
            draws  += winner == "draw"
            print(f"\nRecord: {wins}W - {losses}L - {draws}D")

            if input("\nPlay again? (y/n): ").strip().lower() not in ("y", "yes"):
                break

        except KeyboardInterrupt:
            print("\n\nThanks for playing!")
            break

    print(f"\nFinal record: {wins}W - {losses}L - {draws}D\nGoodbye!")


if __name__ == "__main__":
    main()
