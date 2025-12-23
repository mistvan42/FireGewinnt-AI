"""Console-based UI for interactive Connect Four gameplay."""

from typing import Optional
import numpy as np
from numpy.typing import NDArray

from src.agents.base_agent import BaseAgent
from src.agents import RandomAgent, HeuristicAgent
from src.envs.connect_four import ConnectFourEnv


class HumanAgent(BaseAgent):
    """
    Human player agent that accepts console input.

    Implements the BaseAgent interface to allow seamless integration
    with the game loop alongside AI agents.
    """

    def __init__(self, name: str = "Human"):
        """
        Initialize human agent.

        Args:
            name: Display name for this agent
        """
        super().__init__(name)

    def select_action(
        self,
        observation: NDArray[np.int8],
        action_mask: NDArray[np.int8]
    ) -> int:
        """
        Prompt user for column selection via console input.

        Args:
            observation: Board state (6x7 array with values 0/1/2)
            action_mask: Valid actions (length 7, 1=valid, 0=invalid)

        Returns:
            Column index (0-6) to play

        Raises:
            KeyboardInterrupt: If user enters 'q' or 'quit'
        """
        valid_cols = [i for i, valid in enumerate(action_mask) if valid]

        while True:
            user_input = input(f"Choose column {valid_cols}: ").strip()

            if user_input.lower() in ['q', 'quit']:
                raise KeyboardInterrupt

            try:
                action = int(user_input)
                if 0 <= action < 7:
                    if action_mask[action]:
                        return action
                    else:
                        print("Column full! Try again.")
                else:
                    print("Invalid input! Enter a number 0-6.")
            except (ValueError, IndexError):
                print("Invalid input! Enter a number 0-6.")


class ConsoleGame:
    """
    Orchestrates an interactive game session between human and AI.

    Manages the environment, coordinates turn-taking, displays board state,
    and reports game outcomes.
    """

    def __init__(
        self,
        human_agent: HumanAgent,
        ai_agent: BaseAgent,
        human_plays_first: bool = True
    ):
        """
        Initialize console game.

        Args:
            human_agent: Human player agent
            ai_agent: AI opponent agent
            human_plays_first: If True, human plays as player_1 (goes first)
        """
        self.env = ConnectFourEnv(render_mode="human")
        self.human = human_agent
        self.ai = ai_agent

        if human_plays_first:
            self.agents = {"player_1": human_agent, "player_2": ai_agent}
            self.roles = {"player_1": "You", "player_2": ai_agent.name}
        else:
            self.agents = {"player_1": ai_agent, "player_2": human_agent}
            self.roles = {"player_1": ai_agent.name, "player_2": "You"}

    def play_game(self) -> str:
        """
        Play a single game until completion.

        Returns:
            Winner identifier: "human", "ai", or "draw"
        """
        self.env.reset()
        print("\nGame Start!")
        self.env.render()

        while not any(self.env.terminations.values()):
            current_player = self.env.agent_selection
            agent = self.agents[current_player]
            role = self.roles[current_player]

            obs = self.env.observe(current_player)
            mask = self.env.action_mask()

            print(f"\n{role}'s turn")
            action = agent.select_action(obs, mask)

            if agent == self.ai:
                print(f"{self.ai.name} plays column {action}")

            self.env.step(action)
            self.env.render()

        self._show_result()
        return self._get_winner()

    def _show_result(self) -> None:
        """Display final game outcome."""
        if self.env.rewards["player_1"] == 1:
            winner_role = self.roles["player_1"]
        elif self.env.rewards["player_2"] == 1:
            winner_role = self.roles["player_2"]
        else:
            winner_role = None

        print("\n" + "=" * 40)
        if winner_role:
            print(f"Game Over! {winner_role} wins!")
        else:
            print("Game Over! It's a draw!")
        print("=" * 40)

    def _get_winner(self) -> str:
        """
        Determine winner from game outcome.

        Returns:
            "human", "ai", or "draw"
        """
        if self.env.rewards["player_1"] == 1:
            winner_player = "player_1"
        elif self.env.rewards["player_2"] == 1:
            winner_player = "player_2"
        else:
            return "draw"

        if self.agents[winner_player] == self.human:
            return "human"
        else:
            return "ai"


def play_interactive() -> None:
    """
    Entry point for interactive console gameplay.

    Handles agent selection, game configuration, multi-game sessions,
    and statistics tracking.
    """
    print("=" * 40)
    print("Welcome to Connect Four!")
    print("=" * 40)

    # Choose opponent
    print("\nSelect opponent:")
    print("1. Random Agent")
    print("2. Heuristic Agent")

    while True:
        choice = input("Enter choice (1-2): ").strip()
        if choice == "1":
            ai = RandomAgent(name="Random")
            break
        elif choice == "2":
            ai = HeuristicAgent(name="Heuristic")
            break
        else:
            print("Invalid choice! Enter 1 or 2.")

    # Choose play order
    while True:
        order = input("\nDo you want to play first? (y/n): ").strip().lower()
        if order in ['y', 'yes']:
            human_first = True
            break
        elif order in ['n', 'no']:
            human_first = False
            break
        else:
            print("Invalid input! Enter 'y' or 'n'.")

    human = HumanAgent(name="Human")

    # Game session
    wins = 0
    losses = 0
    draws = 0

    print("\nTip: Enter 'q' or 'quit' at any move prompt to exit.")

    while True:
        try:
            game = ConsoleGame(human, ai, human_plays_first=human_first)
            winner = game.play_game()

            if winner == "human":
                wins += 1
            elif winner == "ai":
                losses += 1
            else:
                draws += 1

            print(f"\nYour record: {wins}W - {losses}L - {draws}D")

            again = input("\nPlay again? (y/n): ").strip().lower()
            if again not in ['y', 'yes']:
                break

        except KeyboardInterrupt:
            print("\n\nThanks for playing!")
            break

    print(f"\nFinal record: {wins}W - {losses}L - {draws}D")
    print("Goodbye!")
