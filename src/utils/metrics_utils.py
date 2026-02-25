"""Metrics tracking for training runs."""

import csv
import os


class MetricsTracker:
    """
    Pure in-memory recorder for training and evaluation metrics.

    Buffers rows and writes to CSV only on flush(), keeping I/O out of the
    hot training loop. Produces two files:
      - training.csv: per-eval-step episode, avg_loss, epsilon
      - eval.csv:     per-eval-step win/draw rates vs each opponent
    """

    _TRAIN_HEADER = ["episode", "avg_loss", "epsilon", "avg_turns_win", "avg_turns_loss"]
    _EVAL_HEADER = ["episode", "vs_random_wr", "vs_random_dr", "vs_heuristic_wr", "vs_heuristic_dr"]

    def __init__(self, run_dir: str):
        self._train_path = os.path.join(run_dir, "training.csv")
        self._eval_path = os.path.join(run_dir, "eval.csv")
        self._train_rows: list[tuple] = []
        self._eval_rows: list[tuple] = []

    def record_episode(
        self,
        episode: int,
        avg_loss: float,
        epsilon: float,
        avg_turns_win: float,
        avg_turns_loss: float,
    ) -> None:
        self._train_rows.append((episode, avg_loss, epsilon, avg_turns_win, avg_turns_loss))

    def record_eval(
        self,
        episode: int,
        random_wr: float,
        random_dr: float,
        heuristic_wr: float,
        heuristic_dr: float,
    ) -> None:
        self._eval_rows.append((episode, random_wr, random_dr, heuristic_wr, heuristic_dr))

    def flush(self) -> None:
        """Write buffered rows to CSV files."""
        self._write_csv(self._train_path, self._TRAIN_HEADER, self._train_rows)
        self._write_csv(self._eval_path, self._EVAL_HEADER, self._eval_rows)

    @staticmethod
    def _write_csv(path: str, header: list[str], rows: list[tuple]) -> None:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
