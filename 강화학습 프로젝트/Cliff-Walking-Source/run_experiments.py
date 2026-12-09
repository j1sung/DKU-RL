"""Run the 20 registered configurations using the active Python environment."""
import argparse
from pathlib import Path
import subprocess
import sys

from analyze import SEEDS

CONDITIONS = (
    ("q_original", "q", "original", 30_000),
    ("q_modified", "q", "modified", 30_000),
    ("dqn_original", "dqn", "original", 30_000),
    ("dqn_fast", "dqn", "original", 10_000),
)


def main(output):
    trainer = Path(__file__).with_name("train.py")
    subprocess.run([sys.executable, str(trainer), "--smoke"], check=True)
    output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for name, agent, reward, decay in CONDITIONS:
            print(f"{name} / seed={seed}", flush=True)
            subprocess.run([
                sys.executable, str(trainer), "--agent", agent, "--reward", reward,
                "--seed", str(seed), "--steps", "60000", "--decay-steps", str(decay),
                "--eval-every", "1000", "--output", str(output / f"{name}_{seed}.csv"),
            ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/reproduced"))
    main(parser.parse_args().output)
