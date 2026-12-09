"""Summarize the Cliff Walking experiments and regenerate the report figures."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = {
    "q_original": ("Q-learning / -100", "#16695e"),
    "q_modified": ("Q-learning / -10", "#b05c19"),
    "dqn_original": ("DQN / 30k decay", "#325ba8"),
    "dqn_fast": ("DQN / 10k decay", "#8b4d82"),
}
SEEDS = range(42, 47)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(root, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.45), layout="constrained")
    fall_fig, fall_ax = plt.subplots(figsize=(8.1, 3.4), layout="constrained")
    summary = {}
    rows_for_table = []
    for condition, (label, color) in CONDITIONS.items():
        runs = [read_csv(root / f"{condition}_{seed}.csv") for seed in SEEDS]
        assert all([int(row["step"]) for row in run] == list(range(1000, 60001, 1000))
                   for run in runs), f"Incomplete checkpoints: {condition}"
        assert all(all(int(row["seed"]) == seed for row in run)
                   for seed, run in zip(SEEDS, runs))
        fields = ("success_rate", "original_return", "episode_length", "falls", "train_falls", "train_seconds")
        metrics = {}
        for index in (19, 29, 59):
            metrics[str((index + 1) * 1000)] = {
                field: mean(float(run[index][field]) for run in runs) for field in fields
            }
        first = []
        first_training = []
        final_paths = []
        for seed, run in zip(SEEDS, runs):
            first_step = next((int(row["step"]) for row in run
                               if float(row["success_rate"]) == 1), None)
            training_rows = read_csv(root / f"{condition}_{seed}_episodes.csv")
            first_train = next((int(row["step"]) for row in training_rows if row["success"] == "1"), None)
            first.append(first_step)
            first_training.append(first_train)
            final_paths.append(list(map(int, run[-1]["first_path"].split())))
            rows_for_table.append([condition, seed, first_step, first_train, run[-1]["success_rate"],
                                   run[-1]["original_return"], run[-1]["train_falls"]])
        summary[condition] = {"metrics": metrics, "first": first,
                              "first_training": first_training, "paths": final_paths,
                              "stable_final": sum(float(run[-1]["success_rate"]) == 1 for run in runs)}
        steps = list(range(1000, 60001, 1000))
        for ax, field in zip(axes, ("success_rate", "original_return")):
            values = [[float(row[field]) for row in point] for point in zip(*runs)]
            centers = [mean(point) for point in values]
            spread = list(map(stdev, values))
            style = "--" if condition in ("q_modified", "dqn_fast") else "-"
            ax.plot(steps, centers, style, color=color, label=label, linewidth=1.8)
            if field == "success_rate" and condition in ("q_original", "dqn_original"):
                ax.fill_between(steps, [max(0, a-b) for a,b in zip(centers, spread)],
                                [min(1, a+b) for a,b in zip(centers, spread)], color=color, alpha=0.11)
        if condition.startswith("q_"):
            fall_ax.plot(steps, [mean(float(row["train_falls"]) for row in point) for point in zip(*runs)],
                         "--" if condition.endswith("modified") else "-", label=label, color=color, linewidth=2)
    axes[0].set(ylabel="Goal success (0 to 1)", ylim=(-0.03, 1.06))
    axes[1].set_ylabel("Evaluation return (original reward)")
    for ax in axes:
        ax.set_xlabel("Environment steps")
    axes[0].legend(fontsize=8, loc="lower right")
    fall_ax.set(xlabel="Environment steps", ylabel="Cumulative training falls (mean of 5 seeds)")
    fall_ax.legend()
    fig.savefig(output / "learning.png", dpi=160)
    fall_fig.savefig(output / "falls.png", dpi=160)
    plt.close("all")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output / "per_seed_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["condition", "seed", "first_full_eval_step", "first_training_goal_step",
                         "final_success_rate", "final_original_return", "final_train_falls"])
        writer.writerows(rows_for_table)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results/final"))
    parser.add_argument("--output", type=Path, default=Path("analysis"))
    args = parser.parse_args()
    summarize(args.results, args.output)
