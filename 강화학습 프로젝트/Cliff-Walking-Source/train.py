"""Train and evaluate Q-learning or DQN on Gymnasium Cliff Walking."""
import argparse
import csv
from copy import deepcopy
from collections import deque
from pathlib import Path
import random
import time

import gymnasium as gym
import numpy as np

STATES = 48
ACTIONS = 4
GAMMA = 0.99


def make_env():
    return gym.make("CliffWalking-v1", max_episode_steps=200)


def greedy(values, rng):
    return int(rng.choice(np.flatnonzero(values == values.max())))


class QLearning:
    def __init__(self):
        self.table = np.zeros((STATES, ACTIONS))

    def values(self, state):
        return self.table[state]

    def update(self, state, action, reward, next_state, terminated, step):
        target = reward if terminated else reward + GAMMA * self.table[next_state].max()
        self.table[state, action] += 0.1 * (target - self.table[state, action])


class DQN:
    def __init__(self, seed):
        import torch
        from torch import nn

        self.torch = torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.identity = torch.eye(STATES)
        self.online = nn.Sequential(
            nn.Linear(STATES, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, ACTIONS),
        )
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.001)
        self.loss = nn.SmoothL1Loss()
        self.memory = deque(maxlen=10_000)
        self.rng = random.Random(seed)

    def values(self, state):
        with self.torch.no_grad():
            return self.online(self.identity[state]).numpy()

    def update(self, state, action, reward, next_state, terminated, step):
        self.memory.append((state, action, reward, next_state, terminated))
        if len(self.memory) < 256 or step % 4:
            return
        torch = self.torch
        states, actions, rewards, following, ended = zip(*self.rng.sample(list(self.memory), 32))
        prediction = self.online(self.identity[list(states)])
        chosen = prediction.gather(1, torch.tensor(actions).unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best_next = self.target(self.identity[list(following)]).max(dim=1).values
            target = torch.tensor(rewards, dtype=torch.float32)
            target = target + GAMMA * best_next * (1 - torch.tensor(ended, dtype=torch.float32))
        self.optimizer.zero_grad()
        self.loss(chosen, target).backward()
        self.optimizer.step()
        if step % 200 == 0:
            self.target.load_state_dict(self.online.state_dict())


def evaluate(env, agent, episodes=10):
    rng = np.random.default_rng(2026)
    totals = np.zeros(4)
    first_path = []
    for episode in range(episodes):
        state, _ = env.reset(seed=20_000 + episode)
        path = [int(state)]
        score = falls = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = greedy(agent.values(state), rng)
            state, reward, terminated, truncated, _ = env.step(action)
            path.append(int(state))
            score += reward
            falls += reward == -100
        totals += [score, int(terminated), len(path) - 1, falls]
        if episode == 0:
            first_path = path
    return [*(totals / episodes), " ".join(map(str, first_path))]


def train(args):
    rng = np.random.default_rng(args.seed)
    agent = QLearning() if args.agent == "q" else DQN(args.seed)
    env, eval_env = make_env(), make_env()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    condition = f"{args.agent}_{args.reward}"
    episode, training_falls, episode_falls, episode_score = 0, 0, 0, 0
    episode_length = 0
    elapsed = 0.0
    state, _ = env.reset(seed=args.seed)

    with path.open("w", encoding="utf-8", newline="") as file, (
        path.with_name(path.stem + "_episodes.csv")
    ).open("w", encoding="utf-8", newline="") as episode_file:
        writer, episode_writer = csv.writer(file), csv.writer(episode_file)
        writer.writerow(["condition", "seed", "step", "episode", "train_seconds",
                         "train_falls", "original_return", "success_rate",
                         "episode_length", "falls", "first_path"])
        episode_writer.writerow(["step", "episode", "epsilon", "original_return",
                                 "length", "falls", "success"])
        interval_start = time.perf_counter()
        for step in range(1, args.steps + 1):
            epsilon = max(0.05, 1.0 - 0.95 * (step - 1) / args.decay_steps)
            action = (int(rng.integers(ACTIONS)) if rng.random() < epsilon
                      else greedy(agent.values(state), rng))
            next_state, original, terminated, truncated, _ = env.step(action)
            fell = original == -100
            reward = -10 if fell and args.reward == "modified" else original
            training_falls += fell
            episode_falls += fell
            episode_score += original
            episode_length += 1
            agent.update(state, action, reward, next_state, terminated, step)
            state = next_state
            if terminated or truncated:
                episode += 1
                episode_writer.writerow([step, episode, epsilon, episode_score,
                                         episode_length, episode_falls, int(terminated)])
                episode_falls = episode_score = episode_length = 0
                state, _ = env.reset()
            if step % args.eval_every == 0 or step == args.steps:
                elapsed += time.perf_counter() - interval_start
                result = evaluate(eval_env, agent)
                writer.writerow([condition, args.seed, step, episode, round(elapsed, 3),
                                 training_falls, *result])
                file.flush()
                print(f"step={step} return={result[0]:.1f} success={result[1]:.0%} "
                      f"length={result[2]:.1f} falls={result[3]:.1f}", flush=True)
                interval_start = time.perf_counter()
    env.close()
    eval_env.close()


def smoke():
    env = make_env()
    start, _ = env.reset(seed=42)
    assert start == 36
    assert env.observation_space.n == STATES and env.action_space.n == ACTIONS
    state, reward, terminated, truncated, _ = env.step(1)
    assert (state, reward, terminated, truncated) == (36, -100, False, False)
    env.reset(seed=42)
    rewards = []
    for action in [0] + [1] * 11 + [2]:
        state, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
    assert (state, sum(rewards), terminated, truncated) == (47, -13, True, False)
    env.close()
    print(f"Gymnasium {gym.__version__} | cliff -> 36 / -100 | goal -> 47 / -13")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--agent", choices=["q", "dqn"], default="q")
    parser.add_argument("--reward", choices=["original", "modified"], default="original")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--decay-steps", type=int, default=10_000)
    parser.add_argument("--eval-every", type=int, default=1_000)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.smoke:
        smoke()
        return
    if min(args.steps, args.decay_steps, args.eval_every) < 1:
        parser.error("steps, decay-steps and eval-every must be positive")
    args.output = args.output or f"results/{args.agent}_{args.reward}_{args.seed}.csv"
    train(args)


if __name__ == "__main__":
    main()

