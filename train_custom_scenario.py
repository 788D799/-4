from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_interface import load_scenario_json
from src.environment.hrc_env import HRCEnv
from src.models.dgg_dqn_policy import DGGDQNPolicy
from src.models.dqn_agent import Transition
from src.utils.action_mask import has_legal_action
from src.utils.config import load_config


def next_mask(env: HRCEnv) -> torch.Tensor:
    task = env.next_task()
    if task is None:
        return torch.ones(len(env.scenario.groups), dtype=torch.bool)
    mask = env.legal_mask(task)
    if not has_legal_action(mask):
        return torch.ones(len(env.scenario.groups), dtype=torch.bool)
    return torch.tensor(mask, dtype=torch.bool)


def run_episode(scenario, config, policy, train: bool) -> tuple[float, float | None]:
    env = HRCEnv(scenario, config)
    total_reward = 0.0
    losses = []
    for _ in range(max(100, len(scenario.tasks) * 5)):
        task = env.next_task()
        if task is None:
            next_t = env._next_event_time()
            if next_t is None:
                break
            env._finish_tasks_until(next_t)
            continue
        mask = env.legal_mask(task)
        if not has_legal_action(mask):
            next_t = env._next_event_time()
            if next_t is None:
                break
            env._finish_tasks_until(next_t)
            continue
        state = policy.encode(env.state(), env.scheduled)
        action = policy.agent.act(state, mask, greedy=not train)
        fixed = type("FixedPolicy", (), {"select_action": lambda *_args: action})()
        _, reward, done, _ = env.step(fixed)
        total_reward += reward
        if train:
            next_state = policy.encode(env.state(), env.scheduled)
            policy.agent.push(
                Transition(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    done=done,
                    mask=torch.tensor(mask, dtype=torch.bool),
                    next_mask=next_mask(env),
                )
            )
            loss = policy.agent.learn()
            if loss is not None:
                losses.append(loss)
        if done:
            break
    return total_reward, (sum(losses) / len(losses) if losses else None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal DGG-DQN training loop for custom JSON scenarios.")
    parser.add_argument("--scenario", default=str(ROOT / "examples" / "sample_scenario.json"))
    parser.add_argument("--config", default=str(ROOT / "config" / "default_config.json"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "examples" / "training_log.csv"))
    args = parser.parse_args()

    scenario = load_scenario_json(args.scenario)
    config = load_config(args.config)
    policy = DGGDQNPolicy(scenario, config, seed=42)
    rows = []
    for ep in range(1, args.episodes + 1):
        policy.set_scenario(scenario)
        policy.agent.update_epsilon(ep)
        reward, loss = run_episode(scenario, config, policy, train=True)
        rows.append({"episode": ep, "reward": reward, "loss": loss})
        print(rows[-1])

    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "reward", "loss"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
