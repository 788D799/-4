from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_interface import load_scenario_json
from src.environment.hrc_env import HRCEnv
from src.models.dgg_dqn_policy import DGGDQNPolicy
from src.utils.config import load_config
from src.utils.metrics import summarize_schedule


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the open-source DGG-DQN core on a JSON scenario.")
    parser.add_argument("--scenario", default=str(ROOT / "examples" / "sample_scenario.json"))
    parser.add_argument("--config", default=str(ROOT / "config" / "default_config.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    scenario = load_scenario_json(args.scenario)
    config = load_config(args.config)
    policy = DGGDQNPolicy(scenario, config, seed=args.seed)
    env = HRCEnv(scenario, config)
    scheduled = env.run(policy)
    metrics = summarize_schedule(scheduled, scenario.tasks)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    for item in scheduled:
        print(
            f"task={item.task_id} group={item.group_id} "
            f"start={item.start:.2f} finish={item.finish:.2f} emergency={item.is_emergency}"
        )


if __name__ == "__main__":
    main()
