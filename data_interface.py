from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from src.environment.entities import Group, Scenario, Task


def scenario_from_dict(payload: Dict[str, Any]) -> Scenario:
    """Build a Scenario from a plain JSON-compatible dictionary.

    This adapter is the public data boundary for the open-source core. Users can
    map any benchmark or industrial case into this schema without relying on the
    paper's private experiment scripts.
    """
    groups = [
        Group(
            group_id=int(item["group_id"]),
            worker_capability={k: int(v) for k, v in item["worker_capability"].items()},
            robot_capability={k: int(v) for k, v in item["robot_capability"].items()},
            server_id=int(item["server_id"]),
        )
        for item in payload["groups"]
    ]
    tasks = [
        Task(
            task_id=int(item["task_id"]),
            job_id=int(item.get("job_id", item["task_id"])),
            op_id=int(item.get("op_id", 0)),
            duration_by_group={int(k): float(v) for k, v in item["duration_by_group"].items()},
            requirements={k: int(v) for k, v in item["requirements"].items()},
            deadline=float(item["deadline"]),
            release_time=float(item.get("release_time", 0.0)),
            is_emergency=bool(item.get("is_emergency", False)),
            predecessors=[int(x) for x in item.get("predecessors", [])],
            base_compute=float(item.get("base_compute", 20.0)),
            arrival_time=float(item.get("arrival_time", item.get("release_time", 0.0))),
            expected_robot_time=(
                None if item.get("expected_robot_time") is None else float(item["expected_robot_time"])
            ),
        )
        for item in payload["tasks"]
    ]
    scenario = Scenario(
        name=str(payload.get("name", "custom_scenario")),
        groups=groups,
        tasks=tasks,
        n_servers=int(payload["n_servers"]),
        makespan_limit=float(payload.get("makespan_limit", 900.0)),
    )
    scenario.build_feasibility_cache()
    return scenario


def load_scenario_json(path: str | Path) -> Scenario:
    with Path(path).open("r", encoding="utf-8") as f:
        return scenario_from_dict(json.load(f))


def save_scenario_template(path: str | Path) -> None:
    """Write a minimal scenario template for users who need the schema."""
    template = {
        "name": "custom_scenario",
        "n_servers": 1,
        "makespan_limit": 300.0,
        "groups": [
            {
                "group_id": 0,
                "server_id": 0,
                "worker_capability": {"dexterity": 4, "precision": 2, "payload": 2, "workspace": 2},
                "robot_capability": {"dexterity": 2, "precision": 4, "payload": 4, "workspace": 4},
            }
        ],
        "tasks": [
            {
                "task_id": 0,
                "job_id": 0,
                "op_id": 0,
                "duration_by_group": {"0": 12.0},
                "requirements": {"dexterity": 2, "precision": 2, "payload": 1, "workspace": 1},
                "deadline": 40.0,
                "predecessors": [],
                "base_compute": 20.0,
            }
        ],
    }
    Path(path).write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
