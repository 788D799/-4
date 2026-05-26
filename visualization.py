from __future__ import annotations

from pathlib import Path
from typing import List

from src.environment.entities import ScheduledTask


def write_gantt_svg(scheduled: List[ScheduledTask], path: str | Path, title: str = "Schedule Gantt Chart") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = sorted({x.group_id for x in scheduled})
    row_h = 28
    left = 120
    top = 48
    width = 1100
    max_t = max((x.finish for x in scheduled), default=1.0)
    height = top + row_h * len(groups) + 60
    scale = width / max_t
    colors = {False: "#4f81bd", True: "#c0504d"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{left + width + 80}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="26" font-family="Arial" font-size="18" font-weight="bold">{title}</text>',
    ]
    for idx, gid in enumerate(groups):
        y = top + idx * row_h
        lines.append(f'<text x="10" y="{y + 18}" font-family="Arial" font-size="12">Group {gid}</text>')
        lines.append(f'<line x1="{left}" y1="{y + 22}" x2="{left + width}" y2="{y + 22}" stroke="#ddd"/>')
    for item in scheduled:
        idx = groups.index(item.group_id)
        x = left + item.start * scale
        y = top + idx * row_h + 4
        w = max(2.0, (item.finish - item.start) * scale)
        color = colors[item.is_emergency]
        label = f"T{item.task_id}"
        lines.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="18" fill="{color}" opacity="0.88"/>')
        if w > 24:
            lines.append(f'<text x="{x + 3:.2f}" y="{y + 13}" font-family="Arial" font-size="10" fill="white">{label}</text>')
    for tick in range(0, int(max_t) + 1, max(1, int(max_t // 10) or 1)):
        x = left + tick * scale
        lines.append(f'<line x1="{x:.2f}" y1="{top - 4}" x2="{x:.2f}" y2="{height - 36}" stroke="#eee"/>')
        lines.append(f'<text x="{x:.2f}" y="{height - 16}" font-family="Arial" font-size="10">{tick}</text>')
    lines.append('<text x="10" y="24" font-family="Arial" font-size="11" fill="#4f81bd">Blue: regular</text>')
    lines.append('<text x="10" y="40" font-family="Arial" font-size="11" fill="#c0504d">Red: emergency</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
