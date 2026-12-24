"""Draws the project's Gantt chart (report section 6.1, the planning slide) by course week.

    .venv/bin/python docs/build/gantt.py OUT.png

Weeks follow the course's 14-week plan in the weekly report: Review 1 after week 6, Review 2 after week 14."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

PHASES = {                      # phase: (colour, legend label)
    "plan": ("#5B7DB1", "Survey and design"),
    "build": ("#3C9D6B", "Building the modules"),
    "join": ("#2B8C9E", "Joining up and testing"),
    "write": ("#C98A2B", "Results and reporting"),
}

# (task, owner, first week, last week, phase)
TASKS = [
    ("Literature survey (8 papers)", "All", 1, 2, "plan"),
    ("State-of-the-art comparison", "All", 3, 3, "plan"),
    ("Title, objectives and scope", "All", 4, 4, "plan"),
    ("High- and low-level design, tools", "All", 5, 6, "plan"),
    ("Timetable recognition", "Shivam", 7, 9, "build"),
    ("E-mail understanding", "Karthik", 7, 9, "build"),
    ("Travel-time prediction", "Vaibhav", 7, 9, "build"),
    ("Weekly planner and demo", "Vaibhav", 10, 10, "join"),
    ("Testing on real data, fixes", "All", 11, 11, "join"),
    ("Results against baselines", "All", 12, 12, "write"),
    ("Final models and documentation", "All", 13, 13, "write"),
    ("Final report, plagiarism check", "All", 14, 14, "write"),
]
MILESTONES = [("Review 1", 6), ("Review 2", 14)]


def _times() -> None:
    """The report's font, which macOS keeps where matplotlib does not look."""
    from matplotlib import font_manager
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})


def draw(out: Path) -> Path:
    _times()
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
    n = len(TASKS)
    for i, (task, owner, first, last, phase) in enumerate(TASKS):
        y = n - 1 - i
        ax.barh(y, last - first + 1, left=first - 0.5, height=0.62, color=PHASES[phase][0], edgecolor="white")
        label = owner if owner != "All" else "team"
        ax.text(last + 0.62, y, label, va="center", ha="left", fontsize=9.5, color="#333333")
    for name, week in MILESTONES:
        ax.axvline(week + 0.5, color="#B03A2E", linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(week + 0.5, n - 0.25, name, ha="center", va="bottom", fontsize=10, color="#B03A2E", fontweight="bold")
    ax.set_yticks(range(n))
    ax.set_yticklabels([t[0] for t in reversed(TASKS)])
    ax.set_xticks(range(1, 15))
    ax.set_xticklabels([f"W{w}" for w in range(1, 15)])
    ax.set_xlim(0.4, 16.2)
    ax.set_ylim(-0.7, n + 0.35)
    ax.set_xlabel("Course week")
    ax.grid(axis="x", color="#E3E3E3", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=c, label=l) for c, l in PHASES.values()], loc="lower center",
              bbox_to_anchor=(0.45, -0.25), ncol=4, frameon=False, fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(draw(Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "assets" / "gantt.png")))
