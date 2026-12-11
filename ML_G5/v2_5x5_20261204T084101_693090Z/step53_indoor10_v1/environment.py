
import math
import numpy as np
from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Polygon, Patch

# Walls occupy blocked cells. Doorways are always open.
_walls10 = {(r, 4) for r in range(10) if r not in (2, 7)}
_walls10 |= {(4, c) for c in range(10) if c not in (1, 7)}

INDOOR10_CONFIG = {
    "layout_id": "indoor10_rooms_a_v1",
    "size": 10,
    "start": [9, 0],
    "walls": [list(p) for p in sorted(_walls10)],
    "cabinets": [[1, 1], [1, 7], [2, 8], [6, 2], [7, 7], [8, 6]],
    "doorways": [[2, 4], [7, 4], [4, 1], [4, 7]],
    "max_actions": 200,
}

class IndoorFireGridEnv10x10(SafeFireGridEnvV2):
    def __init__(self, config=None, fire_positions=None):
        super().__init__()

        self.layout = deepcopy(
            INDOOR10_CONFIG if config is None else config
        )
        self.size = int(self.layout["size"])
        if self.size != 10:
            raise ValueError("This environment expects a 10 x 10 map.")

        self.layout_id = self.layout["layout_id"]
        self.start = tuple(self.layout["start"])
        self.walls = frozenset(map(tuple, self.layout["walls"]))
        self.cabinets = frozenset(map(tuple, self.layout["cabinets"]))
        self.doorways = frozenset(map(tuple, self.layout["doorways"]))
        self.obstacles = self.walls | self.cabinets
        self.max_steps = int(self.layout["max_actions"])

        for p in [self.start, *self.obstacles, *self.doorways]:
            if len(p) != 2 or not all(
                isinstance(v, (int, np.integer)) and 0 <= v < self.size
                for v in p
            ):
                raise ValueError(
                    "All positions must be integer cells inside the map."
                )

        if (
            self.walls & self.cabinets
            or self.start in self.obstacles
            or self.doorways & self.obstacles
            or self.max_steps <= 0
        ):
            raise ValueError(
                "Overlapping furniture/walls/start/doorway or invalid limit."
            )

        self.max_distance = math.hypot(
            self.size - 1, self.size - 1
        )
        valid = tuple(
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in self.obstacles and (r, c) != self.start
        )
        self.fire_positions = (
            valid if fire_positions is None
            else tuple(sorted(set(map(tuple, fire_positions))))
        )
        if not self.fire_positions or any(
            p not in valid for p in self.fire_positions
        ):
            raise ValueError(
                "Fire must be on a free cell other than robot start."
            )

    def _get_info(self):
        info = super()._get_info()
        info.update(
            environment_version="V2_safe_fire_10x10",
            layout_id=self.layout_id
        )
        return info


def draw_indoor10(env, title="Indoor firefighting", trail=None):
    # Display actual environment state; no action selection here.
    fig, ax = plt.subplots(
        figsize=(8.5, 8.5), facecolor="#f4f7fb"
    )

    for r in range(env.size):
        for c in range(env.size):
            colour = (
                "#edf4f7" if (r < 4) == (c < 4) else "#f8f3e9"
            )
            ax.add_patch(Rectangle(
                (c, r), 1, 1,
                facecolor=colour, edgecolor="#d5dfe6", linewidth=.5
            ))

    for r, c in env.walls:
        ax.add_patch(Rectangle(
            (c, r), 1, 1,
            facecolor="#344559", edgecolor="#263549",
            linewidth=.8, zorder=3
        ))
        ax.plot(
            [c+.12, c+.88], [r+.2, r+.2],
            color="#617184", linewidth=2
        )

    for r, c in env.doorways:
        ax.add_patch(Rectangle(
            (c+.05, r+.05), .9, .9,
            facecolor="#d9eee5", edgecolor="#489c7d",
            linestyle="--", linewidth=1.2
        ))

    for r, c in env.cabinets:
        ax.add_patch(FancyBboxPatch(
            (c+.12, r+.12), .76, .76,
            boxstyle="round,pad=.01,rounding_size=.06",
            facecolor="#8a9aab", edgecolor="#63758a", zorder=3
        ))
        for y in (.38, .62):
            ax.plot(
                [c+.23, c+.77], [r+y]*2,
                color="#e7edf4", linewidth=2
            )

    if trail:
        ax.plot(
            [p[1]+.5 for p in trail],
            [p[0]+.5 for p in trail],
            color="#5088ef", linewidth=2, alpha=.65, zorder=4
        )

    fr, fc = env.fire_position
    ax.add_patch(Rectangle(
        (fc, fr), 1, 1,
        facecolor=(
            "#ffe0af" if env.fire_active else "#d1f1db"
        ),
        zorder=2
    ))

    if env.fire_active:
        flame = np.array([
            [.5,.1], [.68,.4], [.7,.3], [.86,.62], [.76,.83],
            [.5,.91], [.25,.8], [.16,.6], [.34,.32], [.34,.58]
        ])
        for scale, fill in [(1, "#f45117"), (.52, "#ffe34d")]:
            points = (
                (flame - [.5,.65])*scale + [fc+.5, fr+.65]
            )
            ax.add_patch(Polygon(
                points, facecolor=fill,
                edgecolor="#dc4916", zorder=5
            ))
    else:
        ax.text(
            fc+.5, fr+.5, "OUT",
            ha="center", va="center",
            color="#15803d", weight="bold", zorder=5
        )

    r, c = env.position
    ax.add_patch(Circle(
        (c+.5, r+.5), .29,
        facecolor="#2463eb", edgecolor="white",
        linewidth=2, zorder=6
    ))
    dr, dc = env.directions[env.heading]
    ax.arrow(
        c+.5, r+.5, dc*.43, dr*.43,
        head_width=.17, length_includes_head=True,
        color="#123873", linewidth=2, zorder=7
    )

    ax.add_patch(Rectangle(
        (0, 0), env.size, env.size,
        fill=False, edgecolor="#1e293b", linewidth=3, zorder=8
    ))
    ax.set(
        xlim=(-.1, 10.1), ylim=(10.1, -.1), aspect="equal",
        xlabel="Column (grid cells)",
        ylabel="Row (grid cells)", title=title
    )
    ax.set_xticks(np.arange(10)+.5, range(10))
    ax.set_yticks(np.arange(10)+.5, range(10))

    ax.legend(handles=[
        Patch(color="#2463eb", label="Robot + heading"),
        Patch(color="#f45117", label="Active fire"),
        Patch(color="#344559", label="Wall"),
        Patch(color="#8a9aab", label="Cabinet"),
        Patch(color="#d9eee5", label="Open doorway"),
    ], loc="upper center", bbox_to_anchor=(.5, -.08),
       ncol=3, fontsize=9)

    fig.tight_layout()
    return fig, ax
