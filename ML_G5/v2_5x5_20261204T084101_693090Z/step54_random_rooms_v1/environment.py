
import math
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque
from matplotlib.patches import Rectangle, Circle, Polygon

RANDOM_ROOM_SETTINGS = {
    "rows": 5,
    "cols": 5,
    "cabinets": 3,
    "max_actions": 100,
}

class RandomRoomFireEnv(SafeFireGridEnvV2):
    def __init__(
        self, rows=5, cols=5, cabinets=3, max_actions=100
    ):
        super().__init__()

        values = (rows, cols, cabinets, max_actions)
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, np.integer))
            for v in values
        ):
            raise ValueError(
                "Room dimensions and counts must be integers."
            )

        if (
            rows < 3 or cols < 3
            or not 0 <= cabinets <= rows*cols-3
            or max_actions <= 0
        ):
            raise ValueError(
                "Invalid dimensions, cabinet count or action limit."
            )

        self.rows, self.cols = int(rows), int(cols)
        self.size = max(self.rows, self.cols)
        self.max_steps = int(max_actions)
        self.cabinet_count = int(cabinets)
        self.max_distance = math.hypot(
            self.rows-1, self.cols-1
        )

        self.cells = tuple(
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
        )

        # Start inside a non-corner entrance cell.
        # Heading points into the room.
        self.entrances = tuple(
            [((r, 0), 0) for r in range(1, self.rows-1)]
            + [
                ((r, self.cols-1), 2)
                for r in range(1, self.rows-1)
            ]
            + [((0, c), 1) for c in range(1, self.cols-1)]
            + [
                ((self.rows-1, c), 3)
                for c in range(1, self.cols-1)
            ]
        )

    def _is_free(self, p):
        return (
            0 <= p[0] < self.rows
            and 0 <= p[1] < self.cols
            and p not in self.obstacles
        )

    def _connected_floor(self):
        # Reject disconnected furniture layouts.
        # No route is supplied to the learning agent.
        seen = {self.start}
        queue = deque([self.start])

        while queue:
            r, c = queue.popleft()
            for dr, dc in self.directions:
                p = (r+dr, c+dc)
                if self._is_free(p) and p not in seen:
                    seen.add(p)
                    queue.append(p)

        return len(seen) == (
            self.rows*self.cols - len(self.obstacles)
        )

    def scenario(self):
        return {
            "rows": self.rows,
            "cols": self.cols,
            "entrance": list(self.start),
            "initial_heading": self.initial_heading,
            "cabinets": [
                list(p) for p in sorted(self.obstacles)
            ],
            "fire": list(self.fire_position),
        }

    def _get_info(self):
        info = super()._get_info()
        info.update(
            environment_version="V3_random_room_v1",
            scenario=self.scenario()
        )
        return info

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError(
                "Use reset(seed=...) to reproduce a random scenario."
            )

        gym.Env.reset(self, seed=seed)

        for _ in range(500):
            index = int(
                self.np_random.integers(len(self.entrances))
            )
            self.start, self.initial_heading = (
                self.entrances[index]
            )

            dr, dc = self.directions[self.initial_heading]
            inside = (
                self.start[0]+dr, self.start[1]+dc
            )

            # Keep the entrance and first inward cell clear.
            candidates = [
                p for p in self.cells
                if p not in (self.start, inside)
            ]
            indices = self.np_random.choice(
                len(candidates),
                self.cabinet_count,
                replace=False
            )
            self.obstacles = frozenset(
                candidates[int(i)] for i in indices
            )

            if self._connected_floor():
                break
        else:
            raise RuntimeError(
                "Could not generate a connected room. "
                "Reduce cabinet count."
            )

        self.fire_positions = tuple(
            p for p in self.cells
            if p not in self.obstacles and p != self.start
        )
        fire_index = int(
            self.np_random.integers(len(self.fire_positions))
        )
        self.fire_position = self.fire_positions[fire_index]

        self.position = self.start
        self.heading = self.initial_heading
        self.fire_active = True
        self.fire_entry_attempt = False
        self.elapsed_steps = 0
        self.needs_reset = False

        info = self._get_info()
        info.update(
            collision=False,
            timeout=False,
            extinguished_now=False,
            failure_reason=None
        )
        return self._get_obs(), info


def random_room_check_route(env):
    # Full-map planner validates generated tasks ONLY.
    # This is not a trained controller.
    queue = deque([
        (env.position, env.heading, [])
    ])
    seen = {(env.position, env.heading)}

    while queue:
        p, h, path = queue.popleft()

        if sum(
            abs(a-b)
            for a, b in zip(p, env.fire_position)
        ) == 1:
            return path + [4]

        dr, dc = env.directions[h]
        forward = (p[0]+dr, p[1]+dc)
        choices = [
            (1, p, (h-1) % 4),
            (2, p, (h+1) % 4),
        ]

        if (
            env._is_free(forward)
            and forward != env.fire_position
        ):
            choices.append((0, forward, h))

        for action, position, heading in choices:
            state = (position, heading)
            if state not in seen:
                seen.add(state)
                queue.append((
                    position, heading, path+[action]
                ))

    raise ValueError("No valid extinguishing route.")


def draw_random_room(env, ax):
    for r, c in env.cells:
        ax.add_patch(Rectangle(
            (c, r), 1, 1,
            facecolor="#edf4f7",
            edgecolor="#c8d4df",
            linewidth=.8
        ))

    r, c = env.start
    ax.add_patch(Rectangle(
        (c, r), 1, 1, facecolor="#ccebdc"
    ))

    for r, c in env.obstacles:
        ax.add_patch(Rectangle(
            (c+.12, r+.12), .76, .76,
            facecolor="#8295ab",
            edgecolor="#526881",
            linewidth=1.5
        ))
        ax.plot(
            [c+.25, c+.75], [r+.5, r+.5],
            color="white", linewidth=2
        )

    r, c = env.fire_position
    ax.add_patch(Rectangle(
        (c, r), 1, 1,
        facecolor=(
            "#ffe1b7" if env.fire_active else "#cef0d8"
        )
    ))

    flame = np.array([
        [.5,.1], [.68,.4], [.72,.3], [.86,.65],
        [.72,.86], [.4,.9], [.17,.65],
        [.32,.3], [.32,.58]
    ])

    if env.fire_active:
        for scale, colour in [
            (1, "#f45117"), (.5, "#ffe34d")
        ]:
            points = (
                (flame-[.5,.65])*scale + [c+.5,r+.65]
            )
            ax.add_patch(Polygon(
                points, facecolor=colour
            ))
    else:
        ax.text(
            c+.5, r+.5, "OUT",
            ha="center", va="center",
            color="#15803d", weight="bold"
        )

    r, c = env.position
    ax.add_patch(Circle(
        (c+.5, r+.5), .27,
        facecolor="#2563eb",
        edgecolor="white", linewidth=2
    ))
    dr, dc = env.directions[env.heading]
    ax.arrow(
        c+.5, r+.5, dc*.42, dr*.42,
        head_width=.16,
        length_includes_head=True,
        color="#163d7c", linewidth=2
    )

    ax.set(
        xlim=(0, env.cols),
        ylim=(env.rows, 0),
        aspect="equal",
        xlabel="Column",
        ylabel="Row"
    )
    ax.set_xticks(
        np.arange(env.cols)+.5, range(env.cols)
    )
    ax.set_yticks(
        np.arange(env.rows)+.5, range(env.rows)
    )
