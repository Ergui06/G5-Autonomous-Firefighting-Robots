
"""Advanced indoor firefighting environment.

Simplified, material-dependent heat exposure.
Not a real-world fire physics simulator.

The original frozen environment is not modified.
"""

from copy import deepcopy
from collections import Counter

import numpy as np

import g5_frozen_core as core


# Simplified experimental ignition thresholds.
# Units are simulation actions, not seconds.

IGNITION_THRESHOLDS = {
    "cardboard_boxes": 8,
    "wooden_desk": 12,
    "bookshelf": 12,
    "sofa": 15,
    "floor_covering": 20
}

FURNITURE_TYPES = (
    "wooden_desk",
    "bookshelf",
    "cardboard_boxes",
    "sofa",
    "metal_cabinet"
)

FAN_HEAT_THRESHOLD = 8

MAX_IGNITED_CELLS = 12

DIRECTIONS = (
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1)
)


class AdvancedFireEnv102B(core.DynamicFireEnv94):

    def __init__(
        self,
        progressive_fire=True,
        falling_objects=True,
        **settings
    ):

        super().__init__(**settings)

        self.progressive_fire = bool(
            progressive_fire
        )

        self.falling_objects = bool(
            falling_objects
        )

    def neighbors(self, cell):

        r, c = cell

        return tuple(
            (r + dr, c + dc)

            for dr, dc in DIRECTIONS

            if (
                0 <= r + dr < self.rows
                and
                0 <= c + dc < self.cols
            )
        )

    def reset(self, *, seed=None, options=None):

        obs, info = super().reset(
            seed=seed,
            options=options
        )

        # Preserve the original generated room.

        self.initial_scenario = deepcopy(
            self.scenario()
        )

        self.initial_obstacles = frozenset(
            self.obstacles
        )

        # The visual and material identity of each
        # furniture item is reproducible by room seed.

        self.furniture = {

            cell: FURNITURE_TYPES[
                int(self.np_random.integers(
                    len(FURNITURE_TYPES)
                ))
            ]

            for cell in sorted(
                self.initial_obstacles
            )
        }

        # Clear floor cells use an abstract
        # combustible floor-covering model.

        self.materials = {

            cell: self.furniture.get(
                cell,
                "floor_covering"
            )

            for cell in self.cells
        }

        # Place one ceiling fan near the ignition,
        # if a suitable floor cell exists.

        fan_candidates = [

            cell

            for cell in self.neighbors(
                self.ignition
            )

            if self._is_free(cell)

            and cell != self.start

            and cell != self.ignition
        ]

        fan_candidates = sorted(fan_candidates)

        self.fan_cell = (

            fan_candidates[
                int(self.np_random.integers(
                    len(fan_candidates)
                ))
            ]

            if fan_candidates
            else None
        )

        self.fan_heat = 0

        self.fan_collapsed = False

        self.dynamic_obstacles = set()

        self.heat = {}

        self.fire_age = {
            self.ignition: 0
        }

        self.extinguished_cells = set()

        self.events = []

        self.last_events = []

        self.last_extinguished = None

        self.last_blocked = False

        self.last_blocked_reason = None

        self.blocked_moves = 0

        self.invalid_extinguish = 0

        self.stop_actions = 0

        self.event(
            "initial_ignition",
            self.ignition
        )

        return self._get_obs(), self.advanced_info()

    def event(self, name, cell=None, **details):

        record = {
            "step": int(self.elapsed_steps),

            "type": str(name),

            "cell": (
                list(cell)
                if cell is not None
                else None
            ),

            **details
        }

        self.events.append(record)

        self.last_events.append(record)

    def advanced_info(self):

        info = self._get_info()

        info.update({

            "initial_scenario":
                deepcopy(self.initial_scenario),

            "environment_version":
                "AdvancedEmergency102B",

            "active_fires":
                len(self.fires),

            "total_ignited":
                len(self.ever_burned),

            "fires_extinguished":
                len(self.extinguished_cells),

            "dynamic_obstacles":
                [
                    list(p)
                    for p in sorted(
                        self.dynamic_obstacles
                    )
                ],

            "fan_collapsed":
                bool(self.fan_collapsed),

            "blocked_move":
                bool(self.last_blocked),

            "blocked_reason":
                self.last_blocked_reason,

            "extinguished_now":
                self.last_extinguished is not None,

            "extinguished_cell":
                (
                    list(self.last_extinguished)
                    if self.last_extinguished is not None
                    else None
                ),

            "events":
                deepcopy(self.last_events),

            "timeout":
                bool(
                    self.elapsed_steps >= self.max_steps
                    and self.fires
                )
        })

        return info

    def retarget_fire(self):

        self.fire_active = bool(self.fires)

        if self.fires:

            r, c = self.position

            targets = (
                self.fires - {self.position}
            )

            self.fire_position = min(

                targets or self.fires,

                key=lambda p: (
                    (p[0]-r)**2
                    + (p[1]-c)**2,

                    p
                )
            )

    def update_falling_objects(self, burning):

        if not self.falling_objects:
            return

        if self.fan_cell is None:
            return

        if self.fan_collapsed:
            return

        # A fan accumulates heat while exposed
        # to an active fire in or next to its cell.

        exposed = (

            self.fan_cell in burning

            or any(
                cell in burning

                for cell in self.neighbors(
                    self.fan_cell
                )
            )
        )

        if exposed:

            self.fan_heat += 1

        else:

            self.fan_heat = max(
                0,
                self.fan_heat - 1
            )

        if self.fan_heat < FAN_HEAT_THRESHOLD:
            return

        # Avoid introducing an undefined crushing
        # or robot-damage termination condition.
        # Delay collapse while the robot occupies
        # the candidate landing cell.

        if self.fan_cell == self.position:
            return

        if self.fan_cell in burning:
            return

        if self.fan_cell in self.ever_burned:
            return

        if not self._is_free(self.fan_cell):
            return

        self.dynamic_obstacles.add(
            self.fan_cell
        )

        self.obstacles = frozenset(

            set(self.initial_obstacles)

            | self.dynamic_obstacles
        )

        self.materials[
            self.fan_cell
        ] = "metal_debris"

        self.heat.pop(
            self.fan_cell,
            None
        )

        self.fan_collapsed = True

        self.event(
            "fan_collapse",
            self.fan_cell
        )

    def update_fire(self, burning):

        if not self.progressive_fire:
            return

        # Burning cells may expose adjacent cells.
        # New fires do not spread again during
        # the same action.

        exposed = {

            target

            for source in burning

            for target in self.neighbors(source)

            if target not in self.ever_burned

            and target not in self.dynamic_obstacles

            and self.materials.get(target)
                in IGNITION_THRESHOLDS
        }

        # Unexposed material gradually loses its
        # accumulated abstract heat.

        for cell in list(self.heat):

            if cell not in exposed:

                self.heat[cell] = max(
                    0,
                    self.heat[cell] - 1
                )

                if self.heat[cell] == 0:

                    del self.heat[cell]

        ready = []

        for cell in sorted(exposed):

            self.heat[cell] = (
                self.heat.get(cell, 0) + 1
            )

            material = self.materials[cell]

            threshold = (
                IGNITION_THRESHOLDS[material]
            )

            if self.heat[cell] >= threshold:

                ready.append(cell)

        # Bound total ignition over the entire
        # episode, not just currently active fires.

        available = max(

            0,

            MAX_IGNITED_CELLS
            - len(self.ever_burned)
        )

        # Deterministic prioritization:
        # highest normalized heat exposure first.

        ready.sort(

            key=lambda p: (

                -self.heat[p]
                / IGNITION_THRESHOLDS[
                    self.materials[p]
                ],

                p
            )
        )

        for cell in ready[:available]:

            self.fires.add(cell)

            self.new_fires.add(cell)

            self.ever_burned.add(cell)

            self.fire_age[cell] = 0

            self.heat.pop(cell, None)

            self.event(

                "fire_spread",

                cell,

                material=self.materials[cell]
            )

    def step(self, action):

        if (
            self.needs_reset
            or not self.action_space.contains(action)
        ):

            raise ValueError(
                "Reset the environment or choose "
                "a valid action."
            )

        action = int(action)

        previous_distance = self._distance(
            self.position
        )

        self.last_events = []

        self.new_fires.clear()

        self.last_extinguished = None

        self.last_blocked = False

        self.last_blocked_reason = None

        self.elapsed_steps += 1

        # ------------------------------------------------
        # Original robot action semantics
        # ------------------------------------------------

        if action in (0, 5):

            dr, dc = self.directions[
                self.heading
            ]

            delta = 1 if action == 0 else -1

            r, c = self.position

            target = (

                r + delta*dr,

                c + delta*dc
            )

            self.backward_attempts += int(
                action == 5
            )

            if (

                self._is_free(target)

                and target not in self.fires
            ):

                self.position = target

                self.backward_moves += int(
                    action == 5
                )

            else:

                self.last_blocked = True

                self.blocked_moves += 1

                if target in self.dynamic_obstacles:

                    self.last_blocked_reason = (
                        "fallen_object"
                    )

                elif target in self.fires:

                    self.last_blocked_reason = (
                        "fire"
                    )

                elif target in self.obstacles:

                    self.last_blocked_reason = (
                        "furniture"
                    )

                else:

                    self.last_blocked_reason = (
                        "wall"
                    )

        elif action == 1:

            self.heading = (
                self.heading - 1
            ) % 4

        elif action == 2:

            self.heading = (
                self.heading + 1
            ) % 4

        elif action == 3:

            self.stop_actions += 1

        elif action == 4:

            if self._can_extinguish():

                target = self.fire_position

                self.fires.remove(target)

                self.extinguished_cells.add(
                    target
                )

                self.fire_age.pop(
                    target,
                    None
                )

                self.last_extinguished = target

                self.event(
                    "extinguish",
                    target
                )

            else:

                self.invalid_extinguish += 1

        # Preserve original distance shaping,
        # measured before retargeting.

        reward = (

            previous_distance
            - self._distance(self.position)

        ) / self.max_distance

        # ------------------------------------------------
        # Dynamic emergency events
        # ------------------------------------------------

        burning = set(self.fires)

        for cell in burning:

            self.fire_age[cell] = (
                self.fire_age.get(cell, 0) + 1
            )

        # Extinguishing the final fire prevents
        # any further fire-driven event this action.

        if burning:

            self.update_falling_objects(
                burning
            )

            self.update_fire(
                burning
            )

        self.retarget_fire()

        # ------------------------------------------------
        # Original success and timeout semantics
        # ------------------------------------------------

        success = not self.fires

        timeout = (

            self.elapsed_steps >= self.max_steps

            and not success
        )

        self.needs_reset = bool(
            success or timeout
        )

        reward += (

            self.success_reward * success

            - self.time_cost
        )

        if (

            action == 4

            and self.last_extinguished is None
        ):

            reward -= self.ineffective_cost

        if success:

            self.event("mission_success")

        elif timeout:

            self.event("mission_timeout")

        assert len(self.ever_burned) <= (
            MAX_IGNITED_CELLS
        )

        assert not (

            self.fires
            & self.extinguished_cells
        )

        assert self.position not in (
            self.obstacles
        )

        assert not (

            self.fires
            & self.dynamic_obstacles
        )

        obs = self._get_obs()

        return (

            obs,

            float(reward),

            bool(success),

            bool(timeout),

            self.advanced_info()
        )

    def visual_state(self):

        # Public state for the future 3D interface.
        # This full map is NOT supplied to the policy.

        return {

            "rows": int(self.rows),

            "cols": int(self.cols),

            "robot":
                list(self.position),

            "heading":
                int(self.heading),

            "entrance":
                list(self.start),

            "step":
                int(self.elapsed_steps),

            "max_steps":
                int(self.max_steps),

            "furniture": [

                {
                    "cell": list(cell),
                    "type": material
                }

                for cell, material

                in sorted(
                    self.furniture.items()
                )
            ],

            "fires": [

                {
                    "cell": list(cell),

                    "age":
                        int(
                            self.fire_age[cell]
                        ),

                    # Visual intensity only.
                    "intensity":
                        min(
                            1.0,

                            0.25
                            + self.fire_age[cell]/20
                        )
                }

                for cell in sorted(self.fires)
            ],

            "burned": [

                list(cell)

                for cell in sorted(
                    self.ever_burned
                )
            ],

            "extinguished": [

                list(cell)

                for cell in sorted(
                    self.extinguished_cells
                )
            ],

            "fan": {

                "cell": (
                    list(self.fan_cell)

                    if self.fan_cell is not None
                    else None
                ),

                "heat":
                    int(self.fan_heat),

                "collapsed":
                    bool(self.fan_collapsed)
            },

            "dynamic_obstacles": [

                list(cell)

                for cell in sorted(
                    self.dynamic_obstacles
                )
            ],

            "events":
                deepcopy(self.last_events)
        }


def make_advanced_env(
    dimensions=25,
    progressive_fire=True,
    falling_objects=True,
    **overrides
):

    assert dimensions in (7, 14, 25)

    settings = deepcopy(
        core.MANIFEST["environment"]
    )

    settings.update(overrides)

    env = AdvancedFireEnv102B(

        progressive_fire=progressive_fire,

        falling_objects=falling_objects,

        **settings
    )

    # Keep the exact original observation wrappers.
    # The original 25-step timer is now an
    # outdated expectation, not actual fire timing.

    if dimensions in (14, 25):

        env = core.FireTimeEnv98B(env)

    if dimensions == 25:

        env = core.MemoryEnv98C(env)

    return env
