
"""G5 frozen firefighting simulation core.

Environment and observation classes extracted from
the original research notebook.

This module is for inference and evaluation.
No training runs automatically when imported.
"""

import json
import math
import hashlib

from pathlib import Path
from copy import deepcopy
from collections import Counter, deque
from types import FunctionType

import numpy as np
import gymnasium as gym
import torch

from stable_baselines3 import DQN, PPO
from sb3_contrib import QRDQN

PACKAGE_ROOT = Path(__file__).resolve().parent

with open(PACKAGE_ROOT / "manifest.json",
          encoding="utf-8") as file:
    MANIFEST = json.load(file)

MODEL_MAP = {
    item["controller"]: item
    for item in MANIFEST["models"]
}

MODEL_CLASSES = {
    "DQN": DQN,
    "QR-DQN": QRDQN,
    "PPO": PPO
}

# Models are loaded lazily.
models99B = {}


GRID_SIZE = 3
GRID_START = (2, 0)
GRID_FIRE = (0, 2)
GRID_OBSTACLES = {(1, 1)}
GRID_DIRECTIONS = ((0, 1), (1, 0), (0, -1), (-1, 0))
GRID_HEADING_NAMES = ('Right', 'Down', 'Left', 'Up')
GRID_ACTION_NAMES = ('forward', 'turn_left', 'turn_right', 'stop', 'extinguish')
GRID_MAX_STEPS = 100
GRID_SUCCESS_REWARD = 1.0
GRID_COLLISION_COST = 1.0
GRID_TIME_COST = 1.0 / GRID_MAX_STEPS
GRID_INEFFECTIVE_COST = GRID_TIME_COST
SETTINGS96B = {'rows': 10, 'cols': 30, 'cabinets': 36, 'max_actions': 600}
VISIT_CAP98C = 10
guard_cfg94 = {'name': 'loop+stop', 'repeat_limit': 2, 'replace_stop': True, 'veto_unsafe': True}
DIRS94 = ((0, 1), (1, 0), (0, -1), (-1, 0))
RANGE_SCALE94 = 29.5
MAX_DIST94 = 30.364452901377952

class RandomFireGridEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, fire_positions=None):
        super().__init__()
        self.render_mode = None
        self.size = int(GRID_SIZE)
        self.start = tuple(GRID_START)
        self.obstacles = frozenset(GRID_OBSTACLES)
        self.directions = tuple(GRID_DIRECTIONS)
        self.action_names = tuple(GRID_ACTION_NAMES)
        self.max_steps = int(GRID_MAX_STEPS)
        valid_fires = [(r, c) for r in range(self.size) for c in range(self.size) if (r, c) not in self.obstacles and (r, c) != self.start]
        self.fire_positions = tuple(valid_fires) if fire_positions is None else tuple(sorted(set((tuple(p) for p in fire_positions))))
        if not self.fire_positions or any((p not in valid_fires for p in self.fire_positions)):
            raise ValueError('Fire positions must be free cells, excluding start.')
        self.success_reward = float(GRID_SUCCESS_REWARD)
        self.collision_cost = float(GRID_COLLISION_COST)
        self.time_cost = float(GRID_TIME_COST)
        self.ineffective_cost = float(GRID_INEFFECTIVE_COST)
        self.max_distance = math.hypot(self.size - 1, self.size - 1)
        self.observation_space = gym.spaces.Box(low=np.array([0, 0, 0, 0, 0, -1, 0], dtype=np.float32), high=np.ones(7, dtype=np.float32), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(len(self.action_names))
        self.needs_reset = True

    def _is_free(self, position):
        r, c = position
        return 0 <= r < self.size and 0 <= c < self.size and (position not in self.obstacles)

    def _distance(self, position):
        return math.hypot(position[0] - self.fire_position[0], position[1] - self.fire_position[1])

    def _can_extinguish(self):
        return self.fire_active and sum((abs(a - b) for a, b in zip(self.position, self.fire_position))) <= 1

    def _get_obs(self):
        row, col = self.position
        ranges = []
        for offset in range(4):
            dr, dc = self.directions[(self.heading + offset) % 4]
            probe = (row + dr, col + dc)
            distance = 0.5
            while self._is_free(probe):
                distance += 1.0
                probe = (probe[0] + dr, probe[1] + dc)
            ranges.append(distance)
        dx = self.fire_position[1] - col
        dy = row - self.fire_position[0]
        distance = math.hypot(dx, dy)
        angle = 0.0 if distance == 0 else (math.degrees(math.atan2(dy, dx)) + self.heading * 90 + 180) % 360 - 180
        raw = np.array(ranges + [distance, angle, float(self.fire_active)], dtype=np.float32)
        scales = np.array([self.size - 0.5] * 4 + [self.max_distance, 180.0, 1.0], dtype=np.float32)
        return (raw / scales).astype(np.float32)

    def _get_info(self):
        return {'position': self.position, 'heading': GRID_HEADING_NAMES[self.heading], 'fire_position': self.fire_position, 'fire_active': self.fire_active, 'can_extinguish': bool(self._can_extinguish()), 'steps': self.elapsed_steps, 'is_success': not self.fire_active}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        requested_fire = (options or {}).get('fire_position')
        if requested_fire is None:
            index = int(self.np_random.integers(len(self.fire_positions)))
            self.fire_position = self.fire_positions[index]
        else:
            requested_fire = tuple(requested_fire)
            if requested_fire not in self.fire_positions:
                raise ValueError('Requested fire position is not allowed.')
            self.fire_position = requested_fire
        self.position = self.start
        self.heading = 0
        self.fire_active = True
        self.elapsed_steps = 0
        self.needs_reset = False
        return (self._get_obs(), self._get_info())

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError('Call reset() before starting a new episode.')
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action: {action}')
        action = int(action)
        previous_distance = self._distance(self.position)
        collision = False
        extinguished_now = False
        if action == 0:
            dr, dc = self.directions[self.heading]
            candidate = (self.position[0] + dr, self.position[1] + dc)
            if self._is_free(candidate):
                self.position = candidate
            else:
                collision = True
        elif action == 1:
            self.heading = (self.heading - 1) % 4
        elif action == 2:
            self.heading = (self.heading + 1) % 4
        elif action == 4 and self._can_extinguish():
            self.fire_active = False
            extinguished_now = True
        self.elapsed_steps += 1
        reward = (previous_distance - self._distance(self.position)) / self.max_distance + self.success_reward * float(extinguished_now) - self.collision_cost * float(collision) - self.time_cost
        if action == 4 and (not extinguished_now):
            reward -= self.ineffective_cost
        terminated = bool(collision or extinguished_now)
        truncated = bool(self.elapsed_steps >= self.max_steps and (not terminated))
        self.needs_reset = terminated or truncated
        info = self._get_info()
        info.update({'collision': collision, 'extinguished_now': extinguished_now, 'timeout': truncated})
        return (self._get_obs(), float(reward), terminated, truncated, info)

class SafeFireGridEnvV2(RandomFireGridEnv):

    def __init__(self, fire_positions=None):
        super().__init__(fire_positions=fire_positions)
        self.fire_entry_cost = self.collision_cost
        self.fire_entry_attempt = False

    def _can_extinguish(self):
        distance = sum((abs(a - b) for a, b in zip(self.position, self.fire_position)))
        return bool(self.fire_active and distance == 1)

    def _get_info(self):
        info = super()._get_info()
        info.update({'environment_version': 'V2_safe_fire', 'fire_entry_attempt': bool(self.fire_entry_attempt), 'entered_active_fire': bool(self.fire_active and self.position == self.fire_position)})
        return info

    def reset(self, *, seed=None, options=None):
        self.fire_entry_attempt = False
        obs, info = super().reset(seed=seed, options=options)
        info.update({'collision': False, 'timeout': False, 'extinguished_now': False, 'failure_reason': None})
        return (obs, info)

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError('Call reset() before starting a new episode.')
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action: {action}')
        action = int(action)
        self.fire_entry_attempt = False
        if action == 0:
            dr, dc = self.directions[self.heading]
            candidate = (self.position[0] + dr, self.position[1] + dc)
            if self.fire_active and candidate == self.fire_position:
                self.fire_entry_attempt = True
                obs, reward, _, _, info = super().step(3)
                reward -= self.fire_entry_cost
                self.needs_reset = True
                info.update({'fire_entry_attempt': True, 'collision': False, 'timeout': False, 'failure_reason': 'fire_entry_attempt'})
                return (obs, float(reward), True, False, info)
        obs, reward, terminated, truncated, info = super().step(action)
        info['failure_reason'] = 'collision' if info['collision'] else 'timeout' if truncated else None
        return (obs, reward, terminated, truncated, info)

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

class RandomRoomBackwardEnv(RandomRoomFireEnv):
    def __init__(self, **settings):
        super().__init__(**settings)
        assert len(self.action_names) == 5
        self.action_names = tuple(self.action_names) + ("backward",)
        self.action_space = gym.spaces.Discrete(6)
        self.backward_attempts = self.backward_moves = 0

    def _get_info(self):
        info = super()._get_info()
        info.update(
            environment_version="V3_backward_pilot_v1",
            action_count=6,
            backward_attempts=self.backward_attempts,
            backward_moves=self.backward_moves
        )
        return info

    def reset(self, *, seed=None, options=None):
        self.backward_attempts = self.backward_moves = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError(
                "Call reset() before starting a new episode."
            )
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        # Original actions 0-4 retain their existing behaviour.
        if int(action) != 5:
            return super().step(action)

        # Move opposite to heading, without changing heading.
        previous_distance = self._distance(self.position)
        dr, dc = self.directions[self.heading]
        candidate = (
            self.position[0]-dr,
            self.position[1]-dc
        )

        collision = not self._is_free(candidate)
        self.fire_entry_attempt = bool(
            self.fire_active and candidate == self.fire_position
        )
        self.backward_attempts += 1

        if not collision and not self.fire_entry_attempt:
            self.position = candidate
            self.backward_moves += 1

        self.elapsed_steps += 1
        reward = (
            (previous_distance-self._distance(self.position))
            / self.max_distance
            - self.time_cost
            - self.collision_cost*float(collision)
            - self.fire_entry_cost*float(self.fire_entry_attempt)
        )

        terminated = bool(collision or self.fire_entry_attempt)
        truncated = bool(
            self.elapsed_steps >= self.max_steps
            and not terminated
        )
        self.needs_reset = terminated or truncated

        info = self._get_info()
        info.update(
            collision=bool(collision),
            timeout=truncated,
            extinguished_now=False,
            failure_reason=(
                "fire_entry_attempt"
                if self.fire_entry_attempt
                else "collision" if collision
                else "timeout" if truncated
                else None
            )
        )
        return (
            self._get_obs(), float(reward),
            terminated, truncated, info
        )

class DynamicFireEnv94(RandomRoomBackwardEnv):

    def reset(self, *, seed=None, options=None):

        observation, info = super().reset(
            seed=seed,
            options=options
        )

        self.ignition = self.fire_position
        self.fires = {self.ignition}
        self.ever_burned = set(self.fires)
        self.new_fires = set()

        return observation, info

    def step(self, action):

        if (
            self.needs_reset
            or not self.action_space.contains(action)
        ):
            raise ValueError(
                "Reset the room or choose a valid action."
            )

        action = int(action)

        previous_distance = self._distance(
            self.position
        )

        extinguished = False
        self.new_fires.clear()

        # Forward or backward
        if action in (0, 5):

            dr, dc = self.directions[self.heading]
            delta = 1 if action == 0 else -1
            r, c = self.position

            target = (
                r + delta * dr,
                c + delta * dc
            )

            self.backward_attempts += int(action == 5)

            if (
                self._is_free(target)
                and target not in self.fires
            ):
                self.position = target
                self.backward_moves += int(action == 5)

        # Turn left
        elif action == 1:
            self.heading = (self.heading - 1) % 4

        # Turn right
        elif action == 2:
            self.heading = (self.heading + 1) % 4

        # Extinguish
        elif action == 4 and self._can_extinguish():

            self.fires.remove(self.fire_position)
            extinguished = True

        # Preserve original Step 91 reward
        reward = (
            previous_distance
            - self._distance(self.position)
        ) / self.max_distance

        self.elapsed_steps += 1

        # Simultaneous spread at action 25 only
        if (
            self.elapsed_steps == 25
            and self.ignition in self.fires
        ):

            r, c = self.ignition

            neighbors = (
                (r - 1, c),
                (r + 1, c),
                (r, c - 1),
                (r, c + 1)
            )

            self.new_fires = {
                cell for cell in neighbors
                if self._is_free(cell)
            }

            self.fires.update(self.new_fires)
            self.ever_burned.update(self.new_fires)

        self.fire_active = bool(self.fires)

        # Retarget the nearest remaining fire
        if self.fires:

            r, c = self.position
            targets = self.fires - {self.position}

            self.fire_position = min(
                targets or self.fires,
                key=lambda p: (
                    (p[0] - r)**2
                    + (p[1] - c)**2,
                    p
                )
            )

        success = not self.fire_active

        timeout = (
            self.elapsed_steps >= self.max_steps
            and not success
        )

        self.needs_reset = success or timeout

        reward += (
            self.success_reward * success
            - self.time_cost
        )

        if action == 4 and not extinguished:
            reward -= self.ineffective_cost

        info = self._get_info()

        info.update(
            timeout=timeout,
            extinguished_now=extinguished
        )

        return (
            self._get_obs(),
            float(reward),
            success,
            timeout,
            info
        )

class FireTimeEnv98B(gym.ObservationWrapper):

    """
    Original 7D observation + 7 additional features.

    Thermal information is restricted to:
    - four adjacent cells
    - robot's current cell

    Time information comes from the action counter.

    No full obstacle map, full fire map, or
    global route planning is supplied to the model.
    """

    def __init__(self, env):

        super().__init__(env)

        assert env.observation_space.shape == (7,)

        low = np.concatenate([
            env.observation_space.low,
            np.zeros(7, dtype=np.float32)
        ])

        high = np.concatenate([
            env.observation_space.high,
            np.ones(7, dtype=np.float32)
        ])

        self.observation_space = gym.spaces.Box(
            low=low.astype(np.float32),
            high=high.astype(np.float32),
            dtype=np.float32
        )

    def observation(self, obs):

        base = self.unwrapped

        r, c = base.position
        heading = int(base.heading)

        thermal = []

        # Relative directions:
        # front, right, back, left.
        for offset in range(4):

            direction = (heading + offset) % 4

            dr, dc = base.directions[direction]

            target = (r + dr, c + dc)

            thermal.append(
                float(target in base.fires)
            )

        # Fire directly under the robot.
        thermal.append(
            float(base.position in base.fires)
        )

        remaining_budget = np.clip(
            (base.max_steps - base.elapsed_steps)
            / base.max_steps,
            0.0, 1.0
        )

        until_spread = np.clip(
            (25 - base.elapsed_steps) / 25,
            0.0, 1.0
        )

        extra = np.asarray(
            thermal + [
                remaining_budget,
                until_spread
            ],
            dtype=np.float32
        )

        combined = np.concatenate([
            np.asarray(obs, dtype=np.float32),
            extra
        ]).astype(np.float32)

        assert self.observation_space.contains(
            combined
        )

        return combined

class MemoryEnv98C(gym.Wrapper):

    def __init__(self, env):

        super().__init__(env)

        assert env.observation_space.shape == (14,)

        self.visits = Counter()
        self.previous_action = None

        self.observation_space = gym.spaces.Box(
            low=np.concatenate([
                env.observation_space.low,
                np.zeros(11, dtype=np.float32)
            ]).astype(np.float32),

            high=np.concatenate([
                env.observation_space.high,
                np.ones(11, dtype=np.float32)
            ]).astype(np.float32),

            dtype=np.float32
        )

    def augment(self, obs):

        base = self.unwrapped

        r, c = base.position
        heading = int(base.heading)

        cells = [(r, c)]

        # Relative directions:
        # front, right, back, left.
        for offset in range(4):

            direction = (heading + offset) % 4

            dr, dc = base.directions[direction]

            cells.append(
                (r + dr, c + dc)
            )

        counts = np.asarray([
            min(
                self.visits.get(cell, 0),
                VISIT_CAP98C
            ) / VISIT_CAP98C

            for cell in cells
        ], dtype=np.float32)

        previous = np.zeros(
            6, dtype=np.float32
        )

        if self.previous_action is not None:

            previous[self.previous_action] = 1.0

        combined = np.concatenate([
            np.asarray(obs, dtype=np.float32),
            counts,
            previous
        ]).astype(np.float32)

        assert self.observation_space.contains(
            combined
        )

        return combined

    def reset(self, *, seed=None, options=None):

        obs, info = self.env.reset(
            seed=seed,
            options=options
        )

        self.visits.clear()

        self.previous_action = None

        self.visits[
            tuple(self.unwrapped.position)
        ] = 1

        return self.augment(obs), info

    def step(self, action):

        action = int(action)

        obs, reward, term, trunc, info = (
            self.env.step(action)
        )

        self.previous_action = action

        # Count occupancy after each action,
        # including stop, turn and blocked movement.
        self.visits[
            tuple(self.unwrapped.position)
        ] += 1

        return (
            self.augment(obs),
            reward,
            term,
            trunc,
            info
        )

def read_sensors94(env, obs):

    pos = tuple(env.position)
    heading = int(env.heading)

    ranges = (
        np.asarray(obs[:4], dtype=float)
        * RANGE_SCALE94
    )

    free = {
        (heading + k) % 4:
        bool(ranges[k] > 0.501)
        for k in range(4)
    }

    # Extra local thermal sensing.
    hot = {
        d for d, (dr, dc) in enumerate(DIRS94)
        if (pos[0] + dr, pos[1] + dc) in env.fires
    }

    # Reconstruct target position from observation.
    dist = float(obs[4]) * MAX_DIST94

    theta = math.radians(
        float(obs[5]) * 180.0
        - heading * 90
    )

    fire_xy = (
        round(pos[0] - dist * math.sin(theta)),
        round(pos[1] + dist * math.cos(theta))
    )

    adjacent = (
        bool(obs[6] > 0.5)
        and abs(pos[0] - fire_xy[0])
        + abs(pos[1] - fire_xy[1]) <= 1
    )

    return pos, heading, free, hot, fire_xy, adjacent

class GuardOnly94:

    def __init__(self):

        self.pose_counts = Counter()
        self.cell_visits = Counter()

        self.last_cell = None
        self.pending = None

    def choose(self, env, obs):

        # Same StopModel proposal as Step 87.
        proposed = 3

        pos, heading, free, hot, fire_xy, adjacent = (
            read_sensors94(env, obs)
        )

        pose = (
            pos,
            heading,
            tuple(np.round(obs, 4))
        )

        self.pose_counts[pose] += 1

        if pos != self.last_cell:

            self.cell_visits[pos] += 1
            self.last_cell = pos

        stalled = guard_cfg94["replace_stop"]

        looping = (
            self.pose_counts[pose]
            >= guard_cfg94["repeat_limit"]
        )

        if (
            self.pending is None
            and not (stalled or looping)
        ):
            return proposed

        if adjacent:

            self.pending = None
            return 4

        plans = {}

        for d, (dr, dc) in enumerate(DIRS94):

            if free[d] and d not in hot:

                target = (
                    pos[0] + dr,
                    pos[1] + dc
                )

                plans[target] = {
                    0: (0,),
                    1: (2, 0),
                    2: (5,),
                    3: (1, 0)
                }[(d - heading) % 4]

        if not plans:

            self.pending = None
            return 3

        target = (
            self.pending
            if self.pending in plans
            else min(
                plans,
                key=lambda p: (
                    self.cell_visits[p],
                    (p[0] - fire_xy[0])**2
                    + (p[1] - fire_xy[1])**2,
                    len(plans[p]),
                    p
                )
            )
        )

        action = plans[target][0]

        self.pending = (
            target if action in (1, 2)
            else None
        )

        return action

def cycle_period98C(states):

    tail = states[-100:]

    for period in range(
        1, min(20, len(tail)//3) + 1
    ):

        if (
            tail[-period:]
            == tail[-2*period:-period]
            == tail[-3*period:-2*period]
        ):

            return period

    return 0

def read_sensors101A(env, obs):

    pos = tuple(env.position)
    heading = int(env.heading)

    ranges = (
        np.asarray(obs[:4], dtype=float)
        * RANGE_SCALE94
    )

    free = {
        (heading + k) % 4:
        bool(ranges[k] > 0.501)
        for k in range(4)
    }

    # Extra local thermal sensing.
    hot = {
        d for d, (dr, dc) in enumerate(DIRS94)
        if (pos[0] + dr, pos[1] + dc) in env.fires
    }

    # Reconstruct target position from observation.
    dist = float(obs[4]) * MAX_DIST94

    theta = math.radians(
        float(obs[5]) * 180.0
        - heading * 90
    )

    fire_xy = (
        round(pos[0] - dist * math.sin(theta)),
        round(pos[1] + dist * math.cos(theta))
    )

    adjacent = (
        bool(obs[6] > 0.5)
        and abs(pos[0] - fire_xy[0])
        + abs(pos[1] - fire_xy[1]) == 1
    )

    return pos, heading, free, hot, fire_xy, adjacent

class GuardOnly101A:

    def __init__(self):

        self.pose_counts = Counter()
        self.cell_visits = Counter()

        self.last_cell = None
        self.pending = None

    def choose(self, env, obs):

        # Same StopModel proposal as Step 87.
        proposed = 3

        pos, heading, free, hot, fire_xy, adjacent = (
            read_sensors101A(env, obs)
        )

        pose = (
            pos,
            heading,
            tuple(np.round(obs, 4))
        )

        self.pose_counts[pose] += 1

        if pos != self.last_cell:

            self.cell_visits[pos] += 1
            self.last_cell = pos

        stalled = guard_cfg94["replace_stop"]

        looping = (
            self.pose_counts[pose]
            >= guard_cfg94["repeat_limit"]
        )

        if (
            self.pending is None
            and not (stalled or looping)
        ):
            return proposed

        if adjacent:

            self.pending = None
            return 4

        plans = {}

        for d, (dr, dc) in enumerate(DIRS94):

            if free[d] and d not in hot:

                target = (
                    pos[0] + dr,
                    pos[1] + dc
                )

                plans[target] = {
                    0: (0,),
                    1: (2, 0),
                    2: (5,),
                    3: (1, 0)
                }[(d - heading) % 4]

        if not plans:

            self.pending = None
            return 3

        target = (
            self.pending
            if self.pending in plans
            else min(
                plans,
                key=lambda p: (
                    self.cell_visits[p],
                    (p[0] - fire_xy[0])**2
                    + (p[1] - fire_xy[1])**2,
                    len(plans[p]),
                    p
                )
            )
        )

        action = plans[target][0]

        self.pending = (
            target if action in (1, 2)
            else None
        )

        return action


def file_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def verify_bundle():
    with open(PACKAGE_ROOT / "integrity.json",
              encoding="utf-8") as file:
        integrity = json.load(file)

    for relative_path, expected in integrity.items():
        path = PACKAGE_ROOT / relative_path

        assert path.is_file(), relative_path
        assert file_hash(path) == expected, relative_path

    return len(integrity)


def make_env99A(dimensions, training=False):
    # Clean package is inference-only.
    if training:
        raise ValueError(
            "Use the original research notebook "
            "for training."
        )

    assert dimensions in (7, 14, 25)

    env = DynamicFireEnv94(
        **deepcopy(SETTINGS96B)
    )

    if dimensions in (14, 25):
        env = FireTimeEnv98B(env)

    if dimensions == 25:
        env = MemoryEnv98C(env)

    return env


def load_model(label, checkpoint="selected"):
    assert checkpoint in ("selected", "final")

    item = MODEL_MAP[label]

    path = PACKAGE_ROOT / item["archive"]

    assert file_hash(path) == item["weights_sha256"]

    config = deepcopy(item["configuration"])

    if item["algorithm"] in ("DQN", "QR-DQN"):
        config["buffer_size"] = 1

    env = make_env99A(item["dimensions"])

    try:
        model = MODEL_CLASSES[item["algorithm"]](
            "MlpPolicy",
            env,
            seed=42,
            device="cpu",
            verbose=0,
            policy_kwargs=deepcopy(
                item["policy_kwargs"]
            ),
            **config
        )

        archive = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        model.policy.load_state_dict(
            archive[checkpoint],
            strict=True
        )

        model.policy.set_training_mode(False)

        assert model.observation_space.shape == (
            item["dimensions"],
        )

        assert model.action_space.n == 6

        return model

    finally:
        env.close()


def get_model(label):
    if label not in models99B:
        models99B[label] = load_model(label)

    return models99B[label]


def make_case(seed):
    env = make_env99A(7)

    try:
        env.reset(seed=int(seed))

        return {
            "seed": int(seed),
            "scenario": env.unwrapped.scenario()
        }

    finally:
        env.close()


def evaluate99A(
    model,
    dimensions,
    cases
):

    env = make_env99A(
        dimensions,
        training=False
    )

    rows = []

    try:

        for case in cases:

            obs, _ = env.reset(
                seed=case["seed"]
            )

            base = env.unwrapped

            assert base.scenario() == (
                case["scenario"]
            )

            total_reward = 0.0
            blocked = 0
            invalid = 0
            reversals = 0

            positions = [tuple(base.position)]
            states = []

            term = trunc = False

            for _ in range(base.max_steps):

                action = int(
                    np.asarray(
                        model.predict(
                            obs,
                            deterministic=True
                        )[0]
                    ).item()
                )

                before = tuple(base.position)

                obs, reward, term, trunc, info = (
                    env.step(action)
                )

                after = tuple(base.position)

                total_reward += float(reward)

                if action in (0, 5):

                    blocked += int(before == after)

                if action == 4:

                    invalid += int(
                        not info["extinguished_now"]
                    )

                if (
                    len(positions) >= 2
                    and after == positions[-2]
                    and before != after
                ):

                    reversals += 1

                positions.append(after)

                states.append((
                    after,
                    int(base.heading),
                    tuple(sorted(base.fires)),
                    action
                ))

                if term or trunc:
                    break

            assert bool(term) != bool(trunc)
            assert bool(term) == (
                len(base.fires) == 0
            )
            assert not trunc or (
                base.elapsed_steps == 600
            )

            period = (
                cycle_period98C(states)
                if trunc else 0
            )

            rows.append({
                "seed": int(case["seed"]),
                "success": bool(term),
                "timeout": bool(trunc),
                "steps": int(base.elapsed_steps),
                "return": float(total_reward),
                "fires_remaining": len(base.fires),
                "blocked_moves": blocked,
                "ineffective_extinguish": invalid,
                "immediate_reversals": reversals,
                "failure_cycle_period": period
            })

    finally:

        env.close()

    return rows

def run_room99B(case, label, dims=7):

    env = make_env99A(
        dims,
        training=False
    )

    guard = (
        GuardOnly94()
        if label == "Guard-only"
        else None
    )

    frames = []
    states = []
    positions = []

    blocked = 0
    invalid = 0
    reversals = 0

    total_reward = 0.0
    spread_on_robot = False

    try:

        obs, _ = env.reset(
            seed=case["seed"]
        )

        base = env.unwrapped

        assert base.scenario() == case["scenario"]

        def frame(action):

            return {
                "robot": list(base.position),
                "heading": int(base.heading),
                "action": action,

                "fires": [
                    list(p)
                    for p in sorted(base.fires)
                ],

                "new": [
                    list(p)
                    for p in sorted(base.new_fires)
                ],

                "burned": [
                    list(p)
                    for p in sorted(base.ever_burned)
                ]
            }

        positions.append(tuple(base.position))
        frames.append(frame("Start"))

        term = trunc = False

        for _ in range(600):

            if guard is not None:

                action = int(
                    guard.choose(base, obs)
                )

            else:

                action = int(
                    np.asarray(
                        models99B[label].predict(
                            obs,
                            deterministic=True
                        )[0]
                    ).item()
                )

            before = tuple(base.position)

            obs, reward, term, trunc, info = (
                env.step(action)
            )

            after = tuple(base.position)

            total_reward += float(reward)

            if action in (0, 5):

                blocked += int(before == after)

            if action == 4:

                invalid += int(
                    not info["extinguished_now"]
                )

            if (
                len(positions) >= 2
                and after == positions[-2]
                and before != after
            ):

                reversals += 1

            positions.append(after)

            states.append((
                after,
                int(base.heading),
                tuple(sorted(base.fires)),
                action
            ))

            spread_on_robot |= (
                after in base.new_fires
            )

            frames.append(
                frame(base.action_names[action])
            )

            if term or trunc:
                break

        assert bool(term) != bool(trunc)
        assert bool(term) == (len(base.fires) == 0)

        assert not trunc or (
            base.elapsed_steps == 600
        )

        assert len(base.ever_burned) <= 5
        assert len(frames) == base.elapsed_steps + 1

        assert all(
            not f["new"] or i == 25
            for i, f in enumerate(frames)
        )

        result = {
            "controller": label,
            "seed": int(case["seed"]),
            "success": bool(term),
            "timeout": bool(trunc),

            "outcome": (
                "success" if term else "timeout"
            ),

            "steps": int(base.elapsed_steps),
            "return": float(total_reward),

            "cells_ignited": len(base.ever_burned),

            "fires_remaining": len(base.fires),

            "cells_extinguished": len(
                base.ever_burned - base.fires
            ),

            "blocked_moves": blocked,
            "ineffective_extinguish": invalid,
            "immediate_reversals": reversals,

            "unique_cells_visited":
                len(set(positions)),

            "failure_cycle_period": (
                cycle_period98C(states)
                if trunc else 0
            ),

            "spread_on_robot":
                bool(spread_on_robot)
        }

        return result, frames

    finally:

        env.close()


def run_case(label, case):
    """Run one episode and return its metrics and frames."""

    if label == "Guard-only (corrected)":
        namespace = dict(run_room99B.__globals__)

        namespace["GuardOnly94"] = GuardOnly101A

        runner = FunctionType(
            run_room99B.__code__,
            namespace,
            name="run_corrected_guard",
            argdefs=run_room99B.__defaults__,
            closure=run_room99B.__closure__
        )

        result, frames = runner(
            case, "Guard-only", 7
        )

        result["controller"] = label

        return result, frames

    if label == "Guard-only":
        return run_room99B(
            case, label, 7
        )

    get_model(label)

    return run_room99B(
        case,
        label,
        MODEL_MAP[label]["dimensions"]
    )


def make_ensemble():
    """Create the fixed majority-vote ensemble."""

    labels = [
        "DQN | Enhanced 25D",
        "QR-DQN | Enhanced 25D",
        "PPO | Enhanced 25D"
    ]

    class Ensemble:

        def predict(
            self, observation, deterministic=True
        ):
            assert deterministic

            actions = [
                int(np.asarray(
                    get_model(label).predict(
                        observation,
                        deterministic=True
                    )[0]
                ).item())
                for label in labels
            ]

            action, votes = Counter(
                actions
            ).most_common(1)[0]

            # DQN breaks three-way ties.
            if votes < 2:
                action = actions[0]

            return np.asarray(
                action, dtype=np.int64
            ), None

    return Ensemble()
