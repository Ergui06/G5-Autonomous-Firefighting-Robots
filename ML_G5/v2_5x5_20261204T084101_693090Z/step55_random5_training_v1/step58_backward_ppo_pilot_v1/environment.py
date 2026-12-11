
import gymnasium as gym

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


class BackwardTrainingEnv(RandomRoomBackwardEnv):
    def __init__(self, settings, excluded):
        self.excluded = set(excluded)
        super().__init__(**settings)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        for _ in range(500):
            if room55_geometry(self.scenario()) not in self.excluded:
                return obs, info
            obs, info = super().reset()
        raise RuntimeError(
            "Could not generate a non-reserved training layout."
        )
