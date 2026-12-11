class DynamicFireEnv101A2(RandomRoomBackwardEnv):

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
            self.elapsed_steps == self.spread_step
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

DynamicFireEnv101A2.spread_step = 25
