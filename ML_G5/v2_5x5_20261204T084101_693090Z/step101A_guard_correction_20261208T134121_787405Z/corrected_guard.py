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