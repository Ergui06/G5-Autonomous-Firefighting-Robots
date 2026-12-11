
def room61_geometry(scene):
    # Keep entire entrance/cabinet layouts separate between splits.
    # Fire position is excluded from the geometry identifier.
    return json.dumps({
        k: scene[k] for k in [
            "rows", "cols", "entrance",
            "initial_heading", "cabinets"
        ]
    }, sort_keys=True)


def room61_cases(settings, count, first_seed, used):
    env = RandomRoomBackwardEnv(**settings)
    cases = []
    seed = first_seed

    try:
        while len(cases) < count:
            if seed >= first_seed + 100000:
                raise RuntimeError(
                    "Could not obtain enough unique layouts."
                )

            env.reset(seed=seed)
            scene = env.scenario()
            geometry = room61_geometry(scene)

            if geometry not in used:
                used.add(geometry)
                cases.append({
                    "seed": seed,
                    "scenario": scene
                })

            seed += 1
    finally:
        env.close()

    return cases
