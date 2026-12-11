
import sys
import json

from pathlib import Path

import numpy as np

PROJECT = Path(
    __file__
).resolve().parents[1]

sys.dont_write_bytecode = True

sys.path.insert(

    0,

    str(PROJECT / "engine")
)

import recovery

restored = recovery.restore_project(
    verbose=False
)

assert len(restored["frozen_models"]) == 10

assert len(restored["experimental_models"]) == 6

print("Fresh Python process: PASS")

print("Model recovery: 16/16 PASS")

# Verify that all restored policies can predict
# valid actions from compatible observations.

all_models = list(

    restored["frozen_models"].values()

) + list(

    restored["experimental_models"].values()
)

for model in all_models:

    dimensions = int(

        model.observation_space.shape[0]
    )

    env = recovery.create_environment(

        restored,

        dimensions=dimensions
    )

    try:

        obs, _ = env.reset(
            seed=1300001
        )

        assert obs.shape == (dimensions,)

        assert env.observation_space.contains(obs)

        action = int(

            np.asarray(

                model.predict(

                    obs,

                    deterministic=True

                )[0]

            ).item()
        )

        assert env.action_space.contains(action)

        env.step(action)

    finally:

        env.close()

print("Observation and action checks: 16/16 PASS")

# Reproduce the six known before/after
# demonstration trajectories' key outcomes.

expected = {

    ("DQN", "Enhanced 25D"): (32,4),

    ("DQN", "Reward 25D"): (38,0),

    ("QR-DQN", "Enhanced 25D"): (80,16),

    ("QR-DQN", "Reward 25D"): (20,0),

    ("PPO", "Enhanced 25D"): (20,0),

    ("PPO", "Reward 25D"): (28,0)
}

reference_state = None

demo_results = []

for (algorithm, variant), target in expected.items():

    model = recovery.select_model(

        restored,

        algorithm,

        variant
    )

    env = recovery.create_environment(
        restored, 25
    )

    try:

        obs, _ = env.reset(
            seed=1300001
        )

        base = env.unwrapped

        initial = base.visual_state()

        if reference_state is None:

            reference_state = initial

        else:

            assert initial == reference_state

        positions = [
            tuple(base.position)
        ]

        reversals = 0

        success = False

        timeout = False

        for _ in range(base.max_steps):

            action = int(

                np.asarray(

                    model.predict(

                        obs,

                        deterministic=True

                    )[0]

                ).item()
            )

            obs, reward, success, timeout, info = (

                env.step(action)
            )

            positions.append(

                tuple(base.position)
            )

            if len(positions) >= 3:

                a,b,c = positions[-3:]

                reversals += int(

                    a == c and a != b
                )

            if success or timeout:

                break

        actions = int(base.elapsed_steps)

        assert (actions, reversals) == target

        assert success and not timeout

        assert len(base.fires) == 0

        demo_results.append({

            "algorithm": algorithm,

            "model": variant,

            "actions": actions,

            "reversals": reversals,

            "success": bool(success)
        })

        print(

            "MATCHED:",

            algorithm,

            "|", variant,

            "| Actions:", actions,

            "| Reversals:", reversals
        )

    finally:

        env.close()

assert len(demo_results) == 6

assert recovery.verify_project() == (

    restored["verified_files"]
)

print("Historical demonstration: 6/6 MATCHED")

print("Independent recovery verification: PASS")

print("Training performed: NO")

print("RECOVERY_TEST_JSON=" + json.dumps({

    "models_restored": 16,

    "observation_action_checks": 16,

    "demo_checks": 6,

    "verified_files": restored["verified_files"],

    "demo_results": demo_results,

    "training_performed": False
}))
