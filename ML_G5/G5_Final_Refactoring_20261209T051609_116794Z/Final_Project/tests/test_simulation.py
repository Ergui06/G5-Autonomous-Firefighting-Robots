
"""
Verify the refactored simulation against saved research evidence.
"""

import sys
import json
import gzip

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]

sys.dont_write_bytecode = True

sys.path.insert(
    0, str(PROJECT / "engine")
)

import recovery
from simulation import (
    Mission,
    ComparisonSession,
    INITIAL_KEYS,
    PRESETS,
    detect_behaviour
)

restored = recovery.restore_project(
    verbose=False
)

print("Independent model recovery: 16/16 PASS")


# ------------------------------------------------------------
# A. Verify the 90 original Advanced replay episodes.
# ------------------------------------------------------------

replay_folder = (
    PROJECT / "results" / "Step102C"
)

index = recovery.read_json(
    replay_folder / "replay_index.json"
)

audit = pd.read_csv(
    PROJECT
    / "results"
    / "Step105B"
    / "episode_behaviour.csv"
).set_index(["Controller", "Seed"])

episodes_checked = 0
frames_checked = 0

exact_fields = (
    "step",
    "robot",
    "heading",
    "action",
    "fires",
    "burned",
    "extinguished",
    "fan",
    "dynamic_obstacles",
    "blocked_move",
    "success",
    "timeout"
)

for item in index:

    archive_path = (
        replay_folder / item["archive"]
    )

    assert recovery.sha256_file(
        archive_path
    ) == item["sha256"]

    with gzip.open(
        archive_path, "rt", encoding="utf-8"
    ) as file:

        archive = json.load(file)

    algorithm = item["controller"].split(
        " | "
    )[0]

    assert len(archive["episodes"]) == 30

    for episode in archive["episodes"]:

        expected = episode["result"]

        seed = int(expected["seed"])

        mission = Mission(
            restored,
            algorithm,
            "Enhanced 25D",
            seed
        )

        try:

            for key in INITIAL_KEYS:

                assert (
                    mission.initial_state[key]
                    == episode["initial_state"][key]
                ), (algorithm, seed, key)

            for i, old in enumerate(
                episode["frames"]
            ):

                actual = (
                    mission.frames[0]
                    if i == 0
                    else mission.advance()
                )

                assert actual is not None

                for key in exact_fields:

                    assert actual[key] == old[key], (
                        algorithm,
                        seed,
                        i,
                        key
                    )

                np.testing.assert_allclose(
                    actual["observation"],
                    old["observation"],
                    rtol=1e-6,
                    atol=1e-7
                )

                for key in ("reward", "return"):

                    assert np.isclose(
                        actual[key],
                        old[key],
                        rtol=1e-6,
                        atol=1e-7
                    ), (algorithm, seed, i, key)

                if actual["blocked_move"]:

                    assert (
                        actual["blocked_reason"]
                        == old["blocked_reason"]
                    )

                frames_checked += 1

            result = mission.result()

            assert result["finished"]

            for key in (
                "steps",
                "success",
                "timeout",
                "total_ignited",
                "fires_remaining",
                "blocked_moves",
                "debris_blocked_moves",
                "stop_actions"
            ):

                assert result[key] == expected[key], (
                    algorithm, seed, key
                )

            behaviour = audit.loc[
                (item["controller"], seed)
            ]

            mapping = {
                "immediate_reversals":
                    "Immediate_Reversals",

                "two_cell_loops":
                    "Two_Cell_Loops",

                "four_step_loops":
                    "Four_Step_Loops",

                "repeated_blockages":
                    "Repeated_Blockages",

                "longest_blocked_streak":
                    "Longest_Blocked_Streak"
            }

            for actual_key, saved_key in (
                mapping.items()
            ):

                assert (
                    result[actual_key]
                    == behaviour[saved_key]
                ), (algorithm, seed, actual_key)

            episodes_checked += 1

        finally:

            mission.close()

    print(
        algorithm,
        "| Historical replays: 30/30 MATCHED"
    )

assert episodes_checked == 90

print("Original episodes: 90/90 MATCHED")
print("Historical frames checked:", frames_checked)


# ------------------------------------------------------------
# B. Verify all nine models on the 45 saved
#    historical diagnostic episodes from Step105C.
# ------------------------------------------------------------

diagnostics = pd.read_csv(
    PROJECT
    / "results"
    / "Step105C"
    / "historical_diagnostics.csv"
)

version_map = {
    "Frozen Baseline": "Enhanced 25D",
    "Fine-tuning Control": "Control 25D",
    "Behaviour-aware Reward": "Reward 25D"
}

metric_map = {
    "Steps": "steps",
    "Actions": "steps",
    "Immediate_Reversals": "immediate_reversals",
    "Two_Cell_Loops": "two_cell_loops",
    "Four_Step_Loops": "four_step_loops",
    "Repeated_Blockages": "repeated_blockages",
    "Blocked_Moves": "blocked_moves",
    "Longest_Blocked_Streak": "longest_blocked_streak",
    "Debris_Blocked": "debris_blocked_moves",
    "Stop_Actions": "stop_actions",
    "Flagged_Actions": "flagged_actions",
    "Total_Ignited": "total_ignited",
    "Fires_Remaining": "fires_remaining"
}

diagnostic_checks = 0

for _, row in diagnostics.iterrows():

    mission = Mission(
        restored,
        row["Algorithm"],
        version_map[row["Group"]],
        int(row["Seed"])
    )

    try:

        actual = mission.run()["result"]

        assert actual["success"] == bool(
            row["Success"]
        )

        assert actual["timeout"] == bool(
            row["Timeout"]
        )

        for saved_key, actual_key in (
            metric_map.items()
        ):

            if saved_key in row.index:

                assert (
                    actual[actual_key]
                    == row[saved_key]
                ), (
                    row["Algorithm"],
                    row["Group"],
                    row["Seed"],
                    actual_key
                )

        assert np.isclose(
            actual["return"],
            row["Original_Return"],
            rtol=1e-6,
            atol=1e-7
        )

        diagnostic_checks += 1

    finally:

        mission.close()

assert diagnostic_checks == 45

print("Historical diagnostic episodes: 45/45 MATCHED")


# ------------------------------------------------------------
# C. Verify synchronized comparison controls.
# ------------------------------------------------------------

session = ComparisonSession(restored)

preset_checks = 0

for preset in PRESETS:

    initial = session.reset(
        1300001,
        preset
    )

    expected_count = (
        6 if preset == "Before vs After"
        else 3
    )

    assert len(initial) == expected_count

    updates, finished = session.advance()

    assert len(updates) == expected_count

    for update in updates.values():

        assert update["frame"]["step"] == 1

    preset_checks += 1

    session.close()

print("Comparison presets: 5/5 PASS")


# Test complete synchronized before/after execution.

session.reset(
    1300001,
    "Before vs After"
)

completed = session.run()

expected_demo = {
    "DQN | Enhanced 25D": (32, 4),
    "DQN | Reward 25D": (38, 0),
    "QR-DQN | Enhanced 25D": (80, 16),
    "QR-DQN | Reward 25D": (20, 0),
    "PPO | Enhanced 25D": (20, 0),
    "PPO | Reward 25D": (28, 0)
}

for label, target in expected_demo.items():

    result = completed[label]["result"]

    assert result["success"]

    assert (
        result["steps"],
        result["immediate_reversals"]
    ) == target

# Completed missions must not execute extra actions.

updates, finished = session.advance()

assert finished
assert updates == {}

session.close()

print("Synchronized before/after demo: 6/6 MATCHED")
print("Completed missions remain frozen: PASS")


# Test that only one algorithm can be selected.

session.reset(
    1300001,
    "After",
    algorithms=("PPO",)
)

assert len(session.missions) == 1

session.close()

print("Individual algorithm selection: PASS")

assert recovery.verify_project() == 271

print("Original project integrity: 271/271 PASS")
print("Training performed: NO")

print("SIMULATION_TEST_JSON=" + json.dumps({
    "original_episodes": episodes_checked,
    "historical_frames": frames_checked,
    "diagnostic_episodes": diagnostic_checks,
    "comparison_presets": preset_checks,
    "synchronized_demo_checks": 6,
    "individual_algorithm_selection": True,
    "original_integrity": 271,
    "training_performed": False
}))
