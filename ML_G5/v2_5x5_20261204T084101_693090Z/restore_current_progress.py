# Step 45: Restore saved progress directly from Drive.
# Run this ONE cell after connecting.
# No upload. No training.

import json
import sys
import math
import hashlib
import subprocess
import importlib.util

from pathlib import Path
from copy import deepcopy
from collections import deque
from datetime import datetime, timezone
from time import perf_counter
from importlib.metadata import version, PackageNotFoundError
from google.colab import drive


# ---------- Step 45A: Connect Drive ----------

drive.mount("/content/drive")

indoor5_save_dir = Path(
    "/content/drive/MyDrive/ML_G5/"
    "v2_5x5_20261204T084101_693090Z"
)

step44_dir = (
    indoor5_save_dir
    / "step44_dqn_explore05_20261204T085746_770362Z"
)

step45_setup_path = (
    indoor5_save_dir / "recovery_setup_v1.json"
)

assert step45_setup_path.is_file(), (
    "Saved environment definitions not found. "
    "Check the Drive account."
)
assert (step44_dir / "experiment.json").is_file(), (
    "Saved Step 44 experiment not found."
)


# ---------- Step 45B: Restore required libraries ----------

step45_packages = {
    "gymnasium": ("gymnasium", "1.4.0"),
    "stable-baselines3": ("stable_baselines3", "2.9.2"),
    "sb3-contrib": ("sb3_contrib", "2.9.2"),
}

step45_install = []

for package, (module, expected) in step45_packages.items():
    try:
        installed = version(package)
    except PackageNotFoundError:
        installed = None

    if installed != expected:
        assert module not in sys.modules, (
            f"{package} was imported with another version. "
            "Restart the runtime, then run only Step 45."
        )
        step45_install.append(f"{package}=={expected}")

if importlib.util.find_spec("matplotlib") is None:
    step45_install.append("matplotlib")

if step45_install:
    subprocess.check_call([
        sys.executable,
        "-m", "pip", "install", "-q",
        *step45_install,
    ])

import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt

from stable_baselines3 import DQN, PPO
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env


# ---------- Step 45C: Restore environment definitions ----------

indoor5_runs = {
    label: json.loads(
        (
            indoor5_save_dir / label / "experiment.json"
        ).read_text(encoding="utf-8")
    )
    for label in ["DQN", "QR-DQN", "PPO"]
}

step44_record = json.loads(
    (step44_dir / "experiment.json").read_text(
        encoding="utf-8"
    )
)

INDOOR5_CONFIG = deepcopy(
    indoor5_runs["DQN"]["environment"]["layout"]
)
indoor5_config = deepcopy(INDOOR5_CONFIG)

for record in [*indoor5_runs.values(), step44_record]:
    assert record["environment"]["layout"] == indoor5_config

step45_setup = json.loads(
    step45_setup_path.read_text(encoding="utf-8")
)

exec(
    compile(
        step45_setup["definition_code"],
        "saved_definitions",
        "exec",
    ),
    globals(),
)

step45_probe = IndoorFireGridEnv5x5(
    config=indoor5_config
)

try:
    check_env(
        step45_probe,
        warn=True,
        skip_render_check=True,
    )
    assert step45_probe.size == 5
    assert len(step45_probe.fire_positions) == 20
finally:
    step45_probe.close()

print("5 x 5 environment restored and checked.")


# ---------- Step 45D: Load and verify one saved policy ----------

def restore_step45_policy(
    algorithm, folder, record, expected_rows
):
    weights_path = Path(folder) / "policy_weights.pt"

    if record.get("weights_sha256"):
        actual_hash = hashlib.sha256(
            weights_path.read_bytes()
        ).hexdigest()
        assert actual_hash == record["weights_sha256"]

    weights = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
    )

    env = IndoorFireGridEnv5x5(
        config=deepcopy(indoor5_config)
    )

    try:
        model = algorithm(
            "MlpPolicy",
            env,
            device="cpu",
            seed=record["seed"],
            verbose=0,
            policy_kwargs=deepcopy(
                record["policy_kwargs"]
            ),
            **deepcopy(record["learning_settings"]),
        )

        model.policy.load_state_dict(
            weights["selected"],
            strict=True,
        )
        model.policy.set_training_mode(False)

    finally:
        env.close()

    assert all(
        torch.equal(
            value,
            model.policy.state_dict()[key].detach().cpu(),
        )
        for key, value in weights["selected"].items()
    )

    rows = evaluate_indoor5_positions(
        model,
        config=indoor5_config,
    )

    expected = {
        tuple(row["fire_position"]): row
        for row in expected_rows
    }

    for row in rows:
        saved = expected[tuple(row["fire_position"])]

        for key in [
            "success",
            "collision",
            "fire_entry_attempt",
            "timeout",
            "steps",
        ]:
            assert row[key] == saved[key], (
                f"Restored result mismatch: "
                f"{row['fire_position']}, {key}"
            )

        assert np.isclose(
            row["return"],
            saved["return"],
            rtol=1e-5,
            atol=1e-6,
        )

    model.restored_for_evaluation_only = True
    return model, rows


# ---------- Step 45E: Restore all four policies ----------

indoor5_models = {}
step45_results = {}

for label, algorithm in [
    ("DQN", DQN),
    ("QR-DQN", QRDQN),
    ("PPO", PPO),
]:
    indoor5_models[label], rows = restore_step45_policy(
        algorithm,
        indoor5_save_dir / label,
        indoor5_runs[label],
        indoor5_runs[label]["evaluation"],
    )

    step45_results[f"Original {label}"] = rows

dqn_explore05_model, rows = restore_step45_policy(
    DQN,
    step44_dir,
    step44_record,
    step44_record["selected_evaluation"],
)

step45_results["DQN exploration 0.5"] = rows

step44_selected_rows = deepcopy(
    step44_record["selected_evaluation"]
)
step44_settings = deepcopy(
    step44_record["learning_settings"]
)

safe_dqn_learning_settings = deepcopy(
    indoor5_runs["DQN"]["learning_settings"]
)
safe_qrdqn_learning_settings = deepcopy(
    indoor5_runs["QR-DQN"]["learning_settings"]
)
safe_ppo_learning_settings = deepcopy(
    indoor5_runs["PPO"]["learning_settings"]
)

startup_versions = {
    name: version(name)
    for name in [
        "gymnasium",
        "stable-baselines3",
        "sb3-contrib",
        "numpy",
        "torch",
    ]
}

print("\nVersions:", startup_versions)
print_safe_results(step45_results)

print(
    "All four policies reproduced their saved results "
    "on all 20 fire positions."
)
print(
    "Step 45 complete: progress restored. "
    "No training performed."
)
print(
    "Ready for evaluation, demonstrations and new experiments; "
    "not exact training resume."
)


# Restore additional completed experiments without training.
restored_extra_models = {}
extra_index_path = (
    Path(indoor5_save_dir) / "recovery_extra_models.json"
)

if extra_index_path.is_file():
    extra_index = json.loads(
        extra_index_path.read_text(encoding="utf-8")
    )

    for extra_label, extra_item in extra_index.items():
        extra_folder = Path(extra_item["folder"])
        extra_record = json.loads(
            (extra_folder / "experiment.json").read_text(
                encoding="utf-8"
            )
        )

        extra_algorithm = {
            "DQN": DQN,
            "QR-DQN": QRDQN,
            "PPO": PPO,
        }[extra_item["algorithm"]]

        extra_model, extra_rows = restore_step45_policy(
            extra_algorithm,
            extra_folder,
            extra_record,
            extra_record["selected_evaluation"],
        )

        restored_extra_models[extra_label] = extra_model
        globals()[extra_item["model_variable"]] = extra_model
        step45_results[extra_label] = extra_rows

    print("\nCurrent saved models including additional experiments:")
    print_safe_results(step45_results)

print(
    "Recovery complete: current saved progress ready. "
    "No training performed."
)


# G5_STEP49_SAVED_RECORDS
step49_root = Path(indoor5_save_dir) / "step49_multiseed_v1"

if (step49_root / "all_results.json").is_file():
    step49_saved_batch = json.loads(
        (step49_root / "all_results.json").read_text(
            encoding="utf-8"
        )
    )
    step49_records = step49_saved_batch["records"]
    print(
        "Recovered Step 49 records:",
        step49_saved_batch["completed_new_runs"],
        "/6 new runs completed."
    )

    if (step49_root / "summary.json").is_file():
        step49_summary = json.loads(
            (step49_root / "summary.json").read_text(
                encoding="utf-8"
            )
        )


# G5_STEP50_SAVED_RECORDS
step50_dir = Path(indoor5_save_dir) / "step50_rule_comparison_v1"

if (step50_dir / "results.json").is_file():
    step50_report = json.loads(
        (step50_dir / "results.json").read_text(
            encoding="utf-8"
        )
    )
    step50_rows = step50_report["comparison"]
    print("Recovered Step 50 baseline-comparison records.")


# G5_STEP51_SAVED_RECORDS
step51_dir = Path(indoor5_save_dir) / "step51_collision_audit_v1"

if (step51_dir / "results.json").is_file():
    step51_report = json.loads(
        (step51_dir / "results.json").read_text(
            encoding="utf-8"
        )
    )
    print("Recovered Step 51 collision-audit records.")


# G5_STEP52_SAVED_RECORDS
step52_dir = Path(indoor5_save_dir) / "step52_ppo_guard_v1"

if (step52_dir / "results.json").is_file():
    step52_report = json.loads(
        (step52_dir / "results.json").read_text(
            encoding="utf-8"
        )
    )
    step52_summary = step52_report["summary"]
    print("Recovered Step 52 PPO safety-guard comparison records.")


# G5_STEP53_INDOOR10
indoor10_dir = Path(indoor5_save_dir) / "step53_indoor10_v1"
step53_checks = json.loads(
    (indoor10_dir / "checks.json").read_text(encoding="utf-8")
)
_indoor10_code = (
    indoor10_dir / "environment.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(
    _indoor10_code.encode()
).hexdigest() == step53_checks["code_sha256"]
exec(
    compile(_indoor10_code, "g5_indoor10_env", "exec"),
    globals()
)
indoor10_config = json.loads(
    (indoor10_dir / "config.json").read_text(encoding="utf-8")
)
assert indoor10_config == INDOOR10_CONFIG
print(
    "Step 53 recovered: 10 x 10 environment ready. "
    "No 10 x 10 model trained yet."
)


# G5_STEP54_RANDOM_ROOMS
random_room_dir = (
    Path(indoor5_save_dir) / "step54_random_rooms_v1"
)
step54_report = json.loads(
    (random_room_dir / "checks.json").read_text(
        encoding="utf-8"
    )
)
_room_code = (
    random_room_dir / "environment.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(
    _room_code.encode()
).hexdigest() == step54_report["code_sha256"]
exec(
    compile(_room_code, "g5_random_room", "exec"),
    globals()
)
random_room_settings = json.loads(
    (random_room_dir / "settings.json").read_text(
        encoding="utf-8"
    )
)
assert random_room_settings == RANDOM_ROOM_SETTINGS
print(
    "Step 54 recovered: random-room environment ready. "
    "No random-room model trained yet."
)


# G5_STEP55_RANDOM_TRAINING
room55_dir = (
    Path(indoor5_save_dir) / "step55_random5_training_v1"
)
room55_plan = json.loads(
    (room55_dir / "plan.json").read_text(encoding="utf-8")
)
room55_signature = hashlib.sha256(
    json.dumps(room55_plan,sort_keys=True).encode()
).hexdigest()
_room55_helpers = (
    room55_dir / "helpers.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(
    _room55_helpers.encode()
).hexdigest() == room55_plan["protocol_code_sha256"]
assert (
    step54_report["code_sha256"]
    == room55_plan["environment_code_sha256"]
)
exec(
    compile(
        _room55_helpers, "g5_random_room_training", "exec"
    ),
    globals()
)
random_room_models, room55_records = {}, {}
for _label in ROOM55_ALGORITHMS:
    _folder = room55_dir / _label
    if (_folder / "experiment.json").is_file():
        _record = json.loads(
            (_folder / "experiment.json").read_text(
                encoding="utf-8"
            )
        )
        random_room_models[_label] = room55_restore(
            _label, _folder, _record
        )
        room55_records[_label] = _record
print(
    "Step 55 recovery:", len(random_room_models),
    "/3 completed random-room models restored; no training."
)


# G5_STEP56_RESERVED_TEST
step56_dir = room55_dir / "step56_reserved_test_v1"
if (step56_dir / "results.json").is_file():
    step56_report = json.loads(
        (step56_dir / "results.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        step56_report["method"]["plan_signature"]
        == room55_signature
    )
    for _label, _record in room55_records.items():
        assert (
            step56_report["method"]["models"][_label]["weights_sha256"]
            == _record["weights_sha256"]
        )
        assert (
            step56_report["method"]["models"][_label]["selected"]
            == _record["selected"]
        )
    print(
        "Step 56 reserved-test results recovered. "
        "No testing or training rerun."
    )


# G5_STEP57_DIAGNOSTIC_REPLAY
step57_dir = room55_dir / 'step57_replay_seed90007_v1'
step57_report = json.loads(
    (step57_dir / "actual_rollouts.json").read_text(
        encoding="utf-8"
    )
)
assert (
    step57_report["provenance"]["test_signature"]
    == step56_report["signature"]
)
saved_random_room_replay = step57_dir / "replay.html"
print(
    "Step 57 diagnostic replay records and media paths "
    "recovered. No training."
)


# G5_STEP58_BACKWARD_PILOT
pilot58_dir = room55_dir / "step58_backward_ppo_pilot_v1"
pilot58_plan = json.loads(
    (pilot58_dir / "plan.json").read_text(encoding="utf-8")
)
pilot58_signature = hashlib.sha256(
    json.dumps(pilot58_plan,sort_keys=True).encode()
).hexdigest()
assert (
    pilot58_plan["base_plan_signature"]
    == room55_signature
)
_env58 = (
    pilot58_dir / "environment.py"
).read_text(encoding="utf-8")
_helpers58 = (
    pilot58_dir / "helpers.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(
    _env58.encode()
).hexdigest() == pilot58_plan["env_code_sha256"]
assert hashlib.sha256(
    _helpers58.encode()
).hexdigest() == pilot58_plan["helpers_sha256"]
exec(
    compile(_env58,"g5_backward_environment","exec"),
    globals()
)
exec(
    compile(_helpers58,"g5_backward_helpers","exec"),
    globals()
)
if (pilot58_dir / "experiment.json").is_file():
    pilot58_record = json.loads(
        (pilot58_dir / "experiment.json").read_text(
            encoding="utf-8"
        )
    )
    backward_ppo_pilot = pilot58_restore(pilot58_record)
    print(
        "Step 58 experimental backward PPO recovered. "
        "No training; adoption not decided."
    )


# G5_STEP59_SIX_ACTIONS
backward59_dir = room55_dir / "step59_six_action_5x5_v1"
backward59_plan = json.loads(
    (backward59_dir / "plan.json").read_text(
        encoding="utf-8"
    )
)
backward59_signature = hashlib.sha256(
    json.dumps(backward59_plan,sort_keys=True).encode()
).hexdigest()
assert (
    backward59_plan["pilot_plan_signature"]
    == pilot58_signature
)
assert (
    backward59_plan["ppo_source"]["weights_sha256"]
    == pilot58_record["weights_sha256"]
)
assert (
    backward59_plan["ppo_source"]["selected"]
    == pilot58_record["selected"]
)
_helpers59 = (
    backward59_dir / "helpers.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(
    _helpers59.encode()
).hexdigest() == backward59_plan["helpers_sha256"]
exec(
    compile(_helpers59,"g5_six_action_training","exec"),
    globals()
)
backward_models59 = {"PPO": backward_ppo_pilot}
backward_records59 = {"PPO": pilot58_record}
for _label in BACKWARD59_ALGORITHMS:
    _folder = backward59_dir / _label
    if (_folder / "experiment.json").is_file():
        _record = json.loads(
            (_folder / "experiment.json").read_text(
                encoding="utf-8"
            )
        )
        backward_models59[_label] = backward59_restore(
            _label, _folder, _record
        )
        backward_records59[_label] = _record
if (backward59_dir / "comparison.json").is_file():
    backward_comparison59 = json.loads(
        (backward59_dir / "comparison.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        backward_comparison59["plan_signature"]
        == backward59_signature
    )
print(
    "Step 59 recovery:", len(backward_models59),
    "/3 six-action models ready; no training. "
    "PPO reused from Step 58."
)


# G5_STEP60_SMALL_GRID
step60_dir = room55_dir / "step60_six_action_3x3_v1"
step60_report = json.loads(
    (step60_dir / "results.json").read_text(encoding="utf-8")
)
for _label in ["DQN", "QR-DQN", "PPO"]:
    assert (
        step60_report["method"]["models"][_label]["weights_sha256"]
        == backward_records59[_label]["weights_sha256"]
    )
    assert (
        step60_report["method"]["models"][_label]["selected"]
        == backward_records59[_label]["selected"]
    )
print("Step 60 cross-size evaluation recovered. No training or testing rerun.")


# G5_STEP61_RANDOM10
room61_dir = Path(room55_dir) / "step61_random10_setup_v1"
room61_plan = json.loads(
    (room61_dir / "plan.json").read_text(encoding="utf-8")
)
_code61 = (
    room61_dir / "helpers.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(_code61.encode()).hexdigest() == (
    room61_plan["helpers_sha256"]
)
exec(
    compile(_code61, "g5_random10_helpers", "exec"),
    globals()
)
step61_report = json.loads(
    (room61_dir / "checks.json").read_text(encoding="utf-8")
)
print(
    "Step 61 recovered: random10 setup and scene splits ready. "
    "This stage contains no trained 10x10 model."
)


# G5_STEP62_RANDOM10_TRAINING
room62_dir = Path(room61_dir)/"step62_training_v1"
room62_plan = json.loads(
    (room62_dir/"plan.json").read_text(encoding="utf-8")
)
room62_signature = hashlib.sha256(
    json.dumps(room62_plan,sort_keys=True).encode()
).hexdigest()
assert room62_plan["setup_signature"] == hashlib.sha256(
    json.dumps(room61_plan,sort_keys=True).encode()
).hexdigest()
_helpers62 = (
    room62_dir/"helpers.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(_helpers62.encode()).hexdigest() == (
    room62_plan["helpers_sha256"]
)
exec(
    compile(_helpers62,"g5_random10_training","exec"),
    globals()
)
room62_models,room62_records = {},{}
for _label in ROOM62_ALGORITHMS:
    _folder = room62_dir/_label
    if (_folder/"experiment.json").is_file():
        _record = json.loads(
            (_folder/"experiment.json").read_text(encoding="utf-8")
        )
        room62_models[_label] = room62_restore(
            _label,_folder,_record
        )
        room62_records[_label] = _record
if (room62_dir/"comparison.json").is_file():
    room62_comparison = json.loads(
        (room62_dir/"comparison.json").read_text(encoding="utf-8")
    )
    assert room62_comparison["plan_signature"] == room62_signature
print(
    "Step 62 recovery:",len(room62_models),
    "/3 random10 models ready. No training performed."
)


# G5_STEP63_RESERVED10_TEST
step63_dir = Path(room62_dir)/"step63_reserved_test_v1"
step63_report = json.loads(
    (step63_dir/"results.json").read_text(encoding="utf-8")
)
assert step63_report["method"]["plan_signature"] == room62_signature
for _label in ["DQN","QR-DQN","PPO"]:
    assert (
        step63_report["method"]["models"][_label]["weights_sha256"]
        == room62_records[_label]["weights_sha256"]
    )
    assert (
        step63_report["method"]["models"][_label]["selected"]
        == room62_records[_label]["selected"]
    )
print(
    "Step 63 reserved10 test results recovered. "
    "No training or testing rerun."
)


# G5_STEP64_RANDOM10_REPLAY
step64_dir = Path(room62_dir)/'step64_replay_seed300082_v1'
step64_report = json.loads(
    (step64_dir/"actual_rollouts.json").read_text(encoding="utf-8")
)
assert (
    step64_report["provenance"]["test_signature"]
    == step63_report["signature"]
)
saved_random10_replay = step64_dir/"replay.html"
print(
    "Step64 actual action records recovered. "
    "Media paths available if export completed; no training."
)


# G5_STEP65_ACTION_DIAGNOSIS
step65_dir = Path(step64_dir)/"step65_action_diagnosis_v1"
step65_report = json.loads(
    (step65_dir/"results.json").read_text(encoding="utf-8")
)
assert (
    step65_report["method"]["replay_signature"]
    == step64_report["signature"]
)
print("Step65 action diagnosis recovered. No training or rescoring.")


# G5_STEP66_REWARD_PILOT
pilot66_dir = Path(room62_dir)/"step66_dqn_reward_pilot_v1"
pilot66_plan = json.loads(
    (pilot66_dir/"plan.json").read_text(encoding="utf-8")
)
pilot66_signature = hashlib.sha256(
    json.dumps(pilot66_plan,sort_keys=True).encode()
).hexdigest()
assert pilot66_plan["source_plan_signature"] == room62_signature
_helpers66 = (
    pilot66_dir/"helpers.py"
).read_text(encoding="utf-8")
assert hashlib.sha256(_helpers66.encode()).hexdigest() == (
    pilot66_plan["helpers_sha256"]
)
exec(
    compile(_helpers66,"g5_bounded_reward_pilot","exec"),
    globals()
)
if (pilot66_dir/"experiment.json").is_file():
    pilot66_record = json.loads(
        (pilot66_dir/"experiment.json").read_text(encoding="utf-8")
    )
    pilot66_model = pilot66_restore(pilot66_record)
    print(
        "Step66 DQN pilot recovered. No training; "
        "fresh100test remains unscored by this cell."
    )
else:
    print(
        "Step66 setup recovered. "
        "Incomplete pilot restarts when Step66 is run."
    )


# G5_STEP67_DQN_FRESH_TEST
step67_dir = Path(pilot66_dir)/"step67_fresh_test_v1"
step67_report = json.loads(
    (step67_dir/"results.json").read_text(encoding="utf-8")
)
assert (
    step67_report["method"]["baseline_plan_signature"]
    == room62_signature
)
assert (
    step67_report["method"]["pilot_plan_signature"]
    == pilot66_signature
)
for _label, _record in [
    ("Original DQN", room62_records["DQN"]),
    ("Selected DQN pilot", pilot66_record)
]:
    assert (
        step67_report["method"]["models"][_label]["weights_sha256"]
        == _record["weights_sha256"]
    )
    assert (
        step67_report["method"]["models"][_label]["selected"]
        == _record["selected"]
    )
print(
    "Step67 matched fresh100 DQN comparison recovered. "
    "No training or testing rerun."
)


# G5_STEP68_FIXED_MP4
step68_dir = Path(step64_dir)/"step68_mp4_export_v1"
step68_report = json.loads(
    (step68_dir/"results.json").read_text(encoding="utf-8")
)
assert (
    step68_report["method"]["replay_signature"]
    == step64_report["signature"]
)
fixed_video68 = Path(step64_dir)/step68_report["file"]
assert hashlib.sha256(
    fixed_video68.read_bytes()
).hexdigest() == step68_report["sha256"]
print(
    "Step68 repaired MP4 ready:", fixed_video68,
    "No conversion or training rerun."
)


# G5_STEP69_FIXED_DEMOS
step69_dir = Path(room62_dir)/"step69_fixed_demo_v1"
step69_report = json.loads(
    (step69_dir/"results.json").read_text(encoding="utf-8")
)
assert (
    step69_report["method"]["test_signature"]
    == step63_report["signature"]
)
fixed_demo_videos69 = sorted(
    step69_dir.glob("seed*/normal_replay.mp4")
)
print(
    "Step69 fixed-scene action records recovered;",
    len(fixed_demo_videos69),
    "video files found. No training."
)


# G5_STEP70_RANDOM10X20
room70_dir = (
    Path(indoor5_save_dir)/"step70_random10x20_setup_v1"
)
room70_plan = json.loads(
    (room70_dir/"plan.json").read_text(encoding="utf-8")
)
step70_report = json.loads(
    (room70_dir/"checks.json").read_text(encoding="utf-8")
)
assert room70_plan["environment"] == {
    "rows":10, "cols":20, "cabinets":24, "max_actions":400
}
_env70 = RandomRoomBackwardEnv(**room70_plan["environment"])
try:
    _case70 = room70_plan["validation"][0]
    _obs70, _ = _env70.reset(seed=_case70["seed"])
    assert _env70.scenario() == _case70["scenario"]
    assert _env70.observation_space.contains(_obs70)
finally:
    _env70.close()
print(
    "Step70 random10x20 setup recovered. "
    "No training in this recovery block. "
    "Progression continues to10x30."
)


# G5_STEP71_RANDOM10_TRAINING
wide71_dir = Path(room70_dir) / "step71_training_v1"
wide71_plan = json.loads(
    (wide71_dir / "plan.json").read_text(encoding="utf-8")
)
wide71_signature = hashlib.sha256(
    json.dumps(wide71_plan, sort_keys=True).encode()
).hexdigest()

assert wide71_plan["setup_signature"] == hashlib.sha256(
    json.dumps(room70_plan, sort_keys=True).encode()
).hexdigest()
assert wide71_plan["source_plan_signature"] == room62_signature

for _label, _source in wide71_plan["sources"].items():
    assert (
        _source["weights_sha256"]
        == room62_records[_label]["weights_sha256"]
    )
    assert _source["selected"] == room62_records[_label]["selected"]

_helpers71 = (wide71_dir / "helpers.py").read_text(encoding="utf-8")
assert hashlib.sha256(
    _helpers71.encode()
).hexdigest() == wide71_plan["helpers_sha256"]

exec(compile(
    _helpers71, "g5_random10x20_training", "exec"
), globals())

wide71_models, wide71_records = {}, {}

for _label in WIDE71_ALGORITHMS:
    _folder = wide71_dir / _label
    if (_folder / "experiment.json").is_file():
        _record = json.loads(
            (_folder / "experiment.json").read_text(encoding="utf-8")
        )
        wide71_models[_label] = wide71_restore(
            _label, _folder, _record
        )
        wide71_records[_label] = _record

if (wide71_dir / "comparison.json").is_file():
    wide71_comparison = json.loads(
        (wide71_dir / "comparison.json").read_text(encoding="utf-8")
    )
    assert wide71_comparison["plan_signature"] == wide71_signature

print(
    "Step71 recovery:", len(wide71_models),
    "/3 random10x20 models ready. No training."
)


# G5_STEP72_RESERVED10X20_TEST
step72_dir = Path(wide71_dir) / "step72_reserved_test_v1"
step72_report = json.loads((step72_dir / "results.json").read_text(encoding="utf-8"))
assert step72_report["method"]["plan_signature"] == wide71_signature
assert step72_report["test_cases"] == wide71_plan["reserved_test"]
for _label, _saved_model in step72_report["method"]["models"].items():
    assert _saved_model["selected"] == wide71_records[_label]["selected"]
    assert _saved_model["weights_sha256"] == wide71_records[_label]["weights_sha256"]
print("Step 72 reserved test results restored.")


# G5_STEP73_RANDOM10X30
room73_dir = Path(indoor5_save_dir) / "step73_random10x30_setup_v1"
room73_plan = json.loads((room73_dir / "plan.json").read_text(encoding="utf-8"))
step73_report = json.loads((room73_dir / "checks.json").read_text(encoding="utf-8"))
assert room73_plan["environment"] == {"rows": 10, "cols": 30, "cabinets": 36, "max_actions": 600}
_env73 = RandomRoomBackwardEnv(**room73_plan["environment"])
try:
    _case73 = room73_plan["validation"][0]
    _obs73, _ = _env73.reset(seed=_case73["seed"])
    assert _env73.scenario() == _case73["scenario"]
    assert _env73.observation_space.contains(_obs73)
finally:
    _env73.close()
print("Step 73 setup restored. Ready for Step 74.")


# G5_STEP74_RANDOM10X30_TRAINING
step74_dir = Path(room73_dir) / "step74_training_v1"
plan74 = json.loads((step74_dir / "plan.json").read_text(encoding="utf-8"))
assert plan74["room_plan"] == room73_plan and plan74["source_plan_signature"] == wide71_signature
signature74 = hashlib.sha256(json.dumps(plan74, sort_keys=True).encode()).hexdigest()
_helpers74 = (step74_dir / "helpers.py").read_text(encoding="utf-8")
assert hashlib.sha256(_helpers74.encode()).hexdigest() == plan74["helpers_sha256"]
exec(compile(_helpers74, "step74_helpers", "exec"), globals())

models74, records74 = {}, {}
for _label in ("DQN", "QR-DQN", "PPO"):
    _folder = step74_dir / _label
    _record_path = _folder / "experiment.json"
    if _record_path.is_file():
        _record = json.loads(_record_path.read_text(encoding="utf-8"))
        models74[_label] = load_model74(_label, _folder, _record)
        records74[_label] = _record
print(f"Step 74 recovery: {len(models74)}/3 random 10 x 30 models ready.")


# G5_STEP75_RESERVED10X30_TEST
step75_dir = Path(step74_dir) / "step75_reserved_test_v1"
step75_report = json.loads((step75_dir / "results.json").read_text(encoding="utf-8"))
assert step75_report["method"]["plan_signature"] == signature74
assert step75_report["test_cases"] == plan74["room_plan"]["reserved_test"]
for _label, _saved_model in step75_report["method"]["models"].items():
    assert _saved_model["selected"] == records74[_label]["selected"]
    assert _saved_model["weights_sha256"] == records74[_label]["weights_sha256"]
print("Step 75 reserved test results restored.")


# G5_STEP76_MAP_COMPARISON
step76_dir = Path(indoor5_save_dir) / "step76_map_comparison_v1"
step76_report = json.loads((step76_dir / "results.json").read_text(encoding="utf-8"))
print("Step 76 map comparison restored.")


# G5_STEP77_TIMEOUT_ANALYSIS
step77_dir = Path(indoor5_save_dir) / "step77_random10x30_timeout_analysis_v1"
step77_report = json.loads((step77_dir / "results.json").read_text(encoding="utf-8"))
assert step77_report["source_method"] == step75_report["method"]
print("Step 77 timeout analysis restored.")


# G5_STEP78_TIMEOUT_TRACE
step78_dir = Path(indoor5_save_dir) / "step78_random10x30_trace_v1"
step78_report = json.loads((step78_dir / "actual_traces.json").read_text(encoding="utf-8"))
assert step78_report["source_method"] == step75_report["method"]
print("Step 78 diagnostic paths restored.")


# G5_STEP79_CLASSROOM_DEMO
folder79 = Path(indoor5_save_dir) / "step79_classroom_demo_v1"
html_path79 = folder79 / "firefighting_demo.html"
assert html_path79.is_file()
print("Step 79 classroom demo available:", html_path79)


# G5_STEP80_FIXED_VOTE
step80_dir = Path(indoor5_save_dir) / "step80_fixed_vote_comparison_v1"
step80_report = json.loads((step80_dir / "results.json").read_text(encoding="utf-8"))
assert step80_report["method"]["source"] == step75_report["method"]
print("Step 80 vote comparison restored.")


# G5_STEP81_FINAL_EVIDENCE
step81_dir = Path(indoor5_save_dir) / "step81_final_evidence_v1"
step81_report = json.loads((step81_dir / "manifest.json").read_text(encoding="utf-8"))
print("Step 81 evidence folder:", step81_dir)
