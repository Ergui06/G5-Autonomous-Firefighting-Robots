
import json, hashlib, shutil
import numpy as np
import torch
from pathlib import Path
from copy import deepcopy
from time import perf_counter
from stable_baselines3 import DQN, PPO
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

ROOM55_ALGORITHMS = {
    "DQN": DQN, "QR-DQN": QRDQN, "PPO": PPO
}

def room55_json(path, data):
    pending = path.with_name(path.name+".pending")
    pending.write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    pending.replace(path)

def room55_geometry(scene):
    # Hold out entrance + furniture layout, regardless of fire position.
    keys = [
        "rows", "cols", "entrance",
        "initial_heading", "cabinets"
    ]
    return json.dumps(
        {k: scene[k] for k in keys}, sort_keys=True
    )

def room55_cases(settings, count, first_seed, used):
    env = RandomRoomFireEnv(**settings)
    cases, seed = [], first_seed
    try:
        while len(cases) < count:
            env.reset(seed=seed)
            scene = env.scenario()
            geometry = room55_geometry(scene)
            if geometry not in used:
                used.add(geometry)
                cases.append({
                    "seed": seed, "scenario": scene
                })
            seed += 1
            if seed-first_seed > 10000:
                raise RuntimeError(
                    "Could not build unique evaluation layouts."
                )
    finally:
        env.close()
    return cases

class Room55TrainingEnv(RandomRoomFireEnv):
    def __init__(self, settings, excluded):
        self.excluded = set(excluded)
        super().__init__(**settings)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(
            seed=seed, options=options
        )
        for _ in range(500):
            if room55_geometry(
                self.scenario()
            ) not in self.excluded:
                return obs, info

            # Continue RNG stream, without reseeding each episode.
            obs, info = super().reset()

        raise RuntimeError(
            "Could not sample a non-reserved training layout."
        )

def room55_evaluate(model, cases, repeats=1):
    env = RandomRoomFireEnv(
        **room55_plan["environment"]
    )
    rng = np.random.default_rng(20261206)
    rows = []

    try:
        for case in cases:
            for repeat in range(repeats):
                obs, _ = env.reset(seed=case["seed"])
                assert env.scenario() == case["scenario"], (
                    "Scenario changed since plan creation."
                )
                total = 0.

                for _ in range(env.max_steps):
                    if model is None:
                        action = int(
                            rng.integers(env.action_space.n)
                        )
                    else:
                        prediction, _ = model.predict(
                            obs, deterministic=True
                        )
                        action = int(
                            np.asarray(prediction).item()
                        )

                    obs, reward, terminated, truncated, info = (
                        env.step(action)
                    )
                    total += float(reward)
                    if terminated or truncated:
                        break

                assert terminated or truncated
                assert not info["entered_active_fire"]

                row = {
                    "seed": case["seed"],
                    "repeat": repeat,
                    "steps": int(info["steps"]),
                    "return": total,
                    "success": bool(info["is_success"]),
                    "collision": bool(info["collision"]),
                    "fire_entry_attempt": bool(
                        info["fire_entry_attempt"]
                    ),
                    "timeout": bool(truncated),
                }
                assert sum(row[k] for k in [
                    "success", "collision",
                    "fire_entry_attempt", "timeout"
                ]) == 1
                rows.append(row)
    finally:
        env.close()

    return rows

def room55_summary(rows):
    successes = [r for r in rows if r["success"]]
    out = {
        k: float(100*np.mean([r[k] for r in rows]))
        for k in [
            "success", "collision",
            "fire_entry_attempt", "timeout"
        ]
    }
    out.update(
        cases=len(rows),
        mean_return=float(
            np.mean([r["return"] for r in rows])
        ),
        successful_actions=(
            float(np.mean([
                r["steps"] for r in successes
            ])) if successes else None
        )
    )
    return out

class Room55Checkpoint(BaseCallback):
    def __init__(self):
        super().__init__()
        self.history = []
        self.best_score = None
        self.best_parameters = None
        self.selected = None

    def evaluate_now(self, phase="checkpoint"):
        rows = room55_evaluate(
            self.model, room55_plan["validation"]
        )
        summary = room55_summary(rows)
        record = {
            "step": int(self.model.num_timesteps),
            "phase": phase,
            **summary
        }
        self.history.append(record)

        score = (
            sum(r["success"] for r in rows),
            summary["mean_return"]
        )
        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.best_parameters = deepcopy(
                self.model.get_parameters()
            )
            self.selected = dict(record)

        print(
            f"{phase}: step={record['step']}, "
            f"validation success={score[0]}/{len(rows)}, "
            f"collision={summary['collision']:.1f}%, "
            f"fire-entry={summary['fire_entry_attempt']:.1f}%, "
            f"return={summary['mean_return']:.3f}",
            flush=True
        )
        return rows

    def _on_step(self):
        if (
            self.num_timesteps
            % room55_plan["check_every"] == 0
        ):
            self.evaluate_now()
        return True

def room55_weights(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.policy.state_dict().items()
    }

def room55_restore(label, folder, record):
    assert record["plan_signature"] == room55_signature
    assert record["algorithm"] == label
    assert (
        record["actual_training_steps"]
        == room55_plan["budget"]
    )

    weights_file = folder / "policy_weights.pt"
    assert hashlib.sha256(
        weights_file.read_bytes()
    ).hexdigest() == record["weights_sha256"]
    assert hashlib.sha256(
        (folder / "training.monitor.csv").read_bytes()
    ).hexdigest() == record["monitor_sha256"]

    weights = torch.load(
        weights_file,
        map_location="cpu",
        weights_only=True
    )
    spec = room55_plan["specifications"][label]
    env = RandomRoomFireEnv(
        **room55_plan["environment"]
    )

    try:
        model = ROOM55_ALGORITHMS[label](
            "MlpPolicy", env,
            seed=room55_plan["seed"],
            device="cpu", verbose=0,
            policy_kwargs=deepcopy(spec["policy_kwargs"]),
            **deepcopy(spec["learning_settings"])
        )
        model.policy.load_state_dict(
            weights["selected"], strict=True
        )
        model.policy.set_training_mode(False)
    finally:
        env.close()

    assert all(
        torch.equal(
            value,
            model.policy.state_dict()[key].detach().cpu()
        )
        for key, value in weights["selected"].items()
    )

    rows = room55_evaluate(
        model, room55_plan["validation"]
    )
    assert len(rows) == len(record["selected_validation"])

    for actual, saved in zip(
        rows, record["selected_validation"]
    ):
        for key in [
            "seed", "steps", "success", "collision",
            "fire_entry_attempt", "timeout"
        ]:
            assert actual[key] == saved[key], (
                f"Restored result differs: {label}, {key}"
            )
        assert np.isclose(
            actual["return"], saved["return"],
            rtol=1e-5, atol=1e-6
        )

    model.restored_for_evaluation_only = True
    return model
