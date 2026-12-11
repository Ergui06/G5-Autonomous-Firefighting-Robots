
import json
import hashlib
import numpy as np
import torch

from pathlib import Path
from copy import deepcopy
from stable_baselines3 import DQN, PPO
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import BaseCallback

WIDE71_ALGORITHMS = {"DQN": DQN, "QR-DQN": QRDQN, "PPO": PPO}

def wide71_json(path, data):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(data, indent=2), encoding="utf-8")
    pending.replace(path)
    assert json.loads(path.read_text(encoding="utf-8")) == data

class Wide71TrainingEnv(RandomRoomBackwardEnv):
    def __init__(self, settings, excluded):
        self.excluded = set(excluded)
        super().__init__(**settings)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        for _ in range(500):
            if room61_geometry(self.scenario()) not in self.excluded:
                return obs, info
            obs, info = super().reset()

        raise RuntimeError("Could not generate a non-reserved training layout.")

def wide71_evaluate(model, cases, repeats=1):
    env = RandomRoomBackwardEnv(**wide71_plan["environment"])
    rng = np.random.default_rng(20261206)
    rows = []

    try:
        for case in cases:
            for repeat in range(repeats):
                obs, _ = env.reset(seed=case["seed"])
                assert env.scenario() == case["scenario"]
                total = 0.

                for _ in range(env.max_steps):
                    if model is None:
                        action = int(rng.integers(6))
                    else:
                        action = int(np.asarray(
                            model.predict(obs, deterministic=True)[0]
                        ).item())

                    obs, reward, term, trunc, info = env.step(action)
                    total += float(reward)
                    assert not info["entered_active_fire"]

                    if term or trunc:
                        break

                assert term or trunc

                row = {
                    "seed": case["seed"],
                    "repeat": repeat,
                    "steps": int(info["steps"]),
                    "return": total,
                    "success": bool(info["is_success"]),
                    "collision": bool(info["collision"]),
                    "fire_entry_attempt": bool(info["fire_entry_attempt"]),
                    "timeout": bool(trunc),
                    "backward_attempts": int(info["backward_attempts"]),
                    "backward_moves": int(info["backward_moves"])
                }

                assert sum(row[k] for k in [
                    "success", "collision", "fire_entry_attempt", "timeout"
                ]) == 1

                rows.append(row)
    finally:
        env.close()

    return rows

def wide71_summary(rows):
    successful = [r for r in rows if r["success"]]

    return {
        "episodes": len(rows),
        **{
            k: float(100 * np.mean([r[k] for r in rows]))
            for k in [
                "success", "collision", "fire_entry_attempt", "timeout"
            ]
        },
        "successful_actions": (
            float(np.mean([r["steps"] for r in successful]))
            if successful else None
        ),
        "mean_return": float(np.mean([r["return"] for r in rows]))
    }

def wide71_weights(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.policy.state_dict().items()
    }

class Wide71Checkpoint(BaseCallback):
    def __init__(self, label):
        super().__init__()
        self.label = label
        self.history = []
        self.best_score = None
        self.best_weights = None
        self.selected = None

    def evaluate_now(self, phase="checkpoint"):
        rows = wide71_evaluate(self.model, wide71_plan["validation"])

        score = (
            sum(r["success"] for r in rows),
            float(np.mean([r["return"] for r in rows]))
        )

        record = {
            "step": int(self.model.num_timesteps),
            "phase": phase,
            "success_count": score[0],
            "mean_return": score[1]
        }
        self.history.append(record)

        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.selected = dict(record)
            self.best_weights = wide71_weights(self.model)

        print(
            f"{self.label} | {phase}: NEW steps={record['step']}, "
            f"validation={score[0]}/50, "
            f"collision={sum(r['collision'] for r in rows)}, "
            f"fire-entry={sum(r['fire_entry_attempt'] for r in rows)}, "
            f"return={score[1]:.3f}",
            flush=True
        )
        return rows

    def _on_step(self):
        if self.num_timesteps % wide71_plan["check_every"] == 0:
            self.evaluate_now()
        return True

def wide71_restore(label, folder, record):
    assert record["plan_signature"] == wide71_signature
    assert record["algorithm"] == label
    assert record["actions"] == 6
    assert record["seed"] == wide71_plan["seed"]
    assert record["actual_training_steps"] == wide71_plan["budget"]
    assert record["source"] == wide71_plan["sources"][label]

    assert hashlib.sha256(
        (folder / "policy_weights.pt").read_bytes()
    ).hexdigest() == record["weights_sha256"]

    assert hashlib.sha256(
        (folder / "training.monitor.csv").read_bytes()
    ).hexdigest() == record["monitor_sha256"]

    weights = torch.load(
        folder / "policy_weights.pt",
        map_location="cpu",
        weights_only=True
    )

    spec = wide71_plan["specifications"][label]
    env = RandomRoomBackwardEnv(**wide71_plan["environment"])

    try:
        model = WIDE71_ALGORITHMS[label](
            "MlpPolicy", env,
            seed=wide71_plan["seed"],
            device="cpu", verbose=0,
            policy_kwargs=deepcopy(spec["policy_kwargs"]),
            **deepcopy(spec["learning_settings"])
        )
        model.policy.load_state_dict(weights["selected"], strict=True)
        model.policy.set_training_mode(False)
    finally:
        env.close()

    actual = wide71_evaluate(model, wide71_plan["validation"])
    assert len(actual) == len(record["selected_validation"]) == 50

    for a, b in zip(actual, record["selected_validation"]):
        for k in [
            "seed", "repeat", "steps", "success", "collision",
            "fire_entry_attempt", "timeout",
            "backward_attempts", "backward_moves"
        ]:
            assert a[k] == b[k], f"Restored result differs: {label}, {k}"

        assert np.isclose(
            a["return"], b["return"], rtol=1e-5, atol=1e-6
        )

    model.restored_for_evaluation_only = True
    return model
