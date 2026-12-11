
import json, hashlib, shutil
import numpy as np
import torch
from pathlib import Path
from copy import deepcopy
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

def pilot58_json(path, data):
    pending = path.with_name(path.name+".pending")
    pending.write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    pending.replace(path)
    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == data

def pilot58_evaluate(model, cases):
    env = RandomRoomBackwardEnv(**pilot58_plan["environment"])
    rows = []
    try:
        for case in cases:
            obs, _ = env.reset(seed=case["seed"])
            assert env.scenario() == case["scenario"]
            total = 0.

            for _ in range(env.max_steps):
                prediction, _ = model.predict(
                    obs, deterministic=True
                )
                action = int(np.asarray(prediction).item())
                obs, reward, term, trunc, info = env.step(action)
                total += float(reward)
                if term or trunc:
                    break

            row = {
                "seed": case["seed"],
                "repeat": 0,
                "steps": int(info["steps"]),
                "return": total,
                "success": bool(info["is_success"]),
                "collision": bool(info["collision"]),
                "fire_entry_attempt": bool(info["fire_entry_attempt"]),
                "timeout": bool(trunc),
                "backward_attempts": info["backward_attempts"],
                "backward_moves": info["backward_moves"],
            }
            assert term or trunc
            assert sum(row[k] for k in [
                "success", "collision",
                "fire_entry_attempt", "timeout"
            ]) == 1
            rows.append(row)
    finally:
        env.close()
    return rows

class Pilot58Checkpoint(BaseCallback):
    def __init__(self):
        super().__init__()
        self.history = []
        self.best_score = None
        self.best_parameters = None
        self.selected = None

    def evaluate_now(self, phase="checkpoint"):
        rows = pilot58_evaluate(
            self.model, pilot58_plan["validation"]
        )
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
            self.best_parameters = deepcopy(
                self.model.get_parameters()
            )

        print(
            f"{phase}: step={record['step']}, "
            f"six-action PPO validation={score[0]}/50, "
            f"return={score[1]:.3f}",
            flush=True
        )
        return rows

    def _on_step(self):
        if self.num_timesteps % 10000 == 0:
            self.evaluate_now()
        return True

def pilot58_restore(record):
    assert record["plan_signature"] == pilot58_signature
    assert record["algorithm"] == "PPO"
    assert record["actions"] == 6 and record["seed"] == 42
    assert (
        record["actual_training_steps"]
        == pilot58_plan["budget"]
    )

    weights_path = pilot58_dir / "policy_weights.pt"
    assert hashlib.sha256(
        weights_path.read_bytes()
    ).hexdigest() == record["weights_sha256"]
    assert hashlib.sha256(
        (pilot58_dir / "training.monitor.csv").read_bytes()
    ).hexdigest() == record["monitor_sha256"]

    weights = torch.load(
        weights_path, map_location="cpu", weights_only=True
    )
    spec = pilot58_plan["specification"]
    env = RandomRoomBackwardEnv(**pilot58_plan["environment"])

    try:
        model = PPO(
            "MlpPolicy", env,
            seed=42, device="cpu", verbose=0,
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

    rows = pilot58_evaluate(
        model, pilot58_plan["validation"]
    )
    assert (
        len(rows)
        == len(record["selected_validation"])
        == len(pilot58_plan["validation"])
    )
    for actual, saved in zip(
        rows, record["selected_validation"]
    ):
        for key in [
            "seed", "steps", "success", "collision",
            "fire_entry_attempt", "timeout",
            "backward_attempts", "backward_moves"
        ]:
            assert actual[key] == saved[key]
        assert np.isclose(
            actual["return"], saved["return"],
            rtol=1e-5, atol=1e-6
        )
    return model
