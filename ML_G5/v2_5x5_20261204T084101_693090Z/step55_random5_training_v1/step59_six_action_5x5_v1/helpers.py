
import json, hashlib
import numpy as np
import torch
from copy import deepcopy
from pathlib import Path
from stable_baselines3 import DQN
from sb3_contrib import QRDQN
from stable_baselines3.common.callbacks import BaseCallback

BACKWARD59_ALGORITHMS = {
    "DQN": DQN, "QR-DQN": QRDQN
}

def backward59_json(path, data):
    pending = path.with_name(path.name+".pending")
    pending.write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    pending.replace(path)
    assert json.loads(path.read_text(encoding="utf-8")) == data

class Backward59Checkpoint(BaseCallback):
    def __init__(self, label):
        super().__init__()
        self.label = label
        self.history = []
        self.best_score = None
        self.best_parameters = None
        self.selected = None

    def evaluate_now(self, phase="checkpoint"):
        rows = pilot58_evaluate(
            self.model, pilot58_plan["validation"]
        )
        score = (
            sum(row["success"] for row in rows),
            float(np.mean([row["return"] for row in rows]))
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
            f"{self.label} six actions | {phase}: "
            f"step={record['step']}, "
            f"validation={score[0]}/50, "
            f"return={score[1]:.3f}",
            flush=True
        )
        return rows

    def _on_step(self):
        if (
            self.num_timesteps
            % backward59_plan["check_every"] == 0
        ):
            self.evaluate_now()
        return True

def backward59_weights(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.policy.state_dict().items()
    }

def backward59_restore(label, folder, record):
    assert record["plan_signature"] == backward59_signature
    assert record["algorithm"] == label
    assert record["actions"] == 6 and record["seed"] == 42
    assert (
        record["actual_training_steps"]
        == backward59_plan["budget"]
    )

    assert hashlib.sha256(
        (folder / "policy_weights.pt").read_bytes()
    ).hexdigest() == record["weights_sha256"]
    assert hashlib.sha256(
        (folder / "training.monitor.csv").read_bytes()
    ).hexdigest() == record["monitor_sha256"]

    weights = torch.load(
        folder / "policy_weights.pt",
        map_location="cpu", weights_only=True
    )
    spec = backward59_plan["specifications"][label]
    env = RandomRoomBackwardEnv(
        **backward59_plan["environment"]
    )
    try:
        model = BACKWARD59_ALGORITHMS[label](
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
    assert len(rows) == len(record["selected_validation"]) == 50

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

    model.restored_for_evaluation_only = True
    return model
