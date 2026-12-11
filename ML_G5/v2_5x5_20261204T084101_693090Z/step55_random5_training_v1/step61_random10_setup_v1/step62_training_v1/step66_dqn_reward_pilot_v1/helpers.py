
import json, hashlib
import numpy as np
import torch
from pathlib import Path
from copy import deepcopy
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

class RewardPilot66Env(RandomRoomBackwardEnv):
    def __init__(
        self, settings, excluded=(),
        loop_cost=.05, unsafe_extra=1.
    ):
        self.excluded = set(excluded)
        self.loop_cost = loop_cost
        self.unsafe_extra = unsafe_extra
        super().__init__(**settings)

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)

        for _ in range(500):
            if room61_geometry(self.scenario()) not in self.excluded:
                self.move_history = [self.position]
                self.loop_events = 0
                self.extra_cost_total = 0.
                return obs, info
            obs, info = super().reset()

        raise RuntimeError(
            "Could not sample a non-reserved layout."
        )

    def step(self, action):
        before = self.position
        obs, base_reward, term, trunc, info = super().step(action)
        loop = False

        if self.position != before:
            # First retreat receives no extra loop penalty.
            # A -> B -> A -> B is repeated travel.
            history = self.move_history
            loop = (
                len(history) == 3
                and history[0] == history[2]
                and self.position == history[1]
            )
            self.move_history = (
                history + [self.position]
            )[-3:]

        extra = (
            self.loop_cost * float(loop)
            + self.unsafe_extra * float(
                info["collision"] or info["fire_entry_attempt"]
            )
        )

        self.loop_events += int(loop)
        self.extra_cost_total += extra

        info.update(
            base_reward=float(base_reward),
            extra_reward_penalty=float(extra),
            loop_penalty_events=self.loop_events,
            extra_reward_penalty_total=float(self.extra_cost_total)
        )

        return obs, float(base_reward-extra), term, trunc, info


def pilot66_json(path, data):
    pending = path.with_name(path.name+".pending")
    pending.write_text(
        json.dumps(data, indent=2), encoding="utf-8"
    )
    pending.replace(path)
    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == data


class Pilot66Checkpoint(BaseCallback):
    def __init__(self):
        super().__init__()
        self.history = []
        self.best_score = None
        self.best_weights = None
        self.selected = None

    def evaluate_now(self, phase="checkpoint"):
        # Evaluation uses ORIGINAL reward and physics.
        rows = room62_evaluate(
            self.model, pilot66_plan["validation"]
        )

        success = sum(row["success"] for row in rows)
        unsafe = sum(
            row["collision"] or row["fire_entry_attempt"]
            for row in rows
        )
        mean_return = float(np.mean([
            row["return"] for row in rows
        ]))

        score = (success, -unsafe, mean_return)
        record = {
            "new_training_step": int(self.model.num_timesteps),
            "phase": phase,
            "success_count": success,
            "unsafe_count": unsafe,
            "mean_base_return": mean_return
        }
        self.history.append(record)

        if self.best_score is None or score > self.best_score:
            self.best_score = score
            self.selected = dict(record)
            self.best_weights = room62_weights(self.model)

        print(
            f"{phase}: NEW steps={record['new_training_step']}, "
            f"validation={success}/50, unsafe={unsafe}, "
            f"base return={mean_return:.3f}",
            flush=True
        )
        return rows

    def _on_step(self):
        if self.num_timesteps % pilot66_plan["check_every"] == 0:
            self.evaluate_now()
        return True


def pilot66_restore(record):
    assert record["plan_signature"] == pilot66_signature
    assert (
        record["new_training_steps"]
        == pilot66_plan["new_budget"]
    )
    assert hashlib.sha256(
        (pilot66_dir/"policy_weights.pt").read_bytes()
    ).hexdigest() == record["weights_sha256"]
    assert hashlib.sha256(
        (pilot66_dir/"training.monitor.csv").read_bytes()
    ).hexdigest() == record["monitor_sha256"]

    weights = torch.load(
        pilot66_dir/"policy_weights.pt",
        map_location="cpu", weights_only=True
    )
    spec = pilot66_plan["specification"]
    env = RandomRoomBackwardEnv(**pilot66_plan["environment"])

    try:
        model = DQN(
            "MlpPolicy", env, seed=42,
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

    rows = room62_evaluate(
        model, pilot66_plan["validation"]
    )
    assert len(rows) == len(
        record["selected_validation"]
    ) == 50

    for actual, saved in zip(
        rows, record["selected_validation"]
    ):
        for key in [
            "seed", "repeat", "steps", "success",
            "collision", "fire_entry_attempt", "timeout",
            "backward_attempts", "backward_moves"
        ]:
            assert actual[key] == saved[key]

        assert np.isclose(
            actual["return"], saved["return"],
            rtol=1e-5, atol=1e-6
        )

    model.restored_for_evaluation_only = True
    return model
