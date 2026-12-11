
import hashlib
from copy import deepcopy

import numpy as np
import torch

def evaluate74(model, cases, repeats=1):
    env = RandomRoomBackwardEnv(**plan74["room_plan"]["environment"])
    rng = np.random.default_rng(20261207)
    rows = []
    try:
        for case in cases:
            for repeat in range(repeats):
                obs, _ = env.reset(seed=case["seed"])
                assert env.scenario() == case["scenario"]
                total_reward = 0.0

                for _ in range(env.max_steps):
                    if model is None:
                        action = int(rng.integers(6))
                    else:
                        action = int(np.asarray(model.predict(obs, deterministic=True)[0]).item())

                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += float(reward)
                    assert not info["entered_active_fire"]
                    if terminated or truncated:
                        break

                assert terminated or truncated
                row = {
                    "seed": case["seed"], "repeat": repeat, "steps": int(info["steps"]),
                    "success": bool(info["is_success"]), "collision": bool(info["collision"]),
                    "fire_entry_attempt": bool(info["fire_entry_attempt"]),
                    "timeout": bool(truncated), "return": total_reward,
                    "backward_moves": int(info["backward_moves"]),
                    "backward_attempts": int(info["backward_attempts"]),
                }
                assert sum(row[key] for key in (
                    "success", "collision", "fire_entry_attempt", "timeout"
                )) == 1
                rows.append(row)
    finally:
        env.close()
    return rows

def make_model74(label, env):
    spec = plan74["specifications"][label]
    return WIDE71_ALGORITHMS[label](
        "MlpPolicy", env, seed=plan74["seed"], device="cpu", verbose=0,
        policy_kwargs=deepcopy(spec["policy_kwargs"]),
        **deepcopy(spec["learning_settings"])
    )

def load_model74(label, folder, record):
    assert record["algorithm"] == label and record["plan_signature"] == signature74
    archive = folder / "policy_weights.pt"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == record["weights_sha256"]
    state = torch.load(archive, map_location="cpu", weights_only=True)["selected"]
    env = RandomRoomBackwardEnv(**plan74["room_plan"]["environment"])
    try:
        model = make_model74(label, env)
        model.policy.load_state_dict(state, strict=True)
        model.policy.set_training_mode(False)
        return model
    finally:
        env.close()
