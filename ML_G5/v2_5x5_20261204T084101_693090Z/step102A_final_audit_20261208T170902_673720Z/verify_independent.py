
import sys
import json
import importlib.util

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True
torch.set_num_threads(1)

PROJECT = Path(sys.argv[1])
OUTPUT = Path(sys.argv[2])

assert "models101B" not in globals()
assert "DynamicFireEnv94" not in globals()
assert "core101F" not in globals()

spec = importlib.util.spec_from_file_location(
    "g5_independent_core",
    PROJECT / "firefighting_core.py"
)

core = importlib.util.module_from_spec(spec)

sys.modules[spec.name] = core
spec.loader.exec_module(core)

assert core.verify_bundle() == 168
assert len(core.MODEL_MAP) == 10
assert core.models99B == {}

print("\nIndependent Python process: PASS")
print("Standalone module import: PASS")

validation = core.MANIFEST["validation_cases"]
cases = core.MANIFEST["historical_test_cases"]

assert len(validation) == 50
assert len(cases) == 100

# Environment checks.

for dims in [7, 14, 25]:

    env = core.make_env99A(dims)

    try:

        for case in validation[:5]:

            obs, _ = env.reset(
                seed=case["seed"]
            )

            assert obs.shape == (dims,)
            assert env.observation_space.contains(obs)
            assert env.action_space.n == 6

            assert (
                env.unwrapped.scenario()
                == case["scenario"]
            )

    finally:
        env.close()

    print(f"Environment {dims}D: 5/5 PASS")

# Check every model weight.

for label, item in core.MODEL_MAP.items():

    model = core.get_model(label)

    saved = torch.load(
        PROJECT / item["archive"],
        map_location="cpu",
        weights_only=True
    )["selected"]

    actual = model.policy.state_dict()

    assert set(saved) == set(actual)

    for name in saved:

        assert torch.equal(
            actual[name].detach().cpu(),
            saved[name].detach().cpu()
        )

    print("Model verified:", label)

# Restore historical results.

historical = json.loads(
    (
        PROJECT
        / "Results"
        / "Step99B"
        / "results.json"
    ).read_text()
)

expected = {
    (row["controller"], int(row["seed"])): row
    for row in historical["rooms"]
}

assert len(expected) == 1000

labels = list(dict.fromkeys(
    row["controller"]
    for row in historical["rooms"]
))

assert len(labels) == 10


def compare(actual, expected):

    assert set(expected).issubset(actual), (
        "Missing metrics",
        set(expected) - set(actual)
    )

    for key, value in expected.items():

        if key == "return":

            assert np.isclose(
                actual[key],
                value,
                rtol=1e-7,
                atol=1e-8
            ), (key, actual[key], value)

        else:

            assert actual[key] == value, (
                key, actual[key], value
            )


# Historical reproduction:
# 9 neural controllers + original Guard.

records = []
summary = []

for label in labels:

    rows = []

    print("\nReproducing:", label)

    for i, case in enumerate(cases, 1):

        result, frames = core.run_case(
            label, case
        )

        old = expected[
            (label, int(case["seed"]))
        ]

        assert set(result) == set(old)

        compare(result, old)

        assert len(frames) == (
            result["steps"] + 1
        )

        rows.append(result)

        if i % 25 == 0:
            print(f"Verified {i}/100", flush=True)

    records.extend(rows)

    summary.append({
        "Controller": label,
        "Episodes": len(rows),
        "Matched": len(rows),
        "Success (%)":
            100*np.mean([r["success"] for r in rows])
    })

    print("100/100 PASS")

assert len(records) == 1000

pd.DataFrame(records).to_csv(
    OUTPUT / "historical_reproduced.csv",
    index=False
)

# Corrected Guard reproduction.

guard_path = (
    PROJECT
    / "Results"
    / "Step101A"
    / "Step99B"
    / "corrected_guard_results.csv"
)

guard_expected = {
    int(row["seed"]): row

    for row in pd.read_csv(
        guard_path
    ).to_dict("records")
}

assert len(guard_expected) == 100

guard_rows = []

for case in cases:

    result, frames = core.run_case(
        "Guard-only (corrected)",
        case
    )

    old = dict(
        guard_expected[int(case["seed"])]
    )

    old["controller"] = "Guard-only (corrected)"

    assert set(result) == set(old)

    compare(result, old)

    guard_rows.append(result)

assert len(guard_rows) == 100

pd.DataFrame(guard_rows).to_csv(
    OUTPUT / "corrected_guard_reproduced.csv",
    index=False
)

summary.append({
    "Controller": "Guard-only (corrected)",
    "Episodes": 100,
    "Matched": 100,
    "Success (%)":
        100*np.mean([r["success"] for r in guard_rows])
})

print("\nCorrected Guard: 100/100 PASS")

# DQN 14D validation reproduction.

label14 = "DQN | Fire-Time 14D"

record14 = json.loads(
    (
        (PROJECT / core.MODEL_MAP[label14]["archive"])
        .parent / "experiment.json"
    ).read_text()
)

expected14 = {
    int(row["seed"]): row
    for row in record14["selected_validation"]
}

assert len(expected14) == 50

rows14 = core.evaluate99A(
    core.get_model(label14),
    14,
    validation
)

assert len(rows14) == 50

for row in rows14:
    compare(
        row,
        expected14[int(row["seed"])]
    )

success14 = 100*np.mean(
    [row["success"] for row in rows14]
)

assert np.isclose(
    success14,
    core.MODEL_MAP[label14][
        "expected_validation_success"
    ]
)

summary.append({
    "Controller": label14,
    "Episodes": 50,
    "Matched": 50,
    "Success (%)": success14
})

pd.DataFrame(rows14).to_csv(
    OUTPUT / "dqn14_validation_reproduced.csv",
    index=False
)

print("DQN 14D validation: 50/50 PASS")

# Verify the final package again.

assert core.verify_bundle() == 168

summary_df = pd.DataFrame(summary)

assert summary_df["Matched"].sum() == 1150

summary_df.to_csv(
    OUTPUT / "reproduction_summary.csv",
    index=False
)

# Check library versions.

reference = json.loads(
    (PROJECT / "runtime_versions.json").read_text()
)

versions = {
    name: version(name)
    for name in reference["packages"]
}

result = {
    "independent_python_process": True,
    "fresh_colab_runtime": False,
    "historical_matched": 1000,
    "corrected_guard_matched": 100,
    "dqn14_validation_matched": 50,
    "total_matched": 1150,
    "package_files_verified": 168,
    "model_archives_verified": 10,
    "runtime_versions": versions,
    "training_performed": False
}

(OUTPUT / "verification_results.json").write_text(
    json.dumps(result, indent=2)
)

print("\n", summary_df.to_string(index=False))

print("\nINDEPENDENT REPRODUCTION: 1150/1150 PASS")
