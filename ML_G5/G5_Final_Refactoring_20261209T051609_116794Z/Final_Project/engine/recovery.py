
"""
G5 Autonomous Firefighting Robot
Final recovery module.

Loads previously trained models.
Does not perform training.
"""

import json
import hashlib
import importlib.util
import sys

from pathlib import Path


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

ENGINE_ROOT = PROJECT_ROOT / "engine"

FROZEN_ROOT = ENGINE_ROOT / "frozen_package"


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(

            lambda: file.read(1024 * 1024),

            b""

        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(

        Path(path).read_text(
            encoding="utf-8"
        )
    )


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(

        name,

        str(path)
    )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def verify_project():

    manifest = read_json(

        ENGINE_ROOT / "recovery_integrity.json"
    )

    for relative, expected in manifest.items():

        path = PROJECT_ROOT / relative

        if not path.is_file():

            raise FileNotFoundError(path)

        actual = sha256_file(path)

        assert actual == expected, (

            "Integrity mismatch",

            relative
        )

    return len(manifest)


def verify_policy(model, expected):

    import torch

    actual = model.policy.state_dict()

    assert set(actual) == set(expected)

    for key in expected:

        assert torch.equal(

            actual[key].detach().cpu(),

            expected[key].detach().cpu()

        ), key


def restore_project(verbose=True):

    import torch

    sys.dont_write_bytecode = True

    torch.set_num_threads(1)

    checked = verify_project()

    if verbose:

        print("Project integrity:", checked, "PASS")

    # Import the verified core using its expected name.
    # The advanced environment depends on this module.

    core = import_module(

        "g5_frozen_core",

        FROZEN_ROOT / "firefighting_core.py"
    )

    assert core.verify_bundle() == 168

    assert len(core.MODEL_MAP) == 10

    advanced = import_module(

        "g5_advanced_fire_env",

        ENGINE_ROOT / "advanced_fire_env.py"
    )

    rules = read_json(

        PROJECT_ROOT

        / "results"

        / "Step102B"

        / "advanced_rules.json"
    )

    assert sha256_file(

        ENGINE_ROOT / "advanced_fire_env.py"

    ) == rules["source_sha256"]

    if verbose:

        print("Frozen core: 168/168 PASS")

        print("Advanced environment: VERIFIED")

    # Restore all 10 original model archives.

    frozen = {}

    for label, item in core.MODEL_MAP.items():

        archive = FROZEN_ROOT / item["archive"]

        assert sha256_file(archive) == (

            item["weights_sha256"]
        )

        expected = torch.load(

            archive,

            map_location="cpu",

            weights_only=True

        )["selected"]

        model = core.get_model(label)

        verify_policy(model, expected)

        assert model.action_space.n == 6

        frozen[label] = model

        if verbose:

            print("RESTORED:", label)

    assert len(frozen) == 10

    # Restore the six Step105C checkpoints.

    model_manifest = read_json(

        PROJECT_ROOT

        / "models"

        / "model_manifest.json"
    )

    experimental = {}

    for record in model_manifest[
        "experimental_models"
    ]:

        algorithm = record["algorithm"]

        group = record["group"]

        checkpoint = (

            PROJECT_ROOT

            / record["checkpoint"]
        )

        weights = (

            PROJECT_ROOT

            / record["weights"]
        )

        assert sha256_file(checkpoint) == (

            record["checkpoint_sha256"]
        )

        assert sha256_file(weights) == (

            record["weights_sha256"]
        )

        original = frozen[

            f"{algorithm} | Enhanced 25D"
        ]

        model = type(original).load(

            str(checkpoint),

            device="cpu"
        )

        expected = torch.load(

            weights,

            map_location="cpu",

            weights_only=True
        )

        verify_policy(model, expected)

        assert model.observation_space.shape == (25,)

        assert model.action_space.n == 6

        experimental[(algorithm, group)] = model

        if verbose:

            print("RESTORED:", algorithm, "|", group)

    assert len(experimental) == 6

    recommendations = model_manifest[
        "advanced_qualified_models"
    ]

    results = read_json(

        PROJECT_ROOT

        / "results"

        / "Step105D"

        / "results.json"
    )

    assert recommendations == (
        results["recommended_models"]
    )

    if verbose:

        print("\nFrozen models: 10/10 RESTORED")

        print("Fine-tuned models: 6/6 RESTORED")

        print("Saved results: LOADED")

        print("Training performed: NO")

    return {

        "root": PROJECT_ROOT,

        "core": core,

        "advanced": advanced,

        "frozen_models": frozen,

        "experimental_models": experimental,

        "recommendations": recommendations,

        "evaluation_results": results,

        "verified_files": checked
    }


def select_model(
    restored,
    algorithm,
    version="Reward 25D"
):

    frozen = restored["frozen_models"]

    experimental = restored[
        "experimental_models"
    ]

    if version == "Enhanced 25D":

        return frozen[
            f"{algorithm} | Enhanced 25D"
        ]

    if version == "Reward 25D":

        return experimental[
            (algorithm, "Behaviour-aware Reward")
        ]

    if version == "Control 25D":

        return experimental[
            (algorithm, "Fine-tuning Control")
        ]

    if version == "Qualified 25D":

        group = restored["recommendations"][
            algorithm
        ]

        if group == "Frozen Baseline":

            return frozen[
                f"{algorithm} | Enhanced 25D"
            ]

        return experimental[
            (algorithm, group)
        ]

    if version in ("Original", "Trained 7D"):

        return frozen[
            f"{algorithm} | {version}"
        ]

    raise ValueError(
        f"Unknown model version: {version}"
    )


def create_environment(
    restored,
    dimensions=25
):

    return restored["advanced"].make_advanced_env(

        dimensions=dimensions,

        progressive_fire=True,

        falling_objects=True
    )
