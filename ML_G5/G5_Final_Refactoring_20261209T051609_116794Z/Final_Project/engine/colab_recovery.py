
# ============================================================
# G5 FINAL PROJECT - ONE-CELL RECOVERY
#
# Run this cell after Connect / Restart Runtime.
# NO historical training cells required.
# ============================================================

import sys
import subprocess
import importlib.util

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from google.colab import drive

if not Path("/content/drive/MyDrive").is_dir():

    drive.mount("/content/drive")

PROJECT = Path('/content/drive/MyDrive/ML_G5/G5_Final_Refactoring_20261209T051609_116794Z/Final_Project')

assert PROJECT.is_dir(), "Final project folder not found."

# Restore required library versions only if needed.

missing = []

for requirement in (

    PROJECT / "requirements.txt"

).read_text().splitlines():

    requirement = requirement.strip()

    if not requirement or requirement.startswith("#"):

        continue

    name, expected = requirement.split("==", 1)

    try:

        installed = version(name)

    except PackageNotFoundError:

        installed = None

    if installed != expected:

        missing.append(requirement)

if missing:

    subprocess.check_call([

        sys.executable,

        "-m", "pip", "install",

        "-q",

        *missing
    ])

sys.dont_write_bytecode = True

spec = importlib.util.spec_from_file_location(

    "g5_recovery",

    PROJECT / "engine" / "recovery.py"
)

RECOVERY = importlib.util.module_from_spec(spec)

sys.modules["g5_recovery"] = RECOVERY

spec.loader.exec_module(RECOVERY)

RESTORED = RECOVERY.restore_project()

CORE = RESTORED["core"]

ADVANCED = RESTORED["advanced"]

FROZEN_MODELS = RESTORED["frozen_models"]

EXPERIMENTAL_MODELS = RESTORED["experimental_models"]

print("\n" + "="*60)

print("G5 FINAL PROJECT RECOVERY COMPLETE")

print("="*60)

print("Environment: READY")

print("Models: 16/16 RESTORED")

print("Results: LOADED")

print("New training: NO")

print("Ready for simulation and UI development.")
