import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ML_G5"
PROJECT = DATA / "G5_Final_Refactoring_20261209T051609_116794Z"

os.environ["G5_PROJECT_ROOT"] = str(PROJECT / "Final_Project")
os.environ["G5_BENCHMARK_ROOT"] = str(DATA / "v2_5x5_20261204T084101_693090Z")

APP = PROJECT / "UI_Working_Source" / "app_fire_map.py"
runpy.run_path(str(APP), run_name="__main__")
