# G5 Autonomous Firefighting Robots Using Reinforcement Learning

## How to run

Open G5_Final_ML.ipynb in Google Colab.

Mount Google Drive and execute the notebook cells in order.
If the folder was moved, update the PROJECT path.

No neural-network training is required for inference.

## Main files

- G5_Final_ML.ipynb:
  Clean inference and results launcher.

- firefighting_core.py:
  Original environment hierarchy, 7D/14D/25D
  observations, frozen model loader and evaluation helpers.

- Models:
  Ten verified frozen model archives.

- Results:
  Copies of existing experimental evidence.

- Research:
  Source-only historical research notebook.
  Some historical cells still reference the original Drive
  folders and are not intended to be run automatically.

- manifest.json:
  Portable model paths, configuration and test cases.

- runtime_versions.json:
  Reference software versions.

- integrity.json:
  SHA256 file-integrity manifest.

## Environment

- Grid: 10 x 30
- Normal cabinet count: 36
- Maximum actions: 600
- Normal fire spread: action 25
- Extinguishing: Manhattan distance equals 1
- Six possible actions
- Blocked movements consume an action
- Fire spreading under the robot does not terminate the episode

## Model selection

Official selected checkpoints remain unchanged.

Final checkpoints and majority ensemble are retained
as supplementary evaluation configurations.

## Scope

This is a standalone inference package, not a complete
from-scratch training distribution.

The original research notebook and full historical
experiment folders remain unchanged in Google Drive.

Large historical trajectory archives are not duplicated.

Archived experiment JSON files may retain original
absolute paths as research provenance.

## Current status

Packaging and same-runtime smoke tests completed.

Fresh-runtime reproduction is pending Step 101G.

UI and interactive 3D design are intentionally deferred.
