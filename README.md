# \# Autonomous Firefighting Robots Using Reinforcement Learning

# 

# \## Project Information

# 

# \- Course: BMDS2114 Machine Learning

# \- Institution: Tunku Abdul Rahman University of Management and Technology (TAR UMT)

# \- Semester: 202609

# \- Group: Group 5

# 

# \## Project Overview

# 

# Fire Response G5 is an autonomous firefighting simulation system developed using reinforcement learning. The project investigates the ability of trained agents to navigate indoor environments, avoid obstacles, respond to dynamic fire propagation and extinguish all active fires.

# 

# Three reinforcement learning algorithms and a majority-voting ensemble technique are evaluated through progressive environment scaling, hyperparameter optimisation, observation enhancement, reward optimisation and independent performance evaluation.

# 

# The final system integrates trained models with an interactive Streamlit interface and a 3D firefighting simulation.

# 

# \## Reinforcement Learning Algorithms

# 

# \- Deep Q-Network (DQN)

# \- Quantile Regression Deep Q-Network (QR-DQN)

# \- Proximal Policy Optimization (PPO)

# \- Majority-Voting Ensemble

# 

# The ensemble combines decisions from trained policies and is not an independently trained fourth RL algorithm.

# 

# A predefined rule-based controller is also used as a comparative benchmark.

# 

# \## Key Features

# 

# \- Custom Gymnasium firefighting environment

# \- Progressive environment scaling from 3 x 3 to 10 x 30

# \- Dynamic fire propagation and furniture ignition

# \- Configurable falling-object hazards

# \- Enhanced 25-dimensional observation space

# \- Behaviour-aware reward optimisation

# \- Feature ablation and robustness evaluation

# \- Action budget optimisation

# \- Model checkpoint recovery

# \- Interactive 3D mission replay

# \- Comparative model performance analysis

# \- Large-scale statistical evaluation

# 

# \## Final Deployment Configuration

# 

# | Parameter | Configuration |

# |---|---|

# | Environment size | 10 x 30 |

# | Observation space | 25 dimensions |

# | Action space | 6 discrete actions |

# | Maximum action budget | 300 |

# | Progressive fire propagation | Enabled |

# | Falling-object hazards | Disabled |

# | DQN | Frozen enhanced baseline |

# | QR-DQN | Frozen enhanced baseline |

# | PPO | Behaviour-aware reward model |

# | Model checkpoints | 16 |

# 

# \## Final Evaluation Results

# 

# The combined deployment evaluation covers 17,100 unique room seeds and 51,300 evaluation episodes.

# 

# | Evaluation | Rooms | Episodes | DQN | QR-DQN | PPO |

# |---|---:|---:|---:|---:|---:|

# | Step 106D | 100 | 300 | 100.00% | 97.00% | 98.00% |

# | Step 106E | 1,000 | 3,000 | 97.50% | 95.10% | 96.20% |

# | Step 106F | 10,000 | 30,000 | 96.96% | 94.99% | 96.28% |

# | Step 106G | 6,000 | 18,000 | 97.02% | 94.90% | 96.40% |

# | Combined | 17,100 | 51,300 | 97.03% | 94.98% | 96.33% |

# 

# \### Overall Performance

# 

# \- Successful episodes: 49,305

# \- Unsuccessful episodes: 1,995

# \- Pooled success rate: 96.11%

# \- Rooms where all three controllers failed: 34

# 

# Step 106D represents the selected 300-action configuration from the action budget comparison. Steps 106E to 106G provide additional evaluation on separate room seeds.

# 

# Step 106G reports 6,000 completed rooms recovered from the originally planned 50,000-room experiment.

# 

# The pooled success rate is a descriptive summary across the three controllers, rather than the performance of an individual controller.

# 

# \### Main Findings

# 

# \- DQN achieved the highest pooled mission success rate.

# \- PPO required the fewest average actions among successful missions in Step 106F.

# \- Enhanced observations substantially improved DQN and QR-DQN performance in the primary benchmark.

# \- Feature ablation identified the importance of thermal information and movement history.

# \- Statistical comparisons in Step 106F used Wilson confidence intervals, exact paired McNemar tests and Holm correction.

# 

# \## System Interface

# 

# \### Mission Control

# 

# Configure firefighting missions, select trained controllers and observe autonomous robot behaviour through interactive 3D replay.

# 

# \### Model Comparison

# 

# Compare trained controllers using matched room configurations, mission outcomes, action efficiency and failure diagnostics.

# 

# \### Research Lab

# 

# Explore model development, feature ablation, deployment reliability, statistical comparisons and experimental limitations.

# 

# \## Repository Structure

# 

# ```text

# G5-Autonomous-Firefighting-Robots/

# │

# ├── README.md

# ├── Machine\_Learning.ipynb

# ├── .gitignore

# ├── .gitattributes

# │

# └── ML\_G5/

# &#x20;   ├── G5\_Final\_Refactoring\_20261209T051609\_116794Z/

# &#x20;   │   ├── Final\_Project/

# &#x20;   │   └── UI\_Working\_Source/

# &#x20;   │       ├── app\_fire\_map.py

# &#x20;   │       ├── replay\_with\_fire\_map.html

# &#x20;   │       └── ui\_integrity.json

# &#x20;   │

# &#x20;   └── v2\_5x5\_20261204T084101\_693090Z/

# ```

# 

# The project resource folders contain trained model checkpoints, simulation resources, historical experiments and saved evaluation results.

# 

# \## Technologies Used

# 

# \- Python

# \- Google Colab

# \- Google Drive

# \- Gymnasium

# \- PyTorch

# \- Stable-Baselines3

# \- SB3-Contrib

# \- NumPy

# \- Pandas

# \- Matplotlib

# \- Streamlit

# \- HTML, CSS and JavaScript

# 

# \## Running the System

# 

# \### Step 1: Download the Repository

# 

# Download or clone this repository and retain the original folder names and internal directory structure.

# 

# \### Step 2: Prepare Google Drive

# 

# Upload the complete ML\_G5 folder to the root of your Google Drive.

# 

# The expected Colab paths are:

# 

# ```text

# /content/drive/MyDrive/ML\_G5/

# ```

# 

# Ensure both project resource folders are available inside ML\_G5.

# 

# Avoid renaming files or modifying the saved model checkpoints and integrity manifests.

# 

# \### Step 3: Open the Notebook

# 

# Open Machine\_Learning.ipynb using Google Colab.

# 

# Connect to a Colab runtime and authorise Google Drive access when required.

# 

# \### Step 4: Restore the Final Project

# 

# Locate and execute the Final Recovery section.

# 

# This section is intended to restore the saved project resources and trained model checkpoints.

# 

# Ensure that recovery completes successfully before launching the interface.

# 

# \### Step 5: Launch the Final Interface

# 

# Locate and execute:

# 

# Final UI - Unified Fire Response G5 System

# 

# Open the Streamlit interface using the access method displayed by the notebook.

# 

# The final interface uses previously trained model checkpoints. Additional model training and large-scale evaluation are not required for the demonstration.

# 

# \### Important Notes

# 

# \- Do not use Run All for a standard demonstration.

# \- Historical training and evaluation cells are retained as research evidence.

# \- Preserve existing notebook outputs.

# \- The final launcher depends on the expected Google Drive directory structure and required resource files.

# \- The repository is intended for the Google Colab execution environment.

# \- Execution in a separate environment may require additional configuration.

# 

# \## Research Limitations

# 

# \- The system is a simulation-based research prototype.

# \- Partial observability may affect navigation in complex environments.

# \- Movement loops and repeated blockages remain possible.

# \- The selected 300-action budget is not proven to be globally optimal.

# \- Alternative action budgets were not compared across the subsequent 17,000 evaluation rooms.

# \- The final deployment configuration was evaluated with falling-object hazards disabled.

# \- Step 106G was limited by available evaluation time.

# \- Physical firefighting robot deployment has not been validated.

# 

# \## Future Improvements

# 

# \- Improved fire propagation and smoke simulation

# \- Enhanced sensor integration

# \- Adaptive model selection

# \- Further behaviour-aware reward optimisation

# \- Adaptive action budgets

# \- Expanded training and independent evaluation

# \- Multi-agent firefighting coordination

# \- Controlled physical robot implementation

# 

# \## Project Members

# 

# \- Tan Xiong Hing

# \- Wong Jin Song

# \- Sim Jia Xiong

# 

# \## Academic Documentation

# 

# The final project report contains the complete methodology, experimental results, mathematical formulations, statistical analysis and academic references.

# 

# The presentation slides and demonstration video are provided separately as part of the project submission.

# 

# \## Disclaimer

# 

# This project was developed for academic research and educational demonstration. It is not a certified real-world firefighting system and should not be used for actual emergency operations.

