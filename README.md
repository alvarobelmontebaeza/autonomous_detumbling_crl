# autonomous_detumbling_crl

## Overview

This repository implements constrained reinforcement learning for **autonomous satellite detumbling**, built on top of [Isaac Lab](https://isaac-sim.github.io/IsaacLab). A bimanual Kinova Gen3 robot mounted on a free-floating chaser spacecraft starts in contact with a tumbling cube-satellite and must stabilize it by pressing its disk end-effectors against the ±Y faces of the target.

Constraints are enforced via the **CaT (Constraints as Terminations)** algorithm, which converts constraint violations into probabilistic episode terminations. This allows the policy to learn safe behaviors without negative rewards, keeping the reward function fully positive.

This is a focused extract of the broader `autonomous_detumbling_crl` project, containing only the detumbling (`adr_stabilization`) task and the infrastructure required to run it.

**Keywords:** constrained reinforcement learning, satellite detumbling, space robotics, CaT, Isaac Lab, bimanual manipulation

---

## Task

### `Isaac-AdrStabilization-Direct-v0` — Detumbling

The robot starts with its grippers already in contact with the tumbling cube-satellite and must stabilize it (drive angular velocity to zero) without exceeding torque, force, or velocity constraints. No approach or pose tracking — purely a contact/stabilization control problem.

---

## CaT Algorithm

All constraints are handled as probabilistic terminations rather than reward penalties:

```
reward = clip(raw_reward × (1 − cstr_prob), min=0)
dones  = cstr_prob
```

The termination probability for each constraint is computed by normalizing the violation magnitude against a running Polyak-smoothed maximum, then scaling to `[0, max_p]`. The per-environment probability is the max across all active constraints.

---

## Repository Structure

```
autonomous_detumbling_crl/
├── scripts/
│   ├── list_envs.py
│   ├── random_agent.py
│   ├── zero_agent.py
│   └── rsl_rl/
│       ├── train_cat.py          # Train with CaT (uses CaTOnPolicyRunner)
│       ├── play_cat.py           # Visualize a trained policy
│       └── test_detumbling.py    # Evaluation for the stabilization task
└── source/autonomous_detumbling_crl/autonomous_detumbling_crl/
    ├── algorithms/
    │   ├── cat_on_policy_runner.py   # CaT training runner (extends RSL-RL)
    │   └── rsl_rl_cat_vecenv_wrapper.py
    ├── assets/
    │   ├── adr.py                    # KINOVA_BIMANUAL_CFG articulation config
    │   └── data/                     # ADR.usd, target_satellite.usd
    ├── envs/
    │   ├── constrained_rl_env.py     # Base env: CaT step loop
    │   └── constrained_rl_env_cfg.py
    ├── modules/
    │   ├── constraint_manager.py     # CaT class + ConstraintManager
    │   ├── constraint_term_cfg.py    # ConstraintTermCfg dataclass
    │   └── curriculums.py            # Curriculum functions
    └── tasks/direct/
        └── adr_stabilization/        # Detumbling task
            ├── adr_stabilization_env.py
            ├── adr_stabilization_env_cfg.py
            ├── agents/rsl_rl_ppo_cfg.py
            └── constraints/constraints.py
```

`best_models/adr_stabilization/` contains pre-trained checkpoints carried over from the original project.

---

## Installation

1. Install Isaac Lab following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). Conda or uv is recommended.

2. Install the package in editable mode:

    ```bash
    python -m pip install -e source/autonomous_detumbling_crl
    ```

3. Verify the installation by listing available environments:

    ```bash
    python scripts/list_envs.py
    ```

**Note:** the USD asset paths in `assets/adr.py` and `tasks/direct/adr_stabilization/adr_stabilization_env_cfg.py` are currently hardcoded to `/home/alvaro/autonomous_detumbling_crl/...`. Update them if you move this repository elsewhere.

---

## Usage

### Training

```bash
python scripts/rsl_rl/train_cat.py --task=Isaac-AdrStabilization-Direct-v0 --num_envs=4096
```

### Playing a trained policy

```bash
python scripts/rsl_rl/play_cat.py --task=Isaac-AdrStabilization-Direct-v0 --num_envs=32 --load_run=<run_name>
```

### Evaluating with statistics

```bash
python scripts/rsl_rl/test_detumbling.py \
    --task=Isaac-AdrStabilization-Direct-v0 \
    --num_envs=512 \
    --load_run=<run_name>
```

### Zero / random agents

```bash
python scripts/zero_agent.py   --task=Isaac-AdrStabilization-Direct-v0
python scripts/random_agent.py --task=Isaac-AdrStabilization-Direct-v0
```

---

## IDE Setup (Optional)

Run the VSCode task to configure the Python environment:

1. Press `Ctrl+Shift+P` → `Tasks: Run Task` → `setup_python_env`
2. Enter the absolute path to your Isaac Sim installation when prompted.

This generates `.vscode/.python.env` with all Isaac Sim extension paths for Pylance indexing.

---

## Code Formatting

```bash
pip install pre-commit
pre-commit run --all-files
```
