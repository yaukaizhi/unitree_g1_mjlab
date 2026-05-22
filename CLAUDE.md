# CLAUDE.md — Orientation for Future Sessions

Quick-start context so a fresh Claude Code session can be productive without
re-exploring the tree. For human-facing usage, see [README.md](README.md).

## What this is

Reinforcement-learning framework for Unitree robots built on
[**mjlab**](https://github.com/mujocolab/mjlab) (MuJoCo-backed, Isaac-Lab-style API)
and [**rsl_rl**](https://github.com/leggedrobotics/rsl_rl) (PPO). Workflow:
**Train → Play → Sim2Real** (deploy compiled C++ binary to physical robot or
`unitree_mujoco` sim).

This repo is a downstream copy of `unitreerobotics/unitree_rl_mjlab`, which is
tracked as the `upstream` git remote. Pull from there to sync; push to `origin`.

## Stack

- Python **3.11**
- `mjlab==1.2.0` — task framework
- `mujoco-warp==3.5.0` — GPU physics
- `rsl_rl` — RL algorithms (PPO)
- C++ deployment via `unitree_sdk2` + `cyclonedds` (real robot only)

System deps (Ubuntu 22.04 + NVIDIA driver ≥550) in [doc/setup_en.md](doc/setup_en.md).

## Supported robots

| Quadrupeds | Humanoids |
|------------|-----------|
| Go2, A2, As2, R1 | G1, G1_23DoF, H1_2, H2 |

MJCF descriptions live in [src/assets/robots/unitree_<name>/](src/assets/robots/).

## Repository layout

```
unitree_rl_mjlab/
├── scripts/               # Python entry points (see "Common commands")
├── src/
│   ├── assets/
│   │   ├── robots/        # Per-robot MJCF + meshes
│   │   └── motions/       # Reference motion data (csv → npz)
│   └── tasks/
│       ├── velocity/      # Velocity-tracking tasks; configs at config/<robot>/
│       └── tracking/      # Motion-imitation tasks (G1, G1_23DoF only)
├── deploy/                # C++ control binaries for real robots
│   └── robots/<robot>/    # cmake project per robot (build/ is gitignored)
├── simulate/              # unitree_mujoco bridge (C++ sim) — build dir gitignored
├── doc/                   # setup_en.md, setup_zh.md, GIFs
├── logs/                  # rsl_rl training output (gitignored)
└── README.md              # Canonical usage guide
```

Each task module under `src/tasks/<type>/` follows the same three-folder shape:

- `config/<robot>/` — per-robot env + agent config classes
- `mdp/` — observation, reward, termination, command, event terms
- `rl/` — rsl_rl runner / policy wiring

## Common commands

```bash
# Install (editable)
pip install -e .

# List all registered tasks
python scripts/list_envs.py

# Train velocity-tracking policy (G1, single GPU)
python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096

# Multi-GPU
python scripts/train.py Unitree-G1-Flat --gpu-ids 0 1 --env.scene.num-envs=4096

# Visualize trained policy
python scripts/play.py Unitree-G1-Flat \
    --checkpoint_file=logs/rsl_rl/g1_velocity/<date_time>/model_<iter>.pt

# Motion imitation (G1)
python scripts/csv_to_npz.py --input-file src/assets/motions/g1/dance1_subject2.csv \
    --output-name dance1_subject2.npz --input-fps 30 --output-fps 50 --robot g1
python scripts/train.py Unitree-G1-Tracking-No-State-Estimation \
    --motion_file=src/assets/motions/g1/dance1_subject2.npz --env.scene.num-envs=4096
```

Available velocity tasks: `Unitree-{Go2,G1,G1-23Dof,H1_2,A2,R1}-Flat`
Available tracking tasks: `Unitree-G1-Tracking-No-State-Estimation`,
`Unitree-G1-23Dof-Tracking-No-State-Estimation`

## Outputs

- Checkpoints → `logs/rsl_rl/<robot>_(velocity|tracking)/<date_time>/model_<iter>.pt`
- Deploy export → `policy.onnx` + `policy.onnx.data` next to each checkpoint,
  copied into `deploy/robots/<robot>/config/policy/.../exported/` before building
  the C++ controller.

## Workflow phases

| Phase | Code paths | Output |
|-------|-----------|--------|
| Train | `scripts/train.py`, `src/tasks/<type>/` | `model_*.pt`, `policy.onnx` |
| Play  | `scripts/play.py`                       | MuJoCo viewer rollout |
| Sim2Real (sim) | `simulate/` + `deploy/robots/<robot>/` | `./<robot>_ctrl --network=lo` |
| Sim2Real (real) | `deploy/robots/<robot>/`               | `./<robot>_ctrl --network=enp5s0` |

Real-robot network: `192.168.123.222 / 255.255.255.0`.

## Conventions & gotchas

- Default to `--env.scene.num-envs=4096` for training scale.
- Build directories (`deploy/robots/*/build`, `simulate/build`), `logs/`,
  `outputs/`, `wandb/`, and `__pycache__/` are gitignored — do not commit them.
- `src/assets/motions/g1/dance1_subject2.npz` is intentionally gitignored
  (generated artifact). Regenerate with `csv_to_npz.py`.
- `g1_teleop_plan_mujoco.md` at the repo root is a local design doc for a
  planned ROS 2 teleop + SLAM + Nav2 integration with G1 in MuJoCo — not yet
  implemented in code.
- Two remotes: `origin` = this user's fork, `upstream` =
  `unitreerobotics/unitree_rl_mjlab`. Pull upstream changes via
  `git fetch upstream && git merge upstream/main`.

## First places to look

| Question | File |
|----------|------|
| How do I run it? | [README.md](README.md) |
| How do I install it? | [doc/setup_en.md](doc/setup_en.md) |
| What Python deps? | [setup.py](setup.py) |
| How is a task wired up? | [scripts/train.py](scripts/train.py) → `src/tasks/<type>/config/<robot>/` |
| What robots/scenes exist? | [src/assets/robots/](src/assets/robots/) |
| How does deploy work? | `deploy/robots/<robot>/CMakeLists.txt` + `src/` inside that dir |
