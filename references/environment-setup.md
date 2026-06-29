# Environment Setup Guide

## Overview

In RL paper reproduction, environment inconsistency is one of the most common causes of
result discrepancies. Different versions of the same environment can differ significantly
in dynamics, reward scale, observation format, and more.

---

## Environment Selection Decision Tree

```
What environment does the paper use?
├── Classic Control (CartPole, MountainCar, ...)
│   └── Use latest Gymnasium — differences are minimal
├── MuJoCo (HalfCheetah, Hopper, Walker2d, ...)
│   ├── Pre-2019 paper → likely MuJoCo v2 (mujoco-py)
│   ├── 2019-2022 paper → likely MuJoCo v3/v4 (Gymnasium)
│   └── WARNING: v2 → v3/v4 dynamics and reward may differ!
├── Atari
│   ├── Confirm frame skip (usually 4)
│   ├── Sticky actions enabled?
│   └── Frame stacking is usually 4 frames
├── DM Control / DM Lab
│   └── Watch version number and observation format
├── Custom environment
│   └── Check if the paper provides environment code/description
└── Box2D / PyBullet / Isaac / ...
    └── Verify version compatibility one by one
```

---

## Environment Validation Checklist

After setting up the environment, run the following checks:

### Basic Checks
- [ ] Environment can successfully `reset()` and `step()`
- [ ] `observation_space.shape` matches the paper
- [ ] `action_space.shape` matches the paper
- [ ] `action_space` bounds match the paper (low/high)
- [ ] `reward_range` is within expected bounds

### Run a Few Random Episodes
- [ ] Is the average episode return under a random policy in a reasonable range?
  - Example: Hopper random agent should get very low (~10-50) return
  - If random agent gets high return, reward might be misconfigured
- [ ] Do episodes terminate within a reasonable number of steps?
- [ ] Are observation value ranges reasonable? (too large/small → need normalization)

### Script Validation
```bash
python scripts/setup_env_check.py --env <env_name> --config config.yaml
```

---

## Common Environment Issues

### 1. MuJoCo Version Differences

MuJoCo has gone through multiple version migrations. Results across versions are not
directly comparable:

| Feature | v2 (mujoco-py) | v3/v4 (Gymnasium/MuJoCo) |
|---------|----------------|--------------------------|
| Backend | mujoco-py 2.1.x | MuJoCo 2.x/3.x (direct binding) |
| Dynamics | Slightly different (integrator precision) | Slightly different |
| Reward | Same env name may have different reward scale | |
| Observation | Usually consistent | Usually consistent |

**Recommendation**: Prefer the version explicitly specified by the paper. If unspecified,
try v4 and note the version in your report.

### 2. Atari Environment Differences

| Setting | Common Default | Notes |
|---------|---------------|-------|
| Frame skip | 4 | Used by almost all DQN-family methods |
| Sticky actions | 25% probability | Used by some papers (adds stochasticity) |
| Grayscale | True | Almost always converted |
| Frame stacking | 4 | DQN original, C51/Rainbow, etc. |
| Resize | 84×84 | Industry standard |
| Episode termination | Reset on life loss | Two common approaches exist |
| Reward clipping | ±1 | Used by some algorithms |

### 3. Reward Scale / Clipping

Many papers preprocess rewards — this is frequently overlooked:

- **Reward scaling**: divide reward by a constant (e.g., standard deviation)
- **Reward clipping**: clip reward to [-1, 1] or [-10, 10]
- **Reward normalization**: normalize with running mean/std

If unsure whether the paper applied reward scaling, one signal: check the absolute numerical
range of the paper's reported reward curves, then run a random agent for comparison.

### 4. Observation Normalization

- Many algorithms (PPO, SAC) use running mean/std observation normalization
- The paper may not explicitly mention it, but open-source code usually includes it
- This has a **very large** impact on reproduction results

---

## Version Pinning Recommendations

```txt
# Recommended requirements.txt template
gymnasium>=0.29,<1.0      # or gym==0.26 depending on paper date
numpy>=1.24
torch>=2.0
# If using MuJoCo:
mujoco>=2.3
# If using Atari:
ale-py>=0.8
# Optional dependencies
wandb                      # experiment tracking
tensorboard
```

---

## Quick Environment Test Script Template

```python
"""Minimal environment test — verify the environment runs correctly"""
import gymnasium as gym
import numpy as np

ENV_NAME = "{{ENV_NAME}}"  # Replace with actual env name
N_EPISODES = 5

env = gym.make(ENV_NAME)
print(f"Environment: {ENV_NAME}")
print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")

total_rewards = []
for ep in range(N_EPISODES):
    obs, info = env.reset()
    ep_reward = 0
    steps = 0
    while True:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        steps += 1
        if terminated or truncated:
            break
    total_rewards.append(ep_reward)
    print(f"  Episode {ep}: reward={ep_reward:.2f}, steps={steps}")

print(f"Random policy: {np.mean(total_rewards):.2f} "
      f"± {np.std(total_rewards):.2f}")
```

---

<!-- TODO: user to add more environment-specific content and gotchas -->
