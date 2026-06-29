# Algorithm Implementation Guide

## Overview

The bridge from RL paper to working code. The core philosophy:
- **Progressive verification** — add one component at a time, verify each
- **Framework discipline** — follow the established project structure for consistency
- **Comparison completeness** — implement all baselines the paper compares against

---

## Reference Code Framework

The implementation follows the architecture of the reference project. This layered
design separates concerns and makes the codebase maintainable and extensible:

```
project/
├── run.py                  # Entry point — parse config, instantiate trainer, run
├── configs/                # YAML configuration files
│   ├── default.yaml        #   Base/default hyperparameters
│   └── <algorithm>.yaml    #   Per-algorithm overrides
├── agents/                 # Agent classes (algorithm logic)
│   └── base_agent.py       #   BaseAgent / BaseActorCriticAgent
├── modules/                # PyTorch nn.Module network definitions
│   └── base.py             #   Custom layers
├── trainers/               # Training loop orchestration
│   └── base_trainer.py     #   Base class with shared training loop
├── scenarios/              # Environment definitions
│   └── base_env.py         #   Base environment class
└── utils/                  # Shared utilities
    ├── hparams.py          #   Hyperparameter loading/management
    ├── replay_buffer.py    #   Experience replay buffer
    ├── torch_utils.py      #   PyTorch helpers
    ├── tb_logger.py        #   TensorBoard / WandB logging
    ├── checkpoint_utils.py #   Model save/load
    └── scheduler.py        #   Learning rate scheduling
```

### Layer Responsibilities

**`scenarios/` — Environment**
- Implements the RL environment (can wrap Gymnasium or be custom)
- Matches the scenario settings identified in Phase 1
- Single entry point: `reset()` → initial obs, `step(action)` → obs, reward, done, info
- All scenario parameters (map size, agent count, reward coefficients) are configurable

**`modules/` — Network Layers (Pure PyTorch)**
- Contains `nn.Module` subclasses only — no algorithm logic, no loss computation
- Each module is a reusable building block: encoder, actor head, critic head, attention
- Knows its input and output shapes but doesn't know where the data comes from

**`agents/` — Algorithm Logic**
- Extends `BaseAgent` (value-based) or `BaseActorCriticAgent` (actor-critic)
- Owns the network modules (`learned_model`, `target_model` etc.)
- Implements:
  - `action(sample, epsilon, action_mode)` — select action given observation
  - `cal_q_loss(sample, losses, log_vars)` — compute value/Q loss
  - `cal_p_loss(sample, losses, log_vars)` — compute policy loss (actor-critic only)
  - `update_target()` — soft or hard target network update
- Does NOT contain the training loop — that's the trainer's job

**`trainers/` — Training Loop**
- Owns the agent, replay buffer, and environment
- Orchestrates: collect experience → sample batch → compute loss → optimizer step
  → sync target networks → log metrics → evaluate → checkpoint
- Extends `BaseTrainer` with shared logic (logging, checkpointing, evaluation)
- Algorithm-specific trainers override the training step

**`utils/` — Infrastructure**
- `hparams.py`: load YAML config, provide global `hparams` dict accessible everywhere
- `replay_buffer.py`: experience storage with sampling (uniform, prioritized if needed)
- `torch_utils.py`: device management, tensor conversion, gradient utilities
- `tb_logger.py`: metric logging (TensorBoard or WandB)
- `checkpoint_utils.py`: model save/load with training state

**`run.py` — Entry Point**
- Loads configuration from YAML
- Instantiates the trainer class specified in config
- Calls `trainer.run()`
- Minimal logic — all behavior is controlled by config and trainer

### Why This Framework?

1. **Separation of concerns**: changing the network architecture doesn't touch the training
   loop; changing the training loop doesn't touch the environment.
2. **Algorithm comparison**: all comparison algorithms share the same trainer, environment,
   and utilities. The only difference is the agent and its modules — which makes controlled
   comparisons scientifically valid.
3. **Configurability**: switch between algorithms, environments, and hyperparameters
   purely through YAML config, no code changes needed.
4. **Reproducibility**: all settings captured in version-controlled YAML files.

---

## Progressive Implementation Flow

### Step 0: Infrastructure

Before writing any algorithm code:

- [ ] Set up the project following the framework structure above
- [ ] Implement the environment/scenario (`scenarios/`) matching the Phase 1 scenario summary
- [ ] Implement replay buffer (`utils/replay_buffer.py`)
- [ ] Implement logging (`utils/tb_logger.py`) and checkpointing (`utils/checkpoint_utils.py`)
- [ ] Set up hyperparameter config (`configs/default.yaml`, `utils/hparams.py`)
- [ ] Implement base trainer class (`trainers/base_trainer.py`)
- **Verify**: run with random agent for a few episodes — the pipeline should work end-to-end

### Step 1: Core Algorithm (No Tricks)

Implement only the core algorithm mechanism:

- [ ] Implement network modules (`modules/`) — match the data-flow diagram from Phase 1
- [ ] Implement agent (`agents/`) — extend the appropriate base class
- [ ] Implement trainer (`trainers/`) — basic collect→update→log→eval loop
- [ ] Deliberately **omit**: auxiliary losses, complex exploration, LR schedules,
      reward shaping, any trick labeled "we also found X helpful"
- **Verify**: reward curve shows a clear learning trend (even if suboptimal)

### Step 2: Comparison/Baseline Algorithms

Before completing the paper's algorithm, implement all comparison algorithms.
This is critical because:
- The paper's claims of improvement are measured against these baselines
- You need to verify the baselines work correctly in your scenario
- A common failure mode: the paper's algorithm "beats" baselines only because the
  baselines were incorrectly implemented

**Which algorithms to implement:**
- Every algorithm listed in the paper's main results table
- Every algorithm in the paper's ablation experiments
- Focus on algorithms with reported results you intend to reproduce

**How to implement comparison algorithms:**

1. **For classic DRL algorithms**: implement the canonical/original version
   - DQN → Nature 2015 DQN (experience replay + target network, no Double/Dueling/PER unless specified)
   - Double DQN → van Hasselt 2016 (only change: decoupled action selection and evaluation)
   - DDPG → Lillicrap 2016 (deterministic policy gradient with OU noise or Gaussian noise)
   - TD3 → Fujimoto 2018 (clipped double Q, delayed policy updates, target policy smoothing)
   - PPO → Schulman 2017 (clipped surrogate objective, GAE, multi-epoch updates)
   - SAC → Haarnoja 2018 (maximum entropy, learned α, soft value iteration)
   - REINFORCE → Williams 1992 (Monte Carlo policy gradient, no critic)

2. **Do NOT use variants** unless the paper explicitly says "we compare against [Variant Name]":
   - Don't use Dueling DQN if the paper says it compares against DQN
   - Don't use PPO with LSTM if the paper says PPO
   - Don't use Distributional SAC if the paper says SAC

3. **Adapt to the scenario**: all algorithms must handle the same scenario settings:
   - If POMDP → all algorithms get recurrent encoders (even if the original didn't use them)
   - If continuous actions → use algorithms that support continuous actions
   - If multi-agent → use the same agent interaction paradigm across all algorithms

4. **Keep the framework consistent**: every algorithm uses the same trainer base class,
   same replay buffer, same logging. Only the agent and its modules differ.

### Step 3: Full Algorithm (All Tricks)

- [ ] Add the paper's proposed innovations on top of the core algorithm
- [ ] Add one trick at a time, verify each:
      1. Implement trick → run short training → check if metric improves
      2. If regression → the trick implementation or interaction is wrong
      3. Continue only after each trick is verified
- **Verify**: the full algorithm outperforms Step 1 (core) and Step 2 (baselines)

### Step 4: Full Training

- [ ] Final hyperparameter sweep if needed (only if results don't match)
- [ ] Multi-seed runs: ≥3 seeds minimum, ≥5 recommended
- [ ] Reproduce ablation experiments from the paper
- [ ] Record exact git commit hash with each run

---

## Comparison Algorithm Reference

### Value-Based (Discrete Actions)

| Algorithm | Year | Key Features | Canonical Paper |
|-----------|------|-------------|-----------------|
| DQN | 2015 | Experience replay, target network | Mnih et al., Nature 2015 |
| Double DQN | 2016 | Decoupled action selection & evaluation | van Hasselt et al., AAAI 2016 |
| Dueling DQN | 2016 | Separate value & advantage streams | Wang et al., ICML 2016 |
| DQN + PER | 2016 | Prioritized experience replay | Schaul et al., ICLR 2016 |
| DRQN | 2015 | DQN + LSTM for POMDP | Hausknecht & Stone, AAAI 2015 |

### Actor-Critic (Continuous Actions)

| Algorithm | Year | Key Features | Canonical Paper |
|-----------|------|-------------|-----------------|
| DDPG | 2016 | Deterministic policy, soft target updates | Lillicrap et al., ICLR 2016 |
| TD3 | 2018 | Clipped double Q, delayed updates, smoothing | Fujimoto et al., ICML 2018 |
| SAC | 2018 | Maximum entropy, learned temperature | Haarnoja et al., ICML 2018 |
| PPO | 2017 | Clipped surrogate, multi-epoch, GAE | Schulman et al., 2017 |

### Multi-Agent

| Algorithm | Year | Key Features | Canonical Paper |
|-----------|------|-------------|-----------------|
| IQL | - | Independent Q-Learning (each agent learns independently) | Tan 1993 |
| VDN | 2018 | Value decomposition (sum of per-agent Q-values) | Sunehag et al., AAMAS 2018 |
| QMIX | 2018 | Monotonic value decomposition | Rashid et al., ICML 2018 |
| MADDPG | 2017 | Centralized critic, decentralized actors | Lowe et al., NeurIPS 2017 |
| MAPPO | 2021 | PPO with centralized critic for multi-agent | Yu et al., 2021 |

---

## Common Implementation Pitfalls

### 1. Target Network Updates

```python
# ❌ Error-prone
def update_target(self):
    self.target.load_state_dict(self.online.state_dict())  # hard update

# ✅ Correct — distinguish hard vs soft update
def update_target(self, tau=None):
    if tau is None:  # hard update
        self.target.load_state_dict(self.online.state_dict())
    else:  # soft update (Polyak averaging)
        for t, o in zip(self.target.parameters(), self.online.parameters()):
            t.data.copy_(tau * o.data + (1 - tau) * t.data)
```

**Checkpoints**:
- DQN: usually hard update every N steps
- DDPG/TD3/SAC: usually soft update, τ ≈ 0.005
- Update frequency: "every K environment steps" or "every K gradient steps"?

### 2. GAE Calculation

```python
# ❌ Common GAE bugs:
# 1. Forgetting the done signal when computing backward
# 2. Confusing TD error with advantage

# ✅ Correct GAE computation
def compute_gae(rewards, values, dones, gamma, lam):
    advantages = []
    gae = 0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * values[t+1] * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)
    return advantages
```

### 3. Replay Buffer Sampling

| Pitfall | Description |
|---------|-------------|
| Sampling method | Uniform or prioritized? If prioritized, what are α and β? |
| n-step returns | If using n-step, what is n? |
| Sequence vs random sampling | RNN-based methods need sequence sampling |
| Buffer full handling | FIFO replacement or reservoir sampling? |

### 4. Episode Termination Handling

```python
# ❌ Common error: not distinguishing timeout from true termination
done = terminated or truncated
next_value = 0 if done else critic(next_obs)  # Wrong!

# ✅ Correct: timeout should NOT set successor value to 0
value_next = 0 if terminated else critic(next_obs)
```

This is a very common and high-impact bug — many open-source RL libraries have had this issue.

### 5. Observation / Action Preprocessing

- Is the running mean/std for observation normalization updated at the right time?
- Action scaling: tanh output → map to action space. Is the mapping correct?

### 6. Seed Management

```python
# ✅ Recommended seeding approach
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Note: some CUDA ops are not fully deterministic even with fixed seed
```

---

## Training Monitoring

### Must-Record Metrics

| Metric | Description |
|--------|-------------|
| `episode_return` | Total reward per episode |
| `policy_loss` | Actor/policy loss |
| `value_loss` | Critic/value loss |
| `entropy` | Policy entropy (detect entropy collapse) |
| `q_value_mean` | Average Q-value (detect Q-value explosion) |
| `learning_rate` | Current learning rate |

### Anomaly Quick Reference

| Symptom | Possible Cause | Investigation Direction |
|---------|---------------|------------------------|
| Q-values grow without converging | Target network update issue / reward scale too large | Check target update, reward scale |
| Entropy rapidly drops near 0 | Entropy coefficient too small / learning rate too large | Adjust entropy coef |
| Policy loss oscillates wildly | Learning rate too large / clip range misconfigured | PPO: check clip range |
| Value loss diverging | Critic learning rate too large / target computation bug | Check target value computation |
| Reward curve completely flat | Implementation bug / extremely poor hyperparameters | Progressive investigation |

> For detailed diagnosis, load `rl-assistant` skill's `references/debug.md`

---

## Recommended Code Organization (Detailed)

```
project/
├── run.py                          # Entry point
├── requirements.txt                # Dependencies
├── configs/
│   ├── default.yaml                # Shared defaults
│   ├── <scenario_name>.yaml        # Scenario-specific config
│   └── <algorithm_name>.yaml       # Algorithm-specific overrides
├── agents/
│   ├── __init__.py
│   ├── base_agent.py               # BaseAgent, BaseActorCriticAgent
│   ├── <algorithm1>_agent.py       # One file per algorithm
│   └── <algorithm2>_agent.py
├── modules/
│   ├── __init__.py
│   ├── base.py                     # Custom layers (attention, etc.)
│   ├── encoders.py                 # MLP, CNN, RNN encoders
│   ├── policy_heads.py             # Gaussian, Categorical, Deterministic heads
│   └── critic_heads.py             # Value, Q heads
├── trainers/
│   ├── __init__.py
│   ├── base_trainer.py             # Shared training loop logic
│   ├── value_based_trainer.py      # DQN-family training loop
│   └── actor_critic_trainer.py     # PPO/DDPG/SAC-family training loop
├── scenarios/
│   ├── __init__.py
│   ├── base_env.py                 # Base environment interface
│   └── <scenario_name>.py          # Specific environment
└── utils/
    ├── __init__.py
    ├── hparams.py                  # Hyperparameter management
    ├── replay_buffer.py            # Experience replay
    ├── nstep_buffer.py             # N-step returns buffer
    ├── torch_utils.py              # PyTorch helpers
    ├── tb_logger.py                # Logging
    ├── checkpoint_utils.py         # Model checkpointing
    └── scheduler.py                # LR scheduling
```

---

<!-- TODO: user to add more specific algorithm templates and code examples -->
