---
name: rl-paper-repro
description: >
  End-to-end RL paper reproduction assistant — help users go from a paper PDF/URL to
  a working implementation with verified results. Covers the full pipeline: checking
  for open-source code, reading and extracting algorithm details, implementing core
  algorithms with PyTorch, setting up experiments that match the paper's scenario,
  running training, comparing reproduced results against reported benchmarks, and
  reviewing code for correctness and future directions. Trigger when the user mentions
  reproducing/replicating an RL paper, implementing an algorithm from a paper,
  "复现论文", "复线论文", "根据论文实现", "reproduce results from", "replicate paper",
  or describes working from a specific RL paper (e.g., "I want to reproduce PPO/DQN/SAC/...
  from the original paper"). Also trigger for partial reproduction tasks like "extract
  hyperparameters from this paper" or "set up the same experiment as paper X".
---

# RL Paper Reproduction

## Overview

This skill provides an **end-to-end workflow** from paper to verifiable reproduction results.
It complements `rl-assistant` — `rl-assistant` handles "my training is broken, help me fix it",
while this skill handles "how do I correctly implement the method from this paper and
verify the results."

---

## Core Principles

### Principle 1: Reproduce first, innovate later

The primary goal of reproduction is to **match the paper's setup as faithfully as possible**.
During reproduction, do not "improve" methods, "optimize" hyperparameters, or "fix" settings
that seem unreasonable. **Reproduce first, innovate later.**

Why: if you change a detail and results don't match, you can't tell whether the problem is
the paper or your change.

### Principle 2: Quality over token efficiency

Reproduction quality is the top priority. Use tokens freely to read papers thoroughly,
inspect code carefully, and verify correctness. Only after quality is assured should you
look for opportunities to reduce token consumption — not the other way around.

### Principle 3: Exhaust every detail in the paper

RL results are sensitive to many details. When extracting information, cover:
network architectures, hyperparameters, environment details, training procedures,
evaluation protocols. Information may be scattered across main text, footnotes, appendices,
and supplementary material.

### Principle 4: Progressive verification

```
Baseline (random agent / simple heuristic)
  → Simplified algorithm (remove non-core tricks)
    → Full algorithm (add all tricks and details)
      → Compare with paper results
```

Verify at each step to prevent error accumulation.

### Principle 5: Distinguish "paper says" from "we infer"

Label every configuration item: explicit in paper, inferred from other sources,
reasonable guess, or completely missing. When results don't match, inference points
are the first places to investigate.

### Principle 6: Report uncertainty

Always report: mean ± std (N seeds). No single-seed conclusions. When comparing with
paper results, a difference within 2σ does not mean "reproduction failed."

> See the `rl-assistant` skill's statistical principles for deeper analysis.

---

## Workflow Overview

```
Phase 0: Code Availability Check ──→ Found? ──→ Download & use
                                         │
                                         │ Not found
                                         ↓
Phase 1: Scenario & Algorithm Understanding
                                         ↓
Phase 2: Information Extraction
                                         ↓
Phase 3: Environment Setup
                                         ↓
Phase 4: Implementation & Training
                                         ↓
Phase 5: Result Comparison
                                         ↓
Phase 6: Code Review & Future Directions
```

---

## Phase 0: Code Availability Check

### Goal
Before investing effort in reproduction, determine whether the paper's code is already
open-source. Many papers publish code alongside the paper or shortly after.

### Step 1: Check the paper itself

Read the paper carefully for any mention of open-source code. Look for:
- A footnote or endnote with a GitHub URL
- An "Open Source" or "Code Availability" section
- A URL in the abstract or conclusion
- Links in the appendix or supplementary material

> **Signal phrases**: "our code is available at", "open-source implementation",
> "code repository", "supplementary material includes"

### Step 2: If the paper says code is available

If you find a link in the paper:
1. Tell the user: "This paper states code is available at [URL]."
2. Ask: "Would you like me to fetch/clone this repository, or would you prefer to
   reproduce from scratch?"
3. If the user wants the code: clone it, inspect the structure, and skip to Phase 5
   (Result Comparison) to verify the user can reproduce the paper's reported results
   with the provided code.

### Step 3: If the paper does NOT mention code

Search the open-source community for unofficial implementations. Strategy:

1. **Search GitHub**: Use the paper title (exact or key phrases) as the search query.
   Good paper reproductions on GitHub typically mention the paper title in their README.md
   with phrases like "Implementation of [Paper Title]" or "Reproduction of [Paper Title]"
   and often include a citation suggestion.

   ```bash
   # Example: search for paper title on GitHub via web search
   # Use WebSearch: "[paper title] github implementation pytorch"
   ```

2. **Check PapersWithCode**: Many RL papers have linked implementations.

3. **Evaluate found repositories**:
   - ⭐ Stars and last update date (active/maintained?)
   - README: does it mention the paper title and cite it?
   - Does it report reproducing the paper's results?
   - Are there known issues or limitations documented?

### Step 4: If community code is found

1. Report to the user: "I found a community implementation at [URL]. It has X stars,
   was last updated [date], and [does/does not] claim to reproduce the paper's results."
2. Ask: "Would you like to use this repository, or reproduce from scratch?"
3. If the user wants it: clone and proceed to Phase 5 for verification.

### Step 5: Only if nothing is found anywhere

If no code exists (neither official nor community):
"Neither the paper nor the open-source community appears to have published code for this
paper. I'll proceed with a full reproduction from scratch."

Then proceed to Phase 1.

---

## Phase 1: Scenario & Algorithm Understanding

### Goal
Before implementing anything, understand **what kind of RL problem** the paper addresses
and **what the algorithm does** at the data-flow level. This is the foundation for all
subsequent phases.

### Step 1: Identify the Scenario Type

The scenario determines everything — algorithm choice, network design, training procedure.
Read the paper to answer these fundamental questions:

| Question | Options | Why It Matters |
|----------|---------|----------------|
| Single-agent or multi-agent? | Single / Multi | Multi-agent needs communication protocols, centralized/decentralized training |
| MDP model type? | Fully observable (MDP) / Partially observable (POMDP) / Dec-POMDP | POMDP needs memory (RNN/Transformer), Dec-POMDP adds partial observability per agent |
| Global observability? | Yes (centralized critic) / No (decentralized only) | Centralized critic needs global state during training |
| State space: discrete or continuous? | Discrete / Continuous / Mixed | Determines encoder type and output head design |
| Action space: discrete or continuous? | Discrete / Continuous / Mixed / Parameterized | Determines policy head type (Categorical, Gaussian, Deterministic, etc.) |
| Cooperative, competitive, or mixed? | Cooperative / Competitive / Mixed | Affects reward structure, credit assignment, MARL algorithm choice |
| Homogeneous or heterogeneous agents? | Homogeneous / Heterogeneous | Heterogeneous may need separate networks per agent type |
| Episodic or continuing? | Episodic / Continuing | Affects discount factor choice, termination handling |

**Output a scenario summary** using this template:

```markdown
# Scenario Summary
- Agent count: [N] ([single/multi])
- MDP type: [MDP / POMDP / Dec-POMDP]
- Global observability: [yes / no]
- State space: [discrete/continuous], dimensionality: [...]
- Action space: [discrete/continuous], dimensionality: [...]
- Agent relationship: [cooperative/competitive/mixed]
- Agent homogeneity: [homogeneous/heterogeneous]
- Episode type: [episodic/continuing], max steps: [...]
```

### Step 2: Extract the Core RL Problem Definition

Read the paper to identify and record:

- **State space**: What information does the agent observe at each step? What are the
  dimensions and ranges of each component?
- **Action space**: What actions can the agent take? How are they represented?
  For discrete: how many actions? For continuous: what range per dimension?
- **Reward function**: The exact formula. What terms contribute? How are they weighted?
  Are there auxiliary rewards (shaping, curiosity, etc.)?
- **Transition dynamics**: What happens after an action? (May be described in the
  environment section.)

### Step 3: Understand the Algorithm Pseudocode (Data-Flow Focus)

Read the algorithm pseudocode carefully. For each step, answer:

1. **What goes in?** — Input tensors, their shapes, and where they come from
2. **What comes out?** — Output tensors, their shapes, and where they go
3. **What's the dimensionality?** — Every tensor's dimensions at each stage
4. **How is intermediate data processed?** — Concatenation, masking, attention, gating, etc.

Pay special attention to:
- How observations from multiple agents are combined (in MARL)
- How history/context is encoded (in POMDP settings)
- How the paper's proposed mechanism differs from the baseline algorithm's data flow

**Output a data-flow diagram** (text-based):

```
[Input: obs (batch, obs_dim)] → [Encoder: MLP/RNN/...] → [hidden (batch, hidden_dim)]
→ [Policy Head: Linear(hidden_dim, action_dim)] → [Output: action distribution]
→ [Critic Head: Linear(hidden_dim, 1)] → [Output: value]
```

Label every intermediate tensor with its shape.

### Step 4: Read Broadly

- Read Introduction + Conclusion for the paper's claimed contributions
- Read Related Work for context on baselines and prior art
- Read Experimental Setup for environments, baselines, and evaluation protocol

> For detailed reading methodology, see `references/paper-reading.md`

---

## Phase 2: Information Extraction

### Goal
Extract all configuration details needed for implementation.

### Steps

1. Load `references/paper-reading.md` for the full extraction checklist (40+ items)
2. Extract every configuration item systematically
3. Fill in the YAML configuration template
4. Label each item with source confidence:
   - ✅ **Explicit in paper**
   - ⚠️ **Inferred from other sources** (open-source code, other reproductions)
   - ❓ **Reasonable guess** (not mentioned, filled by domain conventions)
   - ❌ **Missing** (needs experimentation to determine)

5. List all ❓ and ❌ items — these are the primary suspects if results don't match later.

> Detailed extraction checklist and configuration template: `references/paper-reading.md`

---

## Phase 3: Environment Setup

### Goal
Set up the environment exactly as described in the paper.

### Steps

1. Confirm environment name, version, and all configuration parameters
2. Pay special attention to version differences (MuJoCo v2→v4, Atari settings, etc.)
3. Validate: run random-policy episodes, check obs/action space dimensions and reward range
4. Verify against the Phase 1 scenario summary

> Detailed guide: `references/environment-setup.md`

---

## Phase 4: Implementation & Training

### Goal
Implement the paper's algorithm and all relevant comparison algorithms, following the
reference code framework structure.

### Reference Framework

Follow the architecture of the reference project at `D:\mycode\python\comm_cov\Soft-DRGN-main-double\Soft-DRGN-main-double`.
The framework separates concerns into five layers:

```
project/
├── run.py                  # Entry point — parse config, instantiate trainer, run
├── configs/                # YAML configuration files
├── agents/                 # Agent classes (algorithm logic — forward pass, loss, action selection)
│   └── base_agent.py       #   BaseAgent (value-based) / BaseActorCriticAgent (actor-critic)
├── modules/                # PyTorch nn.Module network definitions
│   └── base.py             #   Custom layers (e.g., MultiHeadAttentionLayer)
├── trainers/               # Training loop orchestration (collect → update → log → checkpoint)
│   └── base_trainer.py     #   Base class with shared logic
├── scenarios/              # Environment definitions (Gymnasium interface or custom)
│   └── base_env.py         #   Base environment class
└── utils/                  # Shared utilities
    ├── hparams.py          #   Hyperparameter loading/management
    ├── replay_buffer.py    #   Experience replay buffer
    ├── torch_utils.py      #   PyTorch helpers (device, tensor ops)
    ├── tb_logger.py        #   TensorBoard / WandB logging
    ├── checkpoint_utils.py #   Model save/load
    └── scheduler.py        #   Learning rate scheduling
```

**Key patterns from the reference framework:**

1. **Agent-Module separation**: `agents/` contain algorithm logic (how to compute loss,
   how to select actions) but delegate network layers to `modules/`. Agents hold one or
   more modules (`learned_model`, `target_model` for value-based; `learned_actor_model`,
   `target_actor_model`, `learned_critic_model`, `target_critic_model` for actor-critic).

2. **Base class interface**: Every agent extends `BaseAgent` (value-based) or
   `BaseActorCriticAgent` (actor-critic), implementing:
   - `action(sample, epsilon, action_mode)` — action selection
   - `cal_q_loss(sample, losses, log_vars)` — value loss computation
   - `cal_p_loss(sample, losses, log_vars)` — policy loss (actor-critic only)
   - `update_target()` — target network soft/hard update

3. **Trainer orchestration**: The trainer owns the agent, replay buffer, and environment.
   It runs the training loop: collect experience → sample batch → compute loss → update
   → sync target networks → log → evaluate.

4. **YAML-driven configuration**: All hyperparameters are specified in YAML files under
   `configs/` and loaded via `utils/hparams.py`. The entry point `run.py` simply sets the
   config path and launches the trainer.

5. **Dynamic class loading**: Scenario, agent, module, and trainer classes are specified
   by their import path string in the config (e.g., `scenarios.continuous_mcs.ContinuousMCS`),
   allowing the exact same training loop to work with different environments and algorithms.

### Implementation Steps (Progressive Verification)

```
Step 0: Infrastructure
  ├── Set up the project following the reference framework structure
  ├── Implement environment/scenario (scenarios/)
  ├── Implement replay/rollout buffer (utils/)
  ├── Implement logging and checkpointing (utils/)
  ├── Set up config YAML (configs/)
  └── Run with random agent → verify pipeline works

Step 1: Core Algorithm (no tricks)
  ├── Implement algorithm as an agent class (agents/)
  ├── Implement network modules as nn.Module subclasses (modules/)
  ├── Basic training loop in trainer (trainers/)
  └── Verify: reward curve shows learning signal

Step 2: Comparison Algorithms
  ├── Implement all baseline algorithms the paper compares against
  ├── Every algorithm in the paper's experimental comparison table must be included
  ├── For classic DRL algorithms (DQN, DDPG, PPO, SAC, TD3, etc.):
  │   Keep the canonical/original version — do NOT use variants
  │   unless the paper explicitly compares with a specific variant
  ├── Each algorithm must conform to the same scenario settings identified in Phase 1
  └── Use the same agent/module/trainer architecture for consistency

Step 3: Full Algorithm (all tricks)
  ├── Add the paper's proposed innovations on top of the core algorithm
  ├── Add one trick at a time, verify each
  └── Compare with Step 2 baselines: does the paper's method show improvement?

Step 4: Full Training
  ├── Final hyperparameter sweep (if needed)
  ├── Multiple-seed runs (≥3 seeds minimum)
  └── Reproduce ablation experiments from the paper
```

### Comparison Algorithm Guidelines

When implementing comparison/baseline algorithms:

1. **Always respect the scenario settings from Phase 1**: If the scenario is a POMDP,
   all algorithms must handle partial observability. If multi-agent, all algorithms
   must use the same agent communication paradigm (or lack thereof).

2. **Classic algorithms stay classic**:
   - DQN → canonical DQN (Nature 2015), not Dueling/Double unless the paper says so
   - PPO → canonical PPO (Schulman 2017), with GAE
   - SAC → canonical SAC (Haarnoja 2018), with learned α
   - TD3 → canonical TD3 (Fujimoto 2018), with delayed policy updates
   - DDPG → canonical DDPG (Lillicrap 2016)

3. **Only deviate from canonical when**: The paper explicitly says "we compare against
   [Variant Name]" or the scenario demands it (e.g., POMDP requires recurrent networks
   in the baseline too).

### Implementation Checklist

See `references/implementation.md` for:
- Common RL implementation pitfalls (with correct/incorrect code examples)
- Training monitoring checklist
- Anomaly signal quick reference

---

## Phase 5: Result Comparison

### Goal
Rigorously compare reproduced results with the paper's reported results.

### Steps

1. Load `references/result-comparison.md`
2. Collect reproduction data (≥3 seeds, mean ± std)
3. Compare with paper values (tables + learning curves)
4. Apply statistical criteria (2σ / 5σ thresholds)
5. Output reproduction report

### If Results Don't Match

When the user's reproduced results diverge from the paper, follow this investigation order:

```
Step 1: Environment consistency
  ├── Version, reward scale, obs normalization, episode length
  └── Match Phase 3 validation output against Phase 1 scenario summary

Step 2: Phase 2 items labeled ❓ and ❌
  └── Your inferences or missing values — most likely sources of divergence

Step 3: Implementation correctness
  ├── Target network updates, GAE, replay buffer, episode termination
  ├── Common pitfalls checklist (implementation.md)
  └── Code logic review: does each line match the pseudocode?

Step 4: Evaluation protocol
  ├── Deterministic vs stochastic eval
  ├── Number of eval episodes per checkpoint
  └── Curve smoothing / aggregation method

Step 5: Statistical significance
  ├── Were enough seeds run?
  ├── Is the variance comparable to the paper's?
  └── Recommend rl-assistant's compare_runs.py for deep statistical analysis

Step 6: If still unexplained
  └── Recommend loading rl-assistant skill for comprehensive training diagnosis
      (reward analysis, loss diagnosis, exploration analysis, hyperparameter diagnosis)
```

> Detailed investigation workflow: `references/result-comparison.md`

---

## Phase 6: Code Review & Future Directions

### Goal
After reproduction is complete, review the entire codebase for correctness and identify
limitations and opportunities for future work.

### Step 1: Scenario Correctness

- Does the implemented scenario match the paper's description exactly?
  - Scenario parameters: map size, agent count, obstacle layout, etc.
  - Network parameters: layer sizes, activation functions, initialization
  - Reward function parameters: coefficients, thresholds, scaling factors
  - Units: are all physical units consistent with the paper?
- Any discrepancies between the code and the paper's problem formulation?

### Step 2: Code Correctness

- Code logic: does the implementation follow the pseudocode exactly?
- Bug check: systematically review against the RL Bug Checklist in
  `references/implementation.md` (or load `rl-assistant`'s `references/code-review.md`
  for the full 10-category bug checklist)
- Edge case handling: what happens at episode boundaries? With infeasible actions?
  With buffer underflow before learning starts?

### Step 3: Identify Limitations & Future Work

Think critically about the paper and the reproduction:

**Limitations of the paper's approach:**
- Scenario assumptions: what real-world factors are ignored?
- Algorithmic limitations: where does the method fail or underperform?
- Scalability concerns: how does it scale with more agents / larger state spaces?
- Sample efficiency: does it need too many environment interactions?
- Hyperparameter sensitivity: is the method brittle?

**Potential future research directions:**
- Can the scenario be extended to be more realistic?
- Can the algorithm be improved in sample efficiency, stability, or scalability?
- Would a different network architecture (Transformer, GNN) help?
- Can ideas from other recent papers be combined?
- Are there ablation studies the paper didn't do that would be informative?

**Output a structured analysis:**

```markdown
# Code Review & Future Directions

## Scenario Correctness
[Checklist of all scenario aspects and whether they match]

## Code Correctness
[Bugs found (if any), edge cases handled, areas of concern]

## Limitations
### Scenario Limitations
### Algorithmic Limitations

## Future Research Directions
### Short-term (incremental improvements)
### Medium-term (structural changes)
### Long-term (fundamentally different approaches)
```

---

## Script Tools

| Script | Function | When to Use |
|--------|----------|-------------|
| `scripts/extract_config.py` | Generate YAML config from paper info | Phase 2 |
| `scripts/setup_env_check.py` | Verify environment consistency | Phase 3 |
| `scripts/compare_with_paper.py` | Statistical comparison + verdict | Phase 5 |

```bash
python scripts/extract_config.py --input <paper_info> --output config.yaml
python scripts/setup_env_check.py --env <env_name> --config config.yaml
python scripts/compare_with_paper.py --our-results <csv> --paper-values <json>
```

---

## Coordination with rl-assistant

| Scenario | Use |
|----------|-----|
| Understanding paper, extracting info, planning reproduction | This skill |
| **Training issues** (non-convergence, reward oscillation, etc.) | → **`rl-assistant`** |
| **Code review** (10-category RL bug checklist) | → **`rl-assistant`** `references/code-review.md` |
| **Deep statistical analysis** of experiment results | → **`rl-assistant`** |
| **Performance optimization** (training speed, memory) | → **`rl-assistant`** |
| Scenario design, experiment setup, result comparison | This skill |
| **Results mismatch deep investigation** | Start here → escalate to **`rl-assistant`** |

---

## Reference File Index

- **`references/paper-reading.md`** — Reading methodology, 40+ item extraction checklist, YAML config template, signal word index
- **`references/environment-setup.md`** — Environment setup, version compatibility, validation script template
- **`references/implementation.md`** — Progressive implementation, 6 common pitfalls with code examples, training monitoring, code organization
- **`references/result-comparison.md`** — Comparison methodology, reproduction criteria (2σ/5σ), 6-step investigation workflow, report template

Load the corresponding reference file according to the current Phase.
