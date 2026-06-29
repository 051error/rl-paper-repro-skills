# RL Paper Reproduction

A Claude Code skill for end-to-end reproduction of reinforcement learning research papers.

Go from a paper PDF/URL → working implementation → verified results — with a systematic,
progressive-verification workflow and a proven code framework.

## Features

### 🔍 Phase 0: Code Availability Check
- Check if the paper mentions open-source code (URL, footnote, appendix)
- Search GitHub and PapersWithCode for community implementations using paper title
- Evaluate found repositories (stars, activity, reproducibility claims)
- Only reproduce from scratch when no code exists anywhere

### 📄 Phase 1: Scenario-First Paper Understanding
- **Scenario-first reading**: identify agent count, MDP type, observability, state/action space type
  BEFORE diving into the algorithm
- **Algorithm pseudocode data-flow analysis**: for every step, trace inputs, outputs, and dimensions
- Multi-agent data flow: per-agent encoding, inter-agent communication, centralized critic
- Structured scenario summary and data-flow diagram templates

### 📋 Phase 2: Information Extraction
- 40+ item extraction checklist (with I/O dimension focus)
- YAML configuration template with scenario settings
- Source confidence labeling: ✅ explicit / ⚠️ inferred / ❓ guessed / ❌ missing
- Signal word index for finding hidden implementation details

### 🔧 Phase 3: Environment Setup
- Environment selection decision tree (Classic Control, MuJoCo, Atari, DM Control, custom)
- Version compatibility guide (MuJoCo v2→v4 migration, Atari config details)
- Validation checklist with random-policy baseline

### 💻 Phase 4: Implementation & Training
- **Reference code framework**: proven architecture from `Soft-DRGN` with 5-layer separation
  (scenarios → modules → agents → trainers → utils)
- **Progressive verification**: infrastructure → core algorithm → comparison baselines → full algorithm
- **Comparison algorithm construction**: implement ALL baselines the paper compares against
  - Classic DRL algorithms kept canonical (DQN = Nature 2015, PPO = Schulman 2017, etc.)
  - All algorithms adapted to the same scenario settings
- Common RL pitfalls with correct/incorrect code examples
- Training monitoring checklist and anomaly quick reference

### 📊 Phase 5: Result Comparison
- Reproduction assessment criteria (2σ/5σ thresholds)
- **6+1 step investigation workflow** (Step 0: comparison algorithm sanity check)
- **Escalation guide**: when and how to delegate to `rl-assistant` for deep diagnosis
- 5-category difference source classification

### 🔬 Phase 6: Code Review & Future Directions
- Scenario correctness check (parameters, units, reward function vs. paper)
- Code correctness (bug sweep, edge cases)
- Limitations analysis and future research directions

### 🤝 Coordination with rl-assistant

| When | Action |
|------|--------|
| Training issues (reward, loss, exploration) | → `rl-assistant` `references/debug.md` |
| Code review (10-category RL bug checklist) | → `rl-assistant` `references/code-review.md` |
| Statistical analysis | → `rl-assistant` `scripts/compare_runs.py` |
| Performance optimization | → `rl-assistant` `references/code-review.md` |

### 🐍 Analysis Scripts

| Script | Function |
|--------|----------|
| `scripts/extract_config.py` | Generate training config YAML from paper info |
| `scripts/setup_env_check.py` | Verify environment consistency with paper description |
| `scripts/compare_with_paper.py` | Statistical comparison + reproduction verdict |

## Quick Start

### Reproduce a paper from scratch

```
> I want to reproduce the PPO paper. Here's the PDF.

The skill will:
0. Check if code is already open-source (Phase 0)
1. Understand the scenario and algorithm data flow (Phase 1)
2. Extract all config details with source confidence labels (Phase 2)
3. Help set up the environment with version checks (Phase 3)
4. Implement progressively + all comparison baselines (Phase 4)
5. Compare results with paper benchmarks (Phase 5)
6. Review code + suggest future directions (Phase 6)
```

### Results don't match the paper

```
> My reproduced SAC results are 30% lower than the paper.

The skill will:
1. Run the 6+1 step investigation workflow
2. Check baseline algorithms first (are they in expected range?)
3. Cross-reference against Phase 2 ❓ and ❌ items
4. Review implementation against pseudocode + common pitfalls
5. Escalate to rl-assistant for deep reward/loss/exploration diagnosis
```

## Design Principles

1. **Reproduce first, innovate later** — match the paper before improving it
2. **Quality over token efficiency** — reproduction accuracy is the priority
3. **Exhaust every detail** — RL is sensitive to dozens of configuration choices
4. **Progressive verification** — baseline → core → baselines → full → compare
5. **Label what the paper says vs. what you infer** — makes debugging tractable
6. **Report uncertainty** — mean ± std (N seeds), no single-seed conclusions

## Requirements

- Python 3.8+
- PyTorch 2.0+
- numpy, scipy (for analysis scripts)
- PyYAML (for config scripts)
- Optional: tensorboard, wandb (for training monitoring)

## Project Structure

```
rl-paper-repro/
├── SKILL.md                          # Main entry — 6-phase workflow + scene routing
├── README.md                         # This file (EN)
├── README_CN.md                      # Chinese README
├── references/
│   ├── paper-reading.md              # Scenario-first reading + data-flow analysis + extraction checklist
│   ├── environment-setup.md          # Environment setup + version gotchas + validation
│   ├── implementation.md             # Framework reference + progressive implementation + pitfalls
│   └── result-comparison.md          # Comparison methodology + escalation guide + report template
└── scripts/
    ├── extract_config.py             # Paper info → training config YAML
    ├── setup_env_check.py            # Environment vs. paper consistency check
    └── compare_with_paper.py         # Statistical comparison + reproduction verdict
```

## License

MIT
