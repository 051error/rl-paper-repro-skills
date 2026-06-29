# Result Comparison & Reproduction Assessment

## Overview

The final step of reproduction: rigorously compare your experimental results with the
paper's reported results and determine whether reproduction was successful.

If the user's results don't match the paper, this reference provides a systematic
investigation workflow. For deep training diagnostics (reward analysis, loss patterns,
exploration collapse, hyperparameter sensitivity), **delegate to `rl-assistant`**.

---

## When Results Don't Match — Escalation Guide

Results mismatch is the most common outcome on the first attempt. Don't panic — it's
almost always fixable with systematic investigation.

### Quick Triage

| Observation | Most Likely Cause | Go To |
|-------------|------------------|-------|
| Results off by a constant factor (e.g., always 2× lower) | Reward scaling / environment version | Investigation Step 1 |
| Learning curve shape is different (different convergence speed) | Implementation detail difference | Investigation Step 3 |
| High variance across seeds, unstable training | Hyperparameter sensitivity | Investigation Step 5 → rl-assistant |
| Your baselines also perform poorly | Environment/scenario setup issue | Investigation Step 1 |
| Paper's algorithm doesn't beat baselines | Algorithm implementation bug or the paper's algorithm doesn't transfer | Investigation Step 3, 6 |
| All algorithms perform similarly | Scenario too easy or reward not informative enough | Investigation Step 6 → rl-assistant reward analysis |

### When to Escalate to rl-assistant

Load the `rl-assistant` skill when:
- **Reward analysis needed**: reward not increasing, oscillating, stagnating
  → `rl-assistant` `references/debug.md` (Reward Diagnosis section)
- **Loss diagnosis needed**: policy/value loss exploding, NaN, diverging
  → `rl-assistant` `references/debug.md` (Loss Diagnosis section)
- **Exploration issues**: entropy collapse, insufficient exploration
  → `rl-assistant` `references/debug.md` (Exploration Issues section)
- **Hyperparameter diagnosis**: suspect learning rate, batch size, etc.
  → `rl-assistant` `references/debug.md` (Hyperparameter Diagnosis section)
- **Code review for bugs**: need a systematic bug sweep
  → `rl-assistant` `references/code-review.md` (10-category RL Bug Checklist)
- **Statistical comparison**: need rigorous statistics (t-test, effect size, etc.)
  → `rl-assistant` `scripts/compare_runs.py`
- **Performance optimization**: training too slow, OOM
  → `rl-assistant` `references/code-review.md` (Performance section)

**How to escalate**: Tell the user: "The results don't match for [specific reason].
I recommend we load the `rl-assistant` skill for [specific diagnosis]. Would you like
me to do that?"

---

## Extracting Baseline Values from the Paper

### Numerical Results
- Read values directly from paper tables
- Watch units: some papers use "return", some use "average return per episode"
- Watch error bar type: std or stderr? (stderr = std / sqrt(N))

### Learning Curves
- If the paper provides learning curve figures, tools like WebPlotDigitizer can extract data points
- Pay attention to curve shape, not just final value — shape differences may indicate implementation differences
- Watch the x-axis: environment steps or training steps? Does it include evaluation steps?

### Handling Multiple Benchmarks
- If the paper tests on 5+ environments, complete full reproduction on one flagship environment first
- Don't debug on all environments simultaneously — that makes it impossible to locate issues

---

## Formatting Reproduction Results

### Required Information

```markdown
| Environment | Ours (mean ± std) | Paper (mean ± std) | Δ | N seeds |
|-------------|-------------------|---------------------|---|---------|
| Hopper-v4   | 3420 ± 210        | 3560 ± 180          | -140 | 5 |
| Walker2d-v4 | 4850 ± 320        | 5050 ± 280          | -200 | 5 |
| ...         | ...               | ...                 | ... | ... |
```

### Learning Curve Comparison

```
Show two overlaid curves:
- Paper's learning curve (extracted from figure or run from open-source code)
- Your learning curve (with std shading, multi-seed average)
```

---

## Reproduction Assessment Criteria

### Quantitative Criteria

| Criterion | Assessment |
|-----------|------------|
| Your mean ± std gap from paper mean < 2σ | ✅ Successful reproduction |
| Gap between 2σ ~ 5σ | ⚠️ Partial reproduction, further analysis needed |
| Gap > 5σ or clearly different learning curve shape | ❌ Reproduction failed (but could be the paper's problem) |

Where σ is the larger of your std and the paper's std.

### Qualitative Criteria

Beyond final performance, also check:
- [ ] Are learning curve shapes similar? (convergence speed, plateau presence)
- [ ] Is variance across seeds consistent with the paper?
- [ ] Do ablation experiment trends match the paper?
- [ ] Is algorithm sensitivity to hyperparameters consistent with the paper's description?

---

## Investigation Workflow When Results Don't Match

### Investigation Priority Order

```
Step 0: Comparison algorithm sanity check (NEW)
  ├── Do YOUR baseline algorithm results match expected ranges?
  │   (e.g., DQN on CartPole should get ~200; PPO on HalfCheetah should get ~3000+)
  ├── If baselines also fail → environment or infrastructure issue
  └── If baselines work but paper's algorithm doesn't → algorithm implementation issue

Step 1: Environment consistency
  ├── Environment name and version number
  ├── Reward scale / clipping
  ├── Observation normalization
  ├── Max episode length
  └── Action repeat / frame skip

Step 2: Phase 2 items labeled ❓ and ❌
  └── These are your inferences or missing values — most likely difference sources

Step 3: Implementation correctness
  ├── Compare code line-by-line with pseudocode
  ├── Check data flow: do tensor dimensions match the Phase 1 data-flow diagram?
  ├── Target network update method, GAE computation, episode termination handling
  └── Common pitfalls checklist (implementation.md)
      → If bugs found but unsure: escalate to rl-assistant code-review

Step 4: Evaluation protocol
  ├── Deterministic or stochastic policy for evaluation?
  ├── Number of evaluation episodes per checkpoint
  └── Curve smoothing / aggregation method

Step 5: Statistical significance (→ rl-assistant)
  ├── Were enough seeds run?
  ├── Run Welch's t-test or Mann-Whitney U test
  ├── Is the variance comparable to the paper's?
  └── → Use rl-assistant's compare_runs.py for rigorous statistics

Step 6: Deep training diagnosis (→ rl-assistant)
  ├── Reward analysis: are reward components behaving as expected?
  ├── Loss diagnosis: are losses stable and converging?
  ├── Exploration analysis: is the policy adequately exploring?
  └── → Use rl-assistant's analyze_reward.py for detailed reward profiling
```

---

## Difference Source Classification

When reproduction results don't match the paper, possible causes fall into several categories:

### A. Environment Differences (Most Common)
- Different environment version
- Reward function was modified (paper may have done reward shaping without mentioning it)
- Different observation preprocessing

### B. Implementation Differences
- Code bug
- Implementation details not specified in the paper (your inference differs from the authors' implementation)
- Numerical precision differences (float32 vs float64, CUDA non-determinism)

### C. Hyperparameter Differences
- Paper didn't report all hyperparameters — some missing items used different values
- Paper's hyperparameters were tuned per environment but you used a single set
- Paper did extensive tuning but you only used the reported defaults

### D. Statistical Differences
- Natural fluctuation from different random seeds
- Paper may have selectively reported the best seed (intentional or not)
- Paper may have cherry-picked the best run across all seeds

### E. Paper Itself Issues
- Paper results are not reproducible (intentionally or unintentionally inflated)
- Paper omitted critical implementation details
- Paper's experimental setup has hidden effects on results

---

## Reproduction Report Template

```markdown
# Reproduction Report: [Paper Title]

## Reproduction Overview
- Date: [date]
- Environment: Python X.X, PyTorch X.X, Gymnasium X.X
- Number of seeds: X
- Total training steps: X
- Result: ✅ Success / ⚠️ Partial / ❌ Failed

## Experimental Results

### Main Results
| Environment | Ours | Paper | Δ | Verdict |
|-------------|------|-------|---|---------|
| ... | ... | ... | ... | ... |

### Learning Curves
[figure]

## Difference Analysis
### Explained Differences
### Unexplained Differences
### Possible Causes

## Reproduction Notes
### Details Not Explicitly Stated in the Paper That We Inferred
### Issues Encountered During Implementation and Solutions
### Advice for Future Reproducers

## Conclusion
```

---

<!-- TODO: user to add more statistical testing methods and specific comparison examples -->
