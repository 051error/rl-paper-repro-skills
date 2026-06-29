# Paper Reading & Information Extraction

## Phase 0: Code Availability Signals

Before deep reading, scan the paper for code availability:

| Signal Phrase | Action |
|---------------|--------|
| "our code is available at" / "code repository" | Direct to the URL |
| "open-source implementation" | Search the URL or project name |
| GitHub / GitLab URL anywhere in the paper | Check the repository |
| "supplementary material" or appendix with a link | Follow the link |
| PapersWithCode badge or link | Follow the link |

If no code is mentioned, proceed with reading and prepare to search the open-source
community (see SKILL.md Phase 0 for the full search procedure).

---

## Scenario-First Reading (NEW — read BEFORE the algorithm)

Before diving into the algorithm, understand **what kind of RL problem** this is.
The scenario determines everything else.

### Scenario Identification Questions

Answer these questions from the paper's Problem Formulation / System Model section:

| Question | Options | Where to Find in Paper |
|----------|---------|----------------------|
| Single-agent or multi-agent? | Single / Multi | Problem Formulation, usually Section 2-3 |
| MDP model type? | MDP / POMDP / Dec-POMDP | Look for "partially observable", "each agent only sees" |
| Global observability during training? | CTDE / Fully Decentralized | "centralized training decentralized execution", "global state" |
| State space: discrete or continuous? | Discrete / Continuous / Mixed | State/observation definition section |
| Action space: discrete or continuous? | Discrete / Continuous / Mixed | Action definition section |
| Cooperative, competitive, or mixed? | Cooperative / Competitive / Mixed | "common reward", "zero-sum", "team reward" |
| Homogeneous or heterogeneous agents? | Homogeneous / Heterogeneous | "identical agents", "different capabilities" |
| Episodic or continuing? | Episodic / Continuing | "episode terminates when", "continuing task" |

### Why Each Question Matters

- **Single vs Multi-agent**: Multi-agent requires communication protocol design and
  centralized/decentralized training strategies
- **MDP vs POMDP**: POMDP **requires memory** (RNN, Transformer, or frame stacking) —
  you cannot use a feedforward-only policy
- **CTDE vs Decentralized**: CTDE means the critic can see global state during training
  (but not during execution)
- **State space type**: Determines encoder architecture (CNN for images, MLP for vectors,
  specialized encoders for graphs)
- **Action space type**: Determines policy head (Categorical for discrete, Gaussian for
  continuous, special heads for parameterized/mixed)
- **Cooperative/Competitive/Mixed**: Determines reward structure and whether independent
  learning is appropriate
- **Homogeneous vs Heterogeneous**: Heterogeneous agents may need separate networks
  parameterized differently per agent type
- **Episodic vs Continuing**: Affects discount factor, termination bootstrap handling

### Scenario Summary Template

```markdown
# Scenario Summary: [Paper Title]

## Agent Configuration
- Number of agents: [N]
- Agent type: [homogeneous / heterogeneous — specify types]
- Control: [centralized / decentralized / CTDE]

## MDP Model
- Type: [MDP / POMDP / Dec-POMDP]
- State space: [discrete/continuous], dimensions: [full specification]
- Action space: [discrete/continuous], dimensions: [full specification]
- Observation per agent: [what each agent sees, dimensions]
- Global state (if CTDE): [what the critic sees, dimensions]

## Task Characteristics
- Cooperative/competitive/mixed: [...]
- Episodic/continuing: [...]
- Max episode length: [N steps or none]
- Reward: [sparse/dense, single/team/individual, shaping terms]

## State & Action Space Detail
### State Space
| Component | Type | Dimension | Range | Description |
|-----------|------|-----------|-------|-------------|
| ...       | ...  | ...       | ...   | ...         |

### Action Space
| Component | Type | Dimension | Range | Description |
|-----------|------|-----------|-------|-------------|
| ...       | ...  | ...       | ...   | ...         |
```

---

## Reading Methodology

### Pass 1: Scenario-First Quick Skim (5-10 minutes)
Goal: fill in the scenario summary template above.

Read in this order:
1. Problem Formulation / System Model section → fill scenario table
2. Title + Abstract → core idea
3. Introduction last paragraph → list of contributions
4. Figures and tables → experimental results overview
5. Conclusion → limitations

### Pass 2: Deep Algorithm Read (30-60 minutes)
Goal: understand the algorithm design motivation and core mechanisms, with a focus on
**data flow** (what goes in, what comes out, at what dimensions).

- Read the Methodology / Approach section carefully
- Understand the pseudocode (if available) — see Pseudocode Analysis below
- Grasp the intuition behind each equation
- Understand the essential differences from baseline methods

### Pass 3: Detail Extraction (for reproduction)
Goal: extract every detail needed for implementation item by item (see checklist below).

---

## Algorithm Pseudocode Analysis (Data-Flow Focus)

This is the most important part of Phase 1. For each step in the paper's pseudocode:

### For Every Step, Answer:

1. **Input**: What tensors go in? From where? What shape?
2. **Output**: What tensors come out? To where? What shape?
3. **Processing**: What operations transform input to output? (concatenation, attention,
   gating, normalization, etc.)

### Produce a Data-Flow Diagram

```
INPUT LAYER:
  obs[t]          — shape: (batch, obs_dim)           ← from environment
  action[t-1]     — shape: (batch, action_dim)        ← from previous step (optional)

ENCODER:
  → [Encoder Network] → hidden_state[t] — shape: (batch, hidden_dim)

  For POMDP / recurrent:
    hidden_state[t-1] — shape: (batch, hidden_dim)    ← from previous timestep
    → [RNN/GRU/LSTM Cell] → hidden_state[t] — shape: (batch, hidden_dim)
    → [optional: Attention over history] → context[t]

POLICY HEAD:
  hidden_state[t] → [Actor Network] → action_distribution
    Continuous: μ[t] (batch, action_dim), σ[t] (batch, action_dim)
    Discrete: logits[t] (batch, n_actions)

CRITIC HEAD:
  [hidden_state[t] (+ global_state for CTDE)] → [Critic Network] → value[t] (batch, 1)
    Or: Q(s,a) for each action — shape: (batch, n_actions)

LOSS COMPUTATION:
  [collected trajectory / sampled batch] → [Loss Function] → loss[t]
    Policy loss: [...]
    Value loss: [...]
    Auxiliary loss: [...]
```

### Label Every Dimension

For every tensor in the diagram, write its shape explicitly:

```
obs:                    (batch_size, obs_dim)          e.g., (256, 18)
hidden (after encoder): (batch_size, hidden_dim)       e.g., (256, 128)
action (continuous):    (batch_size, action_dim)       e.g., (256, 2)
value:                  (batch_size, 1)                e.g., (256, 1)
```

At implementation time, these dimensions must match exactly.

### Multi-Agent Data Flow

For multi-agent papers, produce a diagram that shows per-agent data flow AND
inter-agent communication:

```
Agent i (at time t):
  local_obs_i[t]      — shape: (batch, n_agents, local_obs_dim)
  → [Local Encoder] → local_hidden_i[t]

  [Communication step]:
    messages from other agents → [Aggregator (Attention/Mean/...)] → global_context_i[t]
    → combined_hidden_i[t] = concat(local_hidden_i[t], global_context_i[t])

  → [Policy Head] → action_i[t]
  → [Critic Head] → value_i[t]  (may use global state if CTDE)
```

---

## Information Extraction Checklist

> Fill in item by item. Do not skip any. Label each item with information source and
> confidence level: ✅ explicit / ⚠️ inferred / ❓ guessed / ❌ missing

### A. Core Algorithm Mechanism

- [ ] Algorithm type (on-policy / off-policy / model-based / offline)
- [ ] Core loss functions (policy loss / value loss / auxiliary loss)
- [ ] What new mechanism does the paper propose? How does it differ from prior methods?
- [ ] Do you understand the meaning of each step in the pseudocode?
- [ ] **Data-flow verified**: inputs, outputs, and dimensions at every step

### B. Network Architecture — Input/Output Dimensions

For each network in the algorithm, specify its I/O dimensions:

**Actor (Policy Network)**
- [ ] Architecture type: MLP / CNN / Transformer / RNN
- [ ] **Input**: what? shape? (this must match the observation space from the scenario summary)
- [ ] **Output**: what? shape? (this must match the action space from the scenario summary)
- [ ] Hidden layers: count and width
- [ ] Activation function
- [ ] Weight initialization method
- [ ] Independent log_std parameter? (for continuous actions)
- [ ] Weight sharing with critic?

**Critic (Value / Q-Network)**
- [ ] Architecture type
- [ ] **Input**: what? shape? (obs only? obs+action? global state for CTDE?)
- [ ] **Output**: what? shape? (scalar value? Q-values per action?)
- [ ] Hidden layers: count and width
- [ ] Activation function
- [ ] Single Q or double Q?
- [ ] Distributional value/critic?

**Other Networks**
- [ ] Encoder / representation network (input → hidden mapping)?
  - **Input shape → Output shape**:
- [ ] Memory network (RNN/GRU/LSTM)?
  - **Hidden state shape**:
- [ ] Communication / attention module (for multi-agent)?
  - **Per-agent input shape → aggregated output shape**:
- [ ] Target network structure: same as learned network?

### C. Hyperparameters

**Optimizer**
- [ ] Optimizer type (Adam / SGD / RMSprop)
- [ ] Learning rate (actor vs critic may differ)
- [ ] Betas / epsilon / weight decay
- [ ] Learning rate schedule?
- [ ] Gradient clip norm

**Algorithm-Specific Hyperparameters**
- [ ] Discount factor γ
- [ ] GAE λ (if used)
- [ ] Entropy coefficient
- [ ] Value loss coefficient
- [ ] Clip range (PPO)
- [ ] Polyak averaging τ (SAC / TD3)
- [ ] Exploration noise (DDPG / TD3)
- [ ] ε-greedy schedule (DQN)

**Data-Related**
- [ ] Replay buffer size
- [ ] Batch size
- [ ] Prioritized replay? (α, β)
- [ ] n-step returns (if used)

**Training Procedure**
- [ ] Environment steps between updates?
- [ ] Gradient steps per update?
- [ ] Update-to-data ratio (UTD)
- [ ] Target network update frequency & method (hard/soft)

### D. Environment Settings

- [ ] Environment name and version number
- [ ] Observation space (dimensions, range) — **cross-check with scenario summary**
- [ ] Action space (dimensions, range, continuous/discrete) — **cross-check with scenario summary**
- [ ] Reward function formula — **every term, every coefficient**
- [ ] Reward scale / clip applied?
- [ ] Observation normalization / clipping?
- [ ] Max episode length
- [ ] Action repeat / frame skip?
- [ ] For Atari: frame stacking, grayscale, resize
- [ ] For MuJoCo: version differences (v2/v3/v4) can be significant

### E. Evaluation Protocol

- [ ] Total training timesteps
- [ ] Evaluation frequency (every N steps)
- [ ] Number of evaluation episodes per evaluation
- [ ] Deterministic or stochastic policy for evaluation?
- [ ] Number of random seeds
- [ ] Mean ± std or mean ± stderr?
- [ ] Learning curve smoothing? (smoothing window size)

### F. Baseline/Comparison Algorithms

- [ ] List every algorithm the paper compares against
- [ ] For each baseline: is it a canonical version or a variant?
- [ ] If variant: what specific modification was made?

---

## Configuration Template

```yaml
paper:
  title: ""
  arxiv_id: ""
  venue: ""
  year: ""

scenario:
  agent_count: null
  agent_type: ""         # single / homogeneous / heterogeneous
  mdp_type: ""           # MDP / POMDP / Dec-POMDP
  global_observability: false
  cooperative: true
  episodic: true
  max_episode_steps: null

algorithm:
  name: ""
  type: ""               # on-policy / off-policy / model-based / offline
  family: ""             # policy_gradient / q_learning / actor_critic / ...

network:
  actor:
    architecture: ""
    input_shape: []
    output_shape: []
    hidden_layers: []
    activation: ""
    output_activation: ""
    init_method: ""
    init_scale: null
  critic:
    architecture: ""
    input_shape: []
    output_shape: []
    hidden_layers: []
    activation: ""
    init_method: ""
    dual_critic: false
  shared_encoder: false
  target_network:
    use: false
    update_method: ""    # hard / polyak
    update_frequency: null
    polyak_tau: null

hyperparameters:
  optimizer:
    type: ""
    learning_rate: null
    actor_lr: null
    critic_lr: null
    betas: [null, null]
    eps: null
    weight_decay: null
  discount_factor: null
  gae_lambda: null
  batch_size: null
  replay_buffer_size: null
  entropy_coef: null
  value_loss_coef: null
  max_grad_norm: null

environment:
  name: ""
  version: ""
  max_episode_steps: null
  reward_scale: null
  observation_clip: null
  action_repeat: null

training:
  total_timesteps: null
  n_seeds: null
  eval_frequency: null
  n_eval_episodes: null
  deterministic_eval: true

comparison_algorithms: []
  # List of (algorithm_name, canonical/variant, paper_reference)

evaluation:
  metrics: []
  baseline_results: {}
```

---

## Signal Word Index

These phrases in papers often hide important implementation details nearby:

| Signal Phrase | Likely Contains |
|---------------|-----------------|
| "our code is available at" / "code repository" | GitHub URL (Phase 0) |
| "we use" / "we set" | Hyperparameter values |
| "following" / "as in" | References to other people's settings |
| "we found ... worked best" | Tuned hyperparameters |
| "consists of" / "architecture" | Network structure |
| "implementation details" / "training details" | Critical info in appendix |
| "we normalize" / "we clip" / "we scale" | Data preprocessing |
| "for fair comparison" | Evaluation protocol |
| "over X seeds" | Statistical significance info |
| "without" (e.g., "without this trick...") | Ablation information |
| "partially observable" / "each agent only observes" | POMDP — need recurrent policy |
| "centralized training decentralized execution" / "CTDE" | Critic sees global state |
| "identical agents" / "parameter sharing" | Homogeneous multi-agent |

---

<!-- TODO: user to add specific signal words or reading experiences -->
