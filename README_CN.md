# RL Paper Reproduction（强化学习论文复现）

一个 Claude Code skill，提供从论文到可验证复现结果的端到端支持。

从论文 PDF/URL → 可工作的实现 → 验证结果 — 系统化的递进式验证工作流 + 经过验证的代码框架。

## 功能特性

### 🔍 Phase 0：代码开源检查
- 检查论文是否提及代码开源（URL、脚注、附录）
- 使用论文标题在 GitHub 和 PapersWithCode 搜索社区实现
- 评估找到的仓库（stars、活跃度、可复现性声明）
- 只有确认没有任何开源代码时才从零复现

### 📄 Phase 1：场景优先的论文理解
- **场景优先阅读**：在深入算法之前，先确定 agent 数量、MDP 类型、可观性、状态/动作空间类型
- **算法伪代码数据流分析**：对每一步追踪输入、输出和维度
- 多智能体数据流：每个 agent 的编码、agent 间通信、集中式 critic
- 结构化的场景总结和数据流图模板

### 📋 Phase 2：信息提取
- 40+ 项提取清单（重点关注意 I/O 维度）
- 含场景设置的 YAML 配置模板
- 信息来源可信度标注：✅ 论文明确给出 / ⚠️ 推断 / ❓ 推测 / ❌ 缺失
- 信号词索引，帮你找到隐藏的实现细节

### 🔧 Phase 3：环境搭建
- 环境选择决策树（Classic Control、MuJoCo、Atari、DM Control、自定义）
- 版本兼容性指南（MuJoCo v2→v4 迁移、Atari 配置细节）
- 随机 baseline 验证清单

### 💻 Phase 4：实现与训练
- **参考代码框架**：来自 `Soft-DRGN` 项目验证过的架构，5 层分离
  （scenarios → modules → agents → trainers → utils）
- **递进式验证**：基础设施 → 核心算法 → 对比 baseline → 完整算法
- **对比算法构建**：实现论文对比的所有 baseline
  - 经典 DRL 算法保持经典性（DQN = Nature 2015, PPO = Schulman 2017 等）
  - 所有算法适配到相同的场景设定
- 常见 RL 陷阱（含正确/错误代码对比）
- 训练监控清单和异常信号速查表

### 📊 Phase 5：结果对比
- 复现判定标准（2σ/5σ 阈值）
- **6+1 步排查流程**（Step 0：对比算法合理性检查）
- **升级指南**：何时以及如何委托 `rl-assistant` 进行深度诊断
- 5 类差异来源分类

### 🔬 Phase 6：代码审查与未来方向
- 场景正确性检查（参数、单位、奖励函数是否与论文一致）
- 代码正确性（bug 排查、边界情况）
- 局限性分析与未来研究方向

### 🤝 与 rl-assistant 的配合

| 场景 | 处理方式 |
|------|---------|
| 训练问题（reward、loss、exploration） | → `rl-assistant` `references/debug.md` |
| 代码审查（10 类 RL bug 清单） | → `rl-assistant` `references/code-review.md` |
| 统计分析 | → `rl-assistant` `scripts/compare_runs.py` |
| 性能优化 | → `rl-assistant` `references/code-review.md` |

### 🐍 分析脚本

| 脚本 | 功能 |
|------|------|
| `scripts/extract_config.py` | 从论文信息生成训练 config.yaml |
| `scripts/setup_env_check.py` | 验证环境与论文描述的一致性 |
| `scripts/compare_with_paper.py` | 统计对比 + 复现判定 |

## 快速开始

### 从头复现一篇论文

```
> 我想复现 PPO 的原始论文，这是 PDF。

Skill 会：
0. 检查代码是否已开源（Phase 0）
1. 理解场景设定和算法数据流（Phase 1）
2. 提取所有配置细节并标注来源可信度（Phase 2）
3. 帮你搭建环境并做版本检查（Phase 3）
4. 递进式实现 + 所有对比 baseline（Phase 4）
5. 对比结果与论文基准值（Phase 5）
6. 审查代码 + 提出未来方向（Phase 6）
```

### 结果对不上论文

```
> 我复现的 SAC 结果比论文低了 30%。

Skill 会：
1. 执行 6+1 步排查流程
2. 先检查 baseline 算法是否在合理范围内
3. 交叉比对 Phase 2 中标注为 ❓ 和 ❌ 的项
4. 将实现与伪代码逐行对比、检查常见陷阱
5. 升级到 rl-assistant 进行深度 reward/loss/exploration 诊断
```

## 设计原则

1. **忠实复现优先于创新** — 先匹配论文，再改进
2. **质量优先于 token 节约** — 复现精度是第一优先级
3. **穷尽所有细节** — RL 对大量配置选择高度敏感
4. **递进式验证** — baseline → 核心算法 → 对比算法 → 完整算法 → 对比
5. **标注"论文说的"和"我们推测的"** — 让差异排查有迹可循
6. **报告不确定性** — mean ± std（N seeds），不给单 seed 结论

## 环境要求

- Python 3.8+
- PyTorch 2.0+
- numpy, scipy（分析脚本需要）
- PyYAML（配置脚本需要）
- 可选：tensorboard, wandb（训练监控）

## 项目结构

```
rl-paper-repro/
├── SKILL.md                          # 主入口 — 6 Phase 工作流 + 场景路由
├── README.md                         # 英文 README
├── README_CN.md                      # 本文件（中文 README）
├── references/
│   ├── paper-reading.md              # 场景优先阅读 + 数据流分析 + 提取清单
│   ├── environment-setup.md          # 环境搭建指南 + 版本陷阱 + 验证
│   ├── implementation.md             # 框架参考 + 递进式实现 + 常见陷阱
│   └── result-comparison.md          # 对比方法论 + 升级指南 + 报告模板
└── scripts/
    ├── extract_config.py             # 论文信息 → 训练配置 YAML
    ├── setup_env_check.py            # 环境一致性检查
    └── compare_with_paper.py         # 统计对比 + 复现判定
```

## 许可证

MIT
