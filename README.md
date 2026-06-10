# robot-vla-flow

> 面向**机器人操作(manipulation)的 VLA(Vision-Language-Action)研究框架:统一的 policy 接口下挂 ACT / Diffusion / Flow 三类动作策略,接 RoboMimic 真 mujoco 闭环,串起语言条件、VLM backbone、learned reward、DPO 与 world-model 一致性分析。三仓 Physical Intelligence 生态中的机器人域**(与 driving-vla-flow 驾驶域平级,共享 embodied-world-model枢纽)。

**系统级主线**:生成式策略「提议」、外部验证器「把关」——本仓让 **world model / learned reward** 充当动作的 verifier 与偏好源;与 driving 共用同一信念,由 embodied-world-model 作统一评价器,把「生成 + 验证」闭环回流到两域。

## TL;DR — 是什么 / 不是什么

**是**:一个让你能**端到端跑通「学策略 → 真闭环评测 → 偏好优化 → world-model 校验」**的操作域研究框架,从 toy 2D pick-place 一路到 RoboMimic Lift 真 robosuite/mujoco 闭环,再到 LeRobot 真机接口。8 个 stage 的结构与契约从 day-1 继承自 driving-vla-flow 的成熟模式。

**不是**:不是单一 SOTA policy 复现;不追大规模 sim2real / 真机量产——真机走 LeRobot 接口 + 安全闸的小步验证路线。

## 这套系统能做什么(能力 × 可开展的实验 × 验证状态)

每一行 = 一项**已实现的能力** + 它**支持开展的实验** + 当前**想法验证状态**(✅ 已验证 / 🟡 跑通待量化 / 🟢 接口就位待真跑):


| 能力                                                | 能开展的实验                          | 状态                   |
| ------------------------------------------------- | ------------------------------- | -------------------- |
| ACT / Diffusion / Flow 三类操作策略(共享 `BasePolicy`)    | 同接口下三策略**公平对比**                 | ✅                    |
| RoboMimic Lift **真 mujoco 闭环**(`robosuite` 1.5)   | closed-loop success rate        | 🟡 success 0%(见下)    |
| 多任务 + instruction templates + 语言增强 encoder        | 语言条件多任务                         | ✅                    |
| VLM backbone(Qwen3-VL-2B / SigLIP,frozen / LoRA)  | VLM vs 简单 encoder               | ✅                    |
| Learned RM + 4 类扰动 + Flow-DPO                     | 偏好优化                            | 🟡 gate 在 baseline>0 |
| World Model 集成(`WorldModelSim` + cross-sim 一致性工具) | WM-vs-sim 一致性 / verifier rerank | 🟡 gated on baseline |
| `RobotSimulator` Protocol + SimplerEnv adapter    | 跨 sim 评测                        | 🟢 simpler_env 未装    |
| LeRobot 真机接口 + workspace/max-delta 双安全闸           | sim2real 小步验证                   | 🟢 待硬件               |


研究入口落点:训练 / 评测 / RM / DPO 走 `scripts/`(9 个 CLI)。

## 这套系统验证了哪些想法

把它当成「假设 → 能不能跑通 / 成不成立」的验证台(数字只作**证据**):

- **RoboMimic Lift 真 mujoco 闭环能跑吗?0% 是欠训吗?** → 环路真跑通(`robosuite`/`mujoco` 实测),但 **closed-loop success 当前为 0%**(头号公开瓶颈)。已诊断:open-loop ADE 随训练单调下降(2.13 → 1.29 / 30ep,**训练本身有效**),故更可能是 **action-scale / obs 归一化不匹配**而非欠训——下游 DPO / WM-rerank 据此**主动 gate 住**,不假装有效。
- **从 driving day-1 继承成熟模式做 clean rebuild,结构能不能站住?** → 能:8 stage 结构完整,**411 单测全绿**,DPO / WM / 真机接口都按同一套 schema 钉死。
- **world model 能不能给操作域产偏好信号?** → 已从 em-wm 产出 32 个 lift WM-based preference pairs,下游 DPO 契约校验通过(效果同样 gate 在 baseline>0)。

## Quick Start

```bash
# 单元测试(lazy-import,不需真 sim;任意装了 torch 的 env 即可)
pytest tests/ -q                      # 411 passed, 4 skipped

# 真闭环 / sim:用 robot conda env(已装 robomimic / robosuite / mujoco / lerobot)
ROBOT_PY=/opt/homebrew/Caskroom/miniforge/base/envs/robot/bin/python
$ROBOT_PY scripts/train_policy.py --head flow \
    --robomimic-path data/robomimic/lift/ph/low_dim_v15.hdf5 \
    --epochs 30 --output-dir outputs/robomimic_lift_flow
$ROBOT_PY scripts/eval_policy.py --checkpoint outputs/robomimic_lift_flow/model.pt \
    --sim robomimic --robomimic-dataset data/robomimic/lift/ph/low_dim_v15.hdf5 --n-rollouts 20
```

偏好数据 / RM / Flow-DPO / WM-vs-sim 对比见 `scripts/{generate_preference_data,train_reward_model,train_flow_dpo,compare_wm_vs_sim}.py` 。

## 三仓 Physical Intelligence 生态

三个平级模块 + 一个共享枢纽:


| repo                                                                                   | 角色         | 关注                                                             |
| -------------------------------------------------------------------------------------- | ---------- | -------------------------------------------------------------- |
| [driving-vla-flow](https://github.com/andrewxucoder/driving-vla-flow/tree/dev)         | 驾驶域 VLA 规划 | trajectory flow/diffusion · VLM-as-constraint · BoN · Flow-DPO |
| **robot-vla-flow**(本仓)                                                                 | 机器人操作域 VLA | ACT/Diffusion/Flow policy · learned RM · DPO · 真闭环 rollout     |
| [embodied-world-model](https://github.com/andrewxucoder/embodied-world-model/tree/dev) | **共享枢纽**   | 跨域 latent world model · 闭环 simulator · WM-based 偏好信号源          |


**与本仓的具体耦合**: `WorldModelSim` adapter 把 em-wm 的 world model 包成 `RobotSimulator`,用于 verifier-guided action selection 与 WM-vs-sim 一致性(cross-sim L2 / Spearman);WM-based preference pairs 由 em-wm 产出、喂入本仓 DPO。`BasePolicy` / `@dataclass` schema / DPO 抽象与 driving-vla-flow 对齐。

> **共享 core 现状**:`embodied_flow_core` 目前是 em-wm 内部抽象的 尚未独立分发。

## 明确边界(Out of Scope)

- 真闭环 success 当前 0%——下游 DPO / WM-rerank 的**效果性结论一律 gate 住**,只跑 pipeline 校验。
- SimplerEnv / ManiSkill 是未来扩展,不阻塞 RoboMimic Lift 主线。
- 真机部署仅到 LeRobot 接口 + 安全闸 + mock device,**无硬件实跑**。
- 不训练 VLM 基座(一律 frozen / LoRA)。

## 项目结构

```text
src/robot_vla/
├── data/          # robomimic adapter · trajectory_sample · 扰动 · 偏好数据 · instruction templates
├── envs/          # toy_pick_place · multi_task_toy · robomimic_env · simpler_env · world_model_sim · lerobot · simulator Protocol
├── models/        # ACT / action heads · observation/text/language-augmented/VLM encoders
├── policies/      # BasePolicy 契约 + ACT / Diffusion / Flow wrapper
├── training/      # train loop · DPO · robomimic/toy common
└── evaluation/    # reward · learned reward · rollout eval · cross-sim 一致性

scripts/           # 9 个 CLI:train_policy/multi_task · generate_*_demos · generate_preference_data · train_reward_model · train_flow_dpo · eval_policy · compare_wm_vs_sim
tests/             # 411 passed, 4 skipped
```

