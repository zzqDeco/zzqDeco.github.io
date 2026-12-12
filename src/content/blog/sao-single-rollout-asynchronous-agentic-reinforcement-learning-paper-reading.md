---
title: "SAO 论文精读：单轨迹异步优化、双边重要性采样与 Agentic RL 稳定训练"
description: "精读 SAO 如何通过单轨迹异步采样、双边 Token 级重要性门控、快速价值模型更新和 Skip-Observation GAE 稳定训练长时域推理与编码智能体"
pubDate: "2026-07-15T09:46:03+08:00"
updatedDate: "2026-07-15T09:46:03+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Reinforcement Learning"
  - "Agentic RL"
  - "Asynchronous RL"
  - "LLM Post-Training"
  - "Training Systems"
draft: false
---

单轮数学题与多轮仓库编码任务，在强化学习训练系统中面临的耗时分布完全不同。

单轮推理中，每条样本生成时间大体在同一量级。为每个 Prompt 并发采样 $G=8$ 条回复并计算组内相对优势的 GRPO，省去了独立价值网络的显存，又能保持训练稳定。但智能体一旦进入多轮代码修改与单元测试循环，不同轨迹的耗时就会拉开数十倍甚至上百倍的差距。只要同一组里 7 条轨迹在 30 秒内结束，第 8 条却卡在长达 300 轮的排错循环里，前 7 条数据就只能原地等待，直到凑齐整组才能算出均值和标准差。

清华大学与 Z.AI 团队提出的 [Single-Rollout Asynchronous Optimization（SAO）](https://arxiv.org/abs/2607.07508) 用于 750B 总参数、40B 激活参数的 [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) 后训练管线。论文将采样组大小压至 $G=1$，单条轨迹完成即入队，并用双边硬门控过滤极端离策 Token，同时以双倍速冻结注意力 Critic 和跨观测 GAE 重建信用分配。在 `Qwen3-30B-A3B` 上，SAO 稳定跑满 1000 步，将 AIME2025 从 `80.4%` 提至 **`97.3%`**、BeyondAIME 从 `53.3%` 提至 `74.8%`，SWE-Bench Verified 达到 `29.8%`。

## 组同步屏障与单轨迹流

### PPO 与 GRPO 的异步两难

假设一个训练批次需要收集 $B=128$ 条轨迹。在工具集成推理或代码修复场景里，简单题目调用一两次 Python 就能结束，复杂任务却可能反复编辑、编译和重跑测试，直逼 50 轮乃至 300 轮上限，生成上十万个 Token。同步批处理下，整批完成时间由最慢的长尾轨迹决定：

$$
T_{\text{batch}}^{\text{sync}}
\approx \max_{i\in\{1,\ldots,B\}} T_i.
$$

异步 Actor-Learner 架构通过物理切分推理节点与训练节点来拆掉批处理屏障：先完成的轨迹直接进入就绪队列，训练端攒够样本立即更新并推送新权重，慢轨迹继续在后台执行。但这把“硬件干等的同步空泡”转换成了“策略滞后与离策分布漂移”——当耗时最长的轨迹终于完成入队时，训练端可能已经更新了十几轮参数。

```text
rollout workers              learner
---------------              -------
trajectory A --done------->  replay / ready queue
trajectory B --------done->  sample -> optimize
trajectory C --done------->  publish new weights
trajectory D ------------->  continue generation
```

在此背景下，PPO 与 GRPO 各自背着不同的包袱。给定问题 $q$ 与自回归序列 $y=[y_1,\ldots,y_{|y|}]$，PPO 计算当前策略与采样参考快照 $\pi_{\theta_{\text{old}}}$ 的逐词概率比，再优化裁剪代理目标：

$$
r_t(\theta)=
\frac{\pi_\theta(y_t\mid q,y_{<t})}
{\pi_{\theta_{\text{old}}}(y_t\mid q,y_{<t})},
\qquad
\mathbb{E}\left[
\frac{1}{|y|}\sum_{t=1}^{|y|}
\min\left(
r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)
\right].
$$

为压低策略梯度方差，PPO 维护与策略同规模的价值网络 $V_\phi$，用均方误差 $\mathcal L_{\phi}^{\mathrm{VF}} = \mathbb E[(V_\phi(q,y_{<t})-R)^2]$ 拟合真实回报，再经广义优势估计（GAE）累积 TD 残差：

$$
\hat A_t^{\mathrm{GAE}}
=\sum_{l=0}^{|y|-t-1}(\gamma\lambda)^l\delta_{t+l},
\qquad
\delta_t=r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t).
$$

PPO 的基线 $V_\phi(s_t)$ 只依赖当前状态，天然支持单问题单轨迹，代价是显存与算力开销翻倍。GRPO 为了省掉 Critic，对每个问题并发采样 $G$ 条回复，用组内奖励均值 $\mu_R$ 和标准差 $\sigma_R$ 构造相对优势：

$$
\hat A_{i,t}
=\frac{R_i-\mu_R}{\sigma_R},
\qquad
\mu_R=\frac{1}{G}\sum_{j=1}^{G}R_j,
\qquad
\sigma_R=
\sqrt{\frac{1}{G}\sum_{j=1}^{G}(R_j-\mu_R)^2+\epsilon_{\text{stab}}}.
$$

这一省显存的技巧到了长时域异步场景就变成了一道同步锁：**只要同组第 $G$ 条慢轨迹尚未跑完，先结束的 $G-1$ 条轨迹就无法算出优势**。而在真实在线交互或不可回滚的外部系统里，同一起始状态也往往无法复制多份并行试错。

### 单轨迹流与全局批次语义

SAO 的切入点是将采样组大小压到 $G=1$，拆掉同问题样本间的等待屏障。

![SAO single-rollout overview](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-fig02-single-rollout-overview.webp)

如上图对比，GRPO 队列必须等待同属一个 Prompt 组的轨迹全部收齐才放行；SAO 则让每个 Prompt 只跑一条轨迹，按实际完成先后顺序流式入队。

需要注意，**单轨迹采样并不等于训练批大小为 1**。实验里 SAO 每次参数更新的全局策略批次仍为 `128` 条轨迹，只是从 GRPO 的 `16 × 8`（16 个问题各采 8 条）变成了 `128 × 1`（128 个独立问题各采 1 条）：

```text
many distinct prompts
  -> 1 rollout per prompt (no sibling barrier)
  -> completion-ordered ready queue
  -> aggregate 128 completed trajectories into 1 global batch
  -> 2 critic updates + 1 policy update
```

同样的 128 条轨迹算力预算下，单步更新能覆盖 8 倍数量的独立问题，同时去掉了组内长尾阻塞。代价随之而来：拿掉组内均值后，异步队列里的陈旧轨迹与单样本方差会直接冲击策略梯度。

## 双边直接重要性采样与硬门控

### 三种策略版本与对数偏移

异步强化学习里有三类容易混淆的策略分布，必须分开处理：

| 策略名称 | 数学记号 | 物理含义 |
| --- | --- | --- |
| 当前策略 | $\pi_\theta$ | 训练端正在执行反向传播与参数更新的模型 |
| 旧策略快照 | $\pi_{\theta_{\text{old}}}$ | 传统 PPO 在单轮优化开始前固定的参考快照 |
| 行为采样策略 | $\pi_{\text{rollout}}$ | 推理引擎生成具体某个动作 Token 那一刻的真实分布 |

同步训练里后两者重合；异步训练中，一条长轨迹生成期间训练端已经更新了多次，拿训练端最近一次的 $\pi_{\theta_{\text{old}}}$ 当分母，根本反映不了轨迹采样时的真实分布。

仅靠模型版本号之差 $\operatorname{lag}(\tau)=v_{\text{learner-at-consume}}-v_{\text{rollout}}$ 来丢弃旧数据同样不够准确。有些常见连接词跨 5 步更新概率几乎不变，有些关键工具调用词跨 2 步就偏移了几个数量级。真正决定单步梯度风险的，是当前策略与采样策略在具体动作 Token 上的对数概率差：

$$
\Delta\ell_t
=\log\pi_\theta(a_t\mid s_t)
-\log\pi_{\text{rollout}}(a_t\mid s_t).
$$

SAO 放弃维护多版本历史快照 $\pi_{\theta_{\text{old}}}$，直接在推理引擎生成每个动作 Token 时把行为对数概率 $\log\pi_{\text{rollout}}(a_t\mid s_t)$ 随轨迹落盘，训练时据此直接计算 Token 级重要性比率：

$$
r_t(\theta)
=\exp\left(
\log\pi_\theta(a_t\mid s_t)
-\log\pi_{\text{rollout}}(a_t\mid s_t)
\right).
$$

### 从软截断到非对称硬清零

标准 PPO 裁剪在异步滞后下会留下单侧漏洞。当优势 $\hat A_t > 0$ 且 $r_t < 1-\epsilon$ 时，$\min(r_t\hat A_t, (1-\epsilon)\hat A_t)$ 会选中未截断的 $r_t\hat A_t$，继续施加梯度硬把当前策略早已放弃的旧动作拉回来；当 $\hat A_t < 0$ 且 $r_t > 1+\epsilon$ 时同样不会截断。在滞后十几步的轨迹里，这类严重离策的尾部 Token 足以在几步内把训练拉崩。

SAO 采用双边直接重要性采样（Direct Double-Sided Importance Sampling, DIS），把优化目标写成：

$$
L(\theta)
=\hat{\mathbb E}_t\left[
f(r_t(\theta);\epsilon_l,\epsilon_h)
\hat A_t
\log\pi_\theta(a_t\mid s_t)
\right],
\qquad
f(x;\epsilon_l,\epsilon_h)=
\begin{cases}
x, & 1-\epsilon_l < x < 1+\epsilon_h,\\
0, & \text{otherwise}.
\end{cases}
$$

**无论优势是正是负，只要比率跌破下界 $1-\epsilon_l$ 或超过上界 $1+\epsilon_h$，该 Token 的梯度直接清零。** 论文在两类任务上标定了非对称可信区间：数学推理取 $\epsilon_{\text{low}}=0.3,\ \epsilon_{\text{high}}=5.0$，对应 $0.7 < r_t(\theta) < 6.0$；SWE-Bench 编码取 $\epsilon_{\text{low}}=0.8,\ \epsilon_{\text{high}}=3.0$，对应 $0.2 < r_t(\theta) < 4.0$。

这里所谓严格门控指的是越界即清零，而不是把区间收得很窄。概率比率的上下两侧在优化动力学上并不对称：对当前策略正在强化的新兴动作可以给到 4～6 倍上界，以保住有效学习信号；对已被当前策略淘汰的极低概率旧动作则收紧下界，避免强行拉回旧分布。

### 对数空间保护与跨引擎对齐

工程实现 DIS 时有两处隐蔽风险。第一，在 `bf16` 混合精度下，不要先求概率再相除，也不要先算 `exp` 再比阈值。严重离策的对数差达到几十时，`exp(delta)` 会溢出成 `Inf`，乘以 `0` 后直接炸出 `NaN`。正确做法是在对数空间完成门控判断 $\log(1-\epsilon_l) < \Delta_t < \log(1+\epsilon_h)$，只对区间内的合法位置计算指数，并用 `.detach()` 阻断比率本身的梯度回传：

```python
log_ratio = current_logprobs - rollout_logprobs
trusted = (log_ratio > math.log(1.0 - eps_low)) & (log_ratio < math.log(1.0 + eps_high))
weight = torch.where(trusted, torch.exp(torch.clamp(log_ratio, max=10.0)), 0.0)
policy_loss = -(weight.detach() * advantages * current_logprobs)[action_mask & trusted].mean()
```

第二，推理引擎与训练引擎在相同权重下的对数概率语义必须对齐。异步系统常以 SGLang 或 vLLM 跑采样，以 Megatron-LM 或 FSDP 跑训练。若采样侧保存的是未除温度或经 Top-$p$ 截断后的概率，而训练侧重算的是全词表原始 Softmax，即便权重完全一致，$r_t(\theta)$ 也会偏离 `1.0`，让 DIS 把框架误差当成策略滞后错杀掉。

## 稳健价值网络：双倍速与冻结注意力

### 为什么滑动均值救不了单轨迹

采样组缩到 $G=1$ 后，每题只剩单个标量奖励 $R$。如果不引入价值网络，改用全局或按题目历史的滑动均值 $\bar R$ 充当基线 $\hat A = R - \bar R$，实验中的 AIME2025 准确率会跌到 `79.8%`，低于未训 RL 的 SFT 起点 `80.4%`。

滑动均值不区分题目难度，也不感知多轮推理的当前状态。一道成功率只有 5% 的难题拿到 $+1$ 分，和一道 99% 都能做对的简单题拿到 $+1$ 分，理应获得强度迥异的梯度信号。只有恢复状态相关的价值网络 $V_\phi(s_t)$，让基线依据题面与已展开上下文动态估计剩余预期回报 $\hat A_t \approx R_t - V_\phi(s_t)$，单轨迹梯度才能控制方差。

### 双时间尺度与 MoE 局部微调

拿掉组内统计保护后，Critic 本身的追踪速度和稳定性直接决定上限。策略每更新一步，轨迹状态分布和回报期望都会漂移；若 Critic 按 1:1 步调跟随，估出来的永远是上一代策略的价值。SAO 借鉴双时间尺度随机逼近的思路，把 Critic 与 Actor 的更新频率设为 `2:1`：

$$
\text{for each policy update:}
\qquad
\underbrace{K\text{ critic updates}}_{K=2}
+\underbrace{1\text{ actor update}}_{1}.
$$

学习率也同步拉开：Policy 取 $1\times10^{-6}$，Critic 取更高的 $5\times10^{-6}$ 并配 10 步线性 Warmup，每次策略更新前先让 Critic 在当前批次迭代两轮。

频率翻倍、学习率放大 5 倍后，新的问题是梯度震荡。在 128K 长上下文加末端稀疏二值奖励下，回归误差反传极易拉爆 Critic 梯度。作者分模块监控全参数 Critic 的梯度范数后发现，**剧烈震荡主要集中在全注意力层，MoE 专家投影层的梯度则平稳得多**。

由于 Critic 与 Policy 同样从已具备推理能力的 SFT 模型初始化，底层 Attention 已经学会在长上下文中关联代码行和报错信息；RL 阶段 Critic 需要调整的，主要是把提取好的高层表征映射到标量回报。SAO 因此在训练全程**冻结 Critic 的全部 Attention 层，仅微调 MoE 投影层**，并前置规模化价值预训练冷启动，在稳定表征与可塑性之间取得平衡。

![SAO value training ablation](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-table03-value-training-ablation.webp)

价值网络专项消融印证了两项改动的份量：把更新次数从 $K=2$ 降回单步更新，AIME2025 从 `97.3` 跌至 `95.0`，更难的 BeyondAIME 下滑超过 5 个百分点至 `69.75`；若不冻结 Attention 而放开全参数训练，AIME2025 直接跌落 `6.68` 个百分点至 **`90.62`**。

## 跨观测的 Token 级优势估计

### 跨观测 GAE 递推与索引

多轮智能体轨迹由模型动作与环境观测交替拼接而成：

$$
\mathcal T=[a_0,o_0,a_1,o_1,\ldots],
$$

其中 $a_i$ 是模型生成的思维链、代码或补丁，$o_i$ 是工具返回的标准输出、文件内容或报错栈。前向传播时两者都以 Token ID 形式进入 Transformer，但在强化学习定义下，**只有 $a_i$ 是策略的决策动作，$o_i$ 属于外部环境的状态转移**。

若按传统方式逐个 Token 倒推 GAE，在第 $i$ 轮动作末尾 $a_{i,N}$ 之后会穿过几百上千个环境日志 Token，不仅把外部文本波动混进价值残差，还会让 $\gamma\lambda$ 的连乘把下一轮决策信号稀释掉。SAO 的 Skip-Observation Token-level GAE 在动作边界直接跳过整段 $o_i$，将第 $i+1$ 轮动作的首个 Token $a_{i+1,0}$ 接回 $a_{i,N}$：

$$
\hat A(a_{i,N})
=\delta_i+\gamma\lambda\hat A(a_{i+1,0}),
\qquad
\delta_i
=r_i+\gamma V(a_{i+1,0})-V(a_{i,N}).
$$

跳过 $o_i$ 并不会丢掉环境反馈。因果自注意力计算 $V(a_{i+1,0})$ 时，输入前缀已经完整包含整段 $o_i$。只要报错栈里出现致命异常，$V(a_{i+1,0})$ 的预测值就会立刻下挫，通过 $\delta_i$ 生成负向残差，直接惩罚触发这次错误调用的动作序列。

数据预处理阶段只需为每个位置构建好 `next_action_index` 跳转表即可落地：

| 轨迹片段类型 | 生成主体 | 参与策略梯度 (`action_mask`) | 参与价值回归 | GAE 倒推下一位置 (`next_action_index`) |
| --- | --- | :---: | :---: | --- |
| 动作内部 Token ($a_{i,k},\ k < N$) | 策略模型 $\pi_\theta$ | `1` | 是 | 相邻下一动作 Token $a_{i,k+1}$ |
| 动作末尾 Token ($a_{i,N}$) | 策略模型 $\pi_\theta$ | `1` | 是 | 跨过 $o_i$，直连下一轮首动作 $a_{i+1,0}$ |
| 环境观测片段 ($o_i$) | 外部工具与沙箱 | `0` | 屏蔽 | 不参与递推，直接跳过 |
| 终局动作末尾 ($a_{\text{last},N}$) | 策略模型 $\pi_\theta$ | `1` | 是 | 终止哨兵，自举价值置 `0` |

### 长度自适应衰减与动作粒度

在 128K 上下文上限下，短样本可能只写 2000 个动作 Token，长样本则达 40000 个。固定常数 $\lambda$ 会让长轨迹前半截的回报信号提前衰减殆尽。SAO 沿用 VAPO 的长度自适应策略衰减，按有效长度 $l$ 动态设定 $\lambda_{\text{policy}}$，而 Critic 回归目标保持无偏的 $\lambda_{\text{critic}}=1$：

$$
\lambda_{\text{policy}}
=1-\frac{1}{\alpha l},
\qquad \alpha=1.5.
$$

序列越长，$\lambda_{\text{policy}}$ 越贴近 `1`，保证终局信号穿透长推理链；序列越短，衰减适度加强以压低方差。

论文附录还对比了 Token 级与按对话轮次聚合的 Step 级优势估计。两种 Step 级变体分别用轮内平均价值 $V(S_i)=\frac{1}{n}\sum_{j=1}^{n}v_{i,j}$ 或轮末价值 $V(S_i)=v_{i,n}$ 计算单一轮级优势并广播给整轮所有 Token。

![SAO token-level versus step-level training](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-fig06-token-vs-step-training.webp)

![SAO action granularity ablation](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-table05-action-granularity.webp)

400 步快照对比中，轮末价值优于轮内平均（`87.3 / 62.8` 对 `85.8 / 60.5`），说明因果注意力汇聚后的轮末隐状态更能概括本轮结论；而 Token 级方案进一步达到 **`89.8 / 66.8`**，并从第 150 步起持续领先。当单轮回复前几百字推导正确、只在末尾写工具调用时拼错一个变量名，整轮广播同一负优势会误伤前段正确推理，逐 Token 优势递推保留了这种局部区分度。

### 核心异步训练参考实现

把单轨迹流式入队、$K=2$ 冻结注意力价值更新、跨观测 GAE 和对数空间 DIS 硬门控组装在一起，主控制流可以浓缩为以下逻辑：

```python
ready_queue = AsyncTrajectoryQueue()

async def rollout_worker(prompt, rollout_model, environment):
    trace = []
    state = environment.reset(prompt)

    while not state.terminal:
        # 采样动作并持久化采样时刻真实的 Token 级行为对数概率
        action, token_ids, logprobs = rollout_model.generate(state.context)
        trace.append({
            "role": "action",
            "token_ids": token_ids,
            "rollout_logprobs": logprobs,
        })

        observation, reward, done = environment.step(action)
        trace.append({
            "role": "observation",
            "text": observation,
        })
        state = state.advance(observation, reward, done)

    # 单条轨迹一完成即刻入队，移除同 Prompt 组内等待屏障
    await ready_queue.put(finalize(trace, reward=state.reward))

def learner_step(batch):
    # 构造 action_mask 以及跨过 observation 的 next_action_index 跳转索引
    token_batch = build_action_and_skip_obs_indices(batch)

    # 1. 双倍速价值更新 (K = 2) + 冻结 Attention 仅训练 MoE 投影层
    for _ in range(2):
        values = critic(token_batch.input_ids)
        value_targets = build_skip_observation_returns(
            token_batch, values, gamma=1.0, lam=1.0
        )
        critic_loss = masked_mse_loss(values, value_targets, token_batch.action_mask)
        update_frozen_attention_critic(critic_loss)

    # 2. Skip-Observation Token-level GAE + 长度自适应 lambda
    with torch.no_grad():
        values = critic(token_batch.input_ids)
        advantages = skip_observation_gae(
            token_batch, values, gamma=1.0, alpha=1.5
        )

    # 3. 对数空间双边直接重要性采样 (DIS) 硬门控
    current_logprobs = policy.logprobs(token_batch.input_ids)
    log_ratio = current_logprobs - token_batch.rollout_logprobs
    trusted = (log_ratio > math.log(1.0 - eps_low)) & (
        log_ratio < math.log(1.0 + eps_high)
    )

    effective_mask = token_batch.action_mask & trusted
    ratio = torch.where(effective_mask, torch.exp(torch.clamp(log_ratio, max=10.0)), 0.0)

    actor_loss = -(ratio.detach() * advantages * current_logprobs)[effective_mask].mean()
    update_policy(actor_loss)
    publish_weights_to_rollout_workers()
```

## 长时域基准与千步动力学验证

### 数学推理与 SWE-Bench 主实验

评测基于 `Qwen3-30B-A3B-Thinking-2507` 展开。数学推理侧先用 GPT-OSS-120B 合成的工具集成推理语料做 3 个 Epoch 的 SFT，再以此初始化 Policy 与 Critic，最大交互 50 轮、上下文上限 128K。SWE-Bench Verified 则直接从基座出发，在 OpenHands 框架下运行，上限 300 轮与 128K 上下文。

![SAO benchmark results](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-fig01-benchmark-results.webp)

![SAO math reasoning results](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-table01-math-reasoning-results.webp)

数学基准主表（AIME2025、HMMT Nov 2025、IMOAnswerBench 为 16 次采样均值，BeyondAIME 为 4 次均值）按组件拆出了递进效果。原生异步 GRPO 在约 160 步即发生崩溃，表内记录的崩溃前高点仅比 SFT 微涨（AIME2025 `80.4` 到 `84.2`，BeyondAIME `53.3` 到 `54.8`）。接入 DIS 门控后，`GRPO + DIS` 将两项成绩拉到 `93.5` 与 `70.8`；进一步把 `16 × 8` 组采样换成 `128 × 1` 单轨迹流，仅配 DIS 的 `SAO (DIS only)` 达到 `94.2 / 71.5 / 86.7 / 71.3`；补齐双倍速与冻结注意力 Critic 后，完整版 SAO 将四项指标推至 **`97.3 / 74.8 / 88.3 / 74.0`**，比 `GRPO + DIS` 高出 `3.8`～`4.3` 个百分点，相比 SFT 提升 `16.9`～`21.5` 个百分点。

![SAO SWE-Bench Verified results](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-table02-swe-bench-verified.webp)

在最高 300 轮仓库交互的 SWE-Bench Verified 上，SAO 将解决率从基座的 `23.0%` 提升到 **`29.8%`**，在同等 DIS 保护下高于 `GRPO (w/ DIS)` 的 `27.0%`。

### 千步曲线与内部动力学诊断

![SAO training performance](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-fig03-training-performance.webp)

长达 1000 步的训练曲线显示出两个阶段。绿色原生 GRPO 在 160 步附近崩盘；前 400 步内，`GRPO w/ DIS` 与 SAO 走势贴近。跨过 **400 步** 后，前者步入平缓平台期，SAO 则依托 8 倍问题多样性与持续校准的 Critic 一直爬升到第 1000 步。

![SAO main ablation](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-table04-main-ablation.webp)

![SAO training dynamics](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-fig04-training-dynamics.webp)

结合主消融表与三联内部监控图，各组件的作用机制可以对应到具体曲线：
- **解释方差与 400 步拐点**：用 $\operatorname{EV} = 1 - \frac{\operatorname{Var}(R-V(s))}{\operatorname{Var}(R)}$ 度量价值拟合精度。前 350 步单次与双倍速更新接近，400 步之后双倍速稳定在 `0.6` 以上，单次更新停在 `0.5` 附近，分叉时刻与准确率曲线吻合。
- **Critic 梯度范数**：放开全参数训练后，梯度范数自第 200 步冲破 `6.0` 并剧烈震荡；冻结 Attention 仅微调 MoE 投影层，全程维持在 `1.5`～`2.5`。
- **千分之六的离策尾部**：整个训练过程里被 DIS 置零的 Token 占比峰值仅为 **`0.006`**，约 `0.4%`～`0.6%`。缺少该门控的 `Vanilla VAPO w/o DIS` 裁剪率接近 `0`，在约 90 步即训练崩溃（崩溃前最高 `91.3 / 69.0`）；用每题最近 8 次奖励滑动均值替代 Critic 则仅停在 `79.8 / 55.3`。

### 非平稳偏好切换模拟

在真实在线交互里，用户或环境偏好会随时间漂移。论文构造了文风切换实验，要求模型在学术、可爱、中二和古风四种风格间响应阶段性切换的目标，由 GLM-4.7 判定质量与风格的乘积奖励 $r=r_{\text{quality}}\times r_{\text{style}}$，对照基线采用最近 128 条历史奖励的滑动窗口均值 $b_t=\mathbb E[r_{t-127:t}]$。

![SAO online learning simulation](/images/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning/sao-fig05-online-learning.webp)

每次穿过灰色目标切换区间，SAO 都能较快压低旧风格比例、拉起新目标风格；滑动窗口基线因窗口内滞留着上一阶段的历史奖励而响应迟缓，高频更新的状态价值网络在收敛速度和最终奖励高度上都更占优。

## 算法谱系与工程权衡边界

将 SAO 放进现有异步与大模型强化学习方法谱系中，各路线在采样粒度、Critic 开销和离策控制上的取舍如下：

| 方法与系统 | 优势基线来源 | 每 Prompt 采样数 | 是否需要 Critic | 应对异步滞后与多轮交互的机制 |
| --- | --- | :---: | :---: | --- |
| PPO | 学习型 Value Model | $1+$ | 是 | 依赖 $\pi_{\theta_{\text{old}}}$ 快照软裁剪，无跨观测跳跃 |
| GRPO / RLOO | Prompt 组内相对统计 | $G > 1$ | 否 | 受制于组内最慢轨迹同步屏障，长尾空泡大 |
| VAPO | 学习型 Value Model | $1+$ | 是 | 提出长度自适应 GAE，但缺少异步硬门控，易早崩 |
| GSPO / IcePop | 组内相对或序列级校准 | $G \ge 1$ | 视配置 | GSPO 用序列级比率；IcePop 启发双边过滤，SAO 去除对 $\pi_{\theta_{\text{old}}}$ 的依赖 |
| IMPALA | V-trace 修正价值 | $1+$ | 是 | 截断重要性权重修正价值，未针对 128K 观测跳跃定制 |
| [AgentRL](/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning-paper-reading/) | GRPO + 任务级 Token 归一化 | $G = 8$ | 否 | 跨组异步但保留组内 8 轨迹屏障，用滞后引擎做跨策略探索 |
| **SAO** | **Token 级 Value Model** | **$G = 1$** | **是** | **行为对数概率双边硬清零 + $K=2$ 冻结注意力 Critic + 跨观测 GAE** |

在系统生态上，SAO 聚焦于单轨迹异步流的算法稳定与信用分配，与负责分布式引擎和异步权重传输的 [THUDM/slime](https://github.com/THUDM/slime)、[AReaL](https://github.com/inclusionAI/AReaL)、[Alibaba ROLL](https://github.com/alibaba/ROLL) 互补，也是本站《[长期收益强化学习算法研究进展](/blog/long-horizon-reinforcement-learning-credit-assignment-agentic-rl/)》所讨论方法在超长交互大模型后训练上的直接落地形态。

实际引入 SAO 时，有四项工程边界需要提前算账：
- **吞吐收益与双倍 Critic 开销**：训练端多出一套同规模 Critic 且每次更新跑两次前反向；只有当多轮沙箱交互占端到端耗时大头时，用训练侧算力换取采样侧零组内等待才划算。
- **冻结 Attention 对 MoE 的依赖**：仅微调 MoE 投影层建立在 `Qwen3-30B-A3B` 与 `GLM-5.2` 的专家容量之上，迁移到稠密 Transformer 时需验证仅训 FFN 或高秩 LoRA 等替代方案。
- **完成顺序偏差**：完成即入队会让耗时 20 秒的简单题比 15 分钟的难题更早填满队列，工程上常需配合时间窗分桶或难度配额防止简单样本主导早期梯度。
- **冷启动价值预训练**：第 0 步即完全依赖 Critic 提供基线，上线前必须准备包含成败轨迹的离线语料完成价值模型预训练。

## 参考资料

- Zhenyu Hou, Yujiang Li, Jie Tang, Yuxiao Dong, [Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07508)（arXiv:2607.07508v1, 2026）
- Z.AI, [GLM-5.2: Built for Long-Horizon Tasks](https://z.ai/blog/glm-5.2) & [GLM-5.2 Model Card](https://huggingface.co/zai-org/GLM-5.2)
- John Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)（2017）& [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)（2015）
- Zhihong Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)（GRPO, 2024）
- Yu Yue et al., [VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks](https://arxiv.org/abs/2504.05118)（2025）
- Chujie Zheng et al., [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)（GSPO, 2025）
- Ling Team et al., [Every Step Evolves: Scaling Reinforcement Learning for Trillion-Scale Thinking Model](https://arxiv.org/abs/2510.18855)（IcePop, 2025）
- Lasse Espeholt et al., [IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures](https://proceedings.mlr.press/v80/espeholt18a.html)（ICML 2018）
- 相关开源异步与智能体强化学习系统：[THUDM/slime](https://github.com/THUDM/slime)、[THUDM/AgentRL](https://github.com/THUDM/AgentRL)、[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL)、[alibaba/ROLL](https://github.com/alibaba/ROLL)
