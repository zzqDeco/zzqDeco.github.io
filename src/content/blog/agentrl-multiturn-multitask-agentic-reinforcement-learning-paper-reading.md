---
title: "AgentRL 论文精读：全异步 Rollout-Training、跨策略采样与多任务 Agent 强化学习"
description: "精读 AgentRL 如何通过全异步多轮训练、统一环境控制面、Cross-Policy Sampling、Task Advantage Normalization 和开源训练框架扩展多任务 Agentic RL"
pubDate: "2026-07-15T11:49:06+08:00"
updatedDate: "2026-07-15T11:49:06+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Reinforcement Learning"
  - "Agentic RL"
  - "Asynchronous RL"
  - "Multi-Task Learning"
  - "Code Reading"
draft: false
---

单轮强化学习与多轮多任务智能体训练，在系统调度和策略优化上属于两类问题。

单轮任务只需生成一次回复并由校验器打分。一旦模型进入 WebShop、MySQL、知识图谱、Ubuntu 终端和 ALFWorld 这类异构沙箱连续交互，同步训练管线会立刻暴露四处瓶颈。长短不一的多轮轨迹让 GPU 长时间空等，有状态容器无法直接塞进训练进程；单策略在多步决策树上容易陷入重复死循环，不同任务轮数和序列长度悬殊，混训时梯度也会互相盖过。

清华大学与 Z.AI 团队提出的 [AgentRL: Scaling Agentic Reinforcement Learning with a Multi-Turn, Multi-Task Framework](https://arxiv.org/abs/2510.04206) 及开源代码库 [THUDM/AgentRL](https://github.com/THUDM/AgentRL)，从系统解耦与训练算法两头切入。系统侧切分独立的推理池与训练池，把异构容器收敛到统一控制面；算法侧用滞后推理池做步骤级跨策略采样，并在 GRPO 之上叠加任务级 Token 优势归一化。未经 SFT 预热，该框架将 `Qwen2.5-32B-Instruct` 在五大环境上的平均成功率从 `37.2%` 提升到 **`70.4%`**，在 16 至 64 张 H800 上取得接近同步基线两倍的训练吞吐。

## 多轮多任务的约束与系统全景

单轮 RLVR 的样本生命周期只有一步：给定 Prompt，模型一次性吐出完整回答，规则校验器打分结束。到了多轮智能体场景，一条轨迹要反复经过模型动作、容器状态转移、观测返回和上下文追加，直到任务成功、触及步数上限或触发未完成惩罚：

```text
prompt / initial observation
  -> model action or tool call
  -> environment state transition
  -> observation and reward signal
  -> append to conversation context
  -> next model action
  -> ...
  -> terminal reward / timeout / task limit (-0.2 penalty)
```

从单轮走向多轮与多任务，基础设施和算法两侧的压力同时变化。

![单轮强化学习与 Agentic RL 的挑战对比](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table02-challenges.webp)

基础设施侧既要消化长短轨迹混杂带来的同步等待，又要调度成千上万个并发有状态容器，并把数据库、终端和网页商城统一到一套接口协议。算法侧既要在策略熵快速下降时防止多轮交互卡死在局部死循环，又要在多任务联合更新时平衡不同环境的梯度尺度、抑制遗忘。

为了同时承接这两类约束，AgentRL 将整套训练系统组织成四条并发数据流：

![AgentRL 总体框架](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig02-framework-overview.webp)

多任务样本经异步 `Task Manager` 交错进入系统，向中央 Controller 申请初始化容器会话。交互时，每一轮都从推理池选取策略生成工具调用，由 Controller 路由到容器化的 `TaskWorker` 执行并回传观测与奖励。已完成的轨迹写入 `Buffer`，凑齐同一问题的 8 条轨迹后再进入 Learner，依次完成 GRPO 组内优势计算、任务级 Token 标准化和 PPO 梯度更新。参数同步分两条频率运行：每更新一步立即向实时推理池推送最新权重，陈旧推理池则按固定步数间隔同步。

## 双层粒度建模与感知组的异步流水线

### 组合状态 MDP 与双层粒度对齐

多轮智能体训练首先要对齐两个粒度：外部环境按“一轮工具调用”推进状态，底层的 Transformer 策略则按“单个 Token”自回归生成。

论文将第 $i$ 个任务定义为马尔可夫决策过程 $\mathcal{T}_i = \left(\mathcal{S}_i^{\mathrm{env}},\mathcal{A}_i,P_i,r_i,\rho_i\right)$，其中 $\mathcal{S}_i^{\mathrm{env}}$ 是容器内部的真实状态，如数据库当前表结构或文件系统目录。由于语言模型无法直接读取容器内存，第 $t$ 步的完整状态写作环境状态与对话上下文的组合：

$$
s_t = \left(s_t^{\mathrm{env}},s_t^{\mathrm{ctx}}\right),
$$

$s_t^{\mathrm{ctx}}\in\mathcal{V}^*$ 保存截至第 $t$ 轮的完整对话历史、已发出的工具调用和环境观测文本。模型在该轮生成的高层动作 $a_t=(y_{t,1},y_{t,2},\ldots,y_{t,L_t})$ 由自回归链式法则分解为 Token 概率连乘：

$$
\pi_\theta(a_t\mid s_t)
=\prod_{k=1}^{L_t}P_\theta\left(y_{t,k}\mid s_t^{\mathrm{ctx}},y_{t,<k}\right).
$$

这样环境按交互步 $t$ 接收完整动作并产生轨迹 $\tau=\left(s^{(0)},a^{(0)},r^{(1)},s^{(1)},\ldots,a^{(T-1)},r^{(T)},s^{(T)}\right)$，训练端则在展开后的每个动作 Token 上计算对数概率、重要性比率和策略梯度。

在多任务集合 $\mathcal{T}=\{\mathcal{T}_1,\ldots,\mathcal{T}_{N_{\mathrm{task}}}\}$ 中，系统对第 $i$ 个任务的样本 $x_{i,j}$ 采样 $K_{i,j}=8$ 条轨迹组成 GRPO 采样组，先计算组内相对优势，再代入带参考模型 KL 正则的标准 PPO 裁剪目标：

$$
\hat A_{i,j,g}=
\frac{\hat R_{i,j,g}-\operatorname{mean}(\hat R_{i,j})}
{\operatorname{std}(\hat R_{i,j})},
$$

$$
\mathcal{L}_{\mathrm{PPO}}(\theta)=
\mathbb{E}_t\left[
\min\left(
r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)
\right],
\qquad
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}.
$$

### 跨组异步与 Buffer 的同步边界

在同步训练里，所有 GPU 先集体跑多轮采样，等整批 2048 条轨迹全部结束再统一转入参数更新。不同样本的轮数差异很大，先跑完的通道只能空转等待最慢的那条长尾会话，时间轴上留出大片空闲区间。

![同步与全异步训练架构对比](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig03-sync-vs-async.webp)

AgentRL 将集群 GPU 物理拆分为常驻的推理池与训练池。数百个异步协程持续向推理池发送多轮交互请求，完成的采样组直接流入队列；训练池只要拉够最小批次下限就开始梯度更新，并经由高速互联把新权重刷回推理端：

```text
rollout GPU pool:  continuously run multi-turn agent sessions ---------->
learner GPU pool:       pull ready groups -> update -> pull -> update -->
NCCL weight stream:                        broadcast latest weights ---->
```

翻看官方仓库的 [`trainer/src/agentrl/trainer/components/buffer.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/trainer/src/agentrl/trainer/components/buffer.py)，可以看到论文中“全异步”在工程上的真实同步边界：

```python
class Buffer:
    def __init__(self, max_size, group_size):
        self.strict_group = group_size > 1
        self.group_size = group_size
        self.groups = {}
        self.queue = deque()

    async def add(self, item):
        if self.strict_group:
            group_id = item["group_id"]
            self.groups.setdefault(group_id, []).append(item)
            if len(self.groups[group_id]) >= self.group_size:
                self.queue.extend(self.groups.pop(group_id))
        else:
            self.queue.append(item)
```

当 `group_size = 8` 时，`self.strict_group` 为真。单条轨迹跑完后不会直接暴露给 Learner，而是先暂存在字典 `self.groups[group_id]` 中；**只有同一问题的 8 条轨迹全部到齐，整组才会弹出并进入就绪队列 `self.queue`**。Learner 调用 `get(minimum, multiple)` 拉数时，会按 `group_size` 与 FSDP 并行倍数的最小公倍数尽量清空当前就绪队列，避免数据积压变旧。

因此这套流水线实际上是“**跨采样组全异步 + 组内 8 轨迹聚拢**”：不同问题之间谁先攒齐 8 条谁先训练，拆掉了整批 256 个问题互相等待的全局屏障，同时保留了 GRPO 组内均值和标准差所需的完整统计结构。在参数同步链路上，[`agentrl_trainer.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/examples/training/agentrl_trainer.py) 绕过磁盘 Checkpoint，由 Actor rank 0 的 `NCCLTensorSender` 直接通过显存互联广播到各 SGLang 节点上的 `NCCLTensorReceiver`。

![AgentRL 异步训练吞吐与同步基线对比](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig04-throughput.webp)

在 `Qwen2.5-14B` 与 WebShop 上的实测曲线显示，这套物理双池架构在 16、32、64 张 GPU 上分别跑出 `17K`、`33K` 和 `56K tokens/s`，对照同步基线的 `9K`、`16K` 和 `29K tokens/s`，吞吐稳定保持在 **`1.89`～`2.06` 倍**。

## 统一环境控制面与掩码契约

### 算力层与沙箱层解耦

GPU 训练负载和真实工具沙箱的资源特征截然相反。模型推理与反向传播是显存与矩阵计算密集型任务，怕 I/O 阻塞；SQL 联表查询、Ubuntu 子进程和网页渲染则是 CPU 与状态隔离密集型任务，随时可能死锁、超时或容器崩溃。

![AgentRL 训练框架与环境部署框架](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig05-environment-deployment-framework.webp)

AgentRL 用 Go 编写中央 Controller，管理多达 `10,000` 个并发会话的路由与心跳，再由部署在 CPU 宿主机上的 Python/FastAPI `TaskWorker` 接管具体容器。训练端只与 Controller 通信，底层无论接入数据库、Linux 沙箱还是新的交互环境，GPU 侧训练代码都不需要改动。

### 统一工具原语与模板差分掩码

为了把异构环境装进同一个训练循环，AgentRL 将 AgentBench 全部任务改写为标准 OpenAI Function Call 协议。每个环境的 TaskWorker 只向 Controller 暴露三个接口：

```text
start(task sample)
  -> session_id + initial messages + tool JSON schemas

observation(session_id, assistant message / tool call)
  -> new environment messages + step reward + status + finish flag

end(session_id, done)
  -> release container session and clean up temporary state
```

多轮对话里同时混杂着系统提示词、模型动作和环境观测，反向传播时必须把它们精确分开。[`trainer/src/agentrl/trainer/agentic/loops.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/trainer/src/agentrl/trainer/agentic/loops.py) 中的 `openai_chat_agent_loop()` 用了对话模板差分编码。会话启动后的初始上下文全标为 `loss_mask = 0`；每轮模型生成回复时，直接保存采样出的 Token ID 与真实行为对数概率，并将这些位置标为 `loss_mask = 1`：

```python
text, received_log_probs = await gen_fn(input_ids=ids)
new_ids = [token_id for log_prob, token_id in received_log_probs]
new_log_probs = [log_prob for log_prob, token_id in received_log_probs]

ids += new_ids
loss_mask += [1] * len(new_ids)
log_probs += new_log_probs
```

随后 `FunctionCallParser` 把文本解析为工具调用发给 Controller。拿到环境返回消息后，代码对比前后两次 Chat Template 编码结果，差分切出新增的环境观测 Token，追加进上下文并屏蔽梯度：

```python
ids += observation_ids
loss_mask += [0] * len(observation_ids)
log_probs += [0] * len(observation_ids)
```

这样后续轮次的自注意力能完整看到前文反馈，而 PPO 损失与优势统计只作用于 `loss_mask == 1` 的动作 Token。另外，如果轨迹到达 `max_turns = 20` 或 `max_total_len = 8192` 仍未正常结束，循环会附加 `incomplete_punishment = -0.2` 的未完成惩罚，促使模型在步数限制内主动收尾。

![基础模型与 AgentRL 的主要终止状态对比](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table07-failure-modes.webp)

终止状态统计印证了这套循环与超时惩罚的效果。原始基座在 ALFWorld 中有 `68.0%` 的轨迹因耗尽 20 轮被迫中止，在 OS 中也有 `44.4%` 死于轮数耗尽；训练后，ALFWorld 的超时比例降到 **`7.4%`**，主动提交完成率从 `7.0%` 升至 `92.6%`，WebShop 的超时率也压到 `2.0%`。

## 跨策略采样：把滞后变成探索

### 步骤级切换与成功支持集扩张

单轮任务探索不足时，调高采样温度往往就能缓解。多轮交互里的“**探索坍缩**”却很难靠温度解决：早期动作决定了后续能看到什么环境状态，同一策略反复自采样，很容易在同一处局部陷阱里打转。

假设一道知识图谱任务需要连续走对 5 步工具调用。模型 A 擅长前两步关系拆解，却在第 3 步习惯直接心算而不调用计数工具；模型 B 前两步经常规划出错，但只要上下文里已有中间列表，就会准确调用计数工具。如果两个模型各自独立采样训练，模型 A 的 8 条轨迹全在第 3 步失败、组内优势全为 0，模型 B 也因前两步失败拿不到正反馈。

AgentRL 的做法是不再让单个策略包办整条轨迹，而是维护策略池 $\mathcal{M}$，在多轮轨迹的**每一个交互步 $t$** 随机抽取一个策略生成当前动作，即跨策略采样（Cross-Policy Sampling）：

$$
\tau^c=\left(s^{(0)},a^{c,(0)},r^{(1)},s^{(1)},\ldots,s^{(T)}\right),
\qquad
a^{c,(t)}\sim \operatorname{random}(\mathcal{M})(\cdot\mid s^{(t)}).
$$

设映射 $\Gamma:\mathcal{L}_{\mathrm{valid}}\rightarrow\Delta(\mathcal{S}^{\mathrm{env}})$ 将合法对话上下文映射到环境状态分布，目标成功状态集合为 $\mathcal{G}$，则所有能通往成功的合法轨迹构成成功原像 $\mathcal{L}_{\mathcal{G}} = \Gamma^{-1}(\mathcal{G})\cap\mathcal{L}_{\mathrm{valid}}$。当策略池内各策略在不同步骤具备互补偏好时，步骤级交替采样覆盖到的成功路径支持集，会严格大于各单策略独立采样支持集的并集：

$$
\operatorname{supp}(\tau^c)\cap\mathcal{L}_{\mathcal{G}}
\supsetneqq
\bigcup_m\left(
\operatorname{supp}(\tau^m)\cap\mathcal{L}_{\mathcal{G}}
\right).
$$

这一点区分开了“步骤级切换”和常见的“轨迹级混合”。

![Single、Mix 与 Cross-Policy 三种采样策略](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig06-rollout-strategies.webp)

如果只是按 50% 比例分别用模型 1 和模型 2 各自跑完一整条轨迹，其可达的成功路径最多等于两个单模型成功集合的简单并集；遇到前半程靠模型 1、后半程靠模型 2 才能解开的题，轨迹级混合再多采样也凑不出正样本。只有在同一条轨迹内部跨步切换，才能把两者的局部优势拼接成新通路。

![KG 任务中 GLM、Llama 与 Cross-Policy 的案例](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig09-cross-policy-kg-case-study.webp)

上图这道知识图谱查询给出了一个具象例证：任务要求查询同时包含藏传佛教与道教的宗教实践数量。单跑 GLM 查出了实体交集，却在后续陷入重复确认循环直到超时；单跑 Llama 果断调用工具，却把 `count` 参数传错导致连续报错。步骤级交替运行时，GLM 先把关键实体关系写入上下文，中间卡壳处切给 Llama 打破僵局，最后切回 GLM 依据已有证据正确调用 `count` 提交答案。

![Cross-Policy Sampling 在 WebShop 推理和训练中的效果](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig08-cross-policy-webshop.webp)

WebShop 上的 `pass@k` 检验进一步支持了支持集扩张的判断。推理期混用 `Qwen2.5-14B` 与 `Llama-3.1-8B` 时，小 $k$ 下随机切换略逊于更强的单模型，但当采样预算增至 $k=8, 16, 32$，Cross-Policy 的 `pass@k` 反超了两个单模型及轨迹级混合 Mix。右侧曲线显示，把该机制接入训练期后，整个 `pass@k` 包络线都有抬升。

### 滞后推理池的源码实现

在线训练时常驻多个异构模型开销过高，且不同家族的 Tokenizer 并不兼容。AgentRL 利用训练过程自身留下的时间差来构造策略池：**从推理 GPU 中切出一小块，专门运行滞后更新的旧版本权重**。当前策略与 25 步前的旧策略架构和词表完全一致，但动作分布已有分化，旧版本往往保留着更发散的早期探索习惯。

在 [`qw14b_waodk.yaml`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/examples/training/configs/qw14b_waodk.yaml) 与 [`agentrl_trainer.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/examples/training/agentrl_trainer.py) 中，这套设计由四个超参和一段几行长的路由函数落地：

```yaml
rollout_ratio: 0.5
rollout_stale_ratio: 0.25
stale_step: 25
task_adv_norm: true
```

```python
def cross_sampler(item, **kwargs):
    if rollout_stale is None:
        return rollout.dispatch_rank(...).generate(**kwargs)
    if random.random() < (1 - stale_ratio):
        return rollout.dispatch_rank(...).generate(**kwargs)
    return rollout_stale.dispatch_rank(...).generate(**kwargs)
```

集群先拿出 50% 的 GPU 做推理，再从中划出 25% 组成陈旧推理池 `rollout_stale`，剩余 75% 作为实时推理池 `rollout`。Actor 每步更新后立刻通过 NCCL 刷新 `rollout`，而 `rollout_stale` 仅在 `global_step % 25 == 0` 时同步一次权重。多轮交互的每一步都经过 `cross_sampler`：75% 概率调用最新策略，25% 概率调用滞后策略。

无论某一步抽中哪个引擎，该引擎采样时的真实 Token 对数概率都会写入 `rollout_log_prob`，供后续重要性比率作为分母使用，再配合 `clip_ratio = 0.2` 与系数 `1e-4` 的 KL 正则将离策偏移限制在可控区间。

## 任务级优势归一化与训练主链

### 组内归一化之外的跨任务失衡

GRPO 已经对每个 Prompt 的 8 条轨迹做了组内标准化，但把五个环境放进同一批次联合训练时，梯度尺度依然会失衡。

原因有两层。第一，在二值成败奖励叠加 `-0.2` 超时惩罚的设定下，8 条轨迹能构成的离散组合有限；ALFWorld 成功率可达 80%，OS 只有 35%，两者展开到 Token 维度后的有效优势方差并不一致。第二，组级优势 $\hat A_{i,j,g}$ 会广播给整条轨迹中所有 `loss_mask == 1` 的动作 Token；WebShop 或 ALFWorld 一条长轨迹动辄 15 轮、约 1500 个动作 Token，DB 任务可能只需 2 轮 SQL、约 120 个动作 Token。直接汇总梯度时，长序列或高方差任务会在更新方向中占压倒性权重。

AgentRL 为此在 GRPO 之上增加了一层任务级优势归一化（Task Advantage Normalization）。在单个训练批次内，针对第 $i$ 个任务，先收集该任务下所有样本、轨迹与轮次中有效动作 Token 的组内优势集合：

$$
\mathcal{A}_i^{\mathrm{tok}}
=\left\{
\hat A_{i,s,g,t,k}
\;\middle|\;
1\le s\le S_i,\ 
1\le g\le K_{i,s},\ 
1\le t\le T_{i,s,g},\ 
1\le k\le L_{i,s,g,t}
\right\}.
$$

再以任务为单位算出均值 $\mu_i$ 和标准差 $\sigma_i$，做二次标准化：

$$
\tilde A_{i,s,g,t,k}
=\frac{\hat A_{i,s,g,t,k}-\mu_i}{\sigma_i},
\qquad
\mu_i=\operatorname{mean}(\mathcal{A}_i^{\mathrm{tok}}),
\qquad
\sigma_i=\operatorname{std}(\mathcal{A}_i^{\mathrm{tok}}).
$$

源码中的 `adv_norm(items)` 按 `data_source` 将批次切分成 5 个任务桶，借助 `loss_mask` 提取有效位置拼成一维向量计算均值和标准差，分母加 `1e-6` 防除零后原地标准化。第一层 GRPO 在同一问题内部区分轨迹优劣，第二层则在五个任务之间拉平 Token 级梯度量纲。

### 14B 五任务训练主链与源码地图

将异步缓冲、双推理池、多任务交错加载和双层归一化接起来，[`agentrl_trainer.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/examples/training/agentrl_trainer.py) 的 14B 五任务主循环按固定节奏运行。初始化阶段，框架读取配置（`max_steps: 1000`、`batch_size: 256`、`n: 8`、`concurrency: 2048`），通过 Ray Placement Groups 划分 `rollout`、`rollout_stale` 与训练池，其中 Actor 和冻结的 Reference 模型以 `num_gpus=0.5` 共驻训练侧 GPU。推理侧拉起 `AsyncSglangWorker`，训练侧拉起 `fsdp_size: 16` 的 `FSDPWorker`，单微批次上限设为 `16384` 个 Token，学习率 `1e-6`，随后建立 NCCL 权重通道并完成首次全量权重同步。

进入循环后，五个环境的 DataLoader 为每个 Prompt 重复 8 次并分配相同 `group_id`，经 `interleave()` 与 `cycle()` 交错送入 2048 个并发交互协程。第 0 步先预热等待队列攒够约 $1.7 \times 256 \times 8 \approx 3482$ 条轨迹，之后每步拉取至少 `real_bsz = 2048` 条成组轨迹，依次完成双层优势计算、Reference 前向、动态打包微批次的 PPO/KL 更新，以及双速 NCCL 权重广播与周期评测（验证集每题重复 `val.n = 4` 次）。

仓库在论文发布后还扩展了 gRPC 反向注册、Web Dashboard、Kubernetes 沙箱控制器及通用 `async_trainer.py`，核心实现分布在以下模块中：

| 模块职责 | 核心源码路径 | 关键实现细节 |
| --- | --- | --- |
| 论文训练主入口 | [`examples/training/agentrl_trainer.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/examples/training/agentrl_trainer.py) | 三组资源划分、`cross_sampler` 路由、`adv_norm` 与双速 NCCL 广播 |
| 五任务超参配置 | [`examples/training/configs/qw14b_waodk.yaml`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/examples/training/configs/qw14b_waodk.yaml) | `rollout_ratio: 0.5`、`rollout_stale_ratio: 0.25`、`stale_step: 25`、`n: 8` |
| 组感知异步队列 | [`trainer/src/agentrl/trainer/components/buffer.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/trainer/src/agentrl/trainer/components/buffer.py) | `self.groups` 8 轨迹聚拢屏障、`self.queue` 与最小公倍数取数 |
| 多轮交互与掩码 | [`trainer/src/agentrl/trainer/agentic/loops.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/trainer/src/agentrl/trainer/agentic/loops.py) | `openai_chat_agent_loop` 模板差分编码、`loss_mask` 与 `-0.2` 超时惩罚 |
| 优势与损失函数 | [`algorithms/advantage.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/trainer/src/agentrl/trainer/algorithms/advantage.py) & [`loss_funcs.py`](https://github.com/THUDM/AgentRL/blob/6a73409d31ba695d383b978a8ad3ef400d90c054/trainer/src/agentrl/trainer/algorithms/loss_funcs.py) | GRPO 组相对优势、`rollout_log_prob` 比率、PPO 裁剪与 KL 损失 |
| 环境控制面与沙箱 | `controller/` 与 `worker/` | Go 高并发 Session 路由、HTTP/gRPC 通信与容器生命周期回收 |

## 评测表现与组件消融

### 五任务扩展与通才对专才

实验在改写为统一函数调用接口的 AgentBench-FC 上进行，包含 ALFWorld、Database、Knowledge Graph、Operating System 和 WebShop 五类环境，覆盖 `Qwen2.5-3B/7B/14B/32B-Instruct` 以及 `GLM-4-9B`。

![AgentRL 在五个环境上的增益和训练过程](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig01-overall-performance.webp)

![AgentRL 五任务主实验结果](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table03-main-results.webp)

未经在线强化学习时，`Qwen2.5-14B-Instruct` 五任务平均成功率只有 `27.2%`，`32B` 基座也只有 `37.2%`。经 AgentRL 多任务训练后，最小的 `Qwen2.5-3B` 达到 `60.0%`（ALFWorld 升至 `92.4%`），高于表中直接提示评测的 Claude-Sonnet-4 Thinking 的 `58.2%`、GPT-5 的 `52.2%` 和 DeepSeek-R1 的 `49.3%`。沿着参数规模扩展，平均分稳步上升：`3B` `60.0%`、`7B` `62.0%`、`14B` `67.7%`、`32B` **`70.4%`**。其中 `32B` 相比基座在 OS、DB、WebShop、KG 和 ALFWorld 上分别提升 `14.7`、`14.6`、`31.1`、`43.2` 和 `62.4` 个百分点；尤其是需要精确语法和长链路推理的 KG 与 OS，从 `3B` 到 `32B` 分别由 `55.0%` 涨到 `77.0%`、由 `40.5%` 涨到 `51.7%`。加入少量函数调用格式 SFT 后，异构家族的 `GLM-4-9B` 同样拿到 `65.0%` 的平均分，KG 达到 `75.7%`。

![AgentRL 单任务训练与多任务训练对比](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table04-single-vs-multitask.webp)

在 `Qwen2.5-14B` 上的单任务与多任务对照，更直接地暴露了单环境强化学习的退化风险。只用 WebShop 训练的 `AgentRL-WS` 在本任务拿到 `60.3%`，但迁移到 ALFWorld 时成功率从基座的 `8.7%` 跌至 `0.0%`，DB 也从 `48.4%` 降到 `24.8%`，五任务均分反而低于未训基座（`25.3%` vs. `27.2%`）。相比之下，如果把五个单任务专家各自最强的单列拼成理论上限，均分是 `67.8%`（`89.7 / 73.9 / 72.2 / 43.1 / 60.3`）；而单套权重的 AgentRL 多任务模型拿到了 **`67.7%`**（`91.5 / 72.2 / 72.8 / 43.6 / 58.5`），在 ALFWorld、KG 和 OS 三项上甚至略高于对应的单任务模型。

### 泛化测试与双组件消融

![AgentRL 在 BFCL-v3 上的泛化结果](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table05-bfcl-generalization.webp)

为了检验五个固定环境的训练是否损害通用工具调用能力，论文在分布外基准 BFCL-v3 上测试了 `AgentRL-Qwen2.5-32B`。单轮非实时项基本持平（`85.8%` vs. `86.0%`），单轮实时交互从 `77.4%` 升至 `79.3%`，多轮项从 `16.2%` 升至 `19.2%`，总分由 `59.9%` 提高到 **`61.4%`**。

![Cross-Policy Sampling 与 Task Advantage Normalization 消融表](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table06-ablation.webp)

![AgentRL Cross-Policy 与任务归一化训练曲线消融](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-fig07-ablation.webp)

14B 模型同阶段快照的消融结果把两项算法改进的贡献分得很开：
- **去掉跨策略采样**：五任务平均分从 `65.0%` 降到 `60.7%`，下降 `4.3` 个百分点；探索空间最大的 KG 从 `67.7%` 跌至 `55.7%`，OS 下降 `5.4` 个百分点。训练曲线显示，无跨策略采样的版本在 300 步后过早进入平台期，完整版则在 300 步之后继续爬升。
- **去掉任务级优势归一化**：平均分跌至 `59.4%`，下降 `5.6` 个百分点，KG、OS 与 WebShop 同步回落；ALFWorld 曲线爬升变慢且全程震荡明显。

## 路线对比与工程边界

![AgentRL 与其他强化学习框架和方法的能力对比](/images/blog/agentrl-multiturn-multitask-agentic-reinforcement-learning/agentrl-table01-framework-comparison.webp)

结合 [VeRL](https://arxiv.org/abs/2409.19256)、[AReaL](https://arxiv.org/abs/2505.24298)、[THUDM/slime](https://github.com/THUDM/slime)、[Alibaba ROLL](https://github.com/alibaba/ROLL) 以及本站关于[长期收益强化学习](/blog/long-horizon-reinforcement-learning-credit-assignment-agentic-rl/)的梳理，大模型智能体训练栈已经形成三层分工。底层由 FSDP/Megatron 和 SGLang/vLLM 承接张量并行与高吞吐生成；中间层由中央控制面管理有状态容器会话；上层则由探索、归一化与离策门控决定收敛质量。

同一团队面向不同任务形态推出的姊妹篇 [SAO](/blog/sao-single-rollout-asynchronous-agentic-reinforcement-learning-paper-reading/)，和 AgentRL 放在一起刚好可以看出两套取舍的分野：

| 核心设计维度 | AgentRL (`arXiv:2510.04206`) | SAO (`arXiv:2607.07508`) |
| --- | --- | --- |
| 主攻任务场景 | 中长轮次（20 轮内）、多任务异构容器联合训练 | 超长时域（50～300 轮、128K 上下文）单任务深度推理与编码 |
| 每 Prompt 采样组 | 保留 $G = 8$ 的 GRPO 组采样 | 压到 $G = 1$ 的单轨迹流 |
| 异步队列同步边界 | 跨组异步 + 组内 8 轨迹聚拢 | 单条轨迹完成即入队，无组内屏障 |
| 优势基线来源 | 无 Critic，GRPO 组内比较 + 任务级 Token 归一化 | Token 级 Value Model，$K=2$ 双倍速更新 + 冻结 Attention |
| 对陈旧策略的处理 | 保留滞后 25 步的 Stale Engine 辅助跨策略探索 | 用 Rollout Log-Prob 双边硬门控直接清零越界梯度 |
| 环境观测处理 | 差分编码设 `loss_mask = 0` | 设 `loss_mask = 0`，并用 Skip-Observation GAE 跨观测倒推 |
| 硬件开销账本 | 省去 Critic 显存，但需采 8 份并常驻陈旧推理池 | 每题只采 1 次，但训练端需承担同规模 Critic 双倍算力 |

落地 AgentRL 时需要权衡三处边界：
- **组内同步长尾上限**：当单轮交互在 20 步以内、且显存不愿再养一个同规模 Critic 时，组感知异步队列收益大；一旦单轨迹拉长到上百轮单元测试，组内 8 等 1 的等待会重新变慢，需要转向 SAO 这类单轨迹架构。
- **陈旧池算力与多样性天花板**：常驻 25% 的推理 GPU 给 `rollout_stale` 占用了固定吞吐，且同源历史权重能提供的策略差异不如真正异构模型宽泛，在后期收敛阶段需要监控滞后步数 `stale_step` 与离策裁剪率。
- **沙箱控制面运维成本**：容器会话隔离解耦了 GPU 故障面，但高并发下的数据库回滚、孤儿容器回收和网络超时重试，仍需要独立监控与限流治理。

## 参考资料

- Hanchen Zhang, Xiao Liu, Bowen Lv, Xueqiao Sun, Bohao Jing, Iat Long Iong, Zhenyu Hou et al., [AgentRL: Scaling Agentic Reinforcement Learning with a Multi-Turn, Multi-Task Framework](https://arxiv.org/abs/2510.04206)（arXiv:2510.04206v1, 2025）
- THUDM, [AgentRL Official Repository](https://github.com/THUDM/AgentRL)（含 `trainer`、`controller`、`worker` 与 `eval` 完整实现）
- Xiao Liu et al., [AgentBench: Evaluating LLMs as Agents](https://arxiv.org/abs/2308.03688)（ICLR 2024）
- Zhenyu Hou et al., [Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07508)（SAO, 2026）
- Zhihong Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)（GRPO, 2024）
- Guangming Sheng et al., [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)（VeRL, 2024）
- Wei Fu et al., [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298)（2025）
- Mohit Shridhar et al., [ALFWorld: Aligning Text and Embodied Environments for Interactive Learning](https://arxiv.org/abs/2010.03768)（ICLR 2021）
- Shunyu Yao et al., [WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents](https://arxiv.org/abs/2207.01206)（NeurIPS 2022）
- Shishir G. Patil et al., [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html)
