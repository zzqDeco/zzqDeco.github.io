---
title: "长期收益强化学习算法研究进展：从时间信用分配到 Agentic RL"
description: "系统梳理长时域、稀疏延迟奖励强化学习中的信用分配、时间抽象、离线到在线、世界模型与 LLM Agent RL 进展"
pubDate: "2026-06-10T18:53:09+08:00"
updatedDate: "2026-06-10T18:53:09+08:00"
tags:
  - "Deep Reading"
  - "Reinforcement Learning"
  - "Long-Horizon RL"
  - "Credit Assignment"
  - "Agentic RL"
  - "Survey"
draft: false
---

设想一个跨越 500 步的任务：智能体在第 20 步捡起钥匙，在第 70 步记下门禁密码，穿过数百步走廊后，直到第 500 步打开保险箱才收到全回合唯一的奖励 $+1$。换成软件工程场景也一样，代码智能体连续执行 40 轮文件检索、编辑、编译和排错，只有最后一刻的单元测试结果给出二元成败。

形式上，标准强化学习目标 $J(\pi)=\mathbb{E}_{\tau\sim \pi}\big[\sum_{t=0}^{T}\gamma^t r_t\big]$ 已经把远期收益写进去了。但在视野漫长、奖励稀疏延迟且状态部分可观测的环境里，单步自举的时序差分学习回传太慢，每一步的逼近误差还会沿长链累积；把整条轨迹总回报无差别广播给每一步的策略梯度，又会被数百步无关动作的方差淹没。

围绕如何让算法驾驭长时域收益，近三十年到 2026 年的研究大致沿着四条主线演进：**先把终局反馈精准归因到早期关键动作，再用时间抽象与动作分块折叠决策视野，进而借助离线先验与短程世界模型降低在线试错代价，最后延伸到多轮大语言模型智能体与无终点的持续性控制**。

## 问题边界与四个瓶颈维度

在马尔可夫决策过程框架下，策略 $\pi(a\mid s)$ 的优化围绕状态价值函数与动作价值函数展开：

$$
V^{\pi}(s)
=
\mathbb{E}_{\pi}
\left[
\sum_{k=0}^{\infty}
\gamma^k r_{t+k}
\mid s_t=s
\right],
\qquad
Q^{\pi}(s,a)
=
\mathbb{E}_{\pi}
\left[
\sum_{k=0}^{\infty}
\gamma^k r_{t+k}
\mid s_t=s,a_t=a
\right].
$$

文献中提到的长期收益强化学习，实际对应三类不同的任务设定。第一类是有限时域稀疏奖励任务，如机器人长程操作、硬探索游戏和软件交互，回合有明确终点且非零奖励集中在末尾。第二类是目标条件强化学习，策略与价值函数显式以目标状态 $g$ 为条件 $\pi(a\mid s,g)$，难点在于远端目标路径容易断裂。第三类是无终止边界的持续性任务，涵盖推荐长期留存、数据中心能耗调度和库存补货；这里人为截断视野或设置较小折扣因子会歪曲长期稳态，通常改用平均奖励准则 $\rho(\pi)=\lim_{T\to\infty}\frac{1}{T}\mathbb{E}_{\pi}\big[\sum_{t=0}^{T-1} r_t\big]$。

进入长时域稀疏环境后，训练困难会拆解成四个互相纠缠的瓶颈。稀疏探索决定经验池能否采到第一批正样本；若随机策略触达目标的概率随步数 $H$ 按 $p^H$ 指数衰减，后续所有优化都会停摆。价值传播决定已采到的终局信号能以多快速度倒推到早期状态。时间抽象则把数百个底层原子动作打包成技能、子目标或动作块，直接压缩有效规划长度。

与前几项交织最深的是**时间信用分配**，它要回答哪些早期准备真正改变了终局结果。Pignatelli 等人在 [Temporal Credit Assignment Survey](https://arxiv.org/abs/2312.01072) 中将其定义为“从有限经验中推断过往动作对未来结果的影响”，并指出真实环境反馈很少直接暴露因果责任。

不同业务场景的瓶颈组合各不相同。网页智能体兼具长视野、稀疏终局反馈与部分可观测性；推荐系统受困于延迟业务指标与持续性稳态；机器人装配则主要卡在稀疏探索与接触动力学。选型前可以先按核心矛盾定位入口：

| 核心诊断问题 | 优先技术路线 |
| --- | --- |
| 现有策略几乎采不到成功轨迹 | 稀疏探索、自动课程学习、离线先验、专家示范 |
| 已有成功轨迹，但难分关键步与冗余步 | RUDDER、TVT、Synthetic Returns、COCOA、HCAPO、过程奖励 |
| 原子动作粒度过细，决策链过长 | 分层强化学习、Options、子目标生成、动作分块 |
| 在线试错成本高或存在业务与物理风险 | 离线强化学习、离线到在线微调、保守策略更新 |
| 环境局部可预测且真实交互样本昂贵 | 世界模型、短程模型预测控制、潜空间规划 |
| 无自然终止边界，关注稳态长期收益 | 平均奖励强化学习、持续性任务优化、离策略评估 |
| 奖励依赖外部验证器或人类偏好模型 | 势函数奖励塑形、过程奖励模型、防奖励黑客约束 |

## 信用分配：从多步回传到反事实归因

### 多步 TD、资格迹与离策略修正

最直接的加速手段是不改任务结构，只改回报与优势的估计器。一阶 TD 采用 $y_t=r_t+\gamma V(s_{t+1})$ 自举，方差低且稳定，但第 $T$ 步的终局奖励传回第 $0$ 步至少需要 $T$ 轮迭代，沿途任何逼近误差都会逐层累积。把自举跨度放宽到 $n$ 步，可以得到多步回报：

$$
G_t^{(n)}
=
\sum_{i=0}^{n-1}\gamma^i r_{t+i}
+
\gamma^n V(s_{t+n}).
$$

增大 $n$ 会把终局回传速度提高 $n$ 倍，并把自举偏差压到 $\gamma^n$ 量级，代价是累加了 $n$ 步状态转移与策略采样的随机性。到了离策略训练里，若轨迹由旧策略 $\mu$ 采样、目标评估策略为 $\pi$，多步连乘重要性比率 $\prod_{i=0}^{n-1}\frac{\pi(a_{t+i}\mid s_{t+i})}{\mu(a_{t+i}\mid s_{t+i})}$ 的方差会迅速发散。

TD($\lambda$) 用几何加权平均在单步低方差与多步快传播之间折中：

$$
G_t^{\lambda}
=
(1-\lambda)
\sum_{n=1}^{\infty}
\lambda^{n-1}G_t^{(n)}.
$$

在后向视图中，资格迹（Eligibility Traces）用向量 $e_t=\gamma\lambda e_{t-1}+\nabla_{\theta} V_{\theta}(s_t)$ 维持近期访问状态的衰减记忆，再配合单步 TD 误差 $\delta_t=r_t+\gamma V_{\theta}(s_{t+1})-V_{\theta}(s_t)$ 回传更新。[GAE](https://arxiv.org/abs/1506.02438) 将这套几何加权搬进优势估计，成为 [PPO](https://arxiv.org/abs/1707.06347) 等策略梯度算法的标准组件：

$$
\hat A_t^{\text{GAE}(\gamma,\lambda)}
=
\sum_{l=0}^{\infty}
(\gamma\lambda)^l \delta_{t+l}^{V},
\qquad
\delta_t^V=r_t+\gamma V(s_{t+1})-V(s_t).
$$

在异步分布式采样或重放缓冲区下，多步回传需要离策略截断修正。[Retrace($\lambda$)](https://arxiv.org/abs/1606.02647) 将每步权重截断为 $c_s = \lambda \min\big(1, \frac{\pi(a_s\mid x_s)}{\mu(a_s\mid x_s)}\big)$，既压住方差又保留 Bellman 算子的 $\gamma$ 收缩性质。[IMPALA](https://arxiv.org/abs/1802.01561) 在 Actor-Learner 异步架构中引入 V-trace，以双重截断修正采样策略滞后。2025 年的 [Deep Reinforcement Learning with Gradient Eligibility Traces](https://arxiv.org/abs/2507.09087) 又把梯度 TD 资格迹推广到了深度非线性网络。

| 方法 | 核心机制 | 长时域收益 | 能力边界 |
| --- | --- | --- | --- |
| 1-step TD | 单步自举更新 | 方差极低，收敛稳健 | 远期奖励回传极慢 |
| $n$-step Return | 累加 $n$ 步奖励后自举 | 提速 $n$ 倍回传终局信号 | $n$ 增大时方差剧增，离策略难修正 |
| TD($\lambda$) 与资格迹 | 多步几何加权与后向迹分配 | 平衡传播速度与方差 | 按时间距离均匀衰减，无法跳步 |
| GAE | 指数加权 TD 残差估计优势 | 改善策略梯度偏差方差折中 | 强依赖基线价值函数精度 |
| Retrace / V-trace | 截断重要性采样修正多步残差 | 支撑大规模分布式异步训练 | 仅纠偏分布偏移，不解决探索与分解 |

这些估计器构成了长时域优化的基础算子，但它们的权重 $(\gamma\lambda)^l$ **严格按时间距离无差别衰减**。当关键动作和终局反馈间隔着数百步平庸操作时，必须引入跨越时间距离的显式归因机制。

### 显式归因：回报分解、记忆与反事实

显式时间信用分配试图拆掉按步倒传的 Bellman 锁链，直接找出轨迹里真正左右结局的步骤。

[RUDDER](https://arxiv.org/abs/1806.07857) 开创了基于序列模型的奖励重分配路线。如果在第 20 步拾起钥匙的瞬间，序列模型对整条轨迹最终回报的预测值从 `0.05` 跃升到 `0.80`，那么原本在第 500 步才发放的奖励就应在事后挪回第 20 步。给定原始总回报 $G_0=\sum_{t=0}^{T} r_t$，RUDDER 用 LSTM 或 Transformer $g_\phi(\tau_{0:t})$ 依据前缀预测总回报，并将相邻步的预测差分定义为重分配奖励：

$$
r'_t = g_\phi(\tau_{0:t}) - g_\phi(\tau_{0:t-1}),
\qquad
\mathbb{E}\left[\sum_{k=1}^{T-t} r'_{t+k}\,\Big|\, s_t,a_t\right]\approx 0.
$$

只要满足回报守恒 $\sum_{t=0}^T r'_t = \sum_{t=0}^T r_t$，最优策略严格不变；理想分解下未来剩余重分配奖励期望归零，$Q(s_t, a_t)$ 的学习直接退化为对单步 $r'_t$ 的回归，省去数百步自举。代价在于高维视觉或长轨迹中，序列模型容易把偶然共现误判成因果贡献。

面对需要跨期回忆的部分可观测任务，[Temporal Value Transport](https://arxiv.org/abs/1810.06721)（TVT）借用了外部记忆模块的读取注意力。若智能体在远期时刻 $t$ 做出高价值决策时，读取头以注意力权重 $w_{t,k}\in[0,1]$ 聚焦于早期时刻 $k$ 写入的记忆槽 $m_k$，算法就在时刻 $k$ 直接叠加来自时刻 $t$ 的价值传输项：

$$
\tilde{r}_k = r_k + \alpha \, w_{t,k} \, V(s_t), \qquad \Delta V(m_k) \propto w_{t,k}\,\Delta V(s_t).
$$

这样“前期看密码、穿过百步迷宫后开门”就能跳过中间迷宫步直接回传价值；潜在局限是读取相关性未必等同于动作因果责任。为了摆脱外部记忆槽结构，[Synthetic Returns](https://arxiv.org/abs/2102.12425) 训练辅助网络 $\hat{g}(s_k)$ 直接预测早期状态 $s_k$ 对远期奖励 $r_t$ 的增量预测贡献，并将合成回报注入时刻 $k$ 的优势估计。

上述方法仍偏向统计共现。更严格的归因要回答反事实问题：假使在 $s_t$ 没选动作 $a_t$ 而是改选替代动作 $\tilde a_t$，最终结果 $Y$ 会变化多少。建立在事后信用分配框架上的 [COCOA](https://proceedings.neurips.cc/paper_files/paper/2023/file/d8bd445c2abe1343cce0e14b361b2fb3-Paper-Conference.pdf) 将时间信用写成期望结果的反事实差分，并以后验逆动作分布 $P(a_t\mid s_t, Y)$ 与先验策略 $\pi(a_t\mid s_t)$ 之比重加权：

$$
C_t(s_t, a_t \to Y)
\approx
\mathbb{E}[Y\mid s_t,a_t]
-
\mathbb{E}_{ \tilde a_t \sim \pi(\cdot\mid s_t)}[\mathbb{E}[Y\mid s_t,\tilde a_t]].
$$

若在 $s_t$ 选任何动作都改变不了结果 $Y$，该步信用严格为零。其工程代价在于需要额外训练逆模型估计后验分布，连续高维动作空间下估计方差偏大。

到了多轮 LLM 智能体里，一次回合包含数十轮思考、API 调用和错误恢复，终局却只有一个二元分 $R\in\{0,1\}$。直接用 GRPO 把回合优势无差别广播给全部轮次，会让成功轨迹里夹带的无效点击和语法报错也得到正向强化。[HCAPO](https://arxiv.org/abs/2603.08754) 引入事后推理评论家，在回合结束后俯瞰整条轨迹 $\tau$ 对每个历史步骤重打分，降低了 WebShop 与 ALFWorld 上的训练崩塌率。[Agentic Credit Assignment Survey](https://arxiv.org/abs/2604.09459) 进一步将 2024–2026 年的智能体归因方法整理为词元、片段、步骤、轮次与多智能体五个作用层级。

| 代表工作 | 归因信号构造方式 | 作用粒度 | 核心失效边界 |
| --- | --- | --- | --- |
| RUDDER | 序列模型总回报差分分解 | 单步 $(s_t, a_t)$ | 高维轨迹下易混入伪相关 |
| TVT | 外部记忆跨期读取注意力权重 | 记忆写入时间步 | 读取相关性未必等于因果责任 |
| Synthetic Returns | 状态到远期奖励的直接回归 | 状态 $s_t$ | 策略剧烈演化时易受分布偏移影响 |
| COCOA | 基于后验分布的反事实差分 | 单步动作 $a_t$ | 逆模型在连续高维空间方差大 |
| HCAPO | LLM 事后反演与步骤级重加权 | 交互轮次与工具调用 | 依赖判别器质量，存在刷分漏洞 |

显式信用分配本质上是挂在环境与策略优化器之间的一层奖励翻译器：翻译准确时样本效率大幅提升，一旦翻译器自身有盲区，策略就会迅速转向刷取虚假归因分。

### 稀疏探索与定向课程

信用分配的前提是经验池里已经有了正样本。高度稀疏的环境中，随机策略在 $H$ 步内碰上目标的概率按 $\lvert\mathcal{A}\rvert^{-H}$ 衰减，如何采到第一批有效轨迹成了前置门槛。

在目标条件强化学习里，[Hindsight Experience Replay](https://arxiv.org/abs/1707.01495)（HER）直接复用失败轨迹。机械臂试图把滑块推向目标 $g$ 失败、最终停在 $g'=\phi(s_T)$ 时，这条轨迹虽对 $g$ 零奖励，却完整演示了如何到达 $g'$；将缓冲中的转移重标注为目标 $g'$，失败样本立刻转成稠密监督信号。不过这一技巧依赖状态与目标空间之间的连续几何映射，难以直接搬到开放网页或代码修复任务。

面对死胡同密布且不可逆陷阱众多的硬探索游戏，传统探索失败常源于**遗忘边界**：智能体好不容易摸到深层房间，下回合又被迫从起点重新随机游走。[Go-Explore](https://arxiv.org/abs/1901.10995) 改为维护已发现前沿状态的归档库，每轮先通过状态快照重置或目标控制返回高潜力前沿，再从该处继续向外探索，拼出通关路径后蒸馏成鲁棒策略。在 *Montezuma's Revenge* 与 *Pitfall!* 上的结果证明，长时域探索的关键在于保持前沿状态的可返回性，单纯加大单步熵正则并不管用。

当环境无法任意重置时，内在动机方法靠自监督内部奖励驱动覆盖。[ICM](https://arxiv.org/abs/1705.05363) 以逆动力学特征空间的前向预测误差衡量好奇心；[RND](https://arxiv.org/abs/1810.12894) 简化到固定一个随机目标网络 $f(s)$，拿预测网络拟合误差 $\lVert\hat{f}_\theta(s)-f(s)\rVert_2^2$ 当新颖度信号。[Skew-Fit](https://arxiv.org/abs/1903.03698) 对经验池做负幂律偏置采样 $p_{\text{skew}}(s)\propto p(s)^\alpha\ (\alpha<0)$ 推动生成低密度边界目标；[DIAYN](https://arxiv.org/abs/1802.06070) 则在无外部奖励时最大化技能隐变量 $z$ 与状态 $s$ 的互信息，预先练出一组可区分的底层运动原语。

无差别追求新颖度在高维空间里容易掉进随机噪声陷阱，或者在无关旁支耗尽算力。[Automatic Curriculum Learning](https://arxiv.org/abs/2003.04664) 把任务分布当成动态优化对象，按当前胜率区间（如 `20%`～`80%`）由浅入深编排难度。2025 年的 [DISCOVER](https://arxiv.org/abs/2505.19850) 在超长时域稀疏目标任务中引入定向探索，评估候选子目标与终局目标在潜流形上的方向一致性，优先沿主干道延伸前沿。

| 经验池正样本丰度 | 关键步骤可辨识度 | 优先技术动作 |
| --- | --- | --- |
| 几乎为零 | 低 | 专家示范、离线先验、状态回溯（Go-Explore）或定向课程 |
| 有明确目标结构但正样本稀缺 | 中 | 事后目标重标注（HER）、偏置或定向采样（Skew-Fit / DISCOVER） |
| 已采到少量成功轨迹 | 低 | 奖励重分配（RUDDER）、事后归因（HCAPO）或过程奖励 |
| 成功样本充足 | 高 | Actor-Critic 稳定化、离策略多步修正、动作分块与世界模型规划 |

## 时间抽象：从分层结构到动作分块

### Options 与分层子目标演进

当任务需要连续执行上千个 50Hz 关节力矩或像素级点击时，在原子粒度优化 $\pi(a_t\mid s_t)$ 会同时拉爆探索空间与回传链长。时间抽象把多步底层操作打包成宏动作或闭环技能，直接把有效视野压缩一个量级。

Sutton 等人的 [Options 框架](https://www-anw.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf) 用半马尔可夫决策过程刻画时间抽象，每个选项定义为三元组：

$$
o=(\mathcal{I}_o,\pi_o,\beta_o),
$$

分别表示允许启动的初始状态集、内部闭环子策略和状态终止概率。若单个选项平均持续 $K$ 步，高层有效视野便缩为 $H/K$。沿着自动发现与训练分层结构的目标，深度分层强化学习分化出三条路径。[Option-Critic](https://arxiv.org/abs/1609.05140) 推导出端到端学习内部策略与终止函数的梯度定理，但缺少正则约束时极易发生选项坍缩——要么单个选项包揽全程，要么每步立刻终止退回原子动作。[FeUdal Networks](https://arxiv.org/abs/1703.01161) 采用低频 Manager 与高频 Worker 双层解耦，Manager 在潜空间输出方向向量 $g_t$，Worker 最大化潜状态位移与该方向的余弦相似度。[HIRO](https://arxiv.org/abs/1805.08296) 则直接用状态空间的相对偏移当子目标以适配连续控制；针对底层策略更新导致高层旧经验失效的非平稳问题，它把历史高层子目标重标注为能让当前底层策略最大概率复现历史轨迹的等效子目标 $\tilde{g}_t = \arg\max_g \log \pi_{\text{low}}(a_{t:t+c-1}\mid s_{t:t+c-1}, g)$。

随着离线数据与基础模型成熟，分层强化学习的重心转向利用离线轨迹和语义先验提炼子目标。在离线长时域任务中，[Guider](https://www.ijcai.org/proceedings/2023/0469.pdf) 用高层序列化生成子目标引导底层拼接；[RD-HRL](https://openreview.net/forum?id=5E5sd3TWGD) 加入价值引导与动力学可达性约束，避免高层给出超出底层能力的分布外目标；[OHIO](https://openreview.net/forum?id=dTPz4rEDok) 针对异构策略采集的数据反演隐式高层变量。2026 年的 [STO-RL](https://arxiv.org/abs/2601.08107) 用 LLM 拆解带严格先后偏序的语义子目标，再配合势函数奖励塑形防止智能体在子目标间反复刷分。

总体看，子目标分层架构要想稳定落地，中间子目标必须同时满足动力学可达、完成度可验证、时序偏序一致和全局目标对齐四项条件，这也是经典 HRL 工程门槛居高不下的主因。

### Q-Chunking 与自适应动作分块

2025–2026 年间，源自机器人模仿学习的**动作分块**（Action Chunking）快速进入强化学习，成为比经典 HRL 更轻量的时间抽象路线。策略不再每步吐出单个动作，而是直接预测连续 $K$ 步动作序列：

$$
\pi(a_{t:t+K-1}\mid s_t), \qquad a_{t:t+K-1} = (a_t, a_{t+1}, \dots, a_{t+K-1}) \in \mathcal{A}^K.
$$

这一改动同时带来三项工程收益：有效决策视野直接折为 $1/K$；块内多步动作天然保持时序连贯，避免了单步独立高斯噪声在高频控制里正负抵消、原地抖动的问题；且无需设计选项终止条件或子目标空间。

[Q-Chunking](https://arxiv.org/abs/2507.07969) 指出，动作分块若要真正提升强化学习样本效率，Critic 的输入自变量必须同步升级为整段动作块 $Q_K(s_t, a_{t:t+K-1})$。将它与经典 $n$-step Q-learning 并列对比，核心差异立刻显现：

$$
\begin{aligned}
\textbf{经典 } n\textbf{-step Q-learning:} &\quad Q(s_t, \underbrace{a_t}_{\in\mathcal{A}}) \leftarrow \sum_{i=0}^{n-1}\gamma^i r_{t+i} + \gamma^n \max_{a'\in\mathcal{A}} Q(s_{t+n}, a'), \\
\textbf{Q-Chunking:} &\quad Q_K(s_t, \underbrace{a_t, a_{t+1}, \dots, a_{t+K-1}}_{\in\mathcal{A}^K}) \leftarrow \sum_{i=0}^{K-1}\gamma^i r_{t+i} + \gamma^K Q_K\big(s_{t+K}, \pi(s_{t+K})\big).
\end{aligned}
$$

经典 $n$-step Q-learning 虽然在目标里累加了 $n$ 步奖励，但左侧 Critic 只看单步动作 $a_t$，既无法评估重放缓冲区里后续 $n-1$ 步动作的质量，也给不出指向它们的策略梯度。**Q-Chunking 把整段 $K$ 步动作送入 Critic，使价值网络能分辨起点相同、后续走势不同的轨迹，并对整块动作计算梯度 $\nabla_{a_{t:t+K-1}}Q_K$**，把离线示范里的时序连贯先验完整带进在线优化。

固定块长 $K$ 也有明显张力：动作维度按 $K\dim(\mathcal{A})$ 线性膨胀，且块内执行期间策略处于开环状态。自由空间移动时，长块能快速跨越距离；一旦进入富含接触的精细插拔或突发扰动阶段，过长的开环块会导致反应滞后。2025–2026 年的后续工作沿着五个方向拆解这一矛盾。

[AC3](https://arxiv.org/abs/2508.11143) 面向极稀疏机器人操作，将连续动作块接入 Actor-Critic，仅在成功轨迹上更新 Actor，并在 Critic 侧结合块内多步回报与自监督内在奖励，在 BiGym 和 RLBench 的 25 项长程任务上稳定收敛。[T-SAC](https://arxiv.org/abs/2503.03660) 保留 Actor 的单步闭环输出以维持高频敏捷度，只把 Critic 换成因果 Transformer，在短轨迹片段上评估多步交互。

为了让块长随环境状态伸缩，[ACSAC](https://arxiv.org/abs/2605.11009) 用因果 Transformer Q 网络同时预测不同前缀长度 $k\in\{1,\dots,K_{\max}\}$ 的块价值，在自由移动期拉长执行跨度，接触期自动退回单步闭环。[AQC](https://arxiv.org/abs/2605.05544) 进一步发现自适应分块里的隐蔽数值偏差：不同块长 $k$ 的 Bellman 目标带着不同的折扣缩放 $\gamma^k$ 与累积方差，稀疏正奖励下直接横向比原始 $Q_k$ 会系统性偏袒特定长度。AQC 减去各跨度对应的状态基线 $V_k(s_t)$，改用视野归一化的相对优势 $A_k(s_t, a_{t:t+k-1}) = Q_k(s_t, a_{t:t+k-1}) - V_k(s_t)$ 裁定块长，显著提高了离线到在线切换的稳定性。在模型基路线上，[MAC](https://openreview.net/forum?id=WXGb9unEHo) 直接学习块级转移跳跃模型 $\hat s_{t+K}=f_\theta(s_t,a_{t:t+K-1})$，绕开单步自回归滚动 $K$ 次累积的误差，再配合扩散或流匹配行为先验做拒绝采样，抑制分布外动作利用。

| 方法 | Actor 输出 | Critic 评估对象 | 块长策略 | 主要解决的问题 |
| --- | --- | --- | --- | --- |
| Q-Chunking | 固定动作块 $a_{t:t+K-1}$ | 块级价值 $Q_K(s_t, a_{t:t+K-1})$ | 固定超参 | 离线到在线转换的连贯探索与块级备份 |
| AC3 | 连续动作块 $a_{t:t+K-1}$ | 含块内多步回报的块级 Critic | 固定超参 | 极稀疏长程机器人操作的训练崩溃 |
| T-SAC | 单步动作 $a_t$ | 短轨迹段 Transformer Critic | Critic 固定，Actor 单步 | 兼顾多步归因与单步闭环响应 |
| ACSAC | 可变长度动作块 | 因果 Transformer 多前缀 Q | 按状态动态选择 | 平衡长块连贯性与精细接触敏捷度 |
| AQC | 可变长度动作块 | 消除了折扣偏差的多视野优势 | 基于相对优势选择 | 修正不同视野 $Q$ 值直接比较的尺度偏置 |
| MAC | 行为分块分布采样 | 块级世界模型 + 保守价值 | 固定块级跳跃 | 压低离线模型滚动的复合误差与 OOD 利用 |

将动作块与传统时间抽象放在一起，四类形态在块内闭环能力与工程复杂度上的取舍如下：

| 抽象形态 | 数学形式 | 块内闭环能力 | 主要工程挑战 |
| --- | --- | --- | --- |
| Option | $(\mathcal{I}_o,\pi_o,\beta_o)$ | 强 | 自动发现语义选项与终止条件稳定训练难 |
| Skill | $\pi(a\mid s,z)$ | 强 | 无奖励预训练技能未必对齐下游任务流形 |
| Subgoal | $\pi_{\text{high}}(g\mid s),\pi_{\text{low}}(a\mid s,g)$ | 中 | 子目标可达性校验与高低层非平稳耦合 |
| Action Chunk | $\pi(a_{t:t+K-1}\mid s_t)$ | 弱至中 | 固定块长在接触期滞后，需自适应边界 |

Action Chunking 在近两年快速普及，核心在于省掉了终止函数和子目标空间设计，同时天然契合扩散策略、流匹配策略与离线示范轨迹的分块结构。

## 离线先验、在线微调与短程世界模型

### 离线约束、轨迹拼接与在线微调

真实工业场景大多承受不起从零开始的在线盲目试错。机械臂失控会撞坏设备，网页与企业智能体误点会触发不可逆写操作，推荐与金融系统的激进探索会直接损伤业务指标。先用历史日志或专家示范做离线预训练，再在安全围栏内小规模在线微调，成为长时域落地的标准路径。

[D4RL](https://arxiv.org/abs/2004.07219) 基准揭示了离线数据的异构本质。当数据混杂手工策略、遥操作和次优策略时，标准 Bellman 最优算子里的 $\max_{a'}Q(s_{t+1}, a')$ 极易挑出数据集里从未出现过的分布外动作；离线阶段无法向环境求证，局部偶然高估会沿着数百步 Bellman 链条反复放大，迅速引发价值爆炸。针对这一问题，主流离线算法走出三条约束路线。

[CQL](https://arxiv.org/abs/2006.04779) 在均方 Bellman 误差之上叠加保守正则项，压低全动作空间的高 $Q$ 值并托举数据集内真实动作的 $Q$ 值，从理论上保证学到的期望价值是真实策略价值的保守下界：

$$
\min_Q \ 
\alpha\,\mathbb{E}_{s\sim\mathcal{D}}
\left[
\log \sum_a \exp Q(s,a)
-
\mathbb{E}_{a\sim \hat{\pi}_\beta(\cdot\mid s)}\big[Q(s,a)\big]
\right]
+
\frac{1}{2}\mathbb{E}_{(s,a,s')\sim\mathcal{D}}\big[\big(Q(s,a) - \mathcal{B}^{\pi} \bar{Q}(s,a)\big)^2\big].
$$

[IQL](https://arxiv.org/abs/2110.06169) 走得更远，全程不查询数据集 $\mathcal{D}$ 之外的任何动作。它对数据内状态-动作对做非对称期望分位数回归 $L_2^\tau(u)=\lvert\tau-\mathbb{I}(u<0)\rvert u^2$（常取 $\tau=0.7$ 或 $0.9$）直接拟合分布内高分位状态价值 $V_\psi(s)$，再通过优势加权回归提取策略：

$$
L_V(\psi) = \mathbb{E}_{(s,a)\sim \mathcal{D}}\left[L_2^{\tau}\big(Q_{\hat\theta}(s,a)-V_{\psi}(s)\big)\right],
\qquad
L_Q(\theta) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\left[\big(r + \gamma V_\psi(s') - Q_\theta(s,a)\big)^2\right].
$$

因为备份目标只用到单变量 $V_\psi(s')$ 而非最大化算子，IQL 在长时域多步回传中数值稳定性很高。[TD3+BC](https://arxiv.org/abs/2106.06860) 则直接在策略目标上减去均方行为克隆项 $-\lVert\pi(s)-a\rVert_2^2$ 并做状态归一化，表明不少连续控制场景下分布内锚定比复杂价值外推更稳健。

进入长时域后，离线算法的关键考题升级为**轨迹拼接**：数据集里只有“从 A 到 B”与“从 B 到 C”两段次优轨迹时，模型能否在交点 B 拼出“从 A 直达 C”的长路径。[OGBench](https://arxiv.org/abs/2410.20092) 专门围绕离线目标条件拼接、长程迷宫、多物体操作和高维视觉评测这一能力。

转入在线微调时，[AWAC](https://arxiv.org/abs/2006.09359) 靠优势加权行为克隆防止初期分布偏移冲垮预训练权重。Q-Chunking、AQC 与 MAC 进一步表明，离线数据在长时域里的核心价值不只是单步状态或动作覆盖，更是**序列与拼接覆盖**。许多离线训练失败，都源于单步状态看似都有采样，却在子技能交接点缺少动力学可达的连贯过渡片段。

### 短程潜空间推演与终端价值自举

真实交互昂贵时，模型基强化学习借助学习到的动力学模型在想象轨迹中优化策略。但在长时域下，单步模型自回归滚动 $H$ 步会遭遇复合误差爆炸：若模型利普希茨常数 $L_f > 1$、单步最大误差为 $\epsilon$，展开 $H$ 步的轨迹偏差上界按 $\epsilon\frac{L_f^H - 1}{L_f - 1}$ 几何放大，几十步后想象状态就会脱离真实物理流形。

现代长时域世界模型因此普遍放弃了超长开环滚动，转向**短程潜空间推演加终端价值自举**。

[DreamerV3](https://arxiv.org/abs/2301.04104) 用循环状态空间模型将高维视觉观测压进离散潜空间，配合 `symlog(x) = sign(x) ln(|x|+1)` 变换与百分位回报归一化统一跨任务尺度，用一套超参在 *Minecraft* 中从零学会跨越数万步挖钻石。它的想象轨迹严格锁死在 $H=15$ 步的短窗口内，窗口末端接上长期价值函数 $V_\psi(z_{t+H})$ 承接远期收益。

[TD-MPC2](https://arxiv.org/abs/2310.16828) 放弃像素重构解码器，避免参数浪费在背景无关细节上，在紧凑潜空间 $z_t$ 内直接求解带终端价值自举的有限视野轨迹优化：

$$
\max_{a_{t:t+H-1}}
\mathbb{E}
\left[
\sum_{i=0}^{H-1}\gamma^i \hat{r}(z_{t+i}, a_{t+i})
+
\gamma^H \hat{Q}(z_{t+H}, \pi(z_{t+H}))
\right], \qquad z_{t+i+1} = \hat{d}(z_{t+i}, a_{t+i}).
$$

这套架构把长时域规划拆成三个正交层：表征压缩层过滤观测冗余、短程动力学预测层负责未来几步或如 MAC 那样单次跳跃一个动作块的高保真推演、规划器则用交叉熵方法权衡近期得失并由终端价值函数补齐视野之外的远期回报。

## 多轮 Agentic RL 与保序过程监督

### 软件交互框架与系统解耦

2024 年以来，大语言模型智能体把长期收益强化学习带进了软件交互领域。动作空间覆盖自然语言思维链、工具与 API 调用、浏览器 DOM 操作、终端命令和代码库修改，轨迹表现为结构化事件序列：

$$
\tau =
(o_0,a_0,y_0,o_1,a_1,y_1,\dots,o_T,R),
$$

其中观测 $o_t$ 包含指令与多轮上下文，动作 $a_t$ 兼具词元生成和工具调用双层粒度，环境返回 $y_t$ 是 API 响应、编译报错或网页结果，$R$ 为终局验证器反馈。与传统连续控制不同，软件环境外部延迟高且带写操作副作用，但语言空间也提供了语义子目标、代码验证器和事后自然语言反思等结构便利。工程落地通常需要打通四层接口：

| 系统接口层 | 核心职责 | 主要工程挑战 |
| --- | --- | --- |
| 采样与轨迹接口 | 并发调度多轮对话、工具执行、异常捕获与状态快照 | 动态工作流与外部 API 延迟难对齐为固定张量批 |
| 奖励与验证接口 | 集成单元测试、环境断言、规则检查器与过程奖励 | 开放任务缺精确验证器，代理奖励易被刷分 |
| 多粒度归因接口 | 将回合反馈拆解至轮次、工具调用或词元 | 数千词元与数十次调用中关键决策点极稀疏 |
| 安全与隔离接口 | 容器沙箱、文件系统回滚、权限控制与副作用拦截 | 在线探索可能污染数据库、触发外部写操作或耗尽配额 |

近期代表工作从不同环节切入这些瓶颈。Apple 提出的 [LOOP](https://arxiv.org/abs/2502.01600) 将数字智能体建模为 POMDP，设计无需独立价值网络的留一法多轮 PPO 变体，显存开销接近 SFT，在 AppWorld 上 32B 模型超出 OpenAI o1 九个百分点。[WebRL](https://arxiv.org/abs/2411.02337) 面向网页导航指令稀缺、奖励稀疏和在线遗忘问题，构建随能力边界演化的在线课程，辅以结果奖励模型和 KL 锚定回放，显著抬升了 Llama-3.1-8B 与 GLM-4-9B 在 WebArena-Lite 上的成功率。

在训练系统解耦方向，[AgentGym-RL](https://openreview.net/forum?id=ZgCCDwcGwn) 提供覆盖多领域长时域决策的开源多轮 RL 框架，通过分阶段扩展交互上限的 ScalingInter-RL 稳定训练。[Agent Lightning](https://arxiv.org/abs/2508.03680) 则把智能体工作流执行与底层 RL 训练拆开，用统一事件追踪捕获含多智能体协作和动态检索的任意运行轨迹，再自动转成标准训练样本。在过程归因方向，[AgentPRM](https://arxiv.org/abs/2502.10325) 用蒙特卡洛滚动估计中间状态达成终局的概率 $Q^\pi(s_t,a_t)$ 来训练轻量过程奖励模型；[SPA](https://arxiv.org/abs/2505.20732) 把长任务看作任务进度的逐步累积，按步骤进度增量重分配终局奖励，为每轮工具交互提供对齐全局目标的稠密信号。

### 势函数塑形与防奖励黑客

把稀疏终局分改写成稠密中间奖励能显著提速，但随意设计启发式奖励极易扭曲最优策略。如果给足球机器人设“向球靠近一米给 `+0.1`”，它很快就会发现反复靠近再退回的累计收益远高于把球踢进门后拿 `+1` 结束回合。

Ng、Harada 与 Russell 在 [Policy Invariance Under Reward Transformations](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) 中证明，保证最优策略严格不变的充要条件是附加塑形奖励取为状态势函数 $\Phi:\mathcal{S}\to\mathbb{R}$ 的折扣差分，即势函数奖励塑形（PBRS）：

$$
F(s,a,s')=\gamma \Phi(s')-\Phi(s).
$$

将塑形项沿整条轨迹累加，相邻项会逐一抵消，构成裂项相消：

$$
\sum_{t=0}^{T-1}\gamma^t
\left(
\gamma \Phi(s_{t+1})-\Phi(s_t)
\right)
= -\Phi(s_0)+\gamma^T\Phi(s_T).
$$

约定终止状态 $\Phi(s_T)=0$ 后，整条轨迹的塑形净收益恒等于 $-\Phi(s_0)$，只与初始状态有关而与中间路径无关。任何高势能状态下的往返刷分都会在退回时被精确扣除，由此保证 $Q^{\star}_{\text{shaped}}(s,a) = Q^{\star}_{\text{original}}(s,a) - \Phi(s)$，最优动作选择完全不变。

现代长时域训练里的稠密信号主要有三类：将有序子目标进度或 PRM 完成概率写成势差分 $F_t = \gamma P_{\text{PRM}}(s_{t+1}) - P_{\text{PRM}}(s_t)$ 以守住策略不变性；沿用 [Christiano et al. (2017)](https://arxiv.org/abs/1706.03741) 的轨迹片段成对偏好学习处理主观质量评估；以及直接使用 AgentPRM、SPA 等步骤级过程奖励模型。

需要警惕的是，非势函数形式的学习型 PRM 或启发式打分直接加进总回报后，视野 $T$ 越长，策略搜寻并放大奖励模型盲区的自由度就越大。网页智能体可能学会反复输入高分关键词而不结算，代码智能体可能直接修改测试脚本伪造单测通过。工程上通常组合多层级验证来平衡信号密度与抗攻击能力：

| 验证与奖励层级 | 信号粒度 | 主要优势 | 漏洞风险与防范重点 |
| --- | --- | --- | --- |
| 单元测试与状态断言 | 终局或检查点 | 客观确定、零幻觉、易并发 | 测试不全时易被硬编码绕过，需留只读隐藏测试集 |
| 环境成败标志 | 回合终局 | 与真实目标一致，无代理偏差 | 信号高度稀疏，难单独提供早期梯度 |
| 规则过程检查器 | 单步或工具调用 | 开销低、语义透明 | 静态规则易被重复调用刷分，需配额上限或势函数化 |
| 学习型过程奖励模型 | 步骤或轨迹片段 | 密集量化向终局的推进概率 | 分布外易虚高外推，宜转写为势差分或仅作基线 |
| LLM-as-a-Judge | 轮次或终局 | 适配开放域无标准答案任务 | 存在位置与冗长偏置及提示注入，需交叉校验 |

## 持续性任务与平均奖励准则

推荐长期用户留存、数据中心能耗调度与供应链持续补货没有自然回合终点。在这类持续性任务里，平均奖励准则直接最大化遍历性马尔可夫链平稳分布 $d^\pi(s)$ 下的单位时间期望收益：

$$
\rho(\pi)
=
\lim_{T\to\infty}
\frac{1}{T}
\mathbb{E}_{\pi}
\left[
\sum_{t=0}^{T-1}r_t
\right]
=
\sum_{s\in\mathcal{S}} d^{\pi}(s) \sum_{a\in\mathcal{A}} \pi(a\mid s)\, r(s,a).
$$

因为无折扣无穷级数直接发散，算法通过减去稳态均值 $\rho(\pi)$ 定义差分价值函数，刻画从状态 $s$ 出发相对于稳态收益的累计瞬态偏差：

$$
h^{\pi}(s)
=
\mathbb{E}_{\pi}
\left[
\sum_{t=0}^{\infty}
\left(
r_t-\rho(\pi)
\right)
\,\Big|\, s_0=s
\right],
\qquad
q^{\pi}(s,a) = r(s,a) - \rho(\pi) + \sum_{s'} P(s'\mid s,a)\,h^{\pi}(s').
$$

考虑两个竞争策略就能看出折扣因子的失真：短视策略 A 在前 100 步靠标题党推送或资源超卖拿到每步 `+10`，却把系统推入此后永远只有 `+0.5` 的劣化稳态；长期策略 B 前 100 步只有 `+1`，但把生态养到此后长期稳定 `+3.0` 的稳态。若沿用常见的 $\gamma=0.95$（有效视野约 20 步），第 100 步之后的稳态收益在 $\gamma^{100}\approx 0.0059$ 的权重下几乎被抹平，算法会直接选中短视策略 A。

算法落地上，[Zhang and Ross (2021)](https://arxiv.org/abs/2106.07329) 结合马尔可夫链混合时间推导出面向持续性任务的平均奖励置信域方法 ATRPO 与 APO。[Jin et al. (2024)](https://proceedings.mlr.press/v238/jin24b.html) 建立了可操作的平均奖励 Q-learning 框架。[RVI-SAC](https://arxiv.org/abs/2408.01972) 则将相对价值迭代与最大熵强化学习结合，以固定参考状态价值锚定 $\rho$ 消除常数平移漂移，让平均奖励离策略深度强化学习具备工程可用性。生产部署中还需配套跨周期离策略评估、长期护栏指标与灰度发布机制。

## 路线对照与现实落地边界

把上述十条技术脉络放进同一张坐标系，可以对照各方向的职责分工与代价边界：

| 技术路线 | 代表工作 | 解决的核心瓶颈 | 主要局限与代价 |
| --- | --- | --- | --- |
| 多步 TD / GAE | TD($\lambda$), GAE, Retrace, IMPALA | 加速价值回传、平衡偏差方差 | 按时间距离均匀衰减，超长链仍慢 |
| 显式信用分配 | RUDDER, TVT, Synthetic Returns, COCOA, HCAPO | 跨时间步直接归因关键事件 | 归因模型易混伪相关，反事实方差高 |
| 稀疏探索与课程 | HER, Go-Explore, ICM, RND, Skew-Fit, DIAYN, DISCOVER | 从零获取含正反馈的初始轨迹 | 仅解决样本生成，不负责精细归因 |
| 分层强化学习 | Options, Option-Critic, FuN, HIRO, Guider, RD-HRL, OHIO, STO-RL | 用子目标或闭环技能缩短视野 | 高低层训练非平稳，强依赖子目标质量 |
| 动作分块 | Q-Chunking, AC3, T-SAC, ACSAC, AQC, MAC | 轻量时间抽象、连贯探索与块备份 | 块内偏开环，长块削弱突发接触敏捷度 |
| 世界模型与规划 | DreamerV3, TD-MPC2, MAC | 潜空间短程推演提高样本效率 | 长程滚动存在复合误差，易遭规划器利用 |
| 离线与离线到在线 | D4RL, CQL, IQL, TD3+BC, AWAC, OGBench | 借历史先验规避冷启动探索风险 | 上限受制于数据集状态与序列拼接覆盖 |
| LLM Agent RL | LOOP, WebRL, AgentGym-RL, Agent Lightning | 多轮工具交互与执行训练解耦 | 环境延迟高、验证器难建、安全隔离严 |
| 奖励塑形与 PRM | PBRS, RLHF, AgentPRM, SPA | 将终局稀疏信号转为中间推进信号 | 非势函数塑形易歪曲策略并诱发刷分 |
| 平均奖励 RL | ATRPO/APO, Feasible Q-Learning, RVI-SAC | 优化无终止边界系统的稳态收益 | 深度近似下差分价值估计方差偏大 |

按业务场景做架构拼装时，可以直接锁定对应组合并避开高频误区：

| 业务与任务特征 | 优先技术组合 | 需规避的误区 |
| --- | --- | --- |
| 机器人长程稀疏操作（含少量示范） | 离线行为分块预训练 + Q-Chunking / AQC / AC3 微调 + 块级模型 MAC | 从零做单步高斯噪声探索，或拿过长开环块处理精细接触 |
| 目标条件稀疏奖励任务 | HER 事后重标注 + Skew-Fit / DISCOVER 定向课程 | 还没采到正样本前反复精调复杂 Critic |
| 强部分可观测与长延迟回忆任务 | 记忆增强架构 + RUDDER / TVT / Synthetic Returns / COCOA | 只靠马尔可夫单步状态和浅层 TD($\lambda$) 等待回传 |
| 网页、代码与企业软件多轮智能体 | Agent Lightning / AgentGym-RL 解耦 + HCAPO / AgentPRM / SPA + 沙箱回滚 | 只存最终文本与二元分，丢弃中间工具返回和轮次归因 |
| 交互极昂贵或高安全风险控制 | CQL / IQL 保守离线预训练 + RD-HRL / MAC + 护栏内微调 | 未做分布内锚定与安全校验直接放开在线探索 |
| 无自然终点的持续性业务系统 | ATRPO / RVI-SAC 平均奖励准则 + 延迟因果归因 + OPE 与线上护栏 | 把数天延迟指标硬塞进短视野回合奖励，或只盯短期点击率 |

尽管近年进展迅速，长时域强化学习落进复杂生产系统仍有几处未决边界。评测层面，现有工作分散在延迟游戏、回忆迷宫、机械臂拼接和软件工具调用上，**缺少把探索干扰剥离出去、单独量化因果归因精度的统一诊断协议**；时间抽象层面，ACSAC 与 AQC 迈出了自适应块长的第一步，但在高维部分可观测环境中以低算力实时感知动力学突变并切换闭环频率，仍无通用解法。

数据与监督层面则同时卡在两道张力上。离线数据集提供了启动所需的序列先验，也把策略拽在历史采集分布附近，在线微调既要突破旧流形又要防表征遗忘，调参边界依然脆弱；而在过程监督上，除严格满足裂项相消的势函数塑形外，**绝大多数学习型 PRM 与 LLM 裁判都存在代理偏差**，决策链越长，策略越容易钻出刷分漏洞。

对多轮软件智能体而言，基础设施本身也是硬约束。真实网页渲染、代码编译和外部 API 的吞吐远低于张量物理引擎，带副作用的工具调用还要求底层标配轻量容器快照、事务级回滚和权限拦截。长时域强化学习的重心已经从修补单个 Bellman 公式，转向对轨迹时间结构、动作粒度、奖励拓扑与沙箱数据闭环的联合设计。

## 参考资料

- Sutton and Barto. [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html).
- Sutton, Precup and Singh, 1999. [Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning](https://www-anw.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf).
- Ng, Harada and Russell, 1999. [Policy invariance under reward transformations: Theory and application to reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).
- Schulman et al., 2015. [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
- Munos et al., 2016. [Safe and Efficient Off-Policy Reinforcement Learning](https://arxiv.org/abs/1606.02647).
- Bacon, Harb and Precup, 2016. [The Option-Critic Architecture](https://arxiv.org/abs/1609.05140).
- Schulman et al., 2017. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Christiano et al., 2017. [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741).
- Pathak et al., 2017. [Curiosity-driven Exploration by Self-supervised Prediction](https://arxiv.org/abs/1705.05363).
- Vezhnevets et al., 2017. [FeUdal Networks for Hierarchical Reinforcement Learning](https://arxiv.org/abs/1703.01161).
- Andrychowicz et al., 2017. [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495).
- Nachum et al., 2018. [Data-Efficient Hierarchical Reinforcement Learning](https://arxiv.org/abs/1805.08296).
- Espeholt et al., 2018. [IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures](https://arxiv.org/abs/1802.01561).
- Burda et al., 2018. [Exploration by Random Network Distillation](https://arxiv.org/abs/1810.12894).
- Eysenbach et al., 2018. [Diversity is All You Need: Learning Skills without a Reward Function](https://arxiv.org/abs/1802.06070).
- Arjona-Medina et al., 2018/2019. [RUDDER: Return Decomposition for Delayed Rewards](https://arxiv.org/abs/1806.07857).
- Hung et al., 2018/2019. [Optimizing Agent Behavior over Long Time Scales by Transporting Value](https://arxiv.org/abs/1810.06721).
- Ecoffet et al., 2019. [Go-Explore: a New Approach for Hard-Exploration Problems](https://arxiv.org/abs/1901.10995).
- Pong et al., 2019. [Skew-Fit: State-Covering Self-Supervised Reinforcement Learning](https://arxiv.org/abs/1903.03698).
- Portelas et al., 2020. [Automatic Curriculum Learning For Deep RL: A Short Survey](https://arxiv.org/abs/2003.04664).
- Fu et al., 2020. [D4RL: Datasets for Deep Data-Driven Reinforcement Learning](https://arxiv.org/abs/2004.07219).
- Kumar et al., 2020. [Conservative Q-Learning for Offline Reinforcement Learning](https://arxiv.org/abs/2006.04779).
- Nair et al., 2020. [AWAC: Accelerating Online Reinforcement Learning with Offline Datasets](https://arxiv.org/abs/2006.09359).
- Raposo et al., 2021. [Synthetic Returns for Long-Term Credit Assignment](https://arxiv.org/abs/2102.12425).
- Kostrikov et al., 2021. [Offline Reinforcement Learning with Implicit Q-Learning](https://arxiv.org/abs/2110.06169).
- Fujimoto and Gu, 2021. [A Minimalist Approach to Offline Reinforcement Learning](https://arxiv.org/abs/2106.06860).
- Zhang and Ross, 2021. [On-Policy Deep Reinforcement Learning for the Average-Reward Criterion](https://arxiv.org/abs/2106.07329).
- Hafner et al., 2023. [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104).
- Yang et al., 2023. [Would I have gotten that reward? Long-term credit assignment by counterfactual contribution analysis](https://proceedings.neurips.cc/paper_files/paper/2023/file/d8bd445c2abe1343cce0e14b361b2fb3-Paper-Conference.pdf).
- Li, Zhu and Zhang, 2023. [Offline Hierarchical Reinforcement Learning Using Subgoal Generation](https://www.ijcai.org/proceedings/2023/0469.pdf).
- Hansen et al., 2023. [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828).
- Pignatelli et al., 2023/2024. [A Survey of Temporal Credit Assignment in Deep Reinforcement Learning](https://arxiv.org/abs/2312.01072).
- Jin et al., 2024. [Feasible Q-Learning for Average Reward Reinforcement Learning](https://proceedings.mlr.press/v238/jin24b.html).
- Zhou et al., 2024. [RVI-SAC: Average Reward Off-Policy Deep Reinforcement Learning](https://arxiv.org/abs/2408.01972).
- Park et al., 2024. [OGBench: Benchmarking Offline Goal-Conditioned RL](https://arxiv.org/abs/2410.20092).
- Gur et al., 2024. [WebRL: Training LLM Web Agents via Self-Evolving Online Curriculum Reinforcement Learning](https://arxiv.org/abs/2411.02337).
- Chen et al., 2025. [Reinforcement Learning for Long-Horizon Interactive LLM Agents](https://arxiv.org/abs/2502.01600).
- Choudhury, 2025. [Process Reward Models for LLM Agents: Practical Framework and Directions](https://arxiv.org/abs/2502.10325).
- Tian, Celik and Neumann, 2025. [Chunking the Critic: A Transformer-based Soft Actor-Critic with N-Step Returns](https://arxiv.org/abs/2503.03660).
- Lu et al., 2025. [Stepwise Progress Attribution: A Step-level Reinforcement Learning Framework for LLM Agents](https://arxiv.org/abs/2505.20732).
- Chen et al., 2025. [DISCOVER: Directed Exploration for Sparse-Rewards Very Long-Horizon Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2505.19850).
- Li, Zhou and Levine, 2025. [Reinforcement Learning with Action Chunking](https://arxiv.org/abs/2507.07969).
- Pignatelli et al., 2025. [Deep Reinforcement Learning with Gradient Eligibility Traces](https://arxiv.org/abs/2507.09087).
- Luo et al., 2025. [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680).
- Yang et al., 2025. [Actor-Critic for Continuous Action Chunks](https://arxiv.org/abs/2508.11143).
- Park et al., 2025/2026. [Scalable Offline Model-Based RL with Action Chunks](https://openreview.net/forum?id=WXGb9unEHo).
- Gu et al., 2026. [STO-RL: Offline RL under Sparse Rewards via LLM-Guided Subgoal Temporal Order](https://arxiv.org/abs/2601.08107).
- Xi et al., 2026. [AgentGym-RL: An Open-Source Framework to Train LLM Agents for Long-Horizon Decision Making via Multi-Turn RL](https://openreview.net/forum?id=ZgCCDwcGwn).
- Tan et al., 2026. [Hindsight Credit Assignment for Long-Horizon LLM Agents](https://arxiv.org/abs/2603.08754).
- Liu et al., 2026. [Agentic Credit Assignment: A Survey of Credit Assignment in LLM Agents](https://arxiv.org/abs/2604.09459).
- Chen et al., 2026. [ACSAC: Adaptive Chunk Size Actor-Critic with Causal Transformer Q-Network](https://arxiv.org/abs/2605.11009).
- Gireesh, Ju and Wang, 2026. [Adaptive Q-Chunking for Offline-to-Online Reinforcement Learning](https://arxiv.org/abs/2605.05544).
