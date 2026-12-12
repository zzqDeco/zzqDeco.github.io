---
title: "DSpark 论文精读：置信度调度推测解码、半自回归生成与大模型推理加速"
description: "精读 DeepSeek DSpark 如何通过半自回归草稿模型、分布重叠置信度校准与硬件感知前缀调度，在高并发推理中同时拉高单用户速度与单卡吞吐"
pubDate: "2026-06-29T14:12:56+08:00"
updatedDate: "2026-06-29T14:12:56+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "LLM Inference"
  - "Speculative Decoding"
  - "Semi-Autoregressive Generation"
  - "DeepSeek"
  - "Systems"
draft: false
---

推测解码（Speculative Decoding）在学术评测和线上部署之间，一直存在一个明显的落差。

论文实验大多跑在 `batch_size = 1` 的单请求环境里。显卡算力富余，草稿模型多猜几个词元几乎没有额外代价，只要平均接受长度 $\tau$ 往上涨，端到端速度就跟着涨。但到了高并发推理集群（如 DeepSeek-V4 线上服务），工程团队最初却只敢开启单步多词元预测 `MTP-1`，每次只猜 1 个词元。

原因在于连续批处理（Continuous Batching）下，**目标模型的验证批容量 $B$ 是全批请求共享的稀缺资源**。几十个请求同时在线，若每个请求都塞入 6、7 个草稿词元，总批大小会成倍膨胀，把 GPU 从访存受限区推入算力饱和区。长草稿末尾又混杂着大量低概率后缀，让全批请求共同降速去验证注定被拒的词元，集群吞吐反而下降。

北大与 DeepSeek-AI 团队提出的 [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147)（开源实现 [deepseek-ai/DeepSpec](https://github.com/deepseek-ai/DeepSpec)，预训练权重 [dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)）同时从两端切入这个问题：草稿端用“并行主干 + 轻量顺序头”修补长草稿后半段准确率下滑的问题；验证端用校准过的置信度结合实测硬件吞吐曲线，按当前并发负载动态截断低价值后缀。

## 单轮解码闭环

标准自回归解码每吐一个词元，都要把数百 GB 的目标模型权重从显存完整搬运一遍，显存带宽限制了单用户生成速率（TPS）。推测解码让轻量草稿模型先提议一小段候选词元，再由目标模型单步并行验证并配合修正拒绝采样，在数学上保证输出分布与目标模型无损一致。

![DSpark architecture and decoding cycle](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig1-architecture-cycle.webp)

如上图所示，DSpark 的单轮解码包含三个阶段。首先，目标模型在上一轮验证结束时采出确定性的锚点词元 `D`，同时输出内部多层的隐藏状态。随后进入草稿阶段（Draft Better）：锚点 `D` 拼上一排掩码占位符，送入 5 层非因果并行主干，一次前向算出所有位置的隐藏表征和基础 logits，再经轻量顺序块依次采出 `E F G H`，并由置信度头给出每个位置的通过概率。

最后是验证调度阶段（Verify Smarter）。调度器将当前批次内所有请求的候选位置拉通排序，对照硬件吞吐曲线评估边际收益：若末尾词元 `H` 的期望产出抵不上它占用的批容量，就直接裁掉，只把 `E F G` 送入目标模型并行验证。最终 `E` 和 `F` 通过，`G` 被拒并重采样出 `G*`，系统以 `G*` 为新锚点进入下一轮。

## 草稿端：并行主干如何解决后缀衰减

草稿模型的架构选择长期存在两难。

以 Eagle3 为代表的自回归路线，按链式法则逐词生成草稿：

$$
q_{\mathrm{AR}}(\hat{x}_{t+1:t+\gamma}\mid x_{\le t}) = \prod_{j=1}^{\gamma} q(\hat{x}_{t+j}\mid x_{\le t},\, \hat{x}_{t+1:t+j-1})
$$

第 $j$ 步知道前面采出了什么词，块内语法连贯，但串行跑 $\gamma$ 次前向会带来 $O(\gamma)$ 延迟。为了控制耗时，Eagle3 只能把网络压到极浅的 1 层，代价是决定全块生死的第 1 个位置预测容量不足。

以 DFlash 为代表的纯并行路线则转向单步块提议：

$$
q_{\mathrm{Parallel}}(\hat{x}_{t+1:t+\gamma}\mid x_{\le t}) = \prod_{j=1}^{\gamma} q_j(\hat{x}_{t+j}\mid x_{\le t})
$$

一次前向就能吐出整块，$O(1)$ 延迟允许把主干堆到 5 层，第 1 个位置的准确率大幅提高。但条件独立假设留下了一个结构性缺陷：**位置 2 不知道位置 1 实际抽中了哪个分支**。

比如上文是“这部电影的剧情非常”，后面接“紧凑”或“扣人心弦”都成立。并行采样时各位置互不知情，位置 1 可能抽中前者的“紧”，位置 2 抽中后者的“人”，拼出毫无意义的“紧人”。多分支语境下，纯并行草稿从第 2 个位置起接受率会明显滑坡，即**后缀衰减（Suffix Decay）**。

为了把“自身猜错”和“被前面位置连带作废”剥离出来，论文统计了逐位置条件接受率——只在前 $k-1$ 个位置全部通过的样本上，考察第 $k$ 个位置被目标模型接受的概率：

![Position-wise conditional acceptance](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig2-position-wise-conditional-acceptance.webp)

Eagle3 受限于单层浅网络，Position 1 起点最低，但自回归解码会随已生成前缀逐步收窄后续分支，后面几个位置反而略有回升；DFlash 靠 5 层主干在 Position 1 拿到高起点，却从 Position 2 开始一路陡降；DSpark 则在保住 5 层主干首词起点的同时，把后续位置的下滑斜率拉平了。

### 轻量顺序头与开销实测

DSpark 把重计算和顺序依赖拆成了两层：5 层非因果（`is_causal=False`）并行 Transformer 主干一次算出全部 $\gamma$ 个位置的隐藏表征和基础 logits，再在采样循环里叠加一个低秩局部偏置 $b(\hat{x}_{j-1}, h_j)$，将上一步采出的词元 $\hat{x}_{j-1}$ 注入当前步分布：

$$
h_1,\ldots,h_\gamma = \mathrm{ParallelBackbone}(x_{\le t}), \qquad U_1,\ldots,U_\gamma = W_{\mathrm{lm}}[h_1,\ldots,h_\gamma]
$$

$$
\tilde{U}_j = U_j + b(\hat{x}_{j-1}, h_j), \qquad \hat{x}_j \sim \mathrm{Softmax}(\tilde{U}_j)
$$

跨序列的注意力计算都在主干里并行完成了，顺序循环只剩查表和低秩线性映射。在 `deepspec/modeling/dspark/markov_head.py` 中，作者提供了三种不同复杂度的顺序头：

| 源码类名 | 依赖范围 | 偏置项 $b_j$ 形式 | 适用场景 |
| --- | --- | --- | --- |
| `VanillaMarkov` | 一阶马尔可夫（仅 $\hat{x}_{j-1}$） | $W_{\mathrm{up}} \cdot \mathrm{SiLU}(W_{\mathrm{down}}[\hat{x}_{j-1}])$ | 默认配置（`markov_rank=256`），开销最低 |
| `GatedMarkovHead` | 结合 $\hat{x}_{j-1}$ 与主干隐状态 $h_j$ | $W_{\mathrm{up}}\!\big(\sigma(W_g[h_j; W_{\mathrm{down}}[\hat{x}_{j-1}]]) \odot W_{\mathrm{down}}[\hat{x}_{j-1}]\big)$ | 引入上下文隐状态做动态门控 |
| `RNNHead` | 块内全前缀循环状态 $\hat{x}_{1:j-1}$ | $s_j, o_j = \mathrm{RNN}(s_{j-1}, W_{\mathrm{down}}[\hat{x}_{j-1}], h_j),\; W_{\mathrm{up}}(o_j)$ | 更长草稿块（$\gamma \ge 8$）的多步修正 |

`VanillaMarkov` 的实现体现了“训练全并行、推理轻串行”的设计：

```python
# 提炼自 deepspec/modeling/dspark/markov_head.py
class VanillaMarkov(nn.Module):
    def __init__(self, vocab_size: int, rank: int = 256):
        super().__init__()
        self.down_proj = nn.Embedding(vocab_size, rank)
        self.act = nn.SiLU()
        self.up_proj = nn.Linear(rank, vocab_size, bias=False)

    def apply_block_logits(self, base_logits: torch.Tensor, prev_tokens: torch.Tensor) -> torch.Tensor:
        """训练期 (Teacher Forcing)：真实前序词元已知，整块一次并行算完"""
        delta_logits = self.up_proj(self.act(self.down_proj(prev_tokens)))
        return base_logits + delta_logits

    @torch.inference_mode()
    def sample_block_tokens(self, base_logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
        """推理期：在 Embedding -> SiLU -> Linear 上执行 gamma-1 步循环"""
        bsz, gamma, _ = base_logits.shape
        sampled = torch.empty((bsz, gamma), dtype=torch.long, device=base_logits.device)
        sampled[:, 0] = sample_from_logits(base_logits[:, 0], temperature)

        for j in range(1, gamma):
            delta_j = self.up_proj(self.act(self.down_proj(sampled[:, j - 1])))
            sampled[:, j] = sample_from_logits(base_logits[:, j, :] + delta_j, temperature)

        return sampled
```

训练时由于真实前序词元 `prev_tokens` 已知，`apply_block_logits` 无需循环，吞吐与纯并行模型相同；推理时多出的仅是 $\gamma-1$ 次小矩阵乘法。

下面两组消融检验了两件事：继续加深纯并行主干能否消除后缀衰减，以及拉长块大小时顺序头会不会拖慢速度。

![Effect of drafter depth](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig3-drafter-depth.webp)

![Effect of proposal length and latency overhead](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig4-proposal-length-latency.webp)

深度消融中，**仅 2 层主干的 `DSpark-2`，平均接受长度就已经超过了 5 层主干的纯并行 `DFlash-5`**——条件独立假设留下的缺口靠堆层数补不回来，加一个低秩顺序头比多叠三层 Transformer 有效得多。块长一路扩到 16 时，DSpark 相对 DFlash 的优势继续拉大；右侧的耗时拆解表明，顺序头逐词采样的额外耗时仅占单轮总时间的 **`0.6%`～`1.3%`**。

## 验证端：置信度校准与硬件感知调度

### 用分布重叠度替代最大概率，并做连乘校准

要在线裁掉低价值后缀，得先准确估计每个候选位置被目标模型接受的概率。直接拿草稿模型自己的词表最大概率 $\max_v q_j(v)$ 往往不准：小模型在知识盲区照样会给出尖锐的错误分布；而且在非零温度采样下，哪怕分布本身很平坦、最大概率不高，只要草稿分布 $q_j$ 与目标分布 $p_j$ 形状重合，采出的词元依然有 `100%` 的概率通过验证。

按推测解码拒绝采样的定义，位置 $j$ 上由 $q_j$ 采样出的词元被 $p_j$ 无条件接受的期望概率，严格等于两个离散分布的重叠面积：

$$
\alpha_j = \sum_{v \in \mathcal{V}} \min\!\big(p_j(v),\, q_j(v)\big) = 1 - \frac{1}{2}\lVert p_j - q_j \rVert_1
$$

DSpark 在 `deepspec/modeling/dspark/loss.py` 中直接用训练期的目标 logits 与草稿 logits 算出 $\alpha_j \in [0, 1]$，截断梯度后作为软标签，监督一个二分类置信度头：

$$
\hat{c}_j = \sigma\!\Big(\mathrm{ConfidenceHead}\big(h_j,\, e(\hat{x}_{j-1}),\, e(\hat{x}_j)\big)\Big), \qquad
\mathcal{L}_{\mathrm{conf}} = \mathrm{BCEWithLogits}\big(\operatorname{logit}(\hat{c}_j),\, \alpha_j\big)
$$

由于目标模型只接受从块首开始的连续前缀，第 $r$ 个请求第 $j$ 个位置的**前缀存活概率**是前 $j$ 步置信度的连乘积：

$$
a_{r,j} = \prod_{i=1}^{j} c_{r,i}
$$

连乘会成倍放大单步偏差。假如单步预测只乐观高估了 `+5%`（真实 `0.80` 预测成 `0.85`），连乘到第 6 个位置，预测存活率 $0.85^6 \approx 0.377$ 就会比真实值 $0.80^6 \approx 0.262$ 虚高 **`44%`**。为此，DSpark 在上线前对连乘后的累积概率做了后验温度校准，并在 `ConfidenceHeadRecorder` 中专门追踪 `confidence_cumprod_bias`。

![Confidence threshold sweep](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig5-confidence-threshold-sweep.webp)

![Reliability diagram on Alpaca](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig6-reliability-diagram-alpaca.webp)

这两组离线验证反映了置信度头的实际表现：将截断阈值从 `0.0` 提高到 `0.7`，代表无效算力的橙色被拒词元大幅削减，代表有效产出的绿色词元几乎没有下降；在 Alpaca 的可靠性图上，未经校准的置信度头虽然排序区分度不错（AUROC `0.81`～`0.90`），但整体落在对角线下方，存在 `3%`～`8%` 的高估误差（ECE）；经后验温度校准后曲线贴近对角线，ECE 降至约 **`1%`**。

### 结合硬件曲线 SPS(B) 的全局贪心调度

拿到当前批内 $R$ 个请求校准后的前缀存活率 $\{a_{r,j}\}$ 后，调度器要为每个请求裁定送验长度 $\ell_r \in \{0, 1, \ldots, \gamma\}$。

![Hardware-Aware Prefix Scheduler](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-algorithm1-hardware-aware-prefix-scheduler.webp)

算上每个请求自带的 1 个锚点词元，目标模型本轮并行验证的总批大小是 $B(\ell) = \sum_{r=1}^{R}(1 + \ell_r)$，期望产出的有效词元数是 $\tau(\ell) = \sum_{r=1}^{R}\!\big(1 + \sum_{j=1}^{\ell_r} a_{r,j}\big)$。结合目标 GPU 上预先压测得到的“批大小 $B$ → 每秒步数 $\mathrm{SPS}(B)$”查找表，集群的期望聚合吞吐可以写作：

$$
\Theta(\ell_1,\ldots,\ell_R) = \tau(\ell_1,\ldots,\ell_R) \cdot \mathrm{SPS}\!\big(B(\ell_1,\ldots,\ell_R)\big)
$$

在 $(\gamma+1)^R$ 种长度组合里求最大化原本是指数级搜索，但有两个结构性质把它化简成了一次全局排序：
- **边际成本相同**：多送验批内任意一个位置 $(r, j)$，总批大小 $B$ 都固定 `+1`，硬件减速代价一致，收益则是加上 $a_{r,j}$。
- **前缀自动连续**：同一请求内部的 $a_{r,j} = \prod_{i \le j} c_{r,i}$ 单调递减，将全批所有 $(r, j)$ 按 $a_{r,j}$ 降序排列并依次纳入时，位置 $j-1$ 必定先于位置 $j$ 被选中，不会出现断头前缀。

因此调度只需四步：先初始化所有 $\ell_r = 0$（此时 $B = R,\; \tau = R$）；将全批候选位置按 $a_{r,j}$ 降序排列；依次试探加入队列（$B \leftarrow B+1,\; \tau \leftarrow \tau + a_{r,j}$）并查表计算 $\Theta = \tau \cdot \mathrm{SPS}(B)$；最后取令 $\Theta$ 最大的截断点，即得全局最优的 $(\ell_1^\ast,\ldots,\ell_R^\ast)$。

把硬件曲线 $\mathrm{SPS}(B)$ 引入目标后，调度器会根据实时负载自动调整松紧，无需手调固定阈值：

| 实时并发负载 | $\mathrm{SPS}(B)$ 局部走势 | 调度器行为 |
| --- | --- | --- |
| **低并发**（访存受限） | $B$ 略微增加，步速几乎不变 | 额外验证词元的耗时代价极低，放宽门槛以拉高单步加速 |
| **中等并发**（过渡区） | 步速开始随 $B$ 明显下滑 | 跨请求倾斜配额：给确定性高的代码/数学多留几步，砍掉闲聊后缀 |
| **高并发**（算力饱和） | 每多一个词元都拖慢整批步速 | 收紧预算，仅放行高把握首词元，平滑退化到接近 `MTP-1` |

## 训练配方：L1 分布损失与多层特征复用

翻看 `deepspec/modeling/dspark/loss.py` 和数据管线，有两处训练细节直接影响最终接受率。

一是**损失函数以 $L_1$ 分布对齐为主，且向块首加权**。传统蒸馏偏重交叉熵，DSpark 则将全词表概率分布的 **$L_1$ 距离权重设为 `0.9`**，硬标签交叉熵仅占 **`0.1`**——因为验证接受率本身就是 $1 - \frac{1}{2}\lVert p - q \rVert_1$，压低 $L_1$ 距离等同于直接最大化接受率。同时，由于块首一旦被拒整块作废，损失按位置引入指数衰减权重 $w_j = \exp(-j / \gamma_{\mathrm{decay}})$（默认 $\gamma_{\mathrm{decay}} = 4.0$），第 0 个位置的梯度权重是第 6 个位置的 **4.5 倍**：

$$
\mathcal{L}_{\mathrm{total}} = \frac{1}{\sum_{j} w_j}\sum_{j=0}^{\gamma-1} w_j \Big( 0.1\,\mathcal{L}_{\mathrm{CE},j} + 0.9\,\mathcal{L}_{L1,j} \Big) + \mathcal{L}_{\mathrm{conf}}
$$

```python
# 提炼自 deepspec/modeling/dspark/loss.py 与 config/dspark/dspark_qwen3_4b.py
def compute_dspark_loss(
    draft_logits: torch.Tensor,      # [B, gamma, V] 经顺序头修正后的草稿 logits
    target_logits: torch.Tensor,     # [B, gamma, V] 目标模型真实 logits
    target_tokens: torch.Tensor,     # [B, gamma] 目标模型自举采样的 token ID
    conf_logits: torch.Tensor,       # [B, gamma] 置信度头 logits
    ce_loss_alpha: float = 0.1,
    l1_loss_alpha: float = 0.9,
    confidence_head_alpha: float = 1.0,
    loss_decay_gamma: float = 4.0,
) -> dict[str, torch.Tensor]:
    p_probs = F.softmax(target_logits.float(), dim=-1)
    q_probs = F.softmax(draft_logits.float(), dim=-1)
    l1_per_pos = torch.abs(p_probs - q_probs).sum(dim=-1)
    true_accept = (1.0 - 0.5 * l1_per_pos).clamp(0.0, 1.0)

    ce_per_pos = F.cross_entropy(
        draft_logits.transpose(1, 2).float(), target_tokens, reduction="none"
    )
    pos = torch.arange(draft_logits.size(1), device=draft_logits.device, dtype=torch.float32)
    weights = torch.exp(-pos / loss_decay_gamma)
    weights = weights / weights.sum()

    weighted_ce = (ce_per_pos.mean(dim=0) * weights).sum()
    weighted_l1 = (l1_per_pos.mean(dim=0) * weights).sum()
    # detach() 防止置信度头反过来拉歪草稿分布
    conf_loss = F.binary_cross_entropy_with_logits(conf_logits.float(), true_accept.detach())

    total = ce_loss_alpha * weighted_ce + l1_loss_alpha * weighted_l1 + confidence_head_alpha * conf_loss
    return {"loss": total, "ce_loss": weighted_ce, "l1_loss": weighted_l1, "conf_loss": conf_loss}
```

二是**目标模型自举语料与多层隐藏状态融合**。若用公开数据集里的人类回复训练草稿模型，上线时草稿分布与目标模型真实输出分布会脱节。DeepSpec 用目标模型自己对 Prompt 自举生成回复，并均匀抽取 5 个深浅层（如 `Qwen3-4B` 的 `[1, 9, 17, 25, 33]` 层）的隐藏状态拼接降维后喂给 5 层草稿主干（默认 `block_size = 7`）。全量离线落盘这些多层特征约占 `38TB` 磁盘；自己复现时如果存储紧张，通常改为双模型同驻显存、在线前向抽完即丢。

## 离线基准与 DeepSeek-V4 线上压测

先看关闭动态截断时的离线草稿对比。实验覆盖 4 个开源目标模型（`Qwen3-4B/8B/14B`、`Gemma4-12B`）和数学、代码、对话 3 类共 9 个基准，在相同提议长度下比较每轮平均接受长度 $\tau$：

![Main speculative decoding results](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-table1-main-results.webp)

主表呈现出两个结果。一方面，DSpark 在全部 4 个模型 × 9 个任务上均高于 Eagle3 和 DFlash：以 `Qwen3-4B` 为例，GSM8K 达到 **`6.11`**（DFlash `5.40`、Eagle3 `5.14`），较发散的 Alpaca 对话也拿到 **`3.54`**（DFlash `2.96`、Eagle3 `2.26`）。另一方面，任务本身的熵划定了推测解码的上限——数学和代码格式受限，各方法普遍能跑到 `4.5`～`6.5`；开放对话表达自由，普遍回落到 `2.2`～`3.8`。这也从数据上解释了混合流量下静态块长为什么吃亏。

在生产端，作者将 5 层主干的 `DSpark-5` 与硬件感知调度器接入 **DeepSeek-V4-Flash** 和 **DeepSeek-V4-Pro** 线上真实流量，与生产基线 `MTP-1` 对比单卡聚合吞吐与单用户生成速率（TPS）的帕累托前沿：

![Throughput vs TPS](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig7-throughput-vs-tps.webp)

- 在 **`80 tok/s/user`** 的交互锚点上，V4-Flash 与 V4-Pro 的单卡聚合吞吐分别比 `MTP-1` 提升 **`+51%`** 和 **`+52%`**。
- 在 **`120 tok/s/user`** 的高交互锚点上，`MTP-1` 撞上单步串行访存极限，吞吐几乎归零；DSpark 跑出了 **`661%`**（V4-Flash）和 **`406%`**（V4-Pro）的相对吞吐，在基线难以支撑的低延迟区间依然维持了可用吞吐。
- 固定同等单卡吞吐时，V4-Flash 单用户提速 **`60%`～`85%`**，V4-Pro 提速 **`57%`～`78%`**。

随着并发请求数从低到高变化，集群总吞吐与调度器分配的每请求平均验证预算 $\bar{\ell}$ 联动如下：

![Load-adaptive throughput and verification budgets](/images/blog/dspark-confidence-scheduled-speculative-decoding/dspark-fig8-load-adaptive-throughput-budget.webp)

低到中并发时，显卡批容量充裕，调度器自动给每个请求分出 **`4`～`6` 个词元**的验证预算；并发继续推高、GPU 逼近算力饱和时，平均预算随 $\mathrm{SPS}(B)$ 变陡自动收紧到 **`1.5`～`2.5` 个高把握词元**，全程无需人工切换配置。

## 路线对比与工程落地边界

将 DSpark 放回主流推测解码路线中对比，各方案在草稿开销、块内一致性和并发预算控制上的取舍如下：

| 技术路线 | 代表工作 | 草稿开销 | 块内一致性 | 高并发批预算控制 |
| --- | --- | --- | --- | --- |
| 独立小模型自回归 | 标准 SpecDec | $O(\gamma)$ 串行小模型 | 强 | 静态块长 |
| 目标模型多头预测 | Medusa / MTP | $O(1)$ 并行多头 | 弱 | 线上常被迫锁死 `MTP-1` |
| 浅层特征自回归 | EAGLE / Eagle3 | $O(\gamma)$ 串行单层 | 强 | 静态阈值或固定树 |
| 深层纯并行块提议 | DFlash | $O(1)$ 5 层并行 | 弱（后缀衰减） | 无负载感知调度 |
| 树状多路径验证 | SpecInfer | 构造候选树 | 多分支覆盖 | 差（高并发下批大小暴涨） |
| **半自回归 + 置信度调度** | **DSpark** | **$O(1)$ 主干 + `<1.3%` 顺序头** | **强** | **按 $\tau \cdot \mathrm{SPS}(B)$ 全局贪心** |

如果要将这套架构引入 vLLM、SGLang 或自研推理引擎，需要额外承担三项维护成本：
- **分布耦合与重训校准**：草稿模型强绑定目标权重和线上业务域，目标模型升级或流量分布漂移时，需要重新自举蒸馏并复核连乘 ECE；一旦校准漂移，调度器会持续错配验证预算。
- **硬件画像标定**：$\mathrm{SPS}(B)$ 查找表与 GPU 型号、TP/EP 并行拓扑强绑定，换卡或升级引擎算子后都得重跑压测表。
- **极端流量熔断**：遇到突发洪峰或长尾异常域时，调度层仍需保留降级到 `MTP-1` 或纯自回归的回退开关。

将草稿质量与在线验证预算放在同一套目标下协同优化，是 DSpark 能走出单卡 `batch_size = 1` 评测、落进高并发生产集群的关键。

## 参考资料

- Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong et al., [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147), arXiv:2607.05147.
- 官方开源代码库：[deepseek-ai/DeepSpec](https://github.com/deepseek-ai/DeepSpec)
- Hugging Face 预训练权重：[deepseek-ai/dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)
- [DFlash: Block Diffusion for Flash Speculative Decoding (arXiv:2602.06036)](https://arxiv.org/abs/2602.06036)
- [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840)
- [Fast Inference from Transformers via Speculative Decoding (ICML 2023)](https://arxiv.org/abs/2211.17192)
- [SGLang: Efficient Execution of Structured Language Model Programs](https://github.com/sgl-project/sglang)
