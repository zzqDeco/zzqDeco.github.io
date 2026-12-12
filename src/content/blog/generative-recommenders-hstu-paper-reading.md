---
title: "Generative Recommenders 论文精读：HSTU、M-FALCON 与万亿参数推荐序列建模"
description: "精读 Meta ICML 2024 Generative Recommenders 如何将推荐系统重构为序列生成问题，并通过 HSTU、Stochastic Length、M-FALCON 和 scaling law 支撑工业级部署"
pubDate: "2026-06-29T11:57:06+08:00"
updatedDate: "2026-06-29T11:57:06+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Recommendation System"
  - "Generative Recommenders"
  - "Sequential Recommendation"
  - "HSTU"
  - "Meta"
draft: false
---

大型推荐平台每天产生的曝光、点击、完播与互动事件动辄百亿级，单日沉淀的行为数据量已经超过 GPT-3 或 LLaMA-2 的全部文本语料。但在过去十年里，当语言模型和视觉模型沿着算力扩展定律持续跃升时，工业界主流的深度学习推荐模型 DLRM 却很难靠增加训练算力换来稳定收益。

症结出在架构形态上。传统 DLRM 依赖数百个手工构造的统计特征、窗口计数、显式交叉网络与业务子塔，计算图高度碎片化，绝大部分参数停留在浅层稀疏查表上，真正参与深层表示计算的算力占比偏低。

Meta 团队在 ICML 2024 发表的 [Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152)（[PMLR](https://proceedings.mlr.press/v235/zhai24a.html)、[官方代码库](https://github.com/meta-recsys/generative-recommenders)）提出了**生成式推荐（Generative Recommenders, GRs）**：把异构特征统一压平为按时间交错的内容与动作序列，用 HSTU 编码器替代标准 Transformer，配合 Stochastic Length 稀疏训练与 M-FALCON 缓存推理将模型推至 `1.5 trillion` 参数。在 8192 长度下，HSTU 比 FlashAttention-2 快 `5.3x`～`15.2x`，并在十亿级用户线上取得 `+12.4%` 核心排序提升。

## 从异构 DLRM 到统一序列转导

### 算力鸿沟与工业推荐的四道约束

将近十年工业推荐模型与主流语言、视觉基础模型放在同一条训练算力坐标轴上，传统 DLRM 长期停留在低算力区间；直到切换至生成式推荐架构 GR-23、GR-24 后，有效训练算力才进入 GPT-3 与 LLaMA-2 的量级。

![Fig. 1: DLRM 与 GR 训练 compute 趋势](/images/blog/generative-recommenders-hstu/hstu-fig01-training-compute.webp)

DLRM 难以扩展，源于工业推荐面临的四项现实约束。其一是异构特征拆分了计算图——生产级 DLRM 往往拼接了稀疏序列 Embedding、池化表征、浮点特征、DIN 目标注意力以及 DCN 高阶交叉模块，结构松散，算力难以集中到深层主干。下图展示了论文作为工业对比基线的完整 DLRM 架构：

![Fig. 9: DLRM DIN+DCN baseline architecture](/images/blog/generative-recommenders-hstu/hstu-fig09-dlrm-din-dcn-baseline.webp)

其二是十亿级动态高基数词表，远超语言模型约十万量级的静态词表，且每时每刻都在新增与下架内容。其三是单遍流式分布，线上行为持续漂移，无法像静态语料那样反复全量洗牌训练。其四是目标感知精排的延迟限制：系统必须在几十毫秒内给数千个候选物品打分，并让每个候选尽早与用户历史交互。

### 内容与动作交错的统一序列

为了把碎片化特征转成规整的序列转导（Sequential Transduction）问题，GR 将主行为序列、辅助序列、类别属性与慢变统计特征按时间戳合并重排，压平为一条由内容表征 $\Phi_i$ 与用户动作 $a_i$ 严格交替的序列：

$$
\left(\Phi_0,\, a_0,\, \Phi_1,\, a_1,\, \ldots,\, \Phi_i,\, a_i\right)
$$

![Fig. 2: DLRM 与 GR 的特征组织和训练流程](/images/blog/generative-recommenders-hstu/hstu-fig02-dlrm-vs-gr-features.webp)

左侧传统 DLRM 把行为按特征源切分、池化后在顶层拼接，丢失了事件先后与因果关系；右侧 GR 则保留了完整时间轴，将静态画像和稠密统计并入对应步的内容表征 $\Phi_i$ 中。两种范式的核心差异如下：

| 对比维度 | 传统工业 DLRM | 生成式推荐 GR |
| --- | --- | --- |
| **输入形态** | 数百个异构特征簇分模块提取与拼接 | 内容 $\Phi_i$ 与动作 $a_i$ 按时间交错的单一序列 |
| **候选交互** | 在精排塔内与静态用户向量交叉 | 将候选 $\Phi_{i+1}$ 直接追加在历史序列末尾 |
| **监督效率** | 单次请求仅对末端单次曝光做点式监督 | 沿整条时间轴做自回归监督，一步前向覆盖全序列 |
| **扩展主轴** | 持续叠加人工特征、交叉层与子塔 | 拉长上下文长度 $n$、加深加宽转导主干 |

### 召回与精排的统一表达

早期序列推荐模型如 GRU4Rec、SASRec 和 BERT4Rec，输入序列往往只包含正向点击的物品 ID。但在真实流量里，用户看完视频并点赞，与划走或点“不感兴趣”面对的是同一条内容 $\Phi_k$，偏好却截然相反。因此，GR 把完播时长、点赞、分享、跳过等联合反馈编码为独立动作 Token $a_k$，紧跟在 $\Phi_k$ 之后。

![Table 1: Ranking 与 retrieval 作为 sequential transduction tasks](/images/blog/generative-recommenders-hstu/hstu-table01-sequential-transduction-tasks.webp)

在此基础上，召回与精排收束到同一个自回归主干中。**召回**是在未指定候选池时，预测下一个最可能产生正向交互的内容分布：

$$
p\left(\Phi_{i+1}\mid \Phi_0,a_0,\Phi_1,a_1,\ldots,\Phi_i,a_i\right)
$$

训练时监督掩码 $m_i$ 仅在 $a_i$ 为正向动作时置 `1`；负反馈样本的 $m_i=0$，不作为生成目标，但仍保留在上下文里供后续判断避开同类内容。

**目标感知精排**则是上游已送来待评估候选 $\Phi_{i+1}$。模型把候选 $\Phi_{i+1}$ 放到序列末尾，让它穿过全部深层自注意力与历史上的每个 $\Phi_k, a_k$ 交互后，再在顶部预测多任务动作分布：

$$
p\left(a_{i+1}\mid \Phi_0,a_0,\Phi_1,a_1,\ldots,\Phi_i,a_i,\Phi_{i+1}\right)
$$

相比只做小词表下一物品预测的传统序列模型，这种双流交错加末端候选注入把召回与多目标精排纳入了同一套结构中。下面两张附录对照表分别梳理了 GR 与现有序列精排、生成式序列建模工作的区别：

![Table 10: sequential recommender 与 GR 相关工作对比](/images/blog/generative-recommenders-hstu/hstu-table10-related-work-ranking.webp)

在生成建模视角下，GR 同时保留了非平稳多动作上下文与目标条件预测，避免退化为仅支持静态词表的物品 ID 分类：

![Table 11: 对内容与动作序列的生成建模](/images/blog/generative-recommenders-hstu/hstu-table11-generative-modeling.webp)

## HSTU 编码器：逐点门控与时空偏置

直接用基于 FlashAttention-2 的标准 Transformer 去跑流式长序列，速度和精度都不理想。论文为此设计了 **HSTU（Hierarchical Sequential Transduction Unit）**。

![Fig. 3: DLRM 与 GR/HSTU 的关键组件](/images/blog/generative-recommenders-hstu/hstu-fig03-model-components.webp)

单层 HSTU 的前向计算由三步构成。给定输入 $X \in \mathbb{R}^{n\times d}$，先经单次线性投影 $f_1$ 与非线性激活 $\phi_1$（SiLU），一次性切分出门控分支 $U(X)$、值 $V(X)$、查询 $Q(X)$ 和键 $K(X)$：

$$
U(X),\, V(X),\, Q(X),\, K(X) = \mathrm{Split}\!\left(\phi_1(f_1(X))\right)
$$

随后计算点积注意力，加入刻画相对位置差与相对时间差的偏置矩阵 $r_{ab}^{p,t}$，**不使用 Softmax**，直接过逐点激活函数 $\phi_2$ 得到注意力权重：

$$
A(X) = \phi_2\!\left(Q(X)K(X)^\top + r_{ab}^{p,t}\right)
$$

最后对聚合结果做归一化，与门控分支 $U(X)$ 做逐元素乘积，再经线性层 $f_2$ 投影输出，**不再串联独立的 FFN 子层**：

$$
Y(X) = f_2\!\left(\mathrm{Norm}\!\left(A(X)V(X)\right) \odot U(X)\right)
$$

这三处改动对应了推荐数据的三个物理特性。首先是移除 Softmax 的行归一化。设想候选广告是一双篮球鞋：用户甲过去一周看了 50 条篮球视频，用户乙历史上只有 1 条误触的篮球视频。标准 Softmax 强制所有位置权重之和为 `1`，甲的 50 条记录各自摊到 `0.02`、总和为 `1.0`，乙的 1 条记录独自拿到 `1.0`——**历史交互总频次与偏好强度被归一化抹平了**。改用逐点激活 $\phi_2$ 并按序列长度缩放后，50 次匹配可以线性累加出远高于 1 次匹配的响应幅值；硬件上也省去了长序列下耗时的逐行求最大值与指数归约同步。

其次是加入相对时空偏置 $r_{ab}^{p,t}$。文本中相隔 5 个词的句法关系不随年代改变，但行为序列里往前数第 5 次点击发生在 3 分钟前还是 3 个月前，意图相关性完全不同。将成对时间戳差值 $|t_b - t_a|$ 做对数分桶并与相对位置偏移 $b - a$ 相加，模型得以直接在注意力打分阶段感知兴趣衰减。

最后是用门控乘积 $\odot U(X)$ 替代独立 FFN。标准 Transformer 的两层 $4d$ 宽 FFN 占据了大部分算力和显存带宽；HSTU 将全局上下文聚合表征 $\mathrm{Norm}(A(X)V(X))$ 与局部投影分支 $U(X)$ 逐元素相乘，在算子内部原生完成类似 DCN 的二阶特征交叉，结构更加紧凑。

### 结构消融与算子吞吐

为检验上述改动各自的作用，作者先在模拟分布漂移和幂律类别的合成单遍流式数据上做了拆解：

![Table 2: synthetic one-pass streaming setting 结果](/images/blog/generative-recommenders-hstu/hstu-table02-synthetic-streaming.webp)

接着又在 MovieLens 和 Amazon Books 公开数据集上复现了同一组对照：

![Table 5: HSTU、HSTU ablation 与 Transformers 对比](/images/blog/generative-recommenders-hstu/hstu-table05-hstu-ablation.webp)

两张表指向同一结论：从完整 `HSTU` 中移除相对时空偏置变为 `HSTU (-rabp,t)`，HR 与 NDCG 出现第一波下滑；在此基础上仅仅把逐点激活 $\phi_2$ 换回 `Softmax`，指标在流式合成数据和长尾稀疏的 Amazon Books 上进一步大幅跌落，几乎退化到普通 `Transformer` 水平。保留历史交互幅值信息，是 HSTU 精度胜出的关键来源。

在编码器算子速度对比上，当序列长度推升至 `8192` 时，HSTU 在取得更低离线归一化熵 NE 的同时，训练与推理速度比 FlashAttention-2 Transformer 快 **`5.3x`～`15.2x`**：

![Fig. 5: HSTU vs FlashAttention2 Transformer 的 encoder-level efficiency](/images/blog/generative-recommenders-hstu/hstu-fig05-encoder-efficiency.webp)

这一提速来自三项工程叠加：省去独立 FFN 子层、取消 Softmax 行归约，以及底层使用 Jagged Tensor 消除变长序列的零填充浪费。

## 长序列稀疏训练与缓存推理

### Stochastic Length 抽稀

把序列拉长到 `2048` 甚至 `8192` 后，训练期每步都跑全长自注意力开销过大；但如果只截断最近 200 条行为训练，线上推理遇到长跨度历史又会出现外推退化。

**Stochastic Length（SL）** 利用了用户行为在时间上的高冗余性：三个月数千条记录里往往反复出现同质兴趣。给定最大长度 $N$ 和原始长度 $n_i$，SL 通过超参数 $\alpha \in (0, 2]$ 按幂律分布随机抽取长度 $L_c \le n_i$ 的子序列参与训练。$\alpha = 2.0$ 表示保持全长；调小至 `1.6` 或 `1.2` 时，绝大多数训练步只计算紧凑子序列，仅以长尾概率保留全长。

![Table 3: Stochastic Length 对序列稀疏性的影响](/images/blog/generative-recommenders-hstu/hstu-table03-sl-sparsity-main.webp)

在 `4096` 或 `8192` 长度下取 $\alpha = 1.6$，注意力计算稀疏度达到 **`70%`～`88%`**。对应的离线归一化熵变化如下：

![Fig. 4: Stochastic Length 对指标的影响](/images/blog/generative-recommenders-hstu/hstu-fig04-stochastic-length-metrics.webp)

省下超过 80% 计算量的同时，模型离线 NE 几乎没有损失，在适度抽稀区间甚至因滤除短期噪声而略优于全长训练；只有当 $\alpha$ 过小、丢弃超过 95% 信息时精度才明显下滑。而在具体挑选保留哪些子序列事件时，按特征重要性加权采样明显优于纯随机丢弃和贪心截断：

![Table 13: Stochastic Length 中 subsequence selection 方法对比](/images/blog/generative-recommenders-hstu/hstu-table13-subsequence-selection.webp)

将时间窗口拉长到工业常见的 60 天和 90 天历史后，用户行为的长尾效应让 SL 跳过的计算比例进一步扩大；到 90 天窗口、$N = 8192$ 时，可稳定削减 `84%`～`96%` 的注意力计算量：

![Table 14: 60 天用户历史下 Stochastic Length 对稀疏性的影响](/images/blog/generative-recommenders-hstu/hstu-table14-sl-sparsity-60d.webp)

![Table 15: 90 天用户历史下 Stochastic Length 对稀疏性的影响](/images/blog/generative-recommenders-hstu/hstu-table15-sl-sparsity-90d.webp)

相比大语言模型常用的“短序列训练 + 推理期位置编码长度外推”（如零样本外推或插值微调），SL 在推荐精排上的表现稳定领先。如果只截取最近 1000 步训练，模型始终只接触几天内的密集交互，从未见过跨月度的时间差分布，导致 $r_{ab}^{p,t}$ 中对应大时间跨度的分桶几乎得不到更新；SL 直接在完整多月历史中抽稀采样，压缩序列长度的同时保留了真实的长跨度时间分布：

![Table 16: Stochastic Length 与 sequence length extrapolation 方法对比](/images/blog/generative-recommenders-hstu/hstu-table16-sl-vs-length-extrapolation.webp)

![Fig. 10: Stochastic Length 对 ranking metrics 的影响](/images/blog/generative-recommenders-hstu/hstu-fig10-sl-ranking-metrics.webp)

### M-FALCON 缓存微批次推理

目标感知精排需要给召回层送来的 $m$ 个候选物品 $\Phi'_0, \ldots, \Phi'_{m-1}$ 逐一打分。若对每个候选单独拼在长度为 $n$ 的历史末尾跑一遍 HSTU，复杂度高达 $O(m \cdot n^2)$，在 $n = 4096, m = 1000$ 的线上规模下完全不可行。

M-FALCON 通过掩码合批、微批次切分与编码器前缀缓存，把复杂度降到 **$O(n^2 + m \cdot n)$**。

![Fig. 11: M-FALCON 训练与推理示意](/images/blog/generative-recommenders-hstu/hstu-fig11-mfalcon-illustration.webp)

首先，将多个候选 $\Phi'_0, \ldots, \Phi'_{b_m-1}$ 并排追加在共享历史末尾做合批推理。为了防止候选之间互相可见造成信息串扰或分数随排列顺序变化，M-FALCON 构造了图 11 右下角的特殊注意力掩码：左侧对应前 $n$ 个用户历史位置全部放行，右侧对应 $b_m$ 个候选的区域**仅保留主对角线为 1，其余置 0**。每个候选只能看到完整用户历史和自己。

![Algorithm 1: M-FALCON pseudocode](/images/blog/generative-recommenders-hstu/hstu-algorithm01-mfalcon.webp)

当单次请求的候选数 $m$ 达到上千时，一次拼接全部候选会拉爆显存与尾延迟，算法将 $m$ 个候选切分为 $\lceil m / b_m \rceil$ 个大小为 $b_m$ 的微批次依次打分。同时，前 $n$ 个用户历史位置满足因果性、看不见末尾候选，因此所有微批次里各层 HSTU 对历史前缀算出的键值和输出完全一致。M-FALCON 仅在首个微批次（或请求预热期）对用户历史执行一次编码并固化缓存，后续微批次只需计算新增 $b_m$ 个候选的查询并与历史缓存做轻量注意力；若同一用户短时间连续刷新，这份编码器缓存还能跨请求复用。

从下图的候选打分吞吐测试可以看到，虽然生成式模型的单序列理论计算量是传统 DLRM 的 **285 倍**，在候选数 $m$ 增大时，配合 M-FALCON 的单卡 QPS 却追平并在部分区间反超了 1x FLOPs 的 DLRM：

![Fig. 6: 不同候选评分设置下的 inference throughput](/images/blog/generative-recommenders-hstu/hstu-fig06-inference-throughput-main.webp)

端到端服务吞吐测试呈现出一致走势。传统 DLRM 虽然单次算量小，但顶层混杂大量用户与候选的耦合特征，面对 $m$ 个候选时大量计算必须重复执行 $m$ 遍，且碎片化访存使 GPU 利用率偏低；M-FALCON 把重头历史编码锁定在 $O(1)$ 次，将随 $m$ 增长的打分转化为规整的稠密矩阵乘：

![Fig. 12: GR w/ M-FALCON 与 DLRM 的端到端吞吐](/images/blog/generative-recommenders-hstu/hstu-fig12-end-to-end-throughput.webp)

调整微批次大小 $b_m$ 的吞吐伸缩曲线如下，适当增大 $b_m$ 能进一步吃满并行算力，同时将显存峰值控制在可控范围内：

![Fig. 13: M-FALCON microbatch throughput scaling](/images/blog/generative-recommenders-hstu/hstu-fig13-mfalcon-throughput-scaling.webp)

## 源码剖析：Jagged 张量与缓存

官方仓库 [`meta-recsys/generative-recommenders`](https://github.com/meta-recsys/generative-recommenders) 的训练主链路如下：

```text
main.py (解析 .gin 配置并 mp.spawn 拉起多卡 DDP)
  -> generative_recommenders/research/trainer/train.py: train_fn()
       -> get_reco_dataset() & movielens_seq_features_from_row()  # 组装 SequentialFeatures
       -> LocalEmbeddingModule() & LearnablePositionalEmbeddingInputFeaturesPreprocessor()
       -> get_sequential_encoder(main_module="HSTU")              # 构建 HSTUJagged 主干
       -> SampledSoftmaxLoss()                                    # 负采样自回归损失
       -> get_top_k_module("MIPSBruteForceTopK")                  # 暴力最大内积评估检索
```

在 [`generative_recommenders/research/modeling/sequential/features.py`](https://github.com/meta-recsys/generative-recommenders/blob/main/generative_recommenders/research/modeling/sequential/features.py) 中，全仓库的数据契约收束为四元组 `SequentialFeatures`：

```python
class SequentialFeatures(NamedTuple):
    past_lengths: torch.Tensor                  # [B]，每个用户的真实有效历史长度
    past_ids: torch.Tensor                      # [B, N]，历史交互物品 ID 序列
    past_embeddings: Optional[torch.Tensor]     # [B, N, D]，转换后的稠密表征序列
    past_payloads: Dict[str, torch.Tensor]      # 挂载 timestamps（时间戳）与 ratings（动作/评分）
```

`past_lengths` 用于在进入编码器前将二维填充张量压平为一维紧凑的 **Jagged Tensor**，跳过所有零填充计算；`past_payloads` 将时间戳 `timestamps` 和动作/评分 `ratings` 透传给预处理器与偏置模块。在 [`configs/ml-1m/hstu-sampled-softmax-n128-large-final.gin`](https://github.com/meta-recsys/generative-recommenders/blob/main/configs/ml-1m/hstu-sampled-softmax-n128-large-final.gin) 里可以看到 ML-1M 上 `HSTU-large` 的完整配置：`max_sequence_length = 200`，`local_batch_size = 128`，`item_embedding_dim = 50`，堆叠 `num_blocks = 8` 层，`num_heads = 2`、`dqk = 25, dv = 25`，使用 `num_negatives = 128` 的 `SampledSoftmaxLoss`。

核心模块集中在 [`generative_recommenders/research/modeling/sequential/hstu.py`](https://github.com/meta-recsys/generative-recommenders/blob/main/generative_recommenders/research/modeling/sequential/hstu.py) 的三个组件中。

对数时间分桶由 `RelativeBucketedTimeAndPositionBasedBias` 实现。跨月度的秒级时间差高达数千万秒，无法直接建表；代码先将成对时间差裁剪到正值并除以基础单位（如 60 秒），再取自然对数除以 $\log(\text{bucket\_divisor})$ 向下取整，映射进默认 128 个桶内。近几分钟保持细粒度分辨率，数月前的远期历史则合并进大桶，再与相对位置偏置 `RelativePositionalBias` 相加注入注意力矩阵。

单层计算由 `SequentialTransductionUnitJagged` 承担。输入摒弃 `[B, N, D]` 稠密填充张量，改用 `[sum(past_lengths), D]` 配合偏移数组 `x_offsets` 的二维 Jagged 表示。代码先做 LayerNorm 并用单层线性投影 `self._uvqk` 一次性算出 `u, v, q, k`，经 `F.silu` 切分；随后在 `_hstu_attention_maybe_from_cache()` 中计算 `QK^T + rel_attn_bias` 并套一层 `F.silu(qk_attn) / n`（替代 Softmax 的逐点激活），乘以 `v` 后通过 `torch.ops.fbgemm.dense_to_jagged` 还原为紧凑张量，最后执行门控输出与残差连接：

```python
# Norm(A(X)V(X)) 与门控分支 u 做逐元素乘积，再经线性层 _o 投出并加上残差连接
return self._o(
    F.dropout(
        self._norm_attn_output(attn_output) * u,
        p=self._dropout_ratio,
        training=self.training,
    )
) + x
```

为支撑 M-FALCON 增量推理，文件顶部显式定义了四元组缓存类型：

```python
HSTUCacheState = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

它保存每层历史前缀算出的 `(v, padded_q, padded_k, output)`。启用缓存时，`_hstu_attention_maybe_from_cache()` 仅对新增候选计算差量查询与键值，拼接到缓存的 `padded_k` 和 `v` 后做注意力。仓库还在 `generative_recommenders/ops/triton` 与 `ops/cpp/hstu_attention` 下提供了融合算子，将分桶偏置与不规则张量矩阵乘合并进单个 GPU Kernel。

## 公开基准、渐进上线与万亿参数扩展

### 公开数据集结果与负采样协议说明

在 MovieLens-1M、MovieLens-20M 和 Amazon Books 三个公开基准上，标准 `HSTU` 与扩容版 `HSTU-large` 在所有 HR 与 NDCG 指标上均领先相同采样 Softmax 管线下的 SASRec。在长尾物品密集的 Amazon Books 上，`HSTU-large` 将 NDCG@10 相对 SASRec 提高 **`65.8%`**，HR@10 提高 `+56.7%`。

![Table 4: 公开数据集多轮 full-shuffle 设置结果](/images/blog/generative-recommenders-hstu/hstu-table04-public-datasets.webp)

查看附录中与更早基线的补充对照时，需要注意一处实验协议细节：仓库 README 注明表中 GRU4Rec 与 BERT4Rec 的结果引用自原论文的全词表负样本训练，而 SASRec 与 HSTU 采用每个正样本配 128 或 512 个采样负例。即便在采样负例条件下，HSTU 仍高于全量负例基线：

![Table 12: traditional sequential recommender 设置下补充比较](/images/blog/generative-recommenders-hstu/hstu-table12-traditional-sequential-results.webp)

### 工业召回与精排的渐进式验证

在日活十亿级的流式生产环境中，论文按三步渐进方式完成了召回与精排的切换验证：先以 `GR (interactions only)` 去掉全部手工统计与交叉特征，仅喂纯“内容 + 动作”交互序列，验证离线指标即可反超满配手工特征的 DLRM；再以 `GR (new source)` 作为新增通道并入现网，与旧 DLRM 共存；最后以 `GR (replace source)` 接管主链路并融入上下文特征。

![Table 6: retrieval model offline/online 对比](/images/blog/generative-recommenders-hstu/hstu-table06-retrieval-offline-online.webp)

召回侧最终在线上 A/B 测试中带来 `+4.7%`～`+6.9%` 的核心指标提升。精排侧的 `GR (new source)` 阶段已先取得 `+6.2%` 的线上收益，全面替换主链路后达到 **`+12.4%`** 提升：

![Table 7: ranking model offline/online 对比](/images/blog/generative-recommenders-hstu/hstu-table07-ranking-offline-online.webp)

### 万亿参数的幂律扩展曲线

将序列长度推升至 `8192`、加深加宽 HSTU 主干并把总参数量扩展到 **`1.5 trillion`** 后，生成式推荐与传统 DLRM 在算力伸缩上的走势彻底分叉：

![Fig. 7: DLRM 与 GR 在大规模工业设置下的 scaling behavior](/images/blog/generative-recommenders-hstu/hstu-fig07-industrial-scaling.webp)

横轴算力跨越三个数量级时，传统 DLRM（蓝线）很快趋平，追加算力不再压低归一化熵 NE；而生成式推荐 GR（红线与绿线）在对数坐标上保持近似线性的幂律下降，尚未出现明显饱和。

## 路线定位与落地门槛

放回工业推荐的长序列与多任务演进版图中，HSTU 与另外两条代表性路线的取舍各有侧重。面对数万步终身历史，阿里 [SIM](/blog/sim-search-based-user-interest-model-ctr-paper-reading/) 选择留在 DLRM 框架内“**先检索降维、再局部注意**”——用 22TB 分布式行为树将 54000 条行为粗筛至 100 条再跑轻量注意力；Meta HSTU 则重写了整个范式，用统一交错序列、Jagged 算子、Stochastic Length 与 M-FALCON 直接在 8192 长度上堆叠深层自注意力。近年来工业界也在将两者合流：先做 SIM 式的超长历史快搜，再把筛选出的千级上下文送入 HSTU 式主干做深层转导。另一方面，当网络容量与训练步幅持续拉高时，流式分布漂移带来的失稳风险也会放大，[Clippy](/blog/clippy-multitask-ranking-training-stability-paper-reading/) 提供的优化器层逐坐标步长护栏，与 HSTU 架构层移除 Softmax、加入 LayerNorm 与门控的做法处于不同层级，可以协同配合。

对于维护存量 DLRM 系统的团队，引入 GR/HSTU 需要跨越三道门槛：
- **序列日志契约重建**：必须把曝光未点击、完播时长、互动与负反馈连同精确时间戳按时间轴统一入流，并严格按曝光时刻截断以防特征穿越。
- **分阶段替换风险控制**：更务实的路径是先用 HSTU 替换离线序列编码子模块，再以 `GR (new source)` 作为增量打分通道挂入现网，而非一次性下线存量手工特征。
- **底层算子与推理缓存投入**：若不配套 Jagged Tensor 融合算子（Triton/CUDA）以及 M-FALCON 前缀缓存与微批次调度，深层序列模型在线上精排很容易被延迟和 GPU 成本卡死。

如果不跨过这三道系统门槛，单把 HSTU 模块插进现有精排里通常跑不出论文里的扩展曲线；反过来，一旦数据契约、稀疏算子和缓存推理配套到位，推荐系统才真正开始吃上算力增长的红利。

## 参考资料

- Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, Yinghai Lu, Yu Shi, [Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152), ICML 2024（[PMLR Vol. 235](https://proceedings.mlr.press/v235/zhai24a.html)）.
- 官方开源仓库：[meta-recsys/generative-recommenders](https://github.com/meta-recsys/generative-recommenders).
- 相关核心文献：[SASRec (ICDM 2018)](https://arxiv.org/abs/1808.09781)、[BERT4Rec (CIKM 2019)](https://arxiv.org/abs/1904.06690)、[DLRM (2019)](https://arxiv.org/abs/1906.00091)、[YouTube DNN (RecSys 2016)](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)、[FlashAttention-2 (2023)](https://arxiv.org/abs/2307.08691).
