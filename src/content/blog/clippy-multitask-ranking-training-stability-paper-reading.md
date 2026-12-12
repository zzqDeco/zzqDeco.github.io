---
title: "Clippy 论文精读：多任务推荐排序模型的训练稳定性、损失发散与自适应更新裁剪"
description: "精读 KDD 2023 Clippy 如何分析 YouTube 多任务排序模型训练不稳定问题，并用 Adagrad 更新裁剪提升大规模推荐模型稳定性"
pubDate: "2026-06-29T11:13:49+08:00"
updatedDate: "2026-06-29T11:13:49+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Recommendation System"
  - "Optimization"
  - "Multitask Learning"
  - "Ranking"
  - "YouTube"
draft: false
---

工业级推荐精排模型在扩容或提速时，常会遇到一种突然的训练失稳：加入 DCN-v2 等显式交叉层、拓宽共享隐藏层，或调高学习率后，任务平稳运行数十万步，训练 Loss 却可能在某一时刻急剧飙升，主任务 AUC 跌至 `0.5` 并永久停滞。即便配上常规梯度裁剪（Gradient Clipping, GC）或自适应梯度裁剪（Adaptive Gradient Clipping, AGC），在基于 Adagrad 训练的排序模型上依然经常拦不住崩盘。

问题出在两处错位。Adagrad 实际作用在参数上的位移，是经历史梯度平方累加器缩放并乘以学习率后的预条件更新量 $\eta_t g_t G_t^{-1/2}$，而不是原始梯度 $g_t$；同时，精排模型常见的 4096 维宽隐藏层包含上千万个参数，少数坐标上的极端跳变会被整层的 $L_2$ 范数大幅摊薄，使常规裁剪响应过弱。

Google 与 YouTube 团队在 KDD 2023 发表的 [Improving Training Stability for Multitask Ranking Models in Recommender Systems](https://dl.acm.org/doi/10.1145/3580305.3599846) 及其 [arXiv 预印本](https://arxiv.org/abs/2302.09178) 和 [TFRS 官方实现](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/experimental/optimizers/clippy_adagrad.py) 提出了 Clippy。它直接对每个坐标的实际更新步长施加“相对参数幅值 + 绝对下界”约束，并取全层最严格的比例系数统一缩放该层更新，让复杂多任务模型得以稳定使用更高学习率。

## 多任务精排的失稳机理

### 微发散与完全发散

当局部损失曲面异常陡峭，而优化器的有效步长超过收敛边界时，参数会一步跳出稳定盆地，引发损失发散（Loss Divergence）。按冲击后能否自愈，论文将其区分为**微发散与完全发散**两类。

![Fig. 1: Loss divergence examples](/images/blog/clippy-multitask-ranking-stability/clippy-fig1-loss-divergence.webp)

上图中，蓝色曲线 `model-a` 在训练约三分之一处出现微发散：Loss 瞬间拉出尖刺，AUC 同步下挫，但参数尚未彻底落入不可逆死区，后续正常 batch 很快将其拉回原轨迹，最终精度基本不受影响。红色曲线 `model-b` 在约 60% 进度处触发完全发散：Loss 持续停留在高位，二分类 AUC 跌至 `0.5` 附近不再回升。网络内部已发生大面积神经元失活，继续训练也无法恢复。

在实际迭代里，完全发散带来三类现实麻烦：受随机种子、异步数据流与并行调度影响，崩盘偶发性强，难以精准复现故障 batch；高频跑评估集拖慢吞吐，低频评估又容易错过早期尖刺；开训前缺乏先验指标预判新结构是否会在几十万步后失稳，往往只能跨容量、跨学习率、多种子做网格压测。

### 共享结构与流式训练的稳定边界

在 YouTube 经典的两阶段架构里，多任务精排模型的发散频率远高于召回模型。召回阶段受限于近似最近邻检索的解耦约束，双塔特征与网络结构相对克制；精排只需评估数百个候选视频，因此汇聚了大量稀疏交叉特征、细粒度统计量、高阶显式交叉层以及数千维宽 MLP。

![Fig. 2: Multitask ranking model](/images/blog/clippy-multitask-ranking-stability/clippy-fig2-multitask-ranking-model.webp)

与此同时，精排必须联合优化点击、完播、点赞等分类目标，观看时长等回归目标以及各类负反馈目标。在典型的共享底层（Shared-Bottom）拓扑中，设底层共享参数为 $\theta_s$，第 $k$ 个任务塔参数为 $\theta_k$，总损失与共享层梯度分别为：

$$
L(\theta_s,\theta_1,\ldots,\theta_K) = \sum_{k=1}^{K} \omega_k L_k(\theta_s,\theta_k), \qquad
\nabla_{\theta_s} L = \sum_{k=1}^{K} \omega_k \nabla_{\theta_s} L_k
$$

平时共享底层能让稀疏任务借用主任务表征；一旦某个回归或稀疏任务在单个 batch 上遭遇离群样本并爆出异常梯度，冲击会直接写入 $\theta_s$，下一步前向传播即把受损表征扩散到所有 $K$ 个任务塔，形成跨任务连锁崩溃。

从二阶近似看，步长为 $\eta$ 的梯度下降 $w_{t+1} = w_t - \eta \nabla L(w_t)$ 若想收敛，必须满足稳定边界条件（Edge of Stability）：

$$
\frac{2}{\eta} > \alpha^\ast \quad \Longleftrightarrow \quad \eta < \frac{2}{\alpha^\ast}
$$

其中 $\alpha^\ast$ 是局部海森矩阵的最大特征值，刻画最陡峭方向的曲率。

![Fig. 3: Edge of stability in a quadratic model](/images/blog/clippy-multitask-ranking-stability/clippy-fig3-edge-of-stability.webp)

上图以最大特征值 $\alpha_1 = 20$ 的二维二次曲面演示了这条边界：理论上限为 $2/\alpha_1 = 0.10$。步长取 `0.09` 时，迭代点虽在峡谷两侧往返，振幅仍逐步收敛；步长略增至 `0.11`，仅超界 10%，反弹误差便在几步内指数级发散。

静态离线数据集只需把初始学习率压到边界以下即可保持平稳，但工业流式训练（Sequential Training）中，有三股因素会持续把局部曲率 $\alpha^\ast$ 推高：热点事件、节假日流量切换或上游候选变更引起的分布漂移；扩容网络宽度与叠加 DCN 乘积交叉层带来的高曲率；以及工程团队为了提速而采用的大 Batch 与高学习率。当峡谷变窄与步幅放大同时发生，跨越 $2/\alpha^\ast$ 就成了高频事件。

## 传统裁剪为何拦不住 Adagrad 崩盘

### 原始梯度与实际更新步长的错位

面对幂律分布的稀疏 ID 特征，工业推荐排序主力优化器通常是 Adagrad。在时间步 $t$，记某层梯度为 $g_t$，Adagrad 逐坐标累加梯度平方和 $G_t$，并据此计算预条件方向 $r_t$ 与参数更新：

$$
G_t = G_{t-1} + g_t^2, \qquad r_t = g_t \cdot G_t^{-1/2}, \qquad w_{t+1} = w_t - \eta_t r_t
$$

真正改变参数的位移是经过累加器缩放并乘上学习率的**实际更新步长** $\Delta w_t = \eta_t r_t$。现有三类常见裁剪或重标定手段，在这里都留有盲区。

标准梯度裁剪 GC 仅监控原始梯度的层级二范数 $\lVert g_t\rVert_2$，超过固定阈值 $\lambda$ 时按 $\lambda / \lVert g_t\rVert_2$ 缩减。不同网络层的梯度量级差异很大，统一阈值很难调，而且它完全看不到 Adagrad 的累加器 $G_t$。

自适应梯度裁剪 AGC 改用梯度范数与权重范数的比值，令缩放系数为 $\min\{\lambda \lVert w_t\rVert_2 / \lVert g_t\rVert_2, 1\}$，缓解了跨层调参难题，但盯住的仍是原始梯度 $g_t$。某个长期罕见激活的坐标累加器 $G_{t,i}$ 极小，哪怕某一轮只收到一个中等大小的梯度 $g_{t,i}$，AGC 判定比值正常而不予干预，除以极小的 $G_{t,i}^{1/2}$ 后，预条件步长 $r_{t,i}$ 仍会失控。

LAMB 则转向监控预条件方向 $r_t$，用 $\lVert w_t\rVert_2 / \lVert r_t\rVert_2$ 重标定步长。但它强行抹掉了更新量本身的幅值信息：训练早期参数范数 $\lVert w_t\rVert_2$ 较小时会过度压低步长，结果模型虽然不发散，收敛速度和最终精度却明显受损。

### `step-b` 窗口与宽层二范数稀释

为了看清发散究竟在几步之内如何演进，作者记录了一次完整崩盘过程中的三个时刻：健康期 `step-a`、失稳起跳窗口 `step-b` 与彻底坍塌的 `step-c`。

![Fig. 4: Training dynamics and clipping factors](/images/blog/clippy-multitask-ranking-stability/clippy-fig4-training-dynamics.webp)

在 `step-b` 时，训练 Loss 刚有抬头迹象，AUC 仅微弱下滑，但顶层共享隐藏层的梯度与更新量已爆出尖刺。紧接着到达 `step-c`，Loss 发散、AUC 跌至 `0.5`，而该层的梯度范数反而骤降至接近 0——`step-b` 迈出的失控大步已把大量神经元推进 ReLU 负半轴死区，前向输出归零，反向梯度随之消失。**唯一能挽救训练的时机，是在 `step-b` 异常更新刚冒头时立刻将其压住。**

但从图 4b 底部两行可以看到，在关键的 `step-b` 时刻，GC 和 AGC 给出的缩放系数都在 `0.1`～`0.5` 之间，只略微削减了步长；只有 Clippy 在同一瞬间给出了 `0.001` 量级的强力抑制，力度相差两个数量级。

这种迟钝来自二范数在宽层中的稀释效应。一个 $4096 \times 4096$ 的隐藏层拥有 $16{,}777{,}216$ 个参数坐标。假设其中 100 个与稀疏交叉特征相连的坐标因数据漂移，预条件步长暴涨 500 倍，其余上千万个坐标保持平稳；整层做平方和开根号后，$L_2$ 范数只温和上涨不到两倍。GC 和 AGC 误判为波动可控，放任这 100 个坐标撞穿稳定边界。

![Fig. 8: Statistics from other layers](/images/blog/clippy-multitask-ranking-stability/clippy-fig8-other-layer-stats.webp)

在其余网络层的同期监测中，这一现象更为直接。上图中间列的二分类任务头在 `step-b` 时，全局梯度 $L_2$ 范数几乎没有波澜，GC 与 AGC 的裁剪系数维持在 `1.0` 未触发任何保护；Clippy 凭逐坐标核查捕捉到了少数坐标的预条件步长跳变，将缩放系数压到 `0.1` 以下。

## Clippy 算法与统一预条件视角

### 逐坐标上界与层级统一缩放

既然问题源于预条件步长失控和 $L_2$ 稀释，Clippy 的做法是把裁剪直接做在预条件步长上：逐坐标检查实际位移 $\eta_t |r_{t,i}|$，取全层最严苛的缩放系数统一作用于该层更新。

![Algorithm 1: Adagrad with Clippy](/images/blog/clippy-multitask-ranking-stability/clippy-algorithm1-adagrad-with-clippy.webp)

在每一步迭代 $t$，Clippy 先按标准 Adagrad 算出梯度 $g_t$、更新累加器 $G_t = G_{t-1} + g_t^2$ 与预条件方向 $r_t = g_t \cdot G_t^{-1/2}$，再计算层级标量裁剪系数 $\sigma_t \in (0, 1]$ 并更新参数 $w_{t+1} = w_t - \eta_t \sigma_t r_t$：

$$
\sigma_t = \min\left\{ 1,\, \min_{i}\left( \frac{\lambda_{\mathrm{rel}}|w_{t,i}|+\lambda_{\mathrm{abs}}}{\eta_t |r_{t,i}|} \right) \right\}
$$

展开内层最小值，它等价于要求该层每一个坐标 $i$ 的实际位移都满足安全上界：

$$
\eta_t \sigma_t |r_{t,i}| \le \lambda_{\mathrm{rel}}|w_{t,i}| + \lambda_{\mathrm{abs}}, \qquad \forall i \in \{1, \ldots, \dim(w_t)\}
$$

这里有三个决定算法行为的细节。第一，**为何取全层最小标量 $\sigma_t$ 统一缩放，而不做逐元素独立截断？** 若只截断越界的少数坐标而放任同层其余坐标不变，整层更新向量 $r_t$ 的方向会被扭曲，拖慢甚至破坏收敛；用满足所有坐标约束的最小标量 $\sigma_t$ 缩放整层，既具备 $L_\infty$ 级别的峰值敏感度——哪怕单个坐标越界也能即时拉住全层，又完整保留了 Adagrad 预条件方向。

第二，分子上的双阈值 $\lambda_{\mathrm{rel}}|w_{t,i}| + \lambda_{\mathrm{abs}}$ 解决了零初始化死锁，论文经验值通常取 $\lambda_{\mathrm{rel}} = 0.5$ 或 `0.1`、$\lambda_{\mathrm{abs}} = 10^{-2}$。偏置项通常初始化为 `0`，许多权重也落在 `0` 附近；若只保留相对项 $\lambda_{\mathrm{rel}}|w_{t,i}|$，零值参数的上界恒为 `0`，第一步就会被冻结。引入 $\lambda_{\mathrm{abs}}$ 后，训练初期由绝对下界主导，表现接近定值裁剪，确保零值与小权重正常启动；中后期权重长成，相对项自然接管，允许大权重按比例迈出更大步幅。

第三，分母显式纳入了当前学习率 $\eta_t$。GC 与 AGC 的缩放比与外部学习率无关，把学习率翻倍后，即便触发同等裁剪，参数实际位移仍会翻倍；Clippy 将 $\eta_t$ 放进分母后，当开启 `2x` 学习率或处于 Warmup 阶段导致部分步的 $\eta_t |r_{t,i}|$ 越界时，$\sigma_t$ 会自动按比例收紧，抵消过高学习率带来的瞬时冲击。

### 四类方法的统一预条件对比

将这四类方案统一写进预条件更新框架 $w_{t+1} = w_t - (\eta_t \sigma_t) r_t$，各自监控对象与局限如下：

| 优化稳定性方法 | 统一框架下的缩放因子 $\sigma_t$ | 监控对象与范数 | 工业精排场景下的表现特征 |
| --- | --- | --- | --- |
| **GC** | $\min\left\{1,\, \frac{\lambda}{\lVert g_t\rVert_2}\right\}$ | 原始梯度 $g_t$，层级 $L_2$ | 忽略参数尺度、学习率与累加器缩放，跨层阈值难调 |
| **AGC** | $\min\left\{1,\, \frac{\lambda \lVert w_t\rVert_2}{\lVert g_t\rVert_2}\right\}$ | 梯度参数比，层级 $L_2$ | 仍只看原始梯度，大宽层 $L_2$ 范数严重稀释局部尖峰 |
| **LAMB** | $\frac{\lVert w_t\rVert_2}{\lVert r_t\rVert_2}$（或带截断） | 预条件方向 $r_t$，层级 $L_2$ | 覆盖了更新幅值信息，初期步长过于保守，拖累收敛精度 |
| **Clippy** | $\min\left\{1,\, \min_i \frac{\lambda_{\mathrm{rel}}\lvert w_{t,i}\rvert+\lambda_{\mathrm{abs}}}{\eta_t \lvert r_{t,i}\rvert}\right\}$ | 实际位移 $\eta_t r_t$，逐坐标 $L_\infty$ | 直接约束每坐标真实位移，对单点尖峰敏感且保持更新方向 |

## TFRS 源码中的三处工程改造

在 TensorFlow Recommenders 的 [`clippy_adagrad.py`](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/experimental/optimizers/clippy_adagrad.py) 中，生产级优化器 `ClippyAdagrad` 相比论文伪代码补充了三处针对流式训练与稀疏张量的改造。

核心边界计算被抽成独立函数 `shrink_by_references()`：给定待裁剪的实际更新张量 `tensor`（`delta = lr * grad * precondition`）、一组参考张量 `references`、对应相对系数 `relative_factors` 与绝对下界 `absolute_factor`，求解全张量统一的缩放因子：

```python
def shrink_by_references(
    tensor: tf.Tensor,
    references: Sequence[tf.Tensor],
    relative_factors: Sequence[float],
    absolute_factor: float,
) -> Tuple[tf.Tensor, tf.Tensor]:
  # 计算每个坐标允许的最大更新量：sum_j (|ref_j| * factor_j) + absolute_factor
  max_delta = tf.reduce_sum(
      [
          tf.math.abs(reference) * relative_factor
          for reference, relative_factor in zip(references, relative_factors)
      ],
      axis=0,
  ) + absolute_factor
  # 算出每个坐标所需的缩放比，当 tensor 坐标为 0 时安全回退为 1.0
  per_element_scale = tf.where(
      tensor == 0.0, 1.0, max_delta / tf.math.abs(tensor)
  )
  # 取全张量所有坐标的最小缩放比，并截断在 1.0 以内
  scale = tf.minimum(1.0, tf.reduce_min(per_element_scale))
  return tensor * scale, scale
```

第一处改造体现在 `update_step()` 传入 `references` 的参数上。除了论文中的变量值 `variable_values`（$|w_t|$），源码还支持传入预条件因子 `precondition`（$(G_t + \epsilon)^{-1/2}$），实际执行的边界变为：

$$
|\Delta w_{t,i}| \cdot \sigma_t \le \lambda_{\mathrm{var}}|w_{t,i}| + \lambda_{\mathrm{acc}}\left(G_{t,i} + \epsilon\right)^{-1/2} + \lambda_{\mathrm{abs}}
$$

新增参数 `accumulator_relative_threshold` 默认设为 `0.0` 以保持与论文一致；开启后，由于累加器 $G_{t,i}$ 单调递增，$(G_{t,i}+\epsilon)^{-1/2}$ 会随特征出现频次自然衰减，使低频坐标在早期获得更宽松的探索空间、后期自动收紧。

第二处改造是**延迟累加器更新**。论文伪代码先算 $G_t = G_{t-1} + g_t^2$ 再计算裁剪系数；但在真实流式日志中，若某一步混入比常态大一万倍的脏梯度 $g_t$，直接把 $g_t^2$ 写入只增不减的累加器 $G_t$，哪怕当步参数位移被成功拦住，该坐标的 $G_t^{-1/2}$ 也会被永久撑爆，后续数百万步的有效学习率近似归零。为此，`ClippyAdagrad` 默认设置 `use_standard_accumulator_update=False`：先用上一步的旧累加器 $G_{t-1}$ 算出预条件步长与 $\sigma_t$，再结合开关 `clip_accumulator_update=True`，用裁剪后的干净梯度 $(\sigma_t g_t)^2$ 去更新累加器，彻底隔离单次异常 batch 的后遗症。

第三处改造面向大规模稀疏表与线上可观测性。TensorFlow 中 Embedding 梯度以 `tf.IndexedSlices` 表示，只含当前 batch 命中的行索引与值。源码为稀疏路径编写了专门分支：用 `tf.gather` 仅抽出活跃行的权重与累加器切片执行 `shrink_by_references()`，再经 `scatter_add` 与 `scatter_sub` 原地写回，避免在百万行全表上做稠密除法。开启 `export_clipping_factors=True` 后，优化器还会为每层维护不可训练的状态槽实时记录 $\sigma_t$，便于在监控面板上追踪各层稳定性。

## YouTube 生产实验与边界验证

### 三档模型压力测试与翻倍学习率

为检验模型逐步扩容、结构变复杂后的稳定性，作者在 YouTube 生产排序数据上构建了三档共享底层 Embedding、联合训练 6 个任务的测试台：

![Table 1: Model settings](/images/blog/clippy-multitask-ranking-stability/clippy-table1-model-settings.webp)

稠密侧参数从 Small 的 `7.5M` 与 2 层 512 维 FFN，扩展至 Large 的 `57.0M` 与 4 层 4096 维 FFN，再到引入 DCN-v2 交叉层与 LayerNorm 的 **Large+DCN**，参数量达 `68.0M`。各方法在基准学习率 `1x` 与翻倍学习率 `2x` 下分别以 3 个随机种子训练，汇报主分类任务 AUC 与回归任务 RMSE：

![Table 2: Overall performance](/images/blog/clippy-multitask-ranking-stability/clippy-table2-overall-performance.webp)

这组对照呈现出几条明确分界。裸跑 Adagrad（Naive）在全部三档配置上 `100%` 发散，说明流式多任务下的局部高曲率冲击属于常态。人工精调阈值的 GC 在纯 MLP 的 Small 和 Large 上都能跑通 `2x` 学习率，但在加上 DCN 交叉层后在 `2x` 下崩溃，只能退回 `1x`，最终 AUC 停在 `72.27%`。AGC 在全部三档模型上均无法承受 `2x` 学习率，在 Large+DCN 的 `1x` 配置下，3 个种子的标准差拉大到 `±0.11`，远高于其余稳定配置的 `±0.02`～`±0.05`。LAMB 虽在全线扛住了 `2x` 学习率，但在 Large+DCN 上 AUC 跌至 `72.07%`、RMSE 升至 `0.8220`，印证了无差别压低步长换来的稳定会直接损害收敛质量。

唯有 **Clippy 在 Large+DCN 上稳定跑通了 `2x` 学习率**，将 AUC 推至 `72.37%`，高出退守 `1x` 的 GC `+0.10%`，同时把回归 RMSE 降至 `0.8180`，随机种子标准差控制在 `±0.02`。

![Fig. 5: AUC curves](/images/blog/clippy-multitask-ranking-stability/clippy-fig5-auc-training-curves.webp)

从全程训练曲线能看到两点细节：在图 5a 实线对应的 `1x` 学习率下，GC、AGC 与 Clippy 的曲线几乎重合，表明 Clippy 在安全区间内不会多余干预收敛；切到虚线对应的 `2x` 后，GC 和 AGC 先后崩盘，Clippy 继续上行。图 5b 则显示，从 Small 到 Large 再到 Large+DCN，网络越复杂，Clippy 相对 GC 的精度差距越明显。

### 跨层裁剪分布与发散诱因消融

记录 Large+DCN 全程各层的裁剪系数 $\sigma_t$（数值越小代表干预越重），层间风险呈现出明显的上下梯度：

![Fig. 6: Clipping factors by layer](/images/blog/clippy-multitask-ranking-stability/clippy-fig6-layer-clipping-factors.webp)

越靠近输入端的共享底层，尤其是 DCN 权重层与 Bottom Hidden，裁剪越频繁且系数更低；靠近输出端的顶层共享层和各任务专属头，裁剪系数大多接近 `1.0`。底层初始权重范数小、汇集了全部 6 个任务的回传梯度，且底层扰动会在上行穿过 4096 维宽层与多项式交叉时被逐层放大。Clippy 未经人工分层调权，自动把约束集中在风险最高的底层。

为了验证上述失稳因素的各自贡献，作者关闭所有裁剪，将 Large+DCN 置于临近边界的 `0.4x` 学习率下，逐次移除单一因素统计发散率：

![Table 3: Divergence ratio ablation](/images/blog/clippy-multitask-ranking-stability/clippy-table3-divergence-ratio.webp)

满配 Large+DCN 5 次运行全部发散，发散率 `100%`；缩小模型容量后降至 `1/3`（`33%`）；单独去掉 DCN、部分输入特征或 1 个任务，发散率均降至 `2/3`（`66%`）；而**从 6 个任务中移除 2 个任务后，3 次运行全部收敛，发散率降至 `0%`**。多任务梯度耦合与高阶交叉扩容的叠加效应由此得到直接验证。

### Transformer 机器翻译的跨界检验

在推荐系统之外，作者还在 WMT 英德翻译基准的 `translate_wmt` 数据集与 `xformer_translate` 模型上，扫描了不同学习率下的验证集错误率：

![Fig. 7: Transformer translation experiment](/images/blog/clippy-multitask-ranking-stability/clippy-fig7-transformer-translation.webp)

图中蓝线所示的原生 Adagrad 在学习率高于 $10^{-1}$ 时即全面发散，最佳验证错误率为 `36.9%`；绿线所示的 Clippy 叠加方案可稳定运行在 $1.0$ 以上学习率，错误率降至 **`33.4%`**。但在纯稠密 Transformer 上，红线代表的 AdamW 仍以 `31.6%` 领先——一阶动量与指数移动平均二阶矩更契合纯稠密注意力网络的曲率特征。而在工业推荐中，百亿级稀疏 Embedding 表难以承担全局动量的内存开销与陈旧梯度漂移，Adagrad 仍是主力选择之一；Clippy 的价值正是在不放弃 Adagrad 的前提下，帮它稳住上层的深层交叉与注意力模块。

## 路线定位与落地边界

在工业推荐技术栈中，Clippy 与架构层的序列建模方案属于互补关系。当精排接入 [SIM](/blog/sim-search-based-user-interest-model-ctr-paper-reading/) 这类长序列注意力分支，或沿 [Generative Recommenders (HSTU)](/blog/generative-recommenders-hstu-paper-reading/) 思路加深网络容量时，流式多目标训练的局部曲率会进一步升高；Clippy 位于优化器层，负责守住训练过程的步长边界。

若要在自有排序系统中引入 `ClippyAdagrad`，建议先从 Shared-Bottom、DCN 交叉层及任务塔等稠密层灰测，参考配置 `variable_relative_threshold=0.1`、`absolute_threshold=1e-2`，保持稀疏 Embedding 表原有更新策略不变，同时开启 `use_standard_accumulator_update=False` 与 `clip_accumulator_update=True` 隔离脏日志梯度。在评估与上线阶段，还有三项边界需要提前核对：
- **防范过度裁剪**：配合 `export_clipping_factors=True` 监控各层 $\sigma_t$，若长期 $\sigma_t \ll 1$ 应放宽阈值，避免退化为欠拟合。
- **对照高步幅收益**：验收时同步测试 `1.5x`～`2x` 学习率或原先易发散的复杂结构，验证是否释放了更高精度上限。
- **区分稳定性与业务正确性**：训练不崩盘无法替代特征穿越检查、选择偏差修正与多目标权重校准。

不引入二阶曲率估计，也不改动精排网络拓扑，Clippy 只是把裁剪边界从原始梯度 $L_2$ 移到 Adagrad 预条件后的逐坐标位移上，正好对准了流式多任务训练最容易失稳的一环。

## 参考资料

- Jiaxi Tang, Yoel Drori, Daryl Chang, Maheswaran Sathiamoorthy, Justin Gilmer, Li Wei, Xinyang Yi, Lichan Hong, Ed H. Chi, [Improving Training Stability for Multitask Ranking Models in Recommender Systems](https://dl.acm.org/doi/10.1145/3580305.3599846), KDD 2023（[arXiv:2302.09178](https://arxiv.org/abs/2302.09178)）.
- 官方开源实现：TensorFlow Recommenders [`clippy_adagrad.py`](https://github.com/tensorflow/recommenders/blob/main/tensorflow_recommenders/experimental/optimizers/clippy_adagrad.py).
- 相关核心文献：[Edge of Stability (ICLR 2021)](https://arxiv.org/abs/2103.00065)、[Loss Curvature Perspective on Training Instability](https://arxiv.org/abs/2110.04369)、[NFNet / Adaptive Gradient Clipping (ICML 2021)](https://arxiv.org/abs/2102.06171)、[YouTube DNN (RecSys 2016)](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/).
