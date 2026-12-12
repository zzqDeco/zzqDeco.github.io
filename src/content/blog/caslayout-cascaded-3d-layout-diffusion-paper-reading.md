---
title: "CasLayout 论文精读：级联 3D 布局扩散、稀疏关系建模与室内场景生成"
description: "精读 CasLayout 如何通过四阶段条件扩散、建筑约束、稀疏关系图与 Relation VAE 实现可控 3D 室内布局生成"
pubDate: "2026-06-26T09:24:04+08:00"
updatedDate: "2026-06-26T09:24:04+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Scene Synthesis"
  - "Diffusion Models"
  - "Computer Vision"
  - "Generative AI"
draft: false
---

给出一张带两扇门和落地窗的客餐厅户型图，要摆下沙发、茶几、电视柜、餐桌和六把餐椅，人类设计师会按顺序推进：先结合面积和门窗决定家具清单，再定下尺寸与款式，接着安排“餐椅围桌”“沙发正对电视柜”的空间关系，最后落到精确坐标与朝向。

主流 3D 室内生成方法却倾向于一步求解。无论是单阶段扩散模型 [DiffuScene](https://arxiv.org/abs/2303.14207)，还是直接回归坐标的 [LayoutGPT](https://arxiv.org/abs/2305.15393)，常把类别、尺寸、形状特征和位姿塞进同一个联合分布里预测。在仅有数千个房间的 [3D-FRONT](https://arxiv.org/abs/2011.09127) 上，这种高维耦合容易导致穿墙堵门或功能散乱。而引入全连接场景图，又会在无关物体间连出 $O(N^2)$ 条偶然边，淹没真正的设计约束。

中科院自动化所、北航与微软亚洲研究院发表的 [CasLayout: Cascaded 3D Layout Diffusion for Indoor Scene Synthesis with Implicit Relation Modeling](https://arxiv.org/abs/2604.27361)（DOI `10.1145/3811347`，开源仓库 [YingruiWoo/CasLayout](https://github.com/YingruiWoo/CasLayout)）将这两类问题拆开处理：一是按因果次序把联合布局拆为四个条件扩散阶段，全程施加门窗与墙体约束；二是按功能区稀疏化场景图，再经双向 Relation VAE 压缩为节点对齐的连续潜变量，并与落位扩散联合训练。

## 为什么单阶段生成容易失衡

一个可用的三维室内布局，必须在家具数量、类别组合、尺寸、网格资产、包围盒位姿、物体间关系和门窗边界七个维度上同时自洽。这些变量彼此牵制。不知道餐桌是圆桌还是长桌，就无法定义“餐椅紧贴餐桌”；不考虑房门开合扇区，摆得再整齐的衣柜也可能堵门。

面对这种多维耦合，现有路线大多卡在三个地方：
- **单阶段联合空间过大**：把离散类别、连续尺寸、形状特征和三维位姿放进单个模型一步去噪，数千房间难以覆盖合法流形。
- **稠密场景图噪声过高**：像 [Graph-to-3D](https://arxiv.org/abs/2108.08841) 那样在任意物体对之间建边，会为玄关鞋柜与卧室台灯强加相对约束，引入大量梯度冲突。
- **语言模型连续几何精度不足**：LLM 与 VLM 擅长列出家具清单或描述功能关系，但直接回归米制坐标和旋转角仍频繁穿模越界。

CasLayout 不让单个模型包办全部决策，而是将语义规划、尺度资产选择、空间拓扑和连续落位拆成逐级条件化的子问题。

## 几何表征与四阶段级联分解

CasLayout 以 3D-FRONT 的卧室、客厅、餐厅为数据基础，从中提取稀疏空间关系构建 3D-Front-Relationship，并从 3D-FUTURE 工业 CAD 库检索三维网格。完整房间布局 $L$ 由建筑元素集合 $A$ 与家具元素集合 $F$ 构成：

$$
A=\{b_i\}_{i=1}^{m}, \quad b_i=(c_i,B_i), \quad c_i\in\{\text{wall},\text{door},\text{window}\},
$$

$$
F=\{f_j\}_{j=1}^{n}, \quad f_j=(c_j, feat_j, B_j), \quad B_j=(s_j,t_j,r_j).
$$

除二值户型图外，每段墙、门、窗都作为显式节点参与注意力计算。家具空间几何用带朝向三维包围盒（OBB）表示，记为 $B=(s,t,r)$。其中 $s\in\mathbb{R}^3$ 为长宽高，$t\in\mathbb{R}^3$ 为相对房间中心的平移，$r=(\cos\theta,\sin\theta)\in\mathbb{R}^2$ 为绕竖直轴旋转角的三角函数编码。采用三角编码而非标量角度 $\theta\in[-\pi,\pi)$，能避开 $-\pi$ 与 $+\pi$ 在周期边界上的数值跳变，让旋转回归处处连续可导。

给定建筑条件 $A$，CasLayout 将条件分布 $p(L\mid A)$ 按因果次序分解为四阶段链式条件乘积：

$$
p(L\mid A)
\approx
p(C\mid A)\,
p(P\mid C,A)\,
p(R_z\mid C,P,A)\,
p(B\mid C,P,R_z,A).
$$

```text
建筑结构 (户型图 + 墙/门/窗节点 A)
  -> Stage 1: 家具数量与类别 C       p(C | A)
  -> Stage 2: 尺寸与检索特征 P       p(P | C, A)  -> VQ-VAE 检索 3D-FUTURE 网格
  -> Stage 3: 节点对齐关系潜变量 R_z  p(R_z | C, P, A)
  -> Stage 4: 最终三维包围盒 B       p(B | C, P, R_z, A)
```

这一顺序严格对应物理约束的依赖方向。只有先确定家具清单 $C$，才能生成合理尺寸与网格特征 $P$。只有拿到真实尺寸，才能刻画“紧贴”与“对齐”等关系 $R_z$。最后汇总全部条件，求解无碰撞的平移与朝向 $B$。

### 物体局部坐标系与节点编码

如果直接在房间全局坐标系下定义“床头柜在床的左侧”，床在房间里一旋转，关系标签就会随全局朝向漂移。CasLayout 为每件家具建立了以自身中心为原点的物体局部坐标系：自身 $+x$ 轴指向左侧，$+y$ 轴指向正前方，反方向对应右侧与后方。这样一来，“椅子在书桌正前方”始终表示椅子中心落在书桌的 $+y$ 轴扇区，彻底与房间全局朝向解耦。

在扩散 Transformer 中，建筑构件与家具统一编码为节点属性 Token $e_i=(c_i,s_i,t_i,r_i,pe_i)$。位置编码 $pe_i$ 用于区分同房间内的多个同类物体，比如六把餐椅。由于房间家具总数 $n$ 动态变化，训练时按最大节点数 $N_{\max}$ 用 `None` 类别和零向量补齐。Stage 1 去噪结束后立即删去 `None` 槽位，仅将有效家具与建筑构件传入后续阶段。

| 级联阶段 | 已知输入条件 | 本阶段生成目标 | 下游作用 |
| --- | --- | --- | --- |
| Stage 1 | 户型图、建筑构件 $A$ | 有效数量 $n$ 与类别 $C$ | 确定节点存在性与功能身份 |
| Stage 2 | 类别 $C$、建筑构件 $A$ | 尺寸 $s_j$ 与检索码 $feat_j$ | 检索 CAD 网格并提供真实尺度 |
| Stage 3 | 类别 $C$、尺寸 $s$、建筑构件 $A$ | 关系潜变量 $R_z$ | 提供功能区拓扑与门窗避让先验 |
| Stage 4 | 类别 $C$、尺寸 $s$、$R_z$、建筑构件 $A$ | 平移 $t_j$ 与旋转 $r_j$ | 输出最终 OBB 布局并组装网格 |

## 稀疏关系图与双向 Relation VAE

定好类别和尺寸之后，场景图建模要跨过两道坎：先去掉 $O(N^2)$ 稠密图里的背景噪声，再把二次方维度的稀疏矩阵压缩进线性潜空间。

### 功能分区与锚点稀疏化

一个包含 15 件家具和构件的客厅，全连接有向图有 210 条边。真正体现设计意图的往往只有十几条局部约束，比如茶几紧贴沙发前方、电视柜正对沙发。其余近两百条跨区连线只是全局摆放后的偶然副产品，比如吊灯相对餐边柜的方位。强行拟合这些近乎随机的边，只会稀释局部结构信号。

CasLayout 在 3D-Front-Relationship 中先定义了两类空间关系。家具间关系覆盖四个维度：局部坐标系下的方位含 `left`、`right`、`front`、`behind`、`under`、`above`；距离按包围盒最小欧氏距离分为 `attach to`、`adjacent`、`distant`；水平投影对齐分为 `edge-align`、`x-center-align`、`y-center-align`；此外还有同类同尺寸家具的镜像对称。家具与建筑的关系则做了收窄：每件家具**只计算到最近一面墙的距离**，以保证靠墙不穿墙；同时**计算到全部门窗的距离**，防止家具侵入房门开合扇区或挡住窗户。

在此基础上，算法按类别把家具归入五大功能区：休闲区、就餐区、睡眠区、照明区与其他区。同一功能区内部保留所有细粒度边，例如餐桌与各把餐椅、主床与两侧床头柜。不同功能区之间则砍掉普通成员连线，仅为每个区选定一个核心锚点物体——例如餐桌、三人主沙发和双人床——只在锚点之间建立跨区连接。

论文用香农信息熵量化了稀疏化的提纯效果。设某类关系在 $n$ 对物体、$m$ 个子类上的经验分布为 $p(x_{ij})$：

$$
H(X) = -\frac{1}{n}\sum_{i=1}^{n}\sum_{j=1}^{m} p(x_{ij})\log_2 p(x_{ij}).
$$

熵越高，关系分布越接近随机噪声；熵越低，设计规律越集中。在结构最复杂的客厅方位关系上，功能区稀疏图将平均熵从稠密图的 **`1.62` 降至 `1.04`**，过滤掉了大量偶然相对位置。

### 节点对齐潜空间与入出边编码

即便关系图已稀疏化，显式 $N\times N$ 矩阵里绝大多数位置仍是代表无连接的 `None` 空边。直接对极度稀疏的离散矩阵加噪去噪，计算量随物体数平方增长，解码时也容易产生环路矛盾。例如模型可能同时预测 $A$ 在 $B$ 左边、$B$ 在 $C$ 左边，却又预测 $A$ 紧贴 $C$ 右侧。

CasLayout 设计了双向关系变分自编码器（Bidirectional Relation VAE），把 $O(N^2)$ 的稀疏有向图压缩为 $O(N)$ 个节点对齐的连续潜变量 $R_z=\{r^l_i\}_{i=1}^N$。

```text
稀疏有向关系图 G (O(N^2) 边)
  -> 节点特征 (屏蔽家具坐标) + 入边交叉注意力 + 出边交叉注意力 + 节点自注意力
  -> 节点对齐潜变量 Z = {z_1, ..., z_N} (O(N) 向量)
  -> 节点对关系分类解码器
```

编码器有三项关键约束。首先是**输入坐标屏蔽**。每条有向边 $v_i\to v_j$ 编码为四元组 $(pe_i,pe_j,R_{ij},R^s_{ij})$。节点端对家具只输入类别 $c_i$ 与位置编码 $pe_i$，不输入真实坐标 $(t_i, r_i)$，唯有建筑构件保留完整 OBB 作为物理参照。屏蔽家具坐标能防止编码器走捷径背诵位置，迫使潜变量真正编码纯拓扑关系。

其次是**入边与出边两步交叉注意力**。在有向空间关系中，入边密集的节点通常是功能区核心锚点，比如多把餐椅都指向餐桌；出边则描述附属物体的依附或避让方向。若混在一起编码，节点会丢失层级角色。因此编码器对每个节点 $v_i$ 顺序执行三步：先对所有入边做交叉注意力聚合依附对象，再对所有出边做交叉注意力聚合参考对象与门窗，最后在全体节点间做自注意力，输出高斯分布参数 $q_\phi(z_i\mid G)=\mathcal{N}(\mu_i,\sigma_i^2 I)$。

原论文的关系重构消融验证了这一设计。稠密图重构准确率为 `91.07%`；切到稀疏图后，仅用入边为 `97.38%`，仅用出边为 `97.95%`，入出边直接拼接混合为 `98.19%`，而两步双向交叉注意力达到 **`99.39%`**。

第三是**轻正则化训练目标**。解码器接收任意节点潜变量对 $(z_i,z_j)$ 分类预测有向边标签，总损失为 $\mathcal{L}_{VAE} = \mathcal{L}_{CE} + \lambda_{KL}\mathcal{L}_{KL}$，其中 $\lambda_{KL}$ 设为极小的 `0.001`。低 KL 权重避免了后验坍缩，优先保住稀疏关系的重构保真度，并把 Stage 3 扩散从 $N\times N$ 离散矩阵降维为长度为 $N$ 的连续序列。

## 级联扩散、特征截断与联合训练

四个生成阶段均采用 Transformer 主干的去噪扩散概率模型 [DDPM](https://arxiv.org/abs/2006.11239)。设当前阶段待生成属性为 $x_0$，前向过程按调度 $\gamma(t)$ 注入标准高斯噪声：

$$
x_t = \sqrt{\gamma(t)}x_0 + \sqrt{1-\gamma(t)}\epsilon, \qquad
\mathcal{L}_{diff} = \mathbb{E}_{\epsilon,t}\left[\lVert \epsilon-\epsilon_{\theta}(X_t,F,t)\rVert_2^2\right].
$$

去噪网络先在家具与建筑构件 Token 间做自注意力，再通过交叉注意力注入二值户型图特征 $F$。进入 Stage 4 时，网络额外开辟第二条交叉注意力通道，专门读取关系潜变量 $R_z$。

### 四个阶段的条件流与特征截断

Stage 1 将每个家具槽位的离散类别独热向量（含 `None` 类）视作连续向量加噪，即 $c_{i,t} = \sqrt{\gamma(t)}c_i + \sqrt{1-\gamma(t)}\epsilon$。反向去噪后取 $\arg\max$，即可同步确定有效家具数量与类别。

Stage 2 在类别 $C$ 已知时同时生成三维尺寸 $s_i$ 与几何检索特征 $feat_i$。作者先提取 3D-FUTURE 资产的 [OpenShape](https://arxiv.org/abs/2305.10764) 形状特征，并用 [VQ-VAE](https://arxiv.org/abs/1711.00937) 量化为离散码本索引。扩散时对该索引的独热向量做连续松弛去噪，推理后再映回最近码本执行 CAD 检索。原论文对比显示，这套方案 FID 为 `18.51`、KID 为 `2.38`，优于直接扩散连续特征的 `18.52 / 2.85` 和离散扩散的 `18.81 / 3.47`。

Stage 2 向后传递条件时有一个反常规的裁剪：**形状检索特征 $feat_i$ 在完成 CAD 检索后立即截断，不再传入 Stage 3 和 Stage 4**。原论文消融发现，若继续向下游喂入细粒度形状特征，布局质量反而退化。家具外观细节——比如雕花木扶手还是现代布艺——与宏观落位并无必然联系，传入下游只会诱发网络对训练集中特定资产偶然摆法的过拟合。

| 节点属性 | 核心用途 | 传入 Stage 3 与 Stage 4 | 原因 |
| --- | --- | :---: | --- |
| 家具类别 $c_i$ | 划分功能区与成组语义 | 是 | 空间关系与落位的语义基准 |
| 三维尺寸 $s_i$ | 占地面积、贴合与避让边界 | 是 | 缺乏尺寸无法界定紧贴与对齐 |
| 检索特征 $feat_i$ | 从 3D-FUTURE 检索 CAD 网格 | **否，截断** | 防止下游网络对特定资产外观过拟合 |
| 建筑构件 $A$ | 约束墙体轮廓与门窗净空 | 是，全程 | 物理硬边界贯穿全部阶段 |

Stage 3 在 $(C,s,A)$ 条件下采样出关系潜变量 $R_z$。Stage 4 通过两条独立交叉注意力通道分别关注 $R_z$ 与户型图 $F$，求解满足功能成组和异形轮廓的平移 $t_i$ 与旋转 $r_i$。

### 建筑重建约束与联合训练

为了防止多步注意力传递中网络逐渐淡忘门窗位置，CasLayout 在全部四个阶段都对 $m$ 个建筑构件施加了辅助包围盒重建损失：

$$
\mathcal{L}_{rc} = \frac{1}{m}\sum_{i=1}^{m}\lVert B_i-\hat{B}_i\rVert_2^2.
$$

其中 $B_i$ 为真实墙门窗 OBB，$\hat{B}_i$ 为对应建筑 Token 的重建预测。这项轻量级监督迫使隐藏层时刻保留精确的门窗空间坐标。

另一项关键机制是 **Relation VAE 与 Stage 4 扩散以 `1:1` 权重端到端联合训练（Co-Training）**。若先单独训完并冻结 VAE，编码器只关心离散边标签的分类准确率，不会顾及潜空间流形是否利于下游连续坐标去噪。联合训练期间，Stage 4 的包围盒扩散梯度会穿过关系交叉注意力反向流回 VAE 编码器，同步塑造拓扑保真度与几何平滑性。移除联合训练后，客厅 FID 从 `18.51` 升至 `18.95`，KID 从 `2.38` 升至 `3.07`。

## 一套权重的五类任务复用

四个阶段把类别、尺寸、关系潜变量和包围盒拆成了独立接口。CasLayout 无需为不同任务重训网络，仅靠阶段跳过、条件替换与采样期梯度引导，就能用一套权重支持五类常见应用：

| 下游任务 | 执行路径 | 核心控制机制 |
| --- | --- | --- |
| 全流程结构感知生成 | Stage 1 $\to$ 2 $\to$ 3 $\to$ 4 | 全程 $\mathcal{L}_{rc}$ 建筑重建与家具-门窗距离编码 |
| 场景重排 | 跳过 1–2，运行 Stage 3 $\to$ 4 | 固定已有家具类别与尺寸，重新生成关系与落位 |
| 场景补全与局部编辑 | 全链路掩码锁定已知物体 | Stage 3 用已知关系的重构损失做梯度引导，拉齐新旧家具 |
| 显式关系图控制 | 跳过 Stage 3 扩散 | 用双向 Relation VAE 编码用户稀疏图得到 $R_z$，交由 Stage 4 落位 |
| 文本 / 图像生场景 | LLM / VLM 接管 Stage 1 与 3 | 模型只抽取家具清单与局部坐标系稀疏关系，尺寸与防碰撞留给 Stage 2 与 4 |

让 LLM 或 VLM 接管 Stage 1 与 Stage 3 是这套解耦架构的实用延伸。语言模型不必再硬猜小数点后三位的三维坐标，只需输出家具清单和相对简单的局部方位，尺寸匹配与门窗避让完全交回扩散模型。

## 实验表现与核心消融

实验在 3D-FRONT 三大房型上进行，包含 `4,041` 个卧室、`900` 个餐厅和 `813` 个客厅，全部扩散网络在单张 NVIDIA A6000 上用 AdamW 训练。论文同时评测了标准训练集版本 **CasLayout**，以及加入旋转与镜像增强后跨房型联合训练的通用版 **CasLayout-G**。

对比基线涵盖自回归模型 [ATISS](https://arxiv.org/abs/2110.03675)、单阶段扩散 [DiffuScene](https://arxiv.org/abs/2303.14207)、全局到局部模型 GLTScene、语义图先验模型 [InstructScene](https://openreview.net/forum?id=ELrEzO9DEq)，以及语言/视觉规划模型 [LayoutGPT](https://arxiv.org/abs/2305.15393) 与 [LayoutVLM](https://openaccess.thecvf.com/content/CVPR2025/html/Sun_LayoutVLM_Differentiable_Optimization_of_3D_Layout_via_Vision-Language_Models_CVPR_2025_paper.html)。

### 生成质量、关系合规与采样耗时

在有户型图与无户型图两类基准上，俯视渲染分布距离 FID（越低越好）对比如下：

| 对比方法 | 有户型图 Bedroom ↓ | 有户型图 Living ↓ | 有户型图 Dining ↓ | 无户型图 Bedroom ↓ | 无户型图 Living ↓ | 无户型图 Dining ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LayoutGPT / GPT-4o | 20.42 | 27.88 | N/A | N/A | N/A | N/A |
| ATISS | 18.77 | 20.12 | 21.07 | 20.71 | 25.54 | 24.72 |
| DiffuScene | 18.48 | 24.62 | 25.78 | 19.75 | 23.94 | 24.07 |
| InstructScene | N/A | N/A | N/A | 20.03 | 22.82 | 21.76 |
| GLTScene | 19.80 | 22.01 | 20.94 | N/A | N/A | N/A |
| **CasLayout** | 17.53 | **18.14** | **18.61** | **18.85** | **21.67** | **19.69** |
| **CasLayout-G** | **17.17** | 18.51 | 18.66 | 19.27 | 22.05 | 19.85 |

数据呈现了明显的场景复杂度分化。在家具较少、格局固定的卧室上，单阶段 DiffuScene 为 `18.48`，与 CasLayout 的 `17.53` 相差不到 1 个点。但进入面积更大、功能区更多、家具数倍增的客厅和餐厅后，DiffuScene 滑落到 `24.62` 与 `25.78`，CasLayout 仍稳定在 **`18.14`** 与 **`18.61`**。物体越多，单阶段联合分布越吃力，级联分解与稀疏关系潜变量的收益就越突出。

论文还组织了 36 名受试者做主观盲评，每人比较 15 组有户型图和 15 组无户型图样本。有户型图条件下，CasLayout-G 获得 **`64.07%`** 首选率，领先 ATISS 的 `19.07%`、GLTScene 的 `9.44%`、DiffuScene 的 `6.67%` 与 LayoutGPT 的 `0.74%`。无户型图条件下，CasLayout-G 同样以 **`62.41%`** 领先 InstructScene 的 `17.96%` 与 DiffuScene 的 `10.00%`。

在显式关系控制测试中，给定家具清单与稀疏关系图，输出布局在五类约束上的合规率普遍超过 `85%`。在卧室、客厅、餐厅三个房型上，物体间方位合规率为 `89.57% / 85.98% / 86.53%`，距离为 `91.81% / 88.87% / 89.66%`，二维对齐为 `93.02% / 90.11% / 91.03%`，镜像对称为 `94.92% / 92.93% / 92.56%`，门窗避让距离达 `94.80% / 91.67% / 92.08%`。

带户型图的重排与补全任务上，CasLayout 相比单阶段基线 DiffuScene 改善幅度更大，包围盒重叠率 OBB IoU 压低近半，真伪分类准确率 SCA 也更接近理想值 `50%`：

| 下游任务 | 方法 | FID ↓ | KID ↓ | SCA 近 50% 佳 | OBB IoU ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| 场景重排 | DiffuScene | 28.60 | 7.23 | 72.87 | 1.69 |
| 场景重排 | **CasLayout** | **18.34** | **1.03** | **63.17** | **0.87** |
| 场景补全 | DiffuScene | 23.04 | 5.85 | 76.93 | 0.85 |
| 场景补全 | **CasLayout** | **16.50** | **1.10** | **63.80** | **0.50** |

四个串联阶段并没有带来沉重延迟。每个阶段只处理紧凑的一维节点 Token 序列，换上 [DPM-Solver++](https://arxiv.org/abs/2211.01095) 或 [UniPC](https://arxiv.org/abs/2302.04867) 后速度提升明显：标准 1000 步 DDPM 耗时 `1562.50 ms`，FID `18.51`、KID `2.38`；25 步 DPM-Solver++ 降至 **`40.95 ms`**，FID `18.72`、KID `2.56`；15 步 UniPC 只需 **`25.57 ms`**，FID 仅上升 `0.06` 至 `18.57`、KID 为 `2.69`，足以支撑实时拖拽重排。

### 级联次序与关系表示消融

客厅数据集上的控制变量消融，逐项检验了级联拆解、稀疏图、潜变量编码和联合训练四块设计的贡献：

| 消融变体 | FID ↓ | KID ↓ | SCA | 关键变化 |
| --- | ---: | ---: | ---: | --- |
| I-Stage，单阶段联合生成 | 22.26 | 6.23 | 73.31 | 离散类别与连续几何强耦合 |
| II-Stage，类别 $\to$ 其余全部 | 21.03 | 4.48 | 74.94 | 尺寸、关系与位姿仍未拆开 |
| III-Stage，移除关系阶段 Stage 3 | 20.52 | 3.71 | 71.02 | 缺少关系建模，功能成组松散 |
| Dense-Relation，四阶段配稠密图 | 20.03 | 4.01 | 69.77 | 偶然边高熵噪声拖累 KID 劣于 III-Stage |
| Exp-Relation，直接扩散稀疏矩阵 | 19.61 | 3.54 | 70.19 | 大量 `None` 空边阻碍收敛 |
| No Co-Training，独立训 VAE 与 Stage 4 | 18.95 | 3.07 | 69.05 | 潜空间缺少下游落位梯度塑形 |
| **CasLayout，完整方案** | **18.51** | **2.38** | **68.88** | 全部指标最优 |

两组对照最具启发性。对比无关系的 `III-Stage`（KID `3.71`）与全连接的 `Dense-Relation`（KID `4.01`），**强行塞入全连接关系图反而让分布质量变差**，唯有经过功能区稀疏化并压缩为节点潜变量，KID 才降到 `2.38`。此外，原论文对调了 Stage 2 与 Stage 3 的次序，改为先关系、后尺寸，表现明确弱于先尺寸、后关系——床宽 1.2 米还是 2.0 米、餐桌是圆是方，直接决定周围能围合几把椅子，尺寸先于关系是不可颠倒的物理因果。

## 路线定位与工程边界

将 CasLayout 放回主流 3D 室内场景生成路线中，各方案在先验来源、资产形态与延迟上的取舍如下：

| 技术路线 | 代表工作 | 几何与资产来源 | 关系与约束机制 | 推理耗时 | 适用边界 |
| --- | --- | --- | --- | --- | --- |
| 自回归序列生成 | ATISS | 家具 OBB + CAD 检索 | 隐式自回归上下文 | 毫秒到百毫秒级 | 简单房型快速生成，显式关系与门窗控制弱 |
| 单阶段联合扩散 | DiffuScene | 家具 OBB + CAD 检索 | 无显式稀疏关系图 | 秒级 | 物体少的卧室尚可，复杂客厅易退化 |
| LLM 规划与优化 | LayoutGPT / LayoutVLM / Holodeck | 程序化布局 + 检索 | 文本提示或可微后处理 | 秒到数十秒级 | 开放文本理解强，连续几何依赖外挂优化器 |
| 2D 视觉引导重建 | Imaginarium | 自建精模库 + 预计算体素 | Flux LoRA 引导 + VLM 支撑树 + 体素与刚体仿真 | 约 4 分钟 | 擅长 30+ 物体高密度陈设，受闭集资产限制 |
| 单图零样本装配 | Diorama | 跨源 60K+ CAD 检索 | 空房平面恢复 + Set-of-Mark 支撑树 + 四阶段优化 | 分钟级 | 面向单张野外照片重建，非从户型图从零生成 |
| **四阶段级联扩散** | **CasLayout** | **OBB + 3D-FUTURE 检索** | **功能区稀疏图 + 双向 Relation VAE + 建筑重建损失** | **25–41 ms** | **强户型门窗约束、实时交互重排与关系控制** |

CasLayout 凭借纯三维条件扩散、全程门窗约束和 25 毫秒级采样速度，很适合需要严守异形户型并支持实时编辑的设计工具。与此同时，这套方案在工程上也有三处限制：
- **上游误差串联传播**：四个阶段顺序执行且缺少跨阶段回溯。若 Stage 1 漏掉主床或 Stage 2 尺寸失调，后续只能在错误前提下求优，工程落地常需挂载房型清单校验或碰撞微调。
- **陈设密度受限于数据分布**：模型直接从 3D-FRONT 学习，主要覆盖床、沙发、桌椅等大件家具，难以在桌面和书架隔层铺满几十件精细小摆件。
- **约束局限于成对关系**：现有关系仍属物体对级别，尚未显式建模人体工学动线宽度、视线遮挡和采光；Stage 2 纯检索方式也受限于 3D-FUTURE 款式边界。

## 参考资料

- Wu et al., 2026. [CasLayout: Cascaded 3D Layout Diffusion for Indoor Scene Synthesis with Implicit Relation Modeling](https://arxiv.org/abs/2604.27361).
- Hugging Face Paper Page. [CasLayout metadata](https://huggingface.co/papers/2604.27361).
- YingruiWoo. [CasLayout official repository](https://github.com/YingruiWoo/CasLayout).
- Fu et al., 2021. [3D-FRONT: 3D Furnished Rooms with Layouts and Semantics](https://arxiv.org/abs/2011.09127).
- Paschalidou et al., 2021. [ATISS: Autoregressive Transformers for Indoor Scene Synthesis](https://arxiv.org/abs/2110.03675).
- Tang et al., 2024. [DiffuScene: Denoising Diffusion Models for Generative Indoor Scene Synthesis](https://arxiv.org/abs/2303.14207).
- Lin and Mu, 2024. [InstructScene: Instruction-Driven 3D Indoor Scene Synthesis with Semantic Graph Prior](https://openreview.net/forum?id=ELrEzO9DEq).
- Feng et al., 2023. [LayoutGPT: Compositional Visual Planning and Generation with Large Language Models](https://arxiv.org/abs/2305.15393).
- Dhamo et al., 2021. [Graph-to-3D: End-to-End Generation and Manipulation of 3D Scenes Using Scene Graphs](https://arxiv.org/abs/2108.08841).
- Zhai et al., 2024. [CommonScenes: Generating Commonsense 3D Indoor Scenes with Scene Graphs](https://arxiv.org/abs/2305.16283).
- Gao et al., 2023. [SceneHGN: Hierarchical Graph Networks for 3D Indoor Scene Generation with Fine-Grained Geometry](https://ieeexplore.ieee.org/document/10045799).
- Sun et al., 2025. [LayoutVLM: Differentiable Optimization of 3D Layout via Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/html/Sun_LayoutVLM_Differentiable_Optimization_of_3D_Layout_via_Vision-Language_Models_CVPR_2025_paper.html).
- Wang et al., 2024. [Chat2Layout: Interactive 3D Furniture Layout with a Multimodal LLM](https://arxiv.org/abs/2407.21333).
- Yang et al., 2024. [Holodeck: Language Guided Generation of 3D Embodied AI Environments](https://arxiv.org/abs/2312.09067).
- Ho et al., 2020. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).
- Lu et al., 2025. [DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models](https://arxiv.org/abs/2211.01095).
- Zhao et al., 2023. [UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models](https://arxiv.org/abs/2302.04867).
- van den Oord et al., 2017. [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937).
- Liu et al., 2023. [OpenShape: Scaling Up 3D Shape Representation Towards Open-World Understanding](https://arxiv.org/abs/2305.10764).
