---
title: "TripoSG 论文精读：大规模 Rectified Flow、SDF VAE 与高保真 3D 形状生成"
description: "精读 TripoSG 如何通过 Rectified Flow Transformer、CLIP+DINOv2 条件注入、SDF/normal/eikonal 混合监督和 2M 高质量数据构建实现高保真 image-to-3D 形状生成"
pubDate: "2026-07-09T17:19:39+08:00"
updatedDate: "2026-07-09T17:19:39+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Generation"
  - "Image-to-3D"
  - "Rectified Flow"
  - "Computer Vision"
  - "Code Reading"
draft: false
---

在二维图像生成里，DiT 搭配笔直的 Rectified Flow 与大规模数据，已经在 SD3 和 FLUX 上兑现了明确的规模效应。但把这套配方直接搬到三维形状生成时，单纯扩大参数往往收效甚微。直接用 80 万个原始 Objaverse 模型训练大型 Transformer，网格依然边缘圆钝、孔洞粘连，甚至椅腿朝向都会扭曲。

问题同时出在数据信噪比、潜空间表示与主干结构三处。原始三维库充斥着破洞、反向法线和冗余地板；二值占用率 VAE 会在曲面上留下台阶并锁死精度上限；直筒式 DiT 则会在逐层抽象中冲淡局部几何锐度。

VAST、香港大学、UT Austin 与上海 AI 实验室在 ICML 2025 论文 [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models](https://arxiv.org/abs/2502.06608)（[PDF](https://arxiv.org/pdf/2502.06608)、[HTML 全文](https://arxiv.org/html/2502.06608)、[项目主页](https://yg256li.github.io/TripoSG-Page/)、[VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG)、[VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG)）中，从这三处协同破局。

整套方案分两段推进：先通过数据清洗与值域、梯度域联合监督的 SDF-VAE 抬高表示上限，再结合 U-ViT 长跳跃连接、双路视觉条件与解码器深层 MoE，将规模推至 4B 参数与 200 万清洗样本。

## 双轮系统总览

![TripoSG teaser](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig01-teaser.webp)

单图三维形状生成（$I \rightarrow z \rightarrow \mathcal{S}$）要跨过三道门槛。数据层上，Objaverse 和 ShapeNet 的原始资产充斥破损拓扑与随机坐标系，直接训练会让网络把几何缺陷学成合法结构。

表示层上，网格连接关系离散，必须先由三维 VAE 压缩成潜变量序列 $X \in \mathbb{R}^{L \times C}$。一旦解码器自身抹平了薄壳或产生台阶，后端流模型再大也补不回来。条件生成层上，单视角图像只暴露正面，模型既要对齐正面局部起伏，又要在背面给出合理补全。

![TripoSG method overview](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig02-method-overview.webp)

TripoSG 因此将工程拆成上下两套协同管线。上半部分的数据构建系统从多源原始网格出发，依次经过渲染打分、规则过滤、网格修复与多焦距增强以及距离场采样，生产出 200 万组标准化 Image-SDF 训练对。下半部分的生成模型先用混合监督的 Transformer SDF-VAE 将表面压缩为潜空间 Token，再训练融合 CLIP 与 DINOv2 条件的 Rectified Flow Transformer 从噪声还原潜变量，最后经由粗到精八叉树提取三角网格。

## 值域与梯度域联合监督的 SDF-VAE

![TripoSG VAE architecture](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig04-vae-architecture.webp)

前端压缩器 SDF-VAE 从物体表面采样 20,480 个点及其法线，用最远点采样（FPS）抽取 $L\in\{512, 2048\}$ 个锚点，经交叉注意力与自注意力编码为通道数 $C=64$ 的潜变量分布。解码器 $\mathcal{D}(x,f)$ 接收潜变量特征 $f$，通过交叉注意力回答任意空间三维坐标 $x\in\mathbb{R}^3$ 的隐式场取值。

### 从二值 Occupancy 到连续 SDF

早期三维潜空间扩散模型（如 3DShape2VecSet、Michelangelo）常把解码器做成二分类器，预测查询点位于物体内部或外部，并用二元交叉熵 $\mathcal{L}=\mathbb{E}_{x}[\mathrm{BCE}(o,\hat{o})]$ 训练。这种方式在几何上过于粗糙：距表面 0.1 毫米与距表面 10 厘米的点标签同为 `1`，零等值面附近缺少平滑的距离梯度约束。

![Occupancy vs SDF](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig05-occ-vs-sdf.webp)

如上图左列所示，二值占用率抽出来的网格布满等高线台阶伪影，薄片结构容易断成悬浮碎块。改用连续截断符号距离场（TSDF，记为 $s=\mathcal{D}(x,f)$）并施加 $\ell_1$ 与 $\ell_2$ 标量值域回归损失后，大面积台阶走样随之消失：

$$
\mathcal{L}_{sdf}
=
|s-\hat{s}|+\|s-\hat{s}\|_2^2.
$$

但只监督标量值 $s$ 依然保不住锐利细节。盔甲刻痕、唇线折角或衣物薄褶在标量距离上的变化只有零点几毫米，单靠 $\mathcal{L}_{sdf}$ 容易被当成高频噪声磨平。但在表面朝向——也就是隐式场对空间坐标的一阶偏导数 $\nabla_x \mathcal{D}(x,f)$ 上，这些转折对应着明显的方向突变。

### 表面法线引导与 Eikonal 正则

为了把毫米级折角留下来，TripoSG 在 VAE 训练期对空间查询坐标 $x$ 开启二阶计算图，实时算出解码器输出对坐标的梯度向量 $\nabla \mathcal{D}(x,f)$，并施加两项相互制衡的梯度域约束。

第一项是表面法线梯度引导 $\mathcal{L}_{sn}$。零等值面处的 SDF 梯度方向垂直于曲面，即等于单位表面法向量。在真实网格表面采样点上，强迫归一化场梯度与真值法线 $\hat{n}$ 对齐：

$$
\mathcal{L}_{sn}
=
1-
\left\langle
\frac{\nabla \mathcal{D}(x,f)}
{\|\nabla \mathcal{D}(x,f)\|},
\hat{n}
\right\rangle.
$$

第二项是程函正则化 $\mathcal{L}_{eik}$。单独调大法线损失权重时，网络为了硬掰表面点的梯度方向，会让表面附近的梯度模长 $\|\nabla \mathcal{D}(x,f)\|$ 剧烈震荡，反而在平坦区域诱发细小波纹。合法的欧氏符号距离场在空间处处满足程函方程 $\|\nabla \mathcal{D}(x,f)\| = 1$，据此引入单位模长约束：

$$
\mathcal{L}_{eik}
=
\left\|
\|\nabla \mathcal{D}(x,f)\|_2 - 1
\right\|_2^2.
$$

$\mathcal{L}_{sn}$ 负责管住梯度方向以雕刻折角，$\mathcal{L}_{eik}$ 负责锁住梯度模长以稳住距离场，连同标量损失 $\mathcal{L}_{sdf}$ 与潜空间 KL 正则构成完整 VAE 训练目标：

$$
\mathcal{L}_{vae}
=
\mathcal{L}_{sdf}
+\lambda_{sn}\mathcal{L}_{sn}
+\lambda_{eik}\mathcal{L}_{eik}
+\lambda_{kl}\mathcal{L}_{kl}.
$$

![TripoSG VAE ablation table](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-table03-vae-ablation.webp)

![TripoSG VAE ablation visualization](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig09-vae-ablation.webp)

这组 VAE 消融直接暴露了单看点云指标的盲区。表中的 Chamfer 距离上，二值 Occupancy（`4.59`）与完整监督的 SDF（`4.51`）相差不多。但对照网格图与法线一致性，四列递进差异立现。

Occupancy 满是台阶与碎裂薄片，纯标量 SDF 消除了台阶但边缘圆钝。加上法线梯度引导后，羽毛与衣褶变得锋利，平坦区却浮现微弱抖动。补上 Eikonal 正则后，锐利轮廓得以保留且表面抖动消除，法线一致性（N.C.）提升至 **`0.958`**。

## U-ViT 矫正流、双路条件与深层 MoE

![TripoSG shape generation pipeline](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig03-shapegen-pipeline.webp)

### 长跳跃连接与双路视觉条件

基础流模型采用隐藏维度 $W=2048$、16 个注意力头、共 $2N+1$ 层的 Transformer 主干。如果像标准 DiT 那样直筒堆叠，无序点集潜变量在浅层捕捉到的局部几何线索，经过十几层全局自注意力混合后容易在末端退化模糊。

TripoSG 借鉴 U-ViT 与 UNet，将前半截划分为编码器块 $\text{EB}^{(i)}$，后半截划分为对称的解码器块 $\text{DB}^{(N-i)}$，并在对称层之间接入**长跳跃残差连接**：

$$
\mathbf{Z}_{DB}^{(N-i)}
= DB^{(N-i)}(\mathbf{Z}_{DB}^{(N-i-1)})
+ EB^{(i)}(\mathbf{Z}_{EB}^{(i-1)}),
\quad i\in\{0,\dots,N\}.
$$

在源码 `triposg_transformer.py` 中，解码器块将对应浅层编码器块的特征拼接回来再经线性层融合，让浅层几何锐度绕过深层瓶颈传向输出端。在后文 180K 数据消融中，仅加上这条连接就让 Normal-FID 从 `10.61` 降至 `9.47`。

每个 Transformer Block 在自注意力后串联了两个独立的交叉注意力层，分别注入两路视觉条件。$I_{\text{local}}$ 来自 DINOv2-Large 的密集局部 Patch 特征，负责锚定衣扣、盔甲纹路与边缘轮廓。$I_{\text{global}}$ 来自 CLIP-ViT-L/14 的全局语义特征，负责约束物体类别、三维对称性与不可见背面的合理补全。将时间步 $t$ 作为独立 Token 拼入潜变量序列 $\mathbf{X}$ 后，单层更新为：

$$
\mathbf{Z}=\mathrm{Concat}(\mathbf{X},t), \qquad
\mathbf{Z}=\mathbf{Z}+\mathrm{SelfAttn}(\mathrm{Norm}(\mathbf{Z})),
$$

$$
\mathbf{Z}=\mathbf{Z}
+\mathrm{CrossAttn}(\mathrm{Norm}(\mathbf{Z}), I_{local})
+\mathrm{CrossAttn}(\mathrm{Norm}(\mathbf{Z}), I_{global}), \qquad
\mathbf{Z}=\mathbf{Z}+\mathrm{FFN}(\mathrm{Norm}(\mathbf{Z})).
$$

### 线性轨迹与时间步调度

相比 DDPM（$x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon$）与 EDM（$x_t=x_0+\sigma(t)\epsilon$）的弯曲去噪路径，TripoSG 采用 Rectified Flow，在噪声 $\epsilon$ 与目标潜变量 $x_0$ 之间构造线性插值轨道：

$$
x_t=t x_0+(1-t)\epsilon, \qquad t\in[0,1].
$$

为了提升训练效率并支撑后续潜空间扩容，时间步采样加入了两项调整。一方面采用对数正态分布 $\pi_{\ln}(t;m,s)$ 将采样权重集中到决定全局结构的中间区间 $t\in[0.3, 0.7]$，减少 $t\to 0$ 与 $t\to 1$ 简单两端的算力浪费：

$$
\pi_{\ln}(t;m,s)
=
\frac{1}{s\sqrt{2\pi}t(1-t)}
\exp\left(
-\frac{(\log(t/(1-t))-m)^2}{2s^2}
\right).
$$

另一方面引入分辨率自适应时间步偏移。当潜变量长度从 $n$（如 512 或 2048）扩到 $m$（如 4096）时，点集变密使冗余度升高，相同噪声比例下的有效信噪比偏高。按平方根比例映射时间步即可保持跨分辨率的信噪比一致：

$$
t_m=
\frac{\sqrt{m/n}t_n}
{1+(\sqrt{m/n}-1)t_n}.
$$

### 无位置编码外推与解码器深层 MoE

从 1.5B 基础模型扩到 4B 旗舰版，TripoSG 避开了全层暴力加宽的做法。

在序列长度上，前端 SDF-VAE 靠 FPS 采样锚点，**全程不使用绑定序列长度的绝对位置编码**。同一个预训练 VAE 可以直接将潜变量从 2048 Token 翻倍外推至 4096 Token，无须重训表示层就能翻倍扩展几何容量。

在模型参数上，前半截编码器主要处理跨类别共享的粗姿态和大轮廓，局部特异细节的分化集中在末端解码器。因此 TripoSG **仅在最后 6 个解码器块中将标准 FFN 替换为 8 专家 MoE 层**，每次由路由动态激活 Top-2 专家外加 1 个常驻共享专家，并辅以负载均衡损失：

$$
\mathbf{Z}
=
\mathbf{Z}
+ \mathrm{Concat}\left(
\mathrm{FFN}^{(i)}(\mathrm{Norm}(\mathbf{Z}))
\right),
\quad i \in \mathrm{TopK}(\mathrm{Router}(\mathbf{Z})).
$$

这样既将总参数扩展到了 4B，又把单次前向的激活计算量（FLOPs）维持在接近 1.5B 稠密模型的水平。

## 数据清洗管线：为什么 18 万胜过 80 万

二维互联网图片哪怕构图平庸，依然是合法的自然光学投影。三维原始资产库则混杂着大量法线反装、内部碎面、带大块背景地板或扁平图标的破损网格，直接喂给大模型会污染几何先验。

![TripoSG data process pipeline](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig06-data-process-pipeline.webp)

TripoSG 构建了四阶段数据提纯管线，将多源原始模型转化为 200 万组高纯度 Image-SDF 样本：

| 阶段 | 处理手段 | 解决的问题 |
| --- | --- | --- |
| 多维渲染打分 | 渲染多视角图，训练几何质量打分器与美学评估器 | 筛出极简方块、残缺扫描件和拓扑混乱的废模 |
| 规则清洗过滤 | 结合打分与拓扑规则硬剔除，80 万原始 Objaverse 砍掉 78% 留 18 万 | 去除带大块地板的场景块、飘散碎零件与二维纸片图标 |
| 修复与多焦距增强 | 统一正视朝向、白模赋标准漫反射、清内面并水密化；正面扇区随机 8 视角渲染 | 修正朝向与破洞，覆盖不同透视畸变 |
| 距离场生产 | 在水密网格周围密集采样查询点，计算真值 TSDF 与表面法线 | 打包为 200 万组标准化 Image-SDF 训练对 |

其中渲染条件图时的相机增强直接影响了真实照片的泛化能力。系统在正面扇区（仰角 $[-15^\circ, 30^\circ]$、方位角 $[0^\circ, 180^\circ]$）随机采样 8 个视角，并从正交投影以及 `35mm`、`50mm`、`85mm`、`135mm` 离散焦距池中随机抽取焦距，让模型同时适应手机广角近拍与长焦远拍。

![TripoSG data quality quantity ablation](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-table04-data-quality-quantity.webp)

数据规模与纯度的对照表给出了直接证据。在相同 512 Token 设置下，直接拿未清洗的 800K Objaverse 全量训练，几何分布误差 Normal-FID 高达 `11.61`。剔除近四分之三脏数据、仅用 **180K 干净子集**训练，Normal-FID 反而压低至 `9.47`。守住数据信噪比底线后，再按同一标准扩充到 2M 干净样本，Normal-FID 降到 `5.81`，叠加 4096 Token 与深层 MoE 后落到 `3.36`。

## 开源实现中的关键工程细节

官方代码 [`VAST-AI-Research/TripoSG`](https://github.com/VAST-AI-Research/TripoSG) 按 `diffusers` 风格组织，有三处实现细节直接影响训练与推理效率。

### 解码器二阶求导与窄带八叉树提取

在 [`triposg/models/autoencoders/autoencoder_kl_triposg.py`](https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/models/autoencoders/autoencoder_kl_triposg.py) 的 `TripoSGDecoder.query_geometry()` 中，场梯度 $\nabla \mathcal{D}(x,f)$ 通过 PyTorch 自动微分实时求得：

```python
grad_value = torch.autograd.grad(
    res_d,
    [queries_d],
    grad_outputs=torch.ones_like(res_d),
    create_graph=self.training,
)[0]
```

`queries_d` 是开启 `requires_grad_(True)` 的三维查询点坐标，`res_d` 为解码器预测的 SDF 标量。训练时设置 `create_graph=self.training`，外层的法线余弦损失与 Eikonal 损失即可继续对解码器权重求二阶导数。推理期则直接跳过求导分支，只做前向 SDF 数值查询。

推理主流程 [`triposg/pipelines/pipeline_triposg.py`](https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/pipelines/pipeline_triposg.py) 经 50 步 `RectifiedFlowScheduler`（含 `time_shift` 与欧拉更新）拿到 2048 个三维潜变量后，需要提取相当于 $512^3$ 分辨率（`hierarchical_octree_depth=9`）的精细网格。直接在 $512^3 \approx 1.34\text{ 亿}$ 个空间格点上跑全量交叉注意力查询耗时过长。[`triposg/inference_utils.py`](https://github.com/VAST-AI-Research/TripoSG/blob/main/triposg/inference_utils.py) 中的 `hierarchical_extract_geometry()` 与 `flash_extract_geometry()` 改用由粗到精的窄带八叉树策略：

```python
xyz_samples, grid_size, length = generate_dense_grid_points_gpu(...)
grid_logits = geometric_func(xyz_samples.unsqueeze(0))
...
edge_coords = find_candidates_band(grid_logits, band_threshold)
expanded_coords = expand_edge_region_fast(edge_coords, grid_size=int(grid_size/2))
...
vertices, faces, normals, _ = measure.marching_cubes(...)
```

算法先在 $128^3$ 或 $256^3$ 低分辨率上跑一遍全空间粗筛，接着由 `find_candidates_band` 挑出 SDF 绝对值小于 `band_threshold` 的零等值面候选格点，再调用 `expand_edge_region_fast` 向外安全膨胀一圈，只在紧贴表面的极少数体素内细分为 $2\times 2\times 2$ 的 $512^3$ 子格点调用解码器，最后送入 `marching_cubes`。这一设计跳过了超过 **95%** 的空白区域无效查询。

### 前景预处理与草图衍生分支

推理脚本 [`scripts/inference_triposg.py`](https://github.com/VAST-AI-Research/TripoSG/blob/main/scripts/inference_triposg.py) 与 [`scripts/image_process.py`](https://github.com/VAST-AI-Research/TripoSG/blob/main/scripts/image_process.py) 强制对齐了输入分布：先调用 `briaai/RMBG-1.4` 去背景，再裁出前景紧致包围盒、四周留白补为正方形并合成纯白背景（`bg_color=[1.0, 1.0, 1.0]`），同时支持通过 `--faces` 调用 `pymeshlab` 将导出网格简化至指定面数。

仓库还附带了一个经过 CFG 蒸馏的 512-token 轻量分支 `TripoSG-scribble`（入口 `scripts/inference_triposg_scribble.py`）。它支持输入二维简笔草图与文本提示词，并通过 `--scribble-conf` 调节草图轮廓约束强弱，在数秒内生成对应的三维白模原型。

## 基准评测与扩展消融

为了单独评估纯几何质量、排除彩色贴图对观感的掩盖，论文定义了 **Normal-FID** 指标：先从真值模型渲染正视图 RGB 与真值法线图，再在完全一致的相机位姿下渲染生成网格的法线图，计算两组法线图的 FID 距离，数值越低说明几何轮廓与表面朝向越贴近真值。

![TripoSG demo comparison](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig07-demo-comparison.webp)

![TripoSG radar chart](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig08-radar-chart.webp)

对照法线定性结果与基于 Claude 3.5 的 GPTEval3D 五维雷达图（三维合理性、图模对齐、几何细节、纹理细节与纹几一致性），TripoSG 相比 TripoSR、MeshLRM、InstantMesh、CRM 与 Craftsman，在复杂镂空球体、机械支架以及照片、卡通、素描等跨风格输入上保留了更锐利的表面折角，五个评测维度均居首位。

### 架构改进与规模扩展消融

在 32 张 A100 上进行的流模型架构与扩展消融，进一步拆清了各模块的边际贡献：

![TripoSG flow improvement ablation](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-table01-flow-improvements.webp)

在 180K 清洗数据与 512 Token 基线上，单用 DINOv2 且无跳跃连接时 Normal-FID 为 `10.69`。加入 CLIP 双路条件后降至 `10.61`，接入 U-ViT 长跳跃连接后直接压到 **`9.47`**。对比三种轨迹公式，直线轨迹的 `R-Flow`（`9.47`）同样略优于 `EDM`（`9.50`）与 `DDPM`（`9.63`）。

![TripoSG scaling ablation](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-table02-flow-scaling.webp)

继续向上扩展，潜空间从 `512` 扩到 `2048` 再外推到 `4096` Token，Normal-FID 依次降至 `8.38` 和 `8.12`。解码器最后 6 层挂载 MoE 扩至 4B 后压到 `7.94`。保持模型结构不变，仅把训练集从 180K Objaverse 切换为 2M 清洗数据，Normal-FID 从 `7.94` 落至 **`3.36`**。

![TripoSG flow ablation visualization](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig10-flow-ablation-visualization.webp)

上图的视觉递进印证了同一趋势：800K 原始数据下宇航员与椅子存在明显扭曲，180K 清洗后结构端正，2M 配合 4096 Token 与 MoE 则把局部细节拉到最锐利状态。

### 白模直出与外接贴图示例

下面的白模样本均由模型直接输出，未做后处理平滑或碎块剔除，覆盖多人物互动雕塑与繁复机械件：

![TripoSG texture-free results](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig11-texture-free-results.webp)

由于底层白模的几何轮廓与表面法线足够准确，直接将渲染法线图送入现成的多视角纹理工具投射贴图，就能得到对齐紧密的彩色网格：

![TripoSG textured results](/images/blog/triposg-high-fidelity-3d-shape-synthesis/triposg-fig12-textured-results.webp)

## 边界与路线对比

工程落地时，有两处边界需要提前核对。

一是论文旗舰规格与开源权重的差异。论文主表与核心展示来自 4B MoE / 4096-token 旗舰版与未开源的 2M 清洗数据集。Hugging Face 上按 MIT 协议公开的 `VAST-AI/TripoSG` 权重是 **1.5B 稠密架构 / 2048-token** 版本，且 `triposg_transformer.py` 头部标注部分注意力代码改编自 Tencent HunyuanDiT，商用集成时需一并确认相关声明。

二是纯几何白模的职责范围。TripoSG 将算力全部投入单图转白模几何细节，本身不内建 UV 展开、切线法线烘焙或原生 PBR 材质预测，进入引擎管线前需衔接下游减面与贴图流程。

将本站精读过的几类三维资产生成工作与场景级 CAD 配准路线放在一起对比，各自的定位如下：

| 代表工作 | 核心机制 | 侧重能力与适用场景 |
| --- | --- | --- |
| **TripoSG**（本文） | 2M 清洗数据 + SDF/Normal/Eikonal VAE + U-ViT 与 4B MoE Rectified Flow | 单图纯几何白模精度，适合高锐度衣褶与复杂空间结构的原型雕刻 |
| [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) | 无场 O-Voxel + 16x 全稀疏 SC-VAE + FlexGEMM + 4B 三阶段流模型 | 非水密开放拓扑与原生四通道 PBR 材质，可处理单层树叶与内部结构 |
| [AssetGen](/blog/assetgen-deployable-3d-asset-generation-paper-reading/) | 两阶段 VecSet 扩散蒸馏 + 全 GPU 减面/UV/法线烘焙 + 10 视角 TextureGen | 14s/30s 实时引擎即用低模，严守 5K–23K 面数预算并附带三维修补图集 |
| [SF3D](/blog/sf3d-stable-fast-3d-mesh-reconstruction-paper-reading/) | 双流 $384\times 384$ PixelShuffle 三平面 + DMTet + 球面高斯去光照 + 箱体 UV | 0.5 秒、约 6GB 显存的单次前馈重建，输出去阴影带基础 PBR 的轻量 GLB |
| [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) / [Diorama](/blog/diorama-zero-shot-single-view-3d-scene-modeling-paper-reading/) | 12 数据集 NOC 弱监督特征 + 双向 Top-$k$ + 各向异性谱图共识 + SupeRANSAC 9D 配准 | 现成标准 CAD 资产库的零样本场景装配，0.53 秒解出 9 自由度位姿 |

TripoSG 用系统消融证实，三维生成同样服从规模效应，但前提是先通过严苛清洗守住几何信噪比，再用值域与梯度域联合监督的连续 SDF-VAE 抬高表示上限，随后扩大 Token 长度、模型参数与数据体量才能稳定转化为更锐利的曲面几何。

## 参考资料

- Yangguang Li, Zi-Xin Zou, Zexiang Liu, Dehu Wang, Yuan Liang, Zhipeng Yu, Xingchao Liu, Yuan-Chen Guo, Ding Liang, Wanli Ouyang, Yan-Pei Cao, [TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models](https://arxiv.org/abs/2502.06608), ICML 2025 / arXiv:2502.06608v3（[PDF](https://arxiv.org/pdf/2502.06608)、[HTML](https://arxiv.org/html/2502.06608)）.
- 官方项目主页、代码与权重：[TripoSG Project Page](https://yg256li.github.io/TripoSG-Page/)、[VAST-AI-Research/TripoSG](https://github.com/VAST-AI-Research/TripoSG)、[Hugging Face Model (VAST-AI/TripoSG)](https://huggingface.co/VAST-AI/TripoSG)、[Hugging Face Space Demo](https://huggingface.co/spaces/VAST-AI/TripoSG)
- 相关基础文献：[3DShape2VecSet (SIGGRAPH 2023)](https://arxiv.org/abs/2301.11445)、[Michelangelo (NeurIPS 2023)](https://arxiv.org/abs/2306.17115)、[Rectified Flow (ICLR 2023)](https://arxiv.org/abs/2209.03003)、[Stable Diffusion 3 (ICML 2024)](https://arxiv.org/abs/2403.03206)、[U-ViT (CVPR 2023)](https://arxiv.org/abs/2209.12152)
