---
title: "AssetGen 论文精读：可部署 3D 资产生成、MeshGen/TextureGen 与交互式低延迟系统"
description: "精读 AssetGen 如何通过两阶段 MeshGen、GPU 几何处理、UV 展开、法线烘焙、多视角 TextureGen、蒸馏和流水线优化实现 30 秒级可部署 3D 资产生成"
pubDate: "2026-07-09T16:14:31+08:00"
updatedDate: "2026-07-09T16:14:31+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Generation"
  - "Image-to-3D"
  - "Computer Graphics"
  - "Generative AI"
  - "Systems"
draft: false
---

单图三维生成论文的展示视频里，常见一种由 Marching Cubes 直接提取出来的稠密网格：动辄包含百万个三角形，颜色绑定在顶点上，转起来细节饱满。但把这类模型拖进移动端游戏或 XR 引擎时，通常会卡在交付门槛外。

百万面片会迅速耗尽实时渲染帧率预算。隐式场遗留的封闭内腔白白占用光栅化算力，缺失二维 UV 图集导致无法接入标准贴图管线，数分钟的推理与离线后处理耗时也难以支撑创作者或智能体的连续修改。

Meta Reality Labs 提出的 [AssetGen: Deployable 3D Asset Generation at Interactive Speed](https://arxiv.org/abs/2605.26137)（[PDF](https://arxiv.org/pdf/2605.26137)、[HTML 全文](https://arxiv.org/html/2605.26137v1)）将问题收束为一份明确的系统契约：给定单张参考图，在交互级延迟内直接交付面数受控、带干净 UV 与切线空间法线贴图的运行时资产。默认模式约 30 秒出图，Flash 模式进一步压低到约 14 秒。

全系统的主线分成两段：前端通过两阶段 VecSet 扩散与步数蒸馏把高模生成压进 4 秒，随后将减面、消隐、UV 展开和法线烘焙全部迁移至 GPU；后端利用相机拓扑裁剪多视角注意力，并在去噪阶段异步预计算三维修补数据结构，将端到端耗时从 220 秒压缩至 30 秒以内。

## 可部署资产契约与系统架构

学术原型与实时渲染引擎对三维模型的格式预期分歧很大，核心差异集中在五项约束上：

| 评估维度 | 学术原型常见形态 | 可部署资产契约 |
| --- | --- | --- |
| 多边形面数预算 | 50 万～100 万面 Marching Cubes 原始网格 | 严格控制在 5K～25K 面，适配移动端与 VR 帧率 |
| 内部冗余几何 | 隐式场遗留封闭内腔、双层薄壳与自交碎片 | 经隐藏面剔除，面数预算全部留给可见外表面 |
| 高频细节载体 | 堆砌高密度顶点硬撑褶皱与凹槽 | 低模保留大轮廓，高频凹凸由切线空间法线贴图承载 |
| 外观存储方式 | 绑定在百万顶点上的顶点色 | 无重叠二维 UV 坐标与 1K/2K 彩色纹理图集 |
| 端到端延迟 | 数分钟扩散采样加离线 Blender 串行脚本 | 默认模式约 30 秒，Flash 模式约 14 秒 |

![AssetGen teaser](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig01-teaser.webp)

上图展示了标准交付物的四件套：简化低模、展开后的 UV 坐标、切线空间法线贴图和彩色纹理图集。与 2024 年主打重度 PBR 材质分解与重光照的 Meta 3D AssetGen 不同，2026 版面向移动端光栅化管线选择了“**彩色贴图加切线法线**”的轻量组合，省去了移动端实时计算多通道着色器的开销。

![AssetGen system overview](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig02-system-overview.webp)

整条管线由三段串联而成：MeshGen 负责两阶段稠密几何生成，几何处理段在 GPU 上完成消隐、减面、UV 展开与法线烘焙，TextureGen 负责 10 视角流匹配纹理生成与三维感知修补。为了兼顾快速草稿与精修导出，系统在同一架构上切出两个运行档位：

| 核心环节 | 默认模式（约 30s） | Flash 模式（约 14s） | 取舍逻辑 |
| --- | --- | --- | --- |
| MeshGen 几何生成 | Coarse 25 步 + Refine 5 步 | 仅运行 Coarse 25 步 | 粗阶段已确立全局拓扑，跳过精炼与高模烘焙可减近 6 秒 |
| TextureGen 采样 | 1024px，双卡并行跑双分支 CFG | 768px，单卡跑 CFG 蒸馏单分支 | 降低潜空间分辨率并折叠无条件分支，采样耗时减半以上 |
| 超分与导出规格 | 启用逐视角超分，导出 2K 图集 | 跳过超分，导出 1K 图集 | 预览和小道具场景不需要 2K 贴图，省去超分与大图光栅化 |

## 数据清洗与防渗漏 SDF 符号估计

在纯渲染任务里，训练资产底下连着一块地面或阴影地台往往不碍事，但进入自动减面与 UV 展开管线后，这类脏几何会直接破坏可用性。一旦生成网格附带大片地板，10K 面数预算和一大半 UV 图集面积都会被无关底面占满，主体模型分不到足够的多边形与像素。

![AssetGen data filtering](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig03-data-filtering.webp)

AssetGen 从内部授权三维库起步，按三道关卡筛查训练样本。第一道用感知哈希和元数据去重，滤掉顶点数过少或极端庞大的异常模型。第二道对多视角渲染图调用视觉语言模型，自动剔除附带背景地台、残缺扫描碎片以及拓扑畸变的废模。第三道执行朝向过滤，去除颠倒或歪斜样本，保证训练集在相机系下具有统一的重力轴与正背面先验。

拿到干净网格后，还需为 MeshGen 构建连续符号距离场（SDF）。水密实心网格很容易判断空间查询点位于内部还是外部，但真实美术资产遍布开口、细缝、单层面片和反向法线。遇到破洞时，传统的光线投射奇偶计数或广义绕数都会把物体内部误判成外部。

![Flood-fill sign estimation](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig04-flood-fill-sign-estimation.webp)

作者设计了一套基于体素形态学操作的泛洪符号估计算法。系统先在 $512^3$ 体素网格上将距离原始表面小于窄带阈值的体素标为表面墙，再对表面窄带执行形态学膨胀，把墙体加厚一圈以堵死所有微孔和接缝。

封孔完成后，算法从网格最外圈向内做连通域泛洪填充：水流能到达的区域标为外部正号，被膨胀墙隔绝的封闭空腔标为内部负号。最后执行一次形态学腐蚀，剥去第一步外扩的厚度层，让零等值面贴回原始网格的真实壁厚。

## MeshGen：两阶段扩散与蒸馏

MeshGen 采用无序点集向量 VecSet 作为潜空间表示。VecSet VAE 将三维形状编码为矩阵 $\mathbf{z}\in\mathbb{R}^{N\times D}$，解码器通过交叉注意力支持任意三维坐标的 SDF 查询。扩散训练采用 $v$-prediction 目标，设干净潜变量为 $\mathbf{z}_0$、高斯噪声为 $\epsilon$，时间步 $t$ 下的加噪状态与速度目标写为：

$$
\mathbf{z}_t=\alpha_t\mathbf{z}_0+\sigma_t\epsilon, \qquad \mathbf{v}_t=\alpha_t\epsilon-\sigma_t\mathbf{z}_0.
$$

主干网络 $\phi_\theta$ 是一个 2.3B 参数的 24 层 DiT，隐藏维数 2048，配备 16 头注意力、SwiGLU 前馈层与 AdaLN 时间步调制。它在冻结的 DINOv2 ViT-G/14 图像特征条件 $\mathbf{c}$ 下最小化速度均方误差：

$$
\mathcal{L}_{DM}
=\mathbb{E}_{t,\epsilon,\mathbf{z}_0}
\left[
\left\|
\phi_\theta(\mathbf{z}_t,t,\mathbf{c})-\mathbf{v}_t
\right\|^2
\right].
$$

![MeshGen dense meshes](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig05-meshgen-dense-meshes.webp)

单阶段扩散很难同时管好全局比例与毫米级表面浮雕。MeshGen 将几何生成拆为两个职责分明的阶段，由粗到精逐步细化。

第一阶段是全局拓扑确立的 Coarse Stage。它使用 $N=4096$ 个维度 $D=64$ 的潜空间 Token，配合 $518\times 518$ 分辨率的 DINOv2 特征。这些 Token 不绑定固定三维坐标，能在全局自注意力里自由协商整体比例、对称性与肢体连通关系，随后经 Marching Cubes 抽出粗网格。

第二阶段是带空间锚点的 Refinement Stage。系统直接在粗网格表面采样并体素化，构建 **$N_{\text{refine}}=16384$ 个带有明确三维坐标锚点的局部 Token**，同时将送入 DINOv2 的输入图像分辨率翻倍至 $1022\times 1022$，使视觉 Patch 数量增至 4 倍。由于每个三维 Token 已知自己所在的表面局部区域，交叉注意力能够精准对齐高清图像对应位置，雕出五官、手指与盔甲刻痕。

### 渐进式蒸馏与 CFG 折叠

标准推理为了贴合参考图，每步都需要运行无分类器引导（CFG）：

$$
\tilde{\mathbf{v}}_t
=\mathbf{v}^{uncond}_t
+s\left(\mathbf{v}^{cond}_t-\mathbf{v}^{uncond}_t\right).
$$

教师模型在粗阶段跑 100 步、精炼阶段跑 20 步，加上 CFG 的条件与无条件双分支，2.3B 模型一共要串行前向 240 次。在单张 A100 上，仅 MeshGen 去噪就需要 `28.20s`，几乎耗尽 30 秒的端到端预算。

为此，作者采用渐进式步数蒸馏配合 CFG 折叠。训练时让教师模型开启 CFG 连续执行多步确定性 DDIM 更新，算出引导后的轨迹终点；学生模型只执行单次条件前向，直接用 MSE 逼近教师的多步结果。经过两轮减半蒸馏，粗阶段降至 25 步，精炼阶段降至 5 步，总前向次数从 240 次压低到 30 次。

![MeshGen distillation human evaluation](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table01-meshgen-distillation-human-eval.webp)

在 A100 实测中，30 步学生模型将耗时从 `28.20s` 压缩至 **`3.78s`**，提速 7.46 倍。盲测人工评审里，教师胜出占 `32.9%`，学生胜出占 `30.5%`，两者打平占 `36.6%`，几乎没有感知质量损失。

## 全 GPU 几何处理与法线烘焙

一旦神经网络采样被压进 4 秒，过去被忽略的离线图形学后处理就变成了主要瓶颈。MeshGen 解码出的稠密高模含数十万三角形，必须依次走完四道工序才能交付给引擎：

```text
稠密高模 (Dense Mesh) ──> [1] 隐藏面剔除 ──> [2] QEM 减面 ──> [3] 并行 UV 展开 ──> [4] 切线空间法线烘焙
```

### 隐藏面剔除与 GPU 并行减面

SDF 提取出的网格内部常藏有封闭气泡和冗余内壁。如果直接减面，算法会把数千个三角形消耗在永不可见的内部表面上，也会把 UV 图集切碎。管线第一步从外围多视角做可见性测试，将完全不可见的隐藏面全部剔除。

![Mesh simplification table](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table02-mesh-simplification.webp)

随后的减面基于 `CuMesh` 风格的 GPU 并行边坍缩与二次误差度量（QEM），在不到 1 秒内将高模压至 5K 或 10K 目标面数。

上表中有两项指标比单纯的 Chamfer 距离更贴近实时渲染需求：翻转法线比例被控制在 `0.21%`，而高模法线烘焙回低模后的平均角度误差 `Baked Mean` 在 10K 面下仅为 **`5.97°`**。在游戏引擎中，人眼看到的表面明暗由“低模轮廓加切线法线贴图”共同决定；只要低模不翻转法线，高模凹凸细节就能借助法线贴图保真还原。

### 并行 UV 展开与 DRTK 法线烘焙

![UV unwrapping human evaluation](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table03-uv-unwrapping-human-eval.webp)

低模减面后需要展开二维 UV 坐标。原版单线程 `xatlas` 在上万面网格上的图块分割平均耗时 `4.70s`。作者将图块分割改造为多线程并行流水线，把耗时压缩到 **`2.56s`**，人工评估中近 80% 的样本观感持平。

![Normal baking table](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table04-normal-baking.webp)

最后一步切线空间法线烘焙最能看出离线工具与 GPU 算子的差距。拉起无头 Blender 跑射线投射烘焙平均耗时 **`2920 ms`**，复杂网格最坏会卡到 `25854 ms`。

AssetGen 移除了 Blender 依赖，基于可微光栅化库 DRTK 实现了全 GPU 驻留烘焙器：先在 GPU 上将低模 UV 光栅化为三维坐标与切线标架，再并行查询高模表面法线并转换至切线空间，最后对 UV 岛边界执行形态学膨胀填充以消除接缝黑线。平均耗时降至 **`271 ms`**，最坏情况仅 `1147 ms`，法线还原误差 `Baked Mean` 还从 Blender 的 `6.07°` 改善至 `5.86°`。

## TextureGen：稀疏视角流匹配与修补

### 正交多视角投影与稀疏注意力

拿到带 UV 和法线贴图的低模网格 $\mathcal{M}$ 后，TextureGen 根据参考图 $\mathbf{I}$ 生成无缝 2K 彩色纹理图集。系统围绕物体布置了 $K=10$ 个正交投影相机，包括间隔 $45^\circ$ 的 8 个水平侧视图、1 个顶视图和 1 个底视图。采用正交投影是为了让物体各部位在贴图采样时获得均匀的像素密度。

推理开始前，DRTK 光栅化器在 `500 ms` 内渲染出 10 个视角的法线图 $\mathbf{N}_k$ 与世界坐标位置图 $\mathbf{P}_k$，比 Blender 快 10 倍，且作为显存张量直接送入纹理网络。

每个 $1024\times 1024$ 视图经图像 VAE 编码为 $64\times 64$ 潜变量网格。1 个不加噪的固定参考图槽位与 10 个加噪目标视角槽位拼成序列 $\mathbf{z}_t$，通过最优传输条件流匹配（OT-CFM）预测速度场 $\mathbf{v}_\theta(\mathbf{z}_t,t,\mathbf{c})$。

全序列共有 $11\times 64\times 64 = 45,056$ 个潜空间 Token，做全量跨视角自注意力开销过大。但从物理可见性看，物体左右两侧几乎不存在重叠表面，无需直接交互。作者据此按相机拓扑裁剪注意力掩码：

| 视角槽位 | 注意力可见范围 |
| --- | --- |
| 全部 10 个目标视角 | 始终关注第 0 号参考图槽位，统一全局配色与风格 |
| 4 个正交主视图（前、后、左、右） | 参考图槽位 + 物理相邻的两个侧视图 |
| 4 个 $45^\circ$ 斜角视图 | 参考图槽位 + 夹住它的两个正交主视图 |
| 顶视图与底视图 | 参考图槽位 + 4 个正交主视图 |

这套稀疏掩码将自注意力上下文窗口缩小约 **4 倍**，同时完整保留了相邻视角的接缝对齐信息。配合渐进蒸馏与双卡 CFG 并行切分，多视角采样耗时从近百秒压低至 6～12 秒。

### 反投影融合与三维 KD-Tree 修补

生成 10 个视角的彩色图 $\{\mathbf{V}_k\}_{k=1}^{10}$ 后，系统采用逆向反投影合成二维 UV 图集 $T$：遍历 UV 图集上的每个有效纹素，先读取其对应的三维坐标与法线，再投影回 10 个相机视图取色，避免正向投影在离散三角形上留洞。

为了防止轮廓边缘的背景色或深度跳变渗入前景，系统根据位置图 $\mathbf{P}_k$ 的空间梯度构建深度不连续边缘掩码，并结合各向异性过滤与多级 Mipmap 链抑制大斜角走样。多视角可见区域按入射角余弦加权融合：

$$
T
=
\frac{
\sum_{k=1}^{K} w_k I_k^\alpha \odot A_k
}{
\sum_{k=1}^{K} w_k I_k^\alpha+\epsilon
},
$$

其中 $A_k$ 是第 $k$ 个视角反投影得到的局部贴图，$I_k$ 为表面法线与相机视线夹角的余弦值，指数 $\alpha$ 放大正对视角的权重优势，视角先验 $w_k$ 赋予正背面主视角更高权重。

腋下、腿间或机械内凹等自遮挡死角会被所有 10 个相机漏拍，在 UV 图集上留下空洞。此时不能在二维 UV 平面直接向邻近像素借色——`xatlas` 排布 UV 岛时，二维图集里紧挨着的两个岛在三维模型上可能分属头顶和鞋底，二维扩边会造成严重的跨部位串色。

AssetGen 将全部已着色纹素按**三维世界坐标与表面法线**构建 KD-Tree。未着色的死角纹素直接在三维空间中检索距离最近且朝向一致的邻居来传播颜色，跨过二维 UV 接缝完成无串色修补。

## 关键路径调度与 220 秒优化账本

对比 MeshGen 与 TextureGen 的分项耗时表，会发现各子阶段直接相加的结果大于底部的 `Total`（分别为 `12.25s` 与 `17.85s`）。

![MeshGen latency breakdown](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table05-meshgen-latency.webp)

![TextureGen latency breakdown](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table06-texturegen-latency.webp)

差值来自系统级关键路径重叠调度。部署上，MeshGen 服务独占 1 张 H100，产出简化网格、UV 和法线贴图后经共享存储交给 TextureGen 服务；后者在默认模式下使用 2 张 H100 分跑 CFG 正负分支，Flash 模式则只需 1 张 H100。

当 TextureGen 的 GPU 正在执行 `12.63s` 的多视角去噪时，CPU 与辅助 CUDA 流已经在后台并行完成了反投影映射预计算（`1.93s`）和三维 KD-Tree 构建（`0.24s`）。等扩散采样与逐视角超分结束，数据结构已经就绪，只需 `0.21s` 即可合并输出最终贴图。

![End-to-end latency](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table07-end-to-end-latency.webp)

计入 `0.65s` 的输入图前景分割后，默认 AssetGen 端到端挂钟耗时为 `30.10s`，Flash 模式为 `13.95s`，而四款商业 3D 生成基线（Commercial Models A–D）普遍落在 `55s` 至 `110s` 区间。

![AssetGen Flash gallery](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig10-flash-gallery.webp)

上图展示了 14 秒 Flash 模式产出的魔法森林主题资产，在跳过精炼阶段与 2K 超分后，仍保持了可用的轮廓完整度与贴图锐度，适合高频草稿预览和智能体循环迭代。

### 端到端延迟的累进优化阶梯

![Latency ablation](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table08-latency-ablation.webp)

上表在标准测试资产上完整记录了系统从未优化基线 `220.83s`（几何 `103.15s` + 纹理 `117.68s`）压降 86% 耗时的累进账本：

| 管线模块 | 累进优化项 | 阶段耗时变化 | 单步节省 |
| --- | --- | --- | --- |
| MeshGen + 几何 | CPU 减面替换为 `CuMesh` GPU 减面 | `103.15s` → `86.10s` | `17.05s` |
| MeshGen + 几何 | 渐进式蒸馏与 CFG 折叠（120 步 → 30 步） | `86.10s` → `24.85s` | `61.25s` |
| MeshGen + 几何 | FlashAttention-3 + `torch.compile` | `24.85s` → `17.30s` | `7.55s` |
| MeshGen + 几何 | 异步 I/O 与驻留内存传输 | `17.30s` → `15.20s` | `2.10s` |
| MeshGen + 几何 | 并行化 `xatlas` UV 分割 | `15.20s` → `13.10s` | `2.10s` |
| MeshGen + 几何 | Blender 烘焙替换为 DRTK GPU 烘焙 | `13.10s` → `12.25s` | `0.85s` |
| TextureGen | 多视角流模型渐进蒸馏 | `117.68s` → `37.45s` | `80.23s` |
| TextureGen | FA3 + `torch.compile` + FP8/INT8 量化 | `37.45s` → `25.60s` | `11.85s` |
| TextureGen | 反投影映射与 KD-Tree 后台异步重叠 | `25.60s` → `22.15s` | `3.45s` |
| TextureGen | DRTK 替换 Blender 渲染 10 视角条件图并优化反投影 | `22.15s` → `19.90s` | `2.25s` |
| TextureGen | 双卡 H100 并行切分 CFG 正负分支 | `19.90s` → `17.85s` | `2.05s` |

这份账本拆出了两段降耗来源：算法蒸馏吃掉了两段管线中最大头的 141 秒，把系统拉进 40 秒区间；随后全靠 GPU 图形算子替换、编译量化与异步重叠，才真正压进 30 秒交互线。

## 基准评测与不同路线的效果对比

在技术美术精选的 101 个高质量资产基准 AssetBench 上，评测同时覆盖三维体素重合度（IoU / Chamfer）与参考图对齐保真度（VLM 语义核验与 GT-CLIP）。

![AssetBench quantitative results](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table09-assetbench.webp)

![Commercial baseline comparison](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig06-commercial-comparison.webp)

Commercial Model B 在纯体素重叠度上略占优势，但 AssetGen 在 VLM 语义一致性（`88.58`）和参考图外观保真度（GT-CLIP `91.61`）上排在首位，生成贴图的色彩还原与纹理锐度更贴近原图。

![CharacterBench results](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table10-characterbench.webp)

在重点检验五官、手指与服饰的 CharacterBench 上，默认 AssetGen 在正脸质量（`3.21`）、面部 CLIP 对齐（`84.89`）、面部参考相似度（`85.94`）和手指结构还原度（`72.42`）四项指标上均居首位。对比默认版与 Flash 版，跳过 16384-token 精炼与 1022px 高清 DINOv2 条件后，正脸评分从 `3.21` 降至 `2.73`，从数据上验证了空间锚点精炼对高频局部结构的贡献。

![Human evaluation](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-table11-human-eval.webp)

在 195 个资产的 1～5 分制双盲人工评分中，默认 AssetGen 的整体质量（`3.45`）、几何质量（`3.47`）和纹理质量（`3.35`）均位列第一，同时交付时间不到商业基线的一半。

![Trellis 2 comparison](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig07-trellis2-comparison.webp)

与 [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) 的并排对比更直接地体现了路线差异。TRELLIS.2 按默认推荐配置导出的网格约含 100 万多边形，依靠高密几何承载细节；AssetGen 经 `CuMesh` 简化后平均仅保留约 **23K 多边形**，面数只有对方的 $1/43$，其余表面凹凸交由 271ms 烘焙的切线法线贴图和 2K 彩色贴图呈现。渲染结果上，低模加贴图组合在立体感和表面锐度上与百万面高模基本持平，却可直接导入移动端渲染管线。

### 主题资产与实拍照片鲁棒性

为了检验高模法线烘焙对不同表面质地的还原能力，论文展示了沙雕与冰雪两类差异较大的主题画廊。沙雕侧重细腻颗粒与浅浮雕轮廓：

![AssetGen sand gallery](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig08-gallery-sand.webp)

冰雪主题则更考验锐利折面和冷色调光泽在不同视角下的连贯性：

![AssetGen ice gallery](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig09-gallery-ice.webp)

除了干净的合成参考图，作者还直接输入了手机随手拍的真实世界照片。面对复杂环境光、杂乱背景残留的前景分割毛刺乃至局部遮挡，系统仍能补全出结构完整的低模资产：

![Real-world input results](/images/blog/assetgen-deployable-3d-asset-generation/assetgen-fig11-real-world-inputs.webp)

## 工程局限与单图 3D 路线取舍

放到真实生产环境中审视，AssetGen 还有三项明确的边界：
- **拓扑尚不支持骨骼动画**：`CuMesh` 减面产出的是不规则三角网格，缺少角色绑定所需的环状边流，关节弯曲时容易出现折痕。
- **未分解完整 PBR 通道**：TextureGen 只输出合成彩色贴图，未分离金属度与粗糙度；强动态光源重光照需参考 Meta 3D AssetGen (2024) 或 [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/)。
- **单视角背面欠约束**：输入仅包含物体正面时，背面的非对称机关或复杂文字仍依赖模型先验补全。

将本站精读过的四篇单图 3D 资产工作放在同一张坐标系里，各条路线在速度、几何上限与可部署性上的侧重各不相同：

| 代表工作 | 典型耗时 | 核心路线 | 交付形态与侧重点 |
| --- | --- | --- | --- |
| [SF3D](/blog/sf3d-stable-fast-3d-mesh-reconstruction-paper-reading/) | `0.5s` | 单次前馈 DINOv2 + $384\times 384$ 三平面 + DMTet | 箱体投影 UV、基础粗糙度/金属度与去光照贴图，适合超低延迟预览，背面细节受限 |
| [TripoSG](/blog/triposg-high-fidelity-3d-shape-synthesis-paper-reading/) | 数十秒 | 4B MoE + 2M 清洗数据 SDF 流匹配 | 专注纯几何白模细节与锐利法线，不内建减面、UV 与法线烘焙 |
| [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) | `3～60s` | 无场 O-Voxel + 16x SC-VAE 4B 流匹配 | 突破水密假设，原生同时生成开放/非流形几何与四通道 PBR 材质 |
| **AssetGen** | `14s / 30s` | 两阶段 VecSet 扩散蒸馏 + 全 GPU 图形管线 | 严控 5K～23K 面数，交付带烘焙法线与三维修补 UV 图集的引擎即用低模 |

AssetGen 没有把所有难题都塞进生成模型内部，而是沿用图形工业成熟的“高模生细节、低模跑渲染、法线贴图做桥接”契约，再把整条传统几何与贴图后处理搬进 GPU 并与扩散去噪重叠调度。

## 参考资料

- Dilin Wang, Xiaoyu Xiang, Kihyuk Sohn, Tom Monnier, Yu-Ying Yeh, Thu Nguyen-Phuoc, Jiawen Zhang, Yuchen Fan, Antoine Toisoul, Hyunyoung Jung, Prithviraj Dhar, Michael Bunnell, Nikolaos Sarafianos, Chuhang Zou, Roman Shapovalov, Andrea Vedaldi, Rakesh Ranjan, [AssetGen: Deployable 3D Asset Generation at Interactive Speed](https://arxiv.org/abs/2605.26137), arXiv:2605.26137v1（[PDF](https://arxiv.org/pdf/2605.26137)、[HTML](https://arxiv.org/html/2605.26137v1)）.
- 前代与对比系统：[Meta 3D AssetGen (2024)](https://arxiv.org/abs/2407.02445)、[TRELLIS.2](https://arxiv.org/abs/2512.14692)、[3DShape2VecSet (SIGGRAPH 2023)](https://arxiv.org/abs/2301.11445)
- 底层几何与系统加速组件：[CuMesh](https://github.com/visualbruno/CuMesh)、[xatlas](https://github.com/jpcy/xatlas)、[DRTK (Differentiable Rasterization Toolkit)](https://github.com/facebookresearch/DRTK)、[FlashAttention-3](https://tridao.me/publications/flash3/flash3.pdf)
