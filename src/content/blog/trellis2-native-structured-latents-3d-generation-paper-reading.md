---
title: "TRELLIS.2 论文精读：O-Voxel、Sparse Compression VAE 与 4B 参数 3D 生成模型"
description: "精读 Native and Compact Structured Latents for 3D Generation 如何通过 O-Voxel、稀疏压缩 VAE、PBR 材质建模与大规模 flow matching 实现高质量 3D 资产生成"
pubDate: "2026-07-07T10:59:40+08:00"
updatedDate: "2026-07-07T10:59:40+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Generation"
  - "Computer Vision"
  - "Generative AI"
  - "3D Assets"
  - "Code Reading"
draft: false
---

二维图像生成无论是扩散模型还是流匹配，都可以直接建立在规则像素网格上，因为自然图像在拓扑上只是平整的矩形平面。进入三维世界后，这套规则假设立刻失效。

真实美术资产里到处是不符合封闭流形假设的结构：单层植物叶片属于没有厚度的开放曲面，锁子甲布满非流形边与细密孔洞，涡轮发动机内部嵌套着多层不可见叶片。角色护目镜与金属胸甲还同时依赖基础色、金属度、粗糙度与不透明度四套物理材质通道。若底层表示强行把网格转成水密符号距离场，或在生成白模后再靠多视角贴图补色，树叶在进模型前就会被吹厚，内部结构会被封死，高光与阴影也会混进贴图接缝。

微软亚洲研究院与清华大学等团队在 [Native and Compact Structured Latents for 3D Generation](https://arxiv.org/abs/2512.14692)（[PDF](https://arxiv.org/pdf/2512.14692)、[项目主页](https://microsoft.github.io/TRELLIS.2/)、[官方代码](https://github.com/microsoft/TRELLIS.2)、[模型权重](https://huggingface.co/microsoft/TRELLIS.2-4B)）中提出 **TRELLIS.2**。它把底层表示替换为不依赖连续场的稀疏体素 O-Voxel，用 16 倍空间下采样的稀疏卷积自编码器压低序列长度，再以三阶段 4B 参数流匹配模型联合生成几何与 PBR 材质。单张 H100 上，模型生成 $512^3$、$1024^3$ 与 $1536^3$ 资产分别耗时约 3 秒、17 秒与 60 秒。

## 表示层瓶颈与解耦流水线

现有三维生成路线在复杂拓扑、原生材质与潜空间紧凑度三者之间始终难以兼顾：

| 表示形式 | 代表工作 | 主要优势 | 生成与资产交付限制 |
| --- | --- | --- | --- |
| 显式三角网格 | PolyGen、MeshGPT | 渲染管线原生通用，可表达锐利边缘与薄片 | 拓扑连接离散，序列随面数剧增，难以扩展到百万面资产 |
| 连续隐式场 | 3DShape2VecSet、Michelangelo、Craftsman、TripoSG | 连续函数易于回归，表面平滑 | 依赖内外分明的水密流形假设，处理薄片、开放面或内腔时必须加厚或封孔 |
| 三平面 / 3DGS | LRM、TripoSR、LGM、前代 TRELLIS | 前馈速度快，新视角合成指标高 | 缺乏干净显式表面，转网格易出现阶梯或气泡，多视角烘焙易留接缝 |
| 高密稀疏等值面 | SparseFlex、FlexiCubes | 局部几何还原度高，可改写开放结构 | 空间压缩率不足，SparseFlex 在 $1024^3$ 下仍需 **225K 个 Token** |

如果表示层在预处理阶段就丢掉了开放边界与物理通道，后端继续堆叠 Transformer 参数量也补不回前端损失的信息。

![Fig. 1: TRELLIS.2 teaser](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig01-teaser.webp)

上图概括了 TRELLIS.2 在表示层带来的变化。左图的 $1536^3$ 涡轮引擎重建中，叶片边缘、镂空孔洞与嵌套转子在多级分辨率下保持独立，未出现隐式场常见的孔洞粘连。中图的机械角色直接输出与几何同源对齐的 Base Color、Metallic、Roughness 与 Alpha 四个 PBR 通道，玻璃面罩半透明效果与金属高光由潜变量直接解码。右图的 Token 数与表面重建质量曲线中，TRELLIS.2 落在左上角前沿，在更少 Token 预算下重建质量高于 Dora、Direct3D-S2、SparseFlex 与前代 TRELLIS。

![Fig. 2: TRELLIS.2 method overview](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig02-method-overview.webp)

围绕这一思路，系统把三维资产生成拆成三个独立环节：

```text
训练方向：原生 3D 资产 (Mesh + PBR) ──[代数互转]──> O-Voxel ──[SC-VAE 编码]──> 紧凑 SLat ──> 训练 Flow Models
推理方向：条件输入图像 ──[三阶段 Flow]──> 预测 SLat ──[SC-VAE 解码]──> 重建 O-Voxel ──[瞬时还原]──> 标准 GLB
```

**计算几何负责拓扑无损，稀疏卷积负责压低序列长度，大规模 Transformer 专心学习条件分布。**

## 无场表示 O-Voxel 与确定性互转

传统 Marching Cubes 或 Dual Contouring 需要在体素格点上定义带正负号的符号距离场（SDF），再找过零点提取表面。一旦遇到没有厚度的树叶或布料，表面两侧都属于外部正号，格点不发生符号翻转，连续场方法便会直接漏掉整张薄片。

TRELLIS.2 彻底弃用连续标量场，提出 **O-Voxel**（Omni-Voxel），仅在表面穿过的 $L$ 个有效稀疏体素上记录特征元组，空白体素不占内存：

$$
f=\{(f_i^{\text{shape}}, f_i^{\text{mat}}, p_i)\}_{i=1}^{L}, \qquad p_i \in \{0,1,\ldots,N-1\}^3.
$$

其中 $p_i$ 是第 $i$ 个有效体素在 $N\times N\times N$ 网格中的整数坐标。

![Fig. 3: O-Voxel conversion](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig03-ovoxel-conversion.webp)

在同一体素坐标 $p_i$ 上，O-Voxel 并行存放几何特征 $f_i^{\text{shape}}$ 与材质特征 $f_i^{\text{mat}}$。

几何侧采用灵活对偶网格（Flexible Dual Grid）。每个有效体素只放 1 个对偶顶点，局部相对坐标为 $v \in [0,1]^3$；格点正负号被替换为 3 个布尔标志 $\delta \in \{0,1\}^3$，直接记录该体素沿 X、Y、Z 正方向的三条网格棱边是否被真实表面穿过。某条棱边点亮 $\delta=1$ 后，环绕这条棱边的 4 个相邻对偶顶点便连成一个空间四边形，再由一个正标量权重 $\gamma \in \mathbb{R}_{>0}$ 决定沿哪条对角线切成两个三角形。单个体素的几何描述仅含 7 个数值：

$$
f^{\text{shape}} = (v, \delta, \gamma) \in \mathbb{R}_{[0,1]}^3 \times \mathbb{B}^3 \times \mathbb{R}_{>0}.
$$

不论穿过体素的是封闭实体、单层薄片，还是三片网格相交的非流形 T 型接缝，只要碰到棱边就触发 $\delta=1$ 并连面，不再依赖内外水密性。

材质侧在完全相同的稀疏坐标 $p_i$ 上存放 6 维物理材质向量，分别对应 RGB 基础色 $c$、金属度 $m$、粗糙度 $r$ 与不透明度 $\alpha$：

$$
f^{\text{mat}} = (c, m, r, \alpha) \in \mathbb{R}_{[0,1]}^3 \times \mathbb{R}_{[0,1]} \times \mathbb{R}_{[0,1]} \times \mathbb{R}_{[0,1]}.
$$

几何与材质共享同一套体素索引，物理属性直接附着在表面体素上，从表示层避开了多视角贴图投影错位与接缝问题。

### 开放边界 QEF 与双向几何互转

正向转换把任意三角网格转成 O-Voxel，核心是确定每个体素内对偶顶点 $v$ 的精确位置。若直接把 $v$ 放在体素中心，还原网格会产生严重锯齿。

![Algorithm 1: Mesh-to-O-Voxel conversion](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-algorithm01-mesh-to-ovoxel.webp)

经典对偶轮廓法通过最小化二次误差函数（QEF）保住锐角：原网格三角形 $T$ 与体素棱边交于点 $q_k$，单位法向量为 $n_k$，算法要求对偶顶点 $v$ 尽量落在各切平面 $(v - q_k)\cdot n_k = 0$ 上，总误差写作：

$$
E_{\text{surf}}(v) = \sum_k \left((v - q_k)\cdot n_k\right)^2 = v^\top A_{\text{surf}} v - 2 b_{\text{surf}}^\top v + c_{\text{surf}}.
$$

总平方距离的极小值落在多个切平面的交线上，从而保住棱角。但遇到只隶属于单个三角形的开放边界边时，例如叶片边缘或衣领口，曲面停在体素内部且缺少另一侧平面约束，传统 QEF 会让对偶顶点在边界处发散漂移。

**Algorithm 1 第 11～16 行专门为开放边界边 $e_{\text{open}}$ 加入了点到直线的距离约束项。** 设开放边界的单位方向向量为 $d$、边上一点为 $p$，构造垂直于边界方向的投影矩阵 $\bar{D} = I - d d^\top$，最小化 $\|\bar{D}(v - p)\|_2^2$ 把对偶顶点拉回开放边直线，再叠加防止矩阵奇异的正则项 $\lambda_{\text{reg}}\|v - \bar{q}\|_2^2$。整套转换无需神经网络拟合或梯度下降，只需逐体素解一个 $3\times 3$ 线性方程组 $A_v v = b_v$，单核 CPU 耗时不到 `0.2 秒`。

![Algorithm 2: O-Voxel-to-Mesh conversion](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-algorithm02-ovoxel-to-mesh.webp)

反向转换在 GPU 上不到 `10 ms` 即可完成。算法将每个体素的局部坐标 $v_i$ 加上整数偏移 $p_i$ 还原为全局顶点，遍历所有 $\delta=1$ 的相交棱边连出四边形 $(w_0, w_1, w_2, w_3)$，再根据切分权重 $\gamma$ 选定对角线 $(w_0, w_2)$ 或 $(w_1, w_3)$ 输出显式三角网格。

### 纹理与体素材质的双向对齐

材质转换同样是纯确定性的几何操作。

![Algorithm 3: Texture-to-O-Voxel conversion](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-algorithm03-texture-to-ovoxel.webp)

将带贴图的资产转为 O-Voxel 时，算法定位穿过每个有效体素的原网格三角形，把体素中心正交投影到三角形表面求出重心坐标与对应 UV，从原资产 PBR 贴图采样 $(c, m, r, \alpha)$ 并按投影距离加权平均写入体素，全程耗时不到 `0.1 秒`。

![Algorithm 4: O-Voxel-to-Texture conversion](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-algorithm04-ovoxel-to-texture.webp)

反向导出提供两条路径。快速预览走 Vertex Mode，直接做三线性插值把 PBR 属性写入网格顶点，耗时不到 `10 ms`。正式交付 GLB 资产则走 Map Mode，先用 `CuMesh` 或 `xatlas` 展开 UV，再把每个有效纹素反查回三维坐标，从稀疏材质体三线性插值烘焙出高清 PBR 贴图。

## 16 倍压缩的 SC-VAE 与算子加速

即便 O-Voxel 只保留表面体素，一个 $1024^3$ 资产仍包含 **30 万～50 万个有效体素**。直接把这么长的序列送进 $\mathcal{O}(L^2)$ 全局自注意力，单步前向就会耗尽显存。

TRELLIS.2 因此构建了全稀疏卷积的 **Sparse Compression VAE**（SC-VAE），在三个空间维度上同步执行 16 倍下采样，将 $1024^3$ 网格折叠进 $64^3$ 稀疏潜空间，每个位置保留 32 维通道，记作 `f16c32`：

$$
z = E_\phi(f), \qquad \hat f = D_\theta(z).
$$

经过 16 倍下采样，单个 $1024^3$ 资产被压缩为约 **9.6K 个结构化潜变量 Token**（SLat），落入现代 FlashAttention 与 DiT 的舒适区间。

### 稀疏残差缩放与两阶段训练

每 $16\times 16\times 16 = 4096$ 个子体素折叠为 1 个潜变量 Token，普通步长卷积和池化很容易把锐利棱角与细密纹理抹平。

![Fig. 4: SC-VAE architecture](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig04-scvae-architecture.webp)

作者在 SC-VAE 里做了两项结构调整。一是**稀疏残差自编码上下采样层**：下采样时在常规步长稀疏卷积之外，旁路并行一条无参数的 Space-to-Channel + Channel Averaging 直通路径，把 $2\times 2\times 2$ 子块直接折叠进通道维并按组求平均加回输出；上采样则对称执行通道复制与 Channel-to-Space 展开，并配合预测出的子体素存在性剪枝掩码 $\rho$ 删掉空白分支。

二是优化稀疏残差块：三维子流形稀疏卷积 $3\times 3\times 3$ SubMConv 需要查哈希表检索 27 个邻居，访存代价远高于逐点线性层。作者把传统 ResBlock 的两次稀疏卷积精简为 **1 次 SubMConv 搭配两层宽通道逐点 MLP**，把空间聚合后的非线性计算转移到高吞吐矩阵乘上。

![Table 4: SC-VAE architecture](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table04-scvae-architecture.webp)

按上表配置，SC-VAE 从 `1x` 的 64 通道经四级下采样升至 `16x` 的 1024 通道再投到 32 维潜空间，总参数量约 **800M**，其中编码器约 354M、解码器约 474M。这套重型稀疏自编码器扛下了空间压缩与局部拓扑还原的主要压力。

训练分两阶段推进。第一阶段在 $512^3$ 数据上直接做特征回归：对偶顶点偏移 $v$ 用均方误差，棱边标志 $\delta$ 与剪枝掩码 $\rho$ 用二元交叉熵，PBR 材质用 $\ell_1$ 损失，外加潜空间 KL 正则：

$$
\mathcal{L}_{s1}
= \lambda_v \|\hat v - v\|_2^2
+ \lambda_\delta \operatorname{BCE}(\hat \delta,\delta)
+ \lambda_\rho \operatorname{BCE}(\hat \rho,\rho)
+ \lambda_{\text{mat}}\|\hat f^{\text{mat}}-f^{\text{mat}}\|_1
+ \lambda_{\text{KL}}\mathcal{L}_{\text{KL}}.
$$

第二阶段转入高分辨率可微渲染微调。切分权重 $\gamma$ 的误差与顶点微小抖动在特征数值上不明显，连成网格打光后却容易暴露。模型直接把解码出的 O-Voxel 可微转为三角网格，渲染多视角掩码、深度、法线与 PBR 着色图，叠加 $\ell_1$、SSIM 与 LPIPS 感知损失：

$$
\mathcal{L}_{s2}=\mathcal{L}_{s1}+\mathcal{L}_{\text{render}}.
$$

SC-VAE 的架构消融直接验证了这几项改动的效果：

![Table 3: SC-VAE ablation](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table03-scvae-ablation.webp)

在 `f16c32` 主配置上，撤掉稀疏残差上下采样直通路径后，Toys4K 网格距离 MD 从 `0.56` 升至 `0.65`，严格表面重合度 $\text{F1}_{1\text{e-}8}$ 下降近 4 个百分点；退回传统双卷积残差块不仅拖慢访存，重建指标也同步回落。横向对比三档压缩率，`f8c16` 需 26.8K Token，`f32c64` 虽压到 1.5K Token 但 MD 恶化至 `1.44`，`f16c32` 约 6.2K Token 的开销正好平衡了序列预算与重建精度。

### FlexGEMM 稀疏卷积算子

800M 参数的全稀疏卷积跑到 $1024^3$ 乃至 $1536^3$ 时，通用库 `spconv`、`torchsparse` 或 `fvdb` 会遭遇显存与带宽瓶颈。传统实现普遍采用“Gather 收集邻居到临时缓冲 → cuBLAS GEMM → Scatter 写回”三步拆分，中间缓冲区读写频次高，分辨率一高就容易触发显存溢出。

![Fig. 9: FlexGEMM speed comparison](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig09-flexgemm-speed.webp)

作者用 Triton 和 CUDA 重写了 **FlexGEMM** 后端，通过三项底层优化支撑高分辨率稀疏训练与推理：

- **掩码隐式矩阵乘**：取消显式 Gather/Scatter 缓冲区，核函数加载寄存器瓦片时按预计算邻域偏移直接读入输入特征，把多次全局显存往返融成单次核函数。
- **格雷码空间排序**：按三维格雷码重排有效体素，相邻格子的二进制编码仅差 1 bit，使空间邻近体素在显存物理地址上聚拢，提升 L2 缓存命中率。
- **Split-K 并行归约**：面对稀疏度高、有效体素偏少导致 SM 利用率不足的层，沿归约维拆分子任务喂满张量核心。

## 三阶段流匹配与级联生成

SLat 由两部分组成：哪些体素坐标 $p_i$ 非空，以及这些坐标上挂载的 32 维几何潜变量 $z^{\text{shape}}$ 与 32 维材质潜变量 $z^{\text{mat}}$。因为不同资产的有效体素分布各不相同，稀疏 Transformer 必须先知道有效坐标位置才能启动采样。

TRELLIS.2 按物理因果顺序串联了三个 **1.3B 参数 DiT**，总参数量约 4B：

```text
输入参考图像 (DINOv2 特征)
  ├─> Sparse Structure Flow (1.3B) ──> 预测 64^3 网格上的有效体素骨架 {p_i}
  ├─> Shape SLat Flow (1.3B)       ──> 在骨架 {p_i} 上生成几何潜变量 z_shape ──> 解码几何网格
  └─> Material SLat Flow (1.3B)    ──> 拼接归一化 z_shape 生成 z_mat        ──> 解码 PBR 通道
```

第一阶段在 $64^3$ 稠密空间经 $4\times$ 压缩后的 $16^3 = 4096$ 个固定 Token 上运行，只回答“物体占据了哪些体素”，解码出稀疏坐标集合 $\{p_i\}$。第二阶段仅在 $\{p_i\}$ 上初始化噪声，生成 32 维几何潜变量 $z^{\text{shape}}$。第三阶段在同一坐标集合上把归一化后的 $z^{\text{shape}}$ 沿通道维直接拼接进输入（`concat_cond`，输入投影变为 `Linear(32+32, 1536)`），在已知局部凹凸起伏与边界的前提下生成 32 维材质潜变量 $z^{\text{mat}}$。

![Table 5: Generative model architecture](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table05-generative-model-architecture.webp)

三个流模型复用同一套纯编码器 DiT 骨架：30 层 Transformer Block、隐藏维度 1536、12 个注意力头、前馈维度 8192，统一引入三维旋转位置编码（3D RoPE）与 QK-Norm 稳定半精度大规模训练。

### 条件流匹配与测试期分辨率扩展

三个阶段均采用直线路径的条件流匹配（Conditional Flow Matching）目标。设真实样本为 $x_0$、高斯噪声为 $\epsilon \sim \mathcal{N}(0, I)$，时间步 $t \in [0,1]$ 上的插值状态与常数速度场为：

$$
x(t) = (1-t)x_0 + t\epsilon, \qquad v(x,t)=\nabla_t x=\epsilon-x_0.
$$

网络 $v_\theta$ 在图像条件与时间步下回归该速度场：

$$
\mathcal{L}_{\text{CFM}}(\theta)
= \mathbb{E}_{t,x_0,\epsilon}
\left\|v_\theta(x(t),t)-(\epsilon-x_0)\right\|_2^2.
$$

![Fig. 8: Test-time scaling](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig08-test-time-scaling.webp)

依托 SC-VAE 的多级稀疏解码结构，模型在测试期支持 `1024_cascade` 与 `1536_cascade` 级联扩展。生成超高分辨率资产时，不必直接在大网格上盲目起手：系统先用 $512^3$ 几何流模型生成 $32^3$ 基础几何潜变量以稳住整体比例，再借解码器上采样层预测 $64^3$ 或 $96^3$ 下的有效坐标作为锚点，引导高分辨率流模型补齐高频几何与材质细节。

### 节点树清洗与真 PBR 语料

如果训练语料里混入大量把高光和阴影烘死在漫反射图里的假材质模型，材质流模型就学不出正确的金属度与粗糙度分解。

![Table 6: Dataset composition](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table06-dataset.webp)

作者从 TexVerse、Objaverse-XL、ABO 与 HSSD 汇总了 `976,736` 个几何可用资产，但仅放行 **`737,962` 个资产进入材质训练集**，淘汰了约 23.8 万个模型并整库剔除了 3D-FUTURE。筛选依托一套 Blender 着色器节点树静态解析脚本：只有实际采用标准 Principled BSDF 金属度-粗糙度工作流、且物理通道存在有效变化的资产才导出 PBR 贴图；仅贴了一张烘焙 RGB 图的模型只参与几何训练，避免污染材质分支。

## 重建、单图生成与人工评测

Table 1 在 Toys4K 与野外复杂资产集 Sketchfab Featured 上检验了表面距离 `MD`/`CD`、严格重合度 $\text{F1}_{1\text{e-}8}$/$\text{F1}_{1\text{e-}6}$ 及法线渲染指标。

![Table 1: Reconstruction comparison](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table01-reconstruction.webp)

两组对照直接反映了 O-Voxel 与 SC-VAE 的收益。对比 $1024^3$ 的 `SparseFlex 1024`，后者每个资产消耗 `225.0K` Token，Toys4K 的 MD 为 `0.90`、A100 解码耗时 `0.785 秒`；**`TRELLIS.2 (Ours 1024)` 只用 `9.6K` Token**（不到对方的 $1/23$），就把 MD 压低到 `0.22`，Sketchfab 上的 $\text{F1}_{1\text{e-}8}$ 从 `54.89` 提升至 `65.37`，解码时间缩至 `0.301 秒`。对比同样消耗约 9.5K Token 的前代 `TRELLIS`，后者在 Toys4K 上的 MD 高达 `3.31`、$\text{F1}_{1\text{e-}8}$ 仅 `31.49`；升级为无场 O-Voxel 与 SC-VAE 后，同规模 Token 下的重建误差降低了一个数量级以上。

单图转三维资产的生成效果如下：

![Fig. 5: Generated assets](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig05-generated-assets.webp)

在层叠盆栽叶片、镂空铁艺灯笼与玻璃罩微缩景观这类包含薄片、空腔和半透明材质的样例上，模型能同步给出干净的法线几何与分离的四通道 PBR 贴图。定量基准上，TRELLIS.2 在语义对齐、法线对齐和三维原生多模态指标上均高于对比方法：

![Table 2: Image-to-3D generation results](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table02-generation.webp)

具体而言，模型在 CLIP 上拿到 `0.894`、法线图对齐 CLIP-N 拿到 `0.758`、三维多模态表征 ULIP-2 与 Uni3D 分别达到 `0.477` 和 `0.436`。与同类单图生成模型的横向视觉对比也印证了薄片边界与复杂孔洞上的差异：

![Fig. 6: Generation comparison](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig06-generation-comparison.webp)

因为第三阶段 `Material SLat Flow` 天然以几何潜变量 $z^{\text{shape}}$ 为条件，拿到现成三维白模和参考图时，只需经几何编码器编码白模，就能单独调用第三阶段生成三维原生 PBR 材质。相比 Hunyuan3D-Paint、TEXGen 等先多视角画二维图再投影拼接的方案，体素潜空间内直接生成的材质避开了侧面拉伸模糊与视图接缝。

![Fig. 7: PBR texture generation](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig07-pbr-texture-generation.webp)

论文还组织了 40 名受试者对 100 组提示词的双盲人类偏好评测，界面分别并排呈现带完整 PBR 渲染的整体质量与纯几何法线质量供盲选投票：

![Fig. 10: User study interface](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-fig10-user-study-interface.webp)

统计结果显示，**TRELLIS.2 在整体质量与几何质量上分别获得 `66.5%` 与 `69.0%` 的偏好比例**，高于 Hunyuan3D 2.1 的 `16.3% / 12.2%` 与 Step1X-3D 的 `7.4% / 5.2%`。

![Table 7: User study statistics](/images/blog/trellis2-native-structured-latents-3d-generation/trellis2-table07-user-study.webp)

## 源码实现与路线取舍

官方仓库 [`microsoft/TRELLIS.2`](https://github.com/microsoft/TRELLIS.2) 将底层表示算子与上层生成管线做了明确隔离。

底层表示被封装为独立的 Python/C++/CUDA 包 [`o-voxel/`](https://github.com/microsoft/TRELLIS.2/tree/main/o-voxel)。其中 `mesh_to_flexible_dual_grid` 与 `flexible_dual_grid_to_mesh` 对应双向几何互转，`textured_mesh_to_volumetric_attr` 对应纹理体素化，`o_voxel.serialize.encode_seq` 负责空间填充曲线序列化，`o_voxel.postprocess.to_glb` 则串联起网格清理、`CuMesh` 减面、UV 展开、体素材质插值烘焙与 GLB 打包。

推理入口 [`trellis2/pipelines/trellis2_image_to_3d.py`](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py) 中的 `Trellis2ImageTo3DPipeline.run()` 按三阶段顺序推进：

```text
preprocess_image -> get_cond (512 / 1024 视觉条件)
  -> sample_sparse_structure (采样稀疏坐标 coords)
  -> sample_shape_slat / sample_shape_slat_cascade (采样或级联生成几何潜变量)
  -> sample_tex_slat (拼接归一化 shape_slat 采样材质潜变量)
  -> decode_latent (SC-VAE 解码网格与 6 通道 PBR 属性体)
```

源码里还有两处面向线上稳定运行的工程保护。一是在 [`sample_shape_slat_cascade()`](https://github.com/microsoft/TRELLIS.2/blob/main/trellis2/pipelines/trellis2_image_to_3d.py) 做 $512^3 \rightarrow 1024^3 / 1536^3$ 级联上采样时设置了动态 Token 预算阈值 `max_num_tokens`：遇到灌木丛等表面繁密的物体导致派生体素激增时，代码实时统计 Token 数量并在超限后自动回退目标分辨率，防止 OOM 崩溃。二是在 [`example.py`](https://github.com/microsoft/TRELLIS.2/blob/main/example.py) 中，渲染或导出前会调用 `mesh.simplify(16777216)` 控制面数以适配 `nvdiffrast` 光栅化上限；导出 GLB 默认把材质设为 `OPAQUE` 避免普通查看器出现半透明排序错误，但模型预测的 `alpha` 通道仍完整烘焙在贴图第 4 通道里，进 Blender 或游戏引擎只需连上 Opacity 输入即可启用。

把 TRELLIS.2 放进现有的三维生成与建模路线中，不同方案的取舍边界也很明确。对比连续 SDF 潜空间流匹配 [TripoSG](/blog/triposg-high-fidelity-3d-shape-synthesis-paper-reading/)，后者以无序点集潜向量配合法线梯度与 Eikonal 正则见长，擅长封闭流形与锐利边缘；TRELLIS.2 则借空间对齐的 O-Voxel 打破水密限制，并把四通道 PBR 纳入同一潜空间。

对比面向实时交付与极速重建的 [AssetGen](/blog/assetgen-deployable-3d-asset-generation-paper-reading/) 与 [SF3D](/blog/sf3d-stable-fast-3d-mesh-reconstruction-paper-reading/)，TRELLIS.2 优先拉高原生物理资产的质量上限，原始解码网格常达数十万至上百万面，需要较重的 `to_glb` 减面与 UV 烘焙；AssetGen 侧重在 14～30 秒内产出严守 23K 面预算的引擎低模，SF3D 则瞄准 0.5 秒单次前向快速重建。至于 [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) 与 [Diorama](/blog/diorama-zero-shot-single-view-3d-scene-modeling-paper-reading/) 这类检索配准系统，它们解决如何从已有资产库挑出标准 CAD 模型并求取 9D 位姿摆入场景；当资产库缺货时，TRELLIS.2 负责从单张图直接补出带 PBR 材质的 GLB 资产。

落地这套架构有三处现实门槛：800M SC-VAE 与 4B 级联流模型本身算力开销不小，高分辨率依赖定制 FlexGEMM 算子栈维护，原始高面数网格到游戏级低模拓扑仍离不开独立后处理管线。但把拓扑表达、稀疏压缩和概率生成彻底拆开后，三维基础模型不再受限于水密连续场的先天失真。

## 参考资料

- Jianfeng Xiang, Xiaoxue Chen, Sicheng Xu, Ruicheng Wang, Zelong Lv, Yu Deng, Hongyuan Zhu, Yue Dong, Hao Zhao, Nicholas Jing Yuan, Jiaolong Yang, [Native and Compact Structured Latents for 3D Generation](https://arxiv.org/abs/2512.14692), arXiv:2512.14692.
- 官方项目主页与代码仓库：[TRELLIS.2 Project Page](https://microsoft.github.io/TRELLIS.2/)、[microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2)
- 预训练模型与在线演示：[Hugging Face Model (TRELLIS.2-4B)](https://huggingface.co/microsoft/TRELLIS.2-4B)、[Hugging Face Space Demo](https://huggingface.co/spaces/microsoft/TRELLIS.2)
- 前代基线与关联文献：[TRELLIS (CVPR 2025)](https://arxiv.org/abs/2412.01506)、[Dual Contouring (SIGGRAPH 2002)](https://dl.acm.org/doi/10.1145/566570.566586)、[FlexiCubes (SIGGRAPH 2023)](https://arxiv.org/abs/2308.05371)
