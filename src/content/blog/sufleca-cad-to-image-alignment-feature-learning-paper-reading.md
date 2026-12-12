---
title: "SUFLECA 论文精读：大规模 NOC 特征学习、几何一致匹配与零样本 CAD 对齐"
description: "精读 SUFLECA 如何通过 12 数据集 NOC 弱监督、DPT 几何特征、互为 Top-k 对应、各向异性尺度共识和 SupeRANSAC，实现高效的单图 CAD-to-image 9D 对齐"
pubDate: "2026-07-22T14:18:27+08:00"
updatedDate: "2026-07-22T14:18:27+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Vision"
  - "CAD Alignment"
  - "Pose Estimation"
  - "Computer Vision"
  - "Code Reading"
draft: false
---

从室内照片里框出一把椅子，和把一份具体的椅子 CAD 模型摆进相机三维坐标系，难度并不在一个量级。

前者只涉及二维语义识别，后者则要同时解出物体的三维旋转 $R$、平移 $t$ 以及沿长宽高三轴的独立缩放比例 $S$。真实场景里的遮挡、单目深度的局部畸变，以及检索出的白模与实物之间的外观和比例差异，都会直接破坏特征匹配。

卢森堡大学与萨拉戈萨大学团队提出的 [SUFLECA: Scaling Up Feature Learning for CAD-to-image Alignment](https://arxiv.org/abs/2607.15058v1)（[官方代码](https://github.com/snt-arg/SUFLECA)）把问题拆回了特征表示与经典几何配准两部分。模型先借助 12 个数据集的归一化对象坐标弱监督，为冻结视觉基础模型注入三维方位感知，但在推理时丢弃坐标预测头、改用前一层 384 维特征在多视角二维缓存上做双向 Top-k 匹配；随后利用点对平方距离消去未知旋转，用谱图滤波提纯内点再交给 SupeRANSAC 求解。在单张 RTX 5090 上，SUFLECA 平均耗时 `0.53 秒`、占显存 `2.1 GB`，未见 ScanNet 姿态标注便取得 `33.4% / 42.3%` 的零样本对齐准确率。

## 9D 对齐的等距性破缺与路线对比

设候选 CAD 模型在自身规范坐标系下的三维点集为 $\mathcal X_{\mathrm{cad}}$，单图 9D 对齐需要求出把它映射到相机坐标系 $\mathcal X_{\mathrm{cam}}$ 的仿射变换：

$$
\mathcal X_{\mathrm{cam}}=RS\mathcal X_{\mathrm{cad}}+t, \qquad R\in SO(3),\quad S=\operatorname{diag}(s_x,s_y,s_z),\quad t\in\mathbb R^3.
$$

三维旋转 $R \in SO(3)$、三维平移 $t$ 与三轴对角缩放 $S$ 各占 3 个自由度，合计 9 个自由度。引入各向异性尺度 $(s_x, s_y, s_z)$ 是资产库检索场景的必然要求：照片里的双人沙发往往比检索到的标准模型宽了三成，高度与进深却接近；若强行做统一尺度 7D 缩放，拉够宽度就会把靠背拉失真。

允许三轴独立缩放也付出了几何代价：**刚体变换的等距性（Isometry）被打破了**。普通 6D 配准里，模型上相距 0.5 米的两点在相机坐标系下仍相距 0.5 米，单凭欧氏距离不变就能筛掉绝大多数错配；各向异性缩放下，横纵方向拉伸比例各不相同，传统距离比过滤随之失效。

围绕如何求解 $(R, S, t)$，现有工作大致分为三条路线：

| 技术路线 | 代表工作 | 工作方式 | 主要局限 |
| --- | --- | --- | --- |
| 直接姿态回归 | Mask2CAD、Total3D、ROCA 回归分支 | 从检测框特征用 MLP 直接预测位姿参数 | 强依赖目标域 3D 姿态标注，跨域泛化弱，对称物体易回归出折中解 |
| 渲染比对优化 | SPARC、MultiObj-SPARC、FoundationPose 精化 | 迭代渲染 CAD 并与图像掩码或特征做梯度优化 | 单物体耗时常达 2～13 秒，显存开销高，初值偏大或重遮挡易陷入局部极小 |
| 对应匹配加几何配准 | ZeroCAD、Diorama、**SUFLECA** | 神经网络建立 3D-3D 像素对应，RANSAC 求解变换 | 无需目标域 9D 标注，但受限于跨域匹配精度与重复结构外点 |

![SUFLECA 在 ScanNet25k 上的准确率、速度与显存比较](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-fig01-accuracy-runtime-vram.webp)

上图中，SUFLECA 把单实例速度拉到了每秒约 2 个物体、峰值显存压到 2.1 GB，同时零样本准确率跨过了全监督方法的平均虚线。

评测口径需要提前界定清楚。单图 CAD 场景构建由目标检测分割、单目度量深度、CAD 检索与 CAD 对齐四段组成。论文里的“零样本”指**对齐阶段完全不使用 ScanNet25k 的图像或 9D 位姿真值训练**；在 ScanNet25k 主表中，为公平比较对齐器本身，各方法共享上游 ROCA 的检测框和检索模型、SAM2 掩码以及微调过的度量深度。将上游同步换成全零样本检索后的退化情况，后文实验一节会单独分析。

## NOC 弱监督特征塑形

直接拿现成的视觉基础模型做密集匹配，在 CAD 对齐上效果并不理想：原生 DINOv3-L 与 DUNE-B 在 ScanNet25k 上的实例准确率分别只有 `15.1%` 和 `16.6%`。

背后有两重冲突。一是域差：真实房间包含复杂光影、木纹与背景杂物，CAD 渲染图则是干净的漫反射白模，原生特征容易受纹理和光照牵制。二是语义不变性与几何配准目标相悖：对比学习倾向把同类部件映射到相近向量，椅子的左前腿和右后腿在原生特征眼里几乎一样；但在三维配准里，把左前腿连到右后腿会让旋转矩阵直接偏转 $180^\circ$。此外，768～2048 维原生特征在多视图缓存与矩阵内积上开销也偏高。

为了给特征装上方位感，SUFLECA 引入**归一化对象坐标**（Normalized Object Coordinates, NOC）作为辅助训练目标：把每个 CAD 放进 $[0,1]^3$ 标准单位立方体，表面每一点对应唯一三维坐标 $\mathbf n=(x,y,z)\in[0,1]^3$。长相相同的左前腿和右后腿在 NOC 空间里位置截然不同，同一曲面上的相邻像素坐标则平滑连续。

### 十二数据集构建与反投影清洗

早期 ZeroCAD 也用过 NOC 监督，但仅覆盖 9 个类别、30 万张干净单物体合成图，遇到真实房间遮挡容易失效。SUFLECA 整合了 9 个真实数据集与 3 个合成数据集，将规模扩到 **`674,851` 帧、约 `228 万` 个标注实例**，平均每帧 `3.38` 个物体。

![SUFLECA 训练数据集统计](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-table01-training-datasets.webp)

这套数据准备里有三个直接影响模型泛化的工程细节。其一是高密度遮挡场景占比高：Hypersim 平均每帧 `13.55` 个物体，3D-FRONT 为 `6.43` 个，ARKitScenes 为 `3.55` 个，迫使网络依据局部可见部位推断整体规范坐标。

其二是“真合配对”与刻意换模。如下图所示，作者为带位姿标注的真实帧在近似相机位姿下渲染合成配对图，随机替换背景和纹理，并按比例**故意把原 CAD 换成形状相近但细节不同的同类模型**。这在训练阶段直接模拟了线上推理“真图匹配近似白模”的处境。

![SUFLECA 多数据集 RGB、NOC 与合成配对示例](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-fig02-multidataset-noc-examples.webp)

其三是五步反投影 NOC 派生与双向验错。对于缺乏像素级 NOC 真值的真实数据集，管线先用已知 CAD 与粗位姿投影出 2D 框，交给 SAM2 提取贴合边缘的像素掩码，再将掩码内深度 $d$ 按相机内参反投影到相机三维点 $\mathbf q(u,v,d) = [(u-c_x)d/f_x,\ (v-c_y)d/f_y,\ d]^\top$，乘以真值位姿逆变换得到反投影 NOC 图。最后一步将反投影 NOC 与直接渲染 CAD 得到的可见表面 NOC 叠合比对，平均误差超标的实例直接丢弃，整帧有效像素不足则整帧淘汰，并对 ScanNet、RealEstate10K 视频流做时间降采样与最小相机位移过滤，去掉冗余相近视角。

### 训练用浅层 NOC 头，推理退回高维特征

![SUFLECA 特征模型架构](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-fig03-feature-model-architecture.webp)

特征网络由三段串联。底层是完全冻结的 DUNE 编码器：主模型用 102M 参数的 `DUNE-B`，轻量版 `SUFLECA-S` 用 29M 参数的 `DUNE-S`。源码 `extractor.py` 不仅设置 `requires_grad=False`，还重写 `train()` 让主干始终锁定在 `eval()` 模式，防止异构多源伪标签冲坏预训练表征。

中层是可训练的 DPT 多尺度融合头，从冻结主干多个中间层提取 Patch Token，剥离 class 与 register token 后经残差卷积融合上采样，输出经 $\ell_2$ 归一化的稠密特征图 $F_{\mathrm{DPT}}$，主模型维度 $d=384$，轻量版 $d=256$。

顶层挂载一个**仅含两层浅卷积的离散化 NOC 头**，只在训练期使用。它将 $x,y,z$ 三轴各自均匀划分为 $m=64$ 个区间（轻量版 $m=50$），由区间中心 $c_j$ 与预测 logit $a_j$ 的 softmax 期望恢复连续坐标，同时用区间交叉熵与期望 $\ell_1$ 误差联合监督：

$$
\hat n=\sum_{j=1}^{m}c_j\,\operatorname{softmax}(a)_j, \qquad \mathcal L_{\mathrm{NOC}} =\mathcal L_{\mathrm{CE}} +\lambda\left\lVert\hat{\mathcal N}-\mathcal N\right\rVert_1, \quad \lambda=0.33.
$$

**训练期把预测头压到极浅两层，推理期却彻底弃用 NOC 坐标输出、退回前一层拿 384 维 $F_{\mathrm{DPT}}$ 做余弦匹配**，这是模型设计里最关键的取舍。浅预测头没有足够容量藏匿复杂的空间推理，只能迫使前面的 384 维 DPT 特征亲自学会编码三维方位。而到了推理阶段，真实世界里的对称方桌或遮挡边缘存在多解歧义，例如某条桌沿既可能是规范左侧 $x=0.1$，也可能是旋转 $180^\circ$ 后的右侧 $x=0.9$。强行用期望求坍缩成 3 个标量坐标，网络在对称歧义处会输出均值 $x=0.5$，同时丢失局部外观判别力；退回 384 维特征空间则既保留了三维方位敏感度，又保留了多模态分布与纹理容错能力。

基于这套结构，论文给出三个档位：

| 模型变体 | 主干与特征构成 | 特征维度 | 参数量 | 适用定位 |
| --- | --- | ---: | ---: | --- |
| SUFLECA | 冻结 DUNE-B + NOC 塑形 DPT 头 | 384 | 102M | 默认主力版，0.53s、2178 MB 显存，已见类别精度最高 |
| SUFLECA-S | 冻结 DUNE-S + NOC 塑形 DPT 头 | 256 | 29M | 轻量版，0.49s、1556 MB 显存，适合显存受限环境 |
| SUFLECA-blend | 384 维 SUFLECA 特征拼 768 维原生 DUNE-B | 1152 | 102M | 零重训特征拼接，未见开放类别泛化最强 |

## 视图空间匹配与各向异性谱图共识

![SUFLECA 官方仓库推理管线](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-repo-inference-pipeline.webp)

拿到 384 维特征后，完整推理管线如上图所示，依次完成视角筛选、防坍缩对应匹配、各向异性谱图滤波与鲁棒几何求解。

### 六视角缓存与双向 Top-k 匹配

传统三维匹配常把多视角 2D 特征反投影回 3D 网格顶点求平均。SUFLECA 选择留在二维视图空间：离线脚本 [`render_cache.py`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/render_cache.py) 为每个候选 CAD 渲染 $n=6$ 个 $448\times 448$ 规范视角，将二维像素特征与对应三维表面坐标分存为 `clean_00.npz ~ clean_05.npz`，并存一份降采样汇总特征 `scores.npz`。

保留 2D 渲染视图有两重收益：一是避免同一顶点在正视与掠射角下的特征被平均抹平；二是渲染光栅化的深度缓冲天然完成了可见性剔除，视图内每个像素都对应当前朝向可见的外表面，防止照片里的正面点错连到模型背面。

查询图像侧在 [`sv_align.py`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/sv_align.py) 中反投影掩码内像素，依次过滤无效深度与超过 `max_depth=5 m` 的远点、用深度分布 `1.5 IQR` 切掉边缘背景飞点、量化到 $32^3$ 体素网格剔除点数少于 2 的孤立噪点，最后以最远点采样抽取最多 $N=512$ 个查询点 $\hat{\mathcal Q}_I$。系统仅需 `43.1 ms` 即可通过平均最大余弦相似度挑出最接近的最佳渲染视图 $V^*$：

$$
V^*=\arg\max_{V\in\mathcal V_C} \frac{1}{\lvert\hat{\mathcal Q}_I\rvert} \sum_{q\in\hat{\mathcal Q}_I} \max_{p\in V}\mathcal F_I(q)^\top\mathcal F_V(p).
$$

在 $V^*$ 的源点特征 $F_s$ 与查询目标特征 $F_t$ 之间建立点对时，单向最近邻会遭遇**多对一坍缩**：当椅子下半截被遮挡，CAD 上对应被挡区域的几百个源点会集体连向目标图里唯一露出的醒目角落，成团外点会直接冲垮后端求解器。而严格互为第一最近邻在跨域匹配下又过于严苛，常把排在第 3 到第 10 名的真实对应误杀。

源码 [`find_correspondences_mknn()`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/geometry.py) 分三步化解这一矛盾。先构造默认 $k=13$ 的宽松双向 Top-$k$ 候选池：

$$
(i,j)\in\mathcal C \iff j\in\mathcal N_k^t(i) \land i\in\mathcal N_k^s(j).
$$

随后把候选池按余弦相似度降序遍历，执行贪心一对一录用——只要源点 $i$ 与目标点 $j$ 均未被更高分匹配占用就锁定配对，兼顾召回容错与严格一对一。若录用配对超过上限 $M=256$，代码并不按相似度截断前 256 对，而是在源点三维坐标上执行最远点采样，避免高分点全挤在单个扶手局部、确保点集均匀张满物体三维包络。

### 消去旋转求三轴尺度与谱图滤波

即便经过双向 Top-13 过滤，最多 256 对候选点里通常仍混有 $30\%\sim 60\%$ 外点。要滤掉外点，得先绕开被各向异性尺度打破的等距性难题。

对任意两对真实内点 $(\mathbf p_i,\mathbf q_i)$ 和 $(\mathbf p_j,\mathbf q_j)$，将 $\mathbf q_i = RS\mathbf p_i + t$ 与 $\mathbf q_j = RS\mathbf p_j + t$ 相减先消掉平移 $t$，得到 $\mathbf q_i - \mathbf q_j = RS(\mathbf p_i - \mathbf p_j)$。再对两边取欧氏范数平方，因为旋转矩阵 $R \in SO(3)$ 满足 $R^\top R = I$，**未知旋转矩阵 $R$ 在平方距离里自动抵消了**：

$$
\|\mathbf q_i-\mathbf q_j\|^2 = \left(RS\Delta_{ij}\right)^\top\left(RS\Delta_{ij}\right) = \Delta_{ij}^\top S^\top R^\top R S\Delta_{ij} = (\mathbf s^2)^\top(\Delta_{ij}\odot\Delta_{ij}).
$$

其中 $\Delta_{ij} = \mathbf p_i - \mathbf p_j$ 是已知源点坐标差，$\mathbf s^2 = [s_x^2, s_y^2, s_z^2]^\top$ 是待求三轴缩放平方。两边同除以已知的 $\|\Delta_{ij}\|^2$，得到一条关于 $\mathbf s^2$ 的线性观测方程：

$$
\phi_{ij}=\mathbf f_{ij}^\top\mathbf s^2, \qquad \mathbf f_{ij}=\frac{\Delta_{ij}\odot\Delta_{ij}}{\|\Delta_{ij}\|^2}, \quad \phi_{ij}=\frac{\|\mathbf q_i-\mathbf q_j\|^2}{\|\Delta_{ij}\|^2}.
$$

左边的 $\phi_{ij}$ 是点对实际伸缩比平方，右边的 $\mathbf f_{ij}$ 三个分量之和恒等于 1，代表连线在三轴上的方向投影权重。256 个点可组成 $\binom{256}{2}=32,640$ 个二元组，在完全不知道旋转和平移的条件下就能先估出三轴尺度。

源码 [`_axis_aligned_consensus_score()`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/geometry.py) 分三步解出稳健粗尺度 $\tilde{\mathbf s}$。先算所有点对的对数距离比 $\psi_{ij}=\frac{1}{2}\log\phi_{ij}$，在 60 区间直方图上取最高峰众数 $\hat\ell_{\mathrm{iso}}$ 作为抗外点的各向同性初值；接着在线性系统 $\phi_{ij}\approx \mathbf f_{ij}^\top\mathbf s^2$ 上跑 5 轮基于对数残差 MAD 的 Huber 迭代重加权最小二乘（IRLS），压低离群二元组权重；最后为了防止相机只拍到平整桌面、$\Delta z_{ij}\approx 0$ 导致 $s_z$ 失去观测约束而发散，代码在对数空间将估计结果按 $\alpha=0.5$ 向各向同性众数收缩一半：

$$
\tilde{\boldsymbol\ell} =\alpha\hat{\boldsymbol\ell} +(1-\alpha)\hat\ell_{\mathrm{iso}}\mathbf1, \qquad \tilde{\mathbf s}^2=\exp(2\tilde{\boldsymbol\ell}).
$$

拿到粗尺度 $\tilde{\mathbf s}$ 后，任意两对匹配的理论目标距离平方为 $\tilde d_{ij}^2=(\tilde{\mathbf s}^2)^\top(\Delta_{ij}\odot\Delta_{ij})$。系统据此构建 $M\times M$ 二值几何共识邻接矩阵 $G$，相对误差低于 $\beta=0.01$ 即连边：

$$
G_{ij}=\mathbf1\!\left[ \left\lvert \frac{\|\mathbf q_i-\mathbf q_j\|^2-\tilde d_{ij}^2}{\tilde d_{ij}^2} \right\rvert<\beta \right],\qquad G_{ii}=0.
$$

几何自洽的真实内点会在图里连成稠密主团簇，错配外点则彼此孤立。代码通过 50 步幂迭代求出 $G$ 的主特征向量 $\mathbf e$，保留中心度不低于峰值 `5%` 的点对：

$$
\mathbf m=\mathbf1[\mathbf e\geq\delta\max(\mathbf e)], \qquad \delta=0.05.
$$

同时，[`geometric_consensus_mask()`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/geometry.py) 在初始点少于 3 个、有效二元组不足 6 个或滤波后剩余点对少于 7 个时，自动退回各向同性共识或原候选点集，避免极端样本清空点集。

### SupeRANSAC 与信息矩阵评分

提纯后的点对连同特征余弦相似度权重被送入仓库内嵌的 C++ **SupeRANSAC** 求解器。采样端用 PROSAC 按相似度由高到低优先抽取，评分端用 MAGSAC 软阈值，配置置信度 `0.999`、迭代次数下限 `500`、上限 `300,000`。内点距离阈值根据目标点云围绕中位数的 96% 包络半径 $r$ 自适应设为 $\tau = \max(0.30r,\ 0.11\ \mathrm m)$，兼顾大型家具与小件物品。

若 SupeRANSAC 所得内点不足 7 个，或解出的尺度违反物理范围（单轴缩放 $\le 0$、大于 10、小于 0.05，或最大最小轴比 `aspect_ratio >= 2.5`），系统自动回退到闭式求解 [`solve_anisotropic_procrustes()`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/geometry.py)：对去中心化点集做 SVD 得正交旋转 $R$，逐轴最小二乘回归正对角尺度 $S$，最后恢复平移 $t$。

为了给场景级 3D NMS 提供可靠的几何置信度，论文没有只看平均残差——共线的 4 个内点残差虽小，却锁不住绕轴旋转。作者对内点残差 $\mathbf r_i = \mathbf q_i - RS\mathbf p_i - t$ 求关于 9 维位姿微扰 $\mathbf x=[\delta\boldsymbol\theta,\delta\mathbf t,\delta\mathbf s]^\top$ 的 $3\times 9$ 雅可比矩阵，再构造 Gauss-Newton 费雪信息矩阵并取对数行列式 $\mathcal S_{\mathrm{fit}} = \log\det(\Lambda)$：

$$
\mathbf J_i= \begin{bmatrix} [RS\mathbf p_i]_\times & -I_3 & -R\operatorname{diag}(\mathbf p_i) \end{bmatrix}, \qquad \Lambda=\frac1{\sigma^2}\sum_i\mathbf J_i^\top\mathbf J_i, \quad \sigma^2=\frac{\sum_i\|\mathbf r_i\|^2}{3\hat M-9}.
$$

$\Lambda^{-1}$ 对应位姿估计的后验不确定性椭球协方差。只有当内点数量充足且在三维空间充分张开、锁死全部 9 个自由度时，$\log\det(\Lambda)$ 才会取高分。

![SUFLECA 消融实验](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-table04-ablation.webp)

Table IV 的消融结果直接拆解了上述几何组件的实际贡献。保持 SUFLECA 特征不变，匹配退回单向最近邻时，准确率从 `33.4% / 42.3%` 降至 `26.3% / 34.2%`，下滑 `7.1 / 8.1` 个百分点；改用严格互为第一最近邻回升至 `30.7% / 39.4%`；换上双向 Top-13 加贪心一对一继续涨到 `32.0% / 41.0%`；叠加各向异性谱图共识才达到完整的 `33.4% / 42.3%`。若在 NMS 排序中去掉信息矩阵得分 $\log\det(\Lambda)$，准确率同样会再降 `3.0～4.2` 个百分点。

## 源码落地时的两处关键修正

单图推理在仓库里串成一条紧凑调用链：

```text
load_sufleca_model(checkpoint)
  -> extract_sufleca_features(image)          # 冻结 DUNE + DPT 头提取 L2 归一化特征
  -> align_single_view(...)
       -> load_scores / load_clean_view       # 读取候选 CAD 的 6 视角缓存
       -> find_correspondences_mknn           # Mutual Top-13 + 贪心一对一 + 256 点 FPS
       -> geometric_consensus_mask            # IRLS 三轴尺度 + 50 步幂迭代谱滤波
       -> run_ransac_registration             # SupeRANSAC + Procrustes SVD 回退
       -> compute_information_matrix          # 9x9 雅可比信息矩阵与 logdet 评分
```

对照源码与论文公式，有两处务实的工程改造影响着在线排序稳定性。

一是**信息矩阵默认关闭了 $1/\sigma^2$ 缩放**。[`compute_information_matrix()`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/sufleca/geometry.py) 虽保留了除以 $\sigma^2$ 的分支，默认参数却设为 `unbiased=False`，在线直接计算 $\log\det(\sum_i \mathbf J_i^\top \mathbf J_i)$。原因在于 $9\times 9$ 矩阵求行列式会把标量系数 $1/\sigma^2$ 放大为 $\sigma^{-18}$：退化样本只剩七八个内点时，9 自由度模型极易把残差压到接近 0，触发 $\sigma^{-18}$ 数值爆炸，让劣质匹配的分值反超 150 个内点的优质解。去掉 $1/\sigma^2$ 后，评分只由内点数和三维张成几何决定，排序稳定得多。

二是**场景级 NMS 采用分位数秩融合**。[`evaluation/eval_sv.py`](https://github.com/snt-arg/SUFLECA/blob/9df942e22601648e8165b0cffd7432ad4dc50d33/evaluation/eval_sv.py) 做 3D NMS 时需同时结合上游语义分与几何拟合分 `logdet_info`。前者落在 $(0,1)$ 区间，后者无界且跨度极大，直接加权容易失衡。代码在每个房间内部把两种分数分别转为 $(0,1)$ 区间的分位数排名 $r_{\mathrm{sem}}$ 与 $r_{\mathrm{geo}}$，以乘积 $s_{\mathrm{mixed}} = r_{\mathrm{sem}}\cdot r_{\mathrm{geo}}$ 排序，无需额外超参数标定就完成了跨量纲融合。

## 基准测试与端到端瓶颈

论文在三套协议上验证了方法表现：带场景级 3D NMS 的 ScanNet25k 9 类主协议（要求平移误差 $<20\text{ cm}$、旋转 $<20^\circ$、尺度 $<20\%$ 同时达标）；彻底去掉 NMS 保护且改用通用单目深度的 DiffCAD 6 类协议；以及包含 2 个已见类与 12 个未见类、叠加矩形遮挡与非精确 SAM3D 网格的 CO3D 600 图开放协议。

![SUFLECA ScanNet25k 与 DiffCAD 结果](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-table02-scannet25k-results.webp)

在 ScanNet25k 上，严格剔除 ScanNet 训练帧的 `sufleca-wo-scannet` 拿到 **`33.4% / 42.3%`** 的类别与实例准确率，几乎是原生 DUNE-B `11.4% / 16.6%` 的三倍，也比同走 NOC 弱监督的 ZeroCAD 高出 `10.3 / 12.2` 个百分点（后者为 `23.1% / 30.1%`）。去掉 NMS 掩护的 DiffCAD 协议里差距拉得更开：ZeroCAD 落到 `15.9% / 20.9%`，SUFLECA 与 SUFLECA-blend 分别拿到 `36.1% / 44.8%` 与 `36.6% / 44.9%`，高于在自身 8 个扩散候选中择优的 DiffCAD (GT) Oracle 的 `35.8% / 41.9%`。

SUFLECA 总体成绩也高于在 ScanNet 上全监督训练的 MultiObj-SPARC `30.3% / 40.3%` 与 CosCAD `27.4% / 33.2%`。拆看逐类表现，它在床 `38.6%`、显示器 `31.4%` 和桌子 `30.7%` 等几何结构明确的类别上领先；但在垃圾桶这类体积小、近乎旋转对称的物体上（`27.6%` 对 MultiObj-SPARC 的 `44.8%`），掌握目标域先验的全监督模型仍占上风。

![SUFLECA CO3D 已见与未见类别结果](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-table03-co3d-seen-unseen.webp)

CO3D 的跨类别测试拆出了两个变体的适用区间。训练见过的椅子和沙发上，384 维 `SUFLECA` 把 3D-IoU 从原生 DUNE-B 的 `23.40%` 提到 `62.63%`，旋转误差从 `35.81°` 降到 `10.24°`。到了训练从未见过的烤面包机、吹风机、微波炉和行李箱等 12 个新类别，拼接了冻结原生特征的 **`SUFLECA-blend` 拿到全场最高的 `49.50%` 3D-IoU 与最低 `12.93°` 旋转误差**——NOC 塑形特征强化常见类别的方位感，原生基础特征为陌生类别保留语义对应。

![SUFLECA 在 CO3D 上的定性对齐比较](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-fig04-qualitative-alignment.webp)

定性结果中，即便目标叠有矩形人为遮挡且输入为不精确的 SAM3D 生成网格，模型仍能稳住主朝向与轮廓包络。

### 上游检索短板与耗时拆解

![SUFLECA 对 CAD retrieval 质量的鲁棒性](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-table05-cad-retrieval-robustness.webp)

Table V 暴露了端到端开放世界 CAD 建模当前最大的制约。输入真值 CAD 时，SUFLECA 对齐准确率可达 `43.0% / 54.2%`；换用 ROCA 有监督检索（精确实例命中率 `34.3%`）为 `33.4% / 42.3%`；**一旦上游切换为完全零样本的 GroundedSAM + OSCAR 检索，精确 CAD 命中率跌到 `3.8%`**。尽管靠各向异性尺度拉伸，SUFLECA 在近似错模上仍保住了 `22.5% / 33.1%` 的对齐率，但这组对比说明真正拖住全链路的是前端零样本模型检索，而非后端配准。

![SUFLECA 单实例对齐效率](/images/blog/sufleca-cad-to-image-alignment-feature-learning/sufleca-table06-efficiency.webp)

单实例总耗时 `530.4 ms` 的构成并不均匀：DPT 特征提取仅占 `86.6 ms`，且同一张图的多物体共享一次前向；6 视角粗选耗时 `43.1 ms`，双向 Top-13 匹配与谱图滤波合占 `68.7 ms`，**`300,000` 次迭代上限的 SupeRANSAC 独自消耗了 `332.0 ms`，占总耗时 `62.6%`**。因此换成轻量版 `SUFLECA-S` 后显存虽降到 `1556 MB`，单实例耗时却只微降至 `0.49 s`。若要在线上进一步压缩延迟，按内点率动态收紧 SupeRANSAC 迭代上限比裁剪视觉网络更直接有效。

## 技术边界与相关路线对比

SUFLECA 在单物体几何配准上表现稳健，但也留有两条明确边界。一方面，纯外观几何对应无法消解完全对称物体的功能朝向歧义——圆柱茶几、四面对称方桌，或把手被遮挡的柜子，仍可能出现 $90^\circ$ 或 $180^\circ$ 朝向翻转。另一方面，它是单实例独立配准器，不含跨物体防穿模碰撞约束与地面物理支撑推理。

把 SUFLECA 放进三维场景建模的技术谱系里，与相邻路线的分工各有侧重。对比场景装配系统 [Diorama](/blog/diorama-zero-shot-single-view-3d-scene-modeling-paper-reading/)，后者负责恢复墙地结构、推理支撑场景图并做多物体防穿模布局，但其底层位姿估计沿用原生 DINOv2 匹配加外挂尺度网络，在 ScanNet25k 上仅得 `8.7% / 11.3%`，SUFLECA 可以直接替换其单物体 9D 配准模块。对比单图 3D 生成模型 [AssetGen](/blog/assetgen-deployable-3d-asset-generation-paper-reading/)、[TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/)、[TripoSG](/blog/triposg-high-fidelity-3d-shape-synthesis-paper-reading/) 与 [SF3D](/blog/sf3d-stable-fast-3d-mesh-reconstruction-paper-reading/)，生成式路线适合资产库缺货时从零合成新网格，而 SUFLECA 服务于家装设计、仿真引擎等已拥有干净美术 CAD 库的场景，在半秒级延迟内把现成资产摆进真实相机的三维空间。

把神经网络收束到“跨真实图像与合成白模的方位感知特征表示”，把旋转、平移与各向异性尺度的求解交给可检验的代数消去与谱图共识，这条分工路线比黑盒回归更省标注，也比在线渲染比对更易落地。

## 参考资料

- Saad Ejaz, Miguel Fernandez-Cortizas, Javier Civera, Holger Voos, Jose Luis Sanchez-Lopez, [SUFLECA: Scaling Up Feature Learning for CAD-to-image Alignment](https://arxiv.org/abs/2607.15058v1), arXiv:2607.15058v1.
- 官方开源仓库：[snt-arg/SUFLECA](https://github.com/snt-arg/SUFLECA)
- 相关核心文献：[NOCS (CVPR 2019)](https://arxiv.org/abs/1901.02970)、[OmniNOCS (ECCV 2024)](https://arxiv.org/abs/2407.08711)、[DUNE (CVPR 2025)](https://arxiv.org/abs/2503.14405)、[DPT (ICCV 2021)](https://arxiv.org/abs/2103.13413)、[ROCA (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Gumeli_ROCA_Robust_CAD_Model_Retrieval_and_Alignment_From_a_Single_CVPR_2022_paper.html)、[Diorama (ICCV 2025)](https://arxiv.org/abs/2411.19492v1)
