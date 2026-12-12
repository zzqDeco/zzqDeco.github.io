---
title: "Diorama 论文精读：零样本单图 3D 场景建模、CAD 检索与语义布局优化"
description: "精读 Diorama 如何通过开放世界感知、PlainRecon、场景图、CAD 检索、9-DoF 位姿估计和分阶段语义布局优化，从单张图像构建可编辑 3D 场景"
pubDate: "2026-07-15T16:20:26+08:00"
updatedDate: "2026-07-15T16:20:26+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Scene Modeling"
  - "Single-view Reconstruction"
  - "CAD Retrieval"
  - "Computer Vision"
  - "Code Reading"
draft: false
---

给出一张日常书房照片——两面斜角墙围着书桌，桌上摆着显示器、笔记本电脑、一摞书和马克杯，地上放着转椅和背包——要把这张扁平图像变成每个物体都能单独挪动、背面几何完整、杯子和书本稳稳贴在桌面上的三维可编辑场景，并不容易。

单目深度估计或神经表面重建只能恢复迎向相机的一面“2.5D 外壳”，转个角度就会露出遮挡黑洞，所有物体也粘连在同一张网格里。而 [Scan2CAD](https://arxiv.org/abs/1811.11187) 与 [ROCA](https://openaccess.thecvf.com/content/CVPR2022/html/Gumeli_ROCA_Robust_CAD_Model_Retrieval_and_Alignment_From_a_Single_CVPR_2022_paper.html) 这类闭集室内 CAD 对齐网络，词表局限于床、沙发、桌子等八九类大件家具，桌上的电脑、书本、水杯和墙上挂画会被直接忽略。即便逐个预测出三维位姿，直接拼回房间也常出现悬空与互穿。

西蒙菲莎大学与布朗大学团队发表的 [Diorama: Unleashing Zero-shot Single-view 3D Scene Modeling](https://arxiv.org/abs/2411.19492v1)（ICCV 2025 Highlight，[论文页](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_Diorama_Unleashing_Zero-shot_Single-view_3D_Indoor_Scene_Modeling_ICCV_2025_paper.html)、[项目主页](https://3dlg-hcvc.github.io/diorama/)、[官方代码](https://github.com/3dlg-hcvc/diorama)）放弃了单模型端到端重建，将问题拆解为一条模块化零样本装配管线：先擦除前景家具恢复非曼哈顿房间外壳，再用视觉语言模型推理有向支撑树，接着经跨源 CAD 检索与稠密块匹配给出初始 9-DoF 位姿，最后靠四阶段课程优化消除悬空与穿模。

## 结构化契约与系统管线

给定单张室内 RGB 图像 $\mathbf I$，Diorama 不预测像素级表面网格，而是输出可直接导入三维引擎的结构化场景描述——源码 [`diorama/scenespec.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/scenespec.py) 定义的 `SceneSpec` 对象：

```json
{
  "architecture": [
    {"id": "floor", "plane": [0, 1, 0, -1.2], "polygon": "..."},
    {"id": "wall_1", "plane": [0, 0, 1, -3.8], "polygon": "..."}
  ],
  "objects": [
    {
      "id": 7,
      "category": "stack of books",
      "caption": "three books beside the monitor",
      "cad_asset": "asset_id",
      "rotation": "3x3 matrix",
      "translation": [0.3, 1.1, 2.4],
      "scale": [0.24, 0.08, 0.19],
      "supported_by": 4
    }
  ]
}
```

单张照片在几何上天然欠约束，无法唯一决定被遮挡背面的形状与绝对尺度。Diorama 选择用检索完整 CAD 网格并保留多组候选假设，换取完整的三维拓扑和对象级可编辑性。

### 零样本、开放世界与免训练边界

论文里的三个核心定位词各有明确边界：
- **零样本**：不在 ScanNet 或 SSDB 上训练端到端 Image-to-CAD 映射，直接组合通用视觉与语言模型推理。
- **开放世界**：跳出八九类主家具限制，桌面笔记本、堆叠书本、水杯、挂画与背包均纳入感知与装配。
- **免端到端训练**：不联合训练场景级大模型，推理时串联 GPT-4o、OWLv2、SAM 2.1、Metric3DV2、DINOv2、DuoDuoCLIP、GigaPose 与 Inpaint-Anything。

### 两段式处理流水线

![Diorama teaser：合成图、网络图与文本到场景](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig01-teaser.webp)

如上图所示，Diorama 支持三类单图输入：SSDB 合成复杂室内图、互联网真实室内照片，以及经 Flux-1 从文本生成的概念图。即使原图里的沙发或书桌被遮住一半，输出的三维场景依然具备完整 CAD 几何和有界墙地平面，支持自由切换视角审视。

![Diorama 两段式系统管线](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig02-pipeline.webp)

系统分为上下两段。前半段是**开放世界感知**：三路并行完成开放词汇检测分割、PlainRecon 房间平面恢复，以及带数字标记的 GPT-4o 支撑场景图推理。后半段是**基于 CAD 的场景建模**：先用 DuoDuoCLIP 从 60K+ 资产池检索 Top-K 模型，再靠 DINOv2 180 视图循环匹配、Umeyama-RANSAC 和 GigaPose 尺度网络解出初始 9-DoF 位姿，最后经四阶段布局优化器输出多组无穿模的场景装配方案。

## 开放世界感知与支撑树推理

### 开放词汇分割与局部点云

多模态大模型语义见识广，但直接输出二维检测框坐标精度偏低，也常漏掉桌面密集小件。[`diorama/vis_agent.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/vis_agent.py) 采取了明确分工。先由 GPT-4o 的 `VLMAgent.understand_scene` 扫描全图，列出开放词汇类别集合 $\mathbf C$；再交给开放词汇检测器 OWLv2 定位二维边界框 $\mathbf B$，用 SAM 或 `SAM2.1 Hiera Large` 提取像素掩码 $\mathbf M$，经类别感知 NMS 去重后得到 $N$ 个二维实例 $\mathcal O=\{o_i=\{c_i,b_i,m_i\}\}_{i=1}^{N}$。

与此同时，[Metric3D v2](https://arxiv.org/abs/2404.15506) 预测全图度量深度 $\mathbf D$ 与表面法线 $\mathbf N$。通过相机内参反投影 $\Pi^{-1}$，每个实例的掩码像素被提升为相机坐标系下的局部三维点云：

$$
p_i=\left\{\Pi^{-1}(u,v,D_{uv})\mid m_i(u,v)=1\right\}.
$$

这团局部点云在后续环节身兼三职：提供初始平移中心、基础物理尺度以及 9-DoF 刚体配准的三维目标点。

### Set-of-Mark 支撑树推理

单目深度只要出现十几厘米误差，三维空间里的水杯就会悬在半空。优化器必须明确知道它应当吸附回书桌顶面、收进书架隔层，还是落到地板上。这就需要显式的支撑层级场景图 $G=\langle V, E\rangle$ 来指路。

![GPT-4o 与 Set-of-Mark 场景图生成](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig10-scene-graph.webp)

当桌上摆着几个杯子和几摞书时，纯文字问 GPT-4o 很容易指代混乱。作者引入 [Set-of-Mark](https://arxiv.org/abs/2310.11441) 视觉提示，经 `augment_image_w_marks` 把每个物体、每面墙和地板的唯一数字编号直接画在分割掩码中心，连同列表喂给 GPT-4o。

模型看着带标号的图像完成两项输出。其一，为每个节点 $v_i\in V$ 生成一句带空间上下文的外观描述，比如 `"three stacked books beside the monitor"`，供下游检索挑选更贴合的资产。其二，为每个被支撑物体指派**唯一的直接支撑父节点** $v_j$，并区分水平放置 `placed on` 与立面挂载 `mounted on`。以地板和墙面为根，单父节点约束使场景图天然成为有向无环支撑树。在 `SceneSpec.add_support_surf` 中，这棵树直接定义了谁提供支撑面、谁贡献接触面，以及哪些书本位于书架内部容纳体积中。

## PlainRecon：先擦家具再建空房

### 去家具修复与法线聚类

传统室内重建常默认房间是正交六面体，即曼哈顿世界假设。一旦遇到斜角墙面、走廊开口或只拍到两面墙的局部照片，六面体假设就会失效。但如果直接对含家具的全图点云跑 RANSAC 拟合平面，大衣柜门、桌面和墙面法线几乎平行，算法会把柜门和桌面误吞进房间边界。

![PlainRecon 建筑恢复流程](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig03-plainrecon.webp)

PlainRecon 把问题反过来拆解：既然家具干扰平面拟合，就先从照片里把家具搬空。

第一步是高召回率前景擦除与空房修复。[`scripts/compute_dichotomous_segmentation.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/scripts/compute_dichotomous_segmentation.py) 组合 BiRefNet、MVANet 与 SEEM 尽量把前景家具框全，再调 Inpaint-Anything 顺着周围墙面与地板纹理填补空白区域，得到干净的空房图像。

第二步在空房图的 Metric3DV2 几何上做**法线优先聚类**。作者注意到一个关键现象：二维图像修复填补出来的像素，估计出的绝对深度往往带有轻微鼓包起伏，但表面法线方向却保持高度一致。因此聚类先在法线空间展开：初始化 12 个 K-means 种子法线，迭代吸收夹角小于 $10^\circ$ 的点，直到未归类点少于 200 个。针对法线平行但空间分离的两面墙，算法再在三维坐标上跑 DBSCAN 拆成独立平面，并用最近邻 $k_n=1$ 收编零散点。

第三步对每个墙面或地板点集运行 RANSAC，拟合无穷平面 $\pi_k: a_k x+b_k y+c_k z+d_k=0$。随后将内点投影到平面二维局部坐标系求凸包，再以旋转卡壳法提取紧致的有界三维多边形，借此兼容斜角墙与任意局部视场。

### 与 RaC 基线的稳定性对比

![PlainRecon 建筑恢复定性结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig12-architecture-results.webp)

![SSDB 建筑平面恢复定量结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table04-architecture-reconstruction.webp)

在 SSDB 全部 `344` 张测试图上，依赖严格平面交线拓扑求解的 RaC 基线有 `86`～`108` 张直接崩溃：搭配 Depth Anything V2 仅成功 `236/344`，搭配 Metric3DV2 成功 `258/344`。房间外壳一旦失败，整张图的后续装配就无法展开。PlainRecon 在全部 `344` 张图上实现了 **`100%` 重建成功**。

精度和速度同步占优。全集评测下，PlainRecon + Metric3DV2 将平面 IoU 从 RaC 的 `45.2` 提高到 **`58.6`**，平面误差 PE 从 `33.7` 降至 `9.6`，边界倒角距离 CDb 压到 `0.447`。单图耗时也从 `49` 秒缩短至 `29` 秒；若改搭 Depth Anything V2，只需 `23` 秒。

## 跨源 CAD 检索与零样本位姿配准

### DuoDuoCLIP 文本初筛与视觉重排

为了覆盖开放世界的日常杂物，Diorama 整合 ShapeNet、ABO、3D-FUTURE、HSSD 与 Objaverse LVIS，构建了超过 **60K** 模型的跨源资产池。如果只拿物体裁剪小图搜视觉相似度，支架被挡住的方形显示器很容易跨类匹配到窗户或相框；如果只按文本类别 `"chair"` 检索，又会丢失具体款式。

[`duoduoclip.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/duoduoclip/duoduoclip.py) 基于多视图 3D 编码器 [DuoDuoCLIP](https://arxiv.org/abs/2406.11579) 做两级检索。算法先用文本嵌入 $f_t(c_i)$ 与 3D 资产嵌入 $f_s(s_j)$ 的余弦相似度做 KNN Top-50 初筛锁死语义大类，再叠加裁剪图视觉嵌入 $f_v(I_i)$ 做 Top-5 重排：

$$
S_{ij}=\lambda_t\,\cos\!\big(f_t(c_i),f_s(s_j)\big)+\lambda_v\,\cos\!\big(f_v(I_i),f_s(s_j)\big).
$$

![不同检索表征的 Chamfer Distance](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table03-retrieval-similarity.webp)

上表对比了同源资产池 SS 与 60K 分布外资产池 OOD 上的 Top-5 最小 L1 Chamfer Distance，数值已乘 $10^3$。DuoDuoCLIP 图文混合模式 DD-H 在三类物体上均拿下最低几何误差：日常小件为 `5.5 / 9.9`，大件家具为 `3.2 / 7.6`，核心承托物为 `3.0 / 6.1`，全面低于纯 2D CLIP 与点云编码器 OpenShape。

### 180 视图循环匹配与尺度解耦

![Diorama 零样本对象位姿估计](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig04-zero-shot-pose.webp)

拿到候选 CAD 网格后，[`correspondence.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/gigazsp/correspondence.py) 与 [`gigazsp.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/gigazsp/gigazsp.py) 利用微调后的 DINOv2 ViT-L 第 17 层 $14\times 14$ 块特征，在真实照片与无纹理 CAD 渲染图间建立对应关系，分四步求解初始 9-DoF 位姿。

第一步是 **180 视图双向循环块匹配**。每个资产预先渲染 $T=180$ 个 $224\times 224$ 灰度参考视图及深度图。对查询图掩码内的块特征 $f_q^i$，先在参考视图找最相似块 $j$，再从 $j$ 反向回查询图找最相似块 $i'$，计算循环偏移 $D_i$：

$$
j=\arg\max_{k:m_r^k>0}S(f_q^i,f_r^k), \qquad
i'=\arg\max_{w:m_q^w>0}S(f_q^w,f_r^j), \qquad
D_i=-\lVert i-i'\rVert_2.
$$

来回跳变偏移过大的单向错配会被直接滤除。第二步在通过循环检验且相似度高于门限 `0.5` 的匹配集 $\mathcal N$ 上，按平均相似度 $\operatorname{sim}(I_q,I_r)=\frac{1}{|\mathcal N|}\sum_{(i,j)\in\mathcal N} S(f_q^i,f_r^j)$ 锁定最佳参考视图，取前 $K=50$ 对高置信度匹配点。

第三步将 2D 匹配点结合查询单目深度和 CAD 渲染深度分别提升为三维点 $q_k$ 与 $p_k$，在 RANSAC 中经闭式 Umeyama 算法 `solve_umeyama_ransac` 最小化 $\sum_{k=1}^{K}\lVert q_k-(sRp_k+t)\rVert_2^2$，解出初始旋转 $R^*\in SO(3)$、平移 $t^*$ 与基础尺度 $s^*$。

第四步专门修补遮挡与边缘深度拖尾引发的尺度漂移。锁定最佳参考视图后，系统同步调用预训练的 [GigaPose](https://arxiv.org/abs/2311.14155) 尺度与面内旋转回归网络——即 [`ist_net.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/gigazsp/ist_net.py) 中的 `ISTNet`——对比查询图与最佳参考视图的整体二维包络比例，修正三维尺度估计。

### 深度误差传递与多假设对冲

![SSDB 零样本 9-DoF 对齐结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table01-zero-shot-9dof.webp)

![不同 CAD 检索数量对 9-DoF 对齐的影响](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table07-retrieval-hypotheses.webp)

上面两张表点明了单图 9-DoF 配准的核心瓶颈与对冲办法。

在 Table 1 的真值深度设定下，结合微调 DINOv2 与 GigaPose 尺度网络的 Diorama 拿下最高单项指标：rAcc 为 `0.45`，tAcc 为 `0.95`，sAcc 为 `0.71`，场景支撑满足率达 **`0.61`**，而未优化基线为 `0.00`。但把真值深度换成 Metric3DV2 预测深度后，旋转准确率只从 `0.45` 略降至 `0.41`，平移准确率却掉到 `0.84`，联合对齐从 `0.33` 降至 `0.25`，支撑满足率也跌到 `0.25`。**单目深度的轻度非线性变形，在三维空间里会被放大为十几厘米的位置错位。**

Table 7 验证了保留多检索候选的价值。如果每个物体只用 Top-1 CAD 模型，一旦长宽比与照片实物存在偏差，对齐准确率只有 `0.09`，估计深度下仅 `0.08`。并行保留前 4 个或前 8 个检索候选后，准确率翻倍升至 **`0.18` 与 `0.21`**，估计深度下也分别达到 `0.15` 与 `0.18`。

## 四阶段语义布局优化

### 为什么不能合并同步优化

独立估计出的物体位姿拼回房间后，杯子悬空、支架插进键盘、书柜穿墙几乎不可避免。如果把接触面法线对齐、贴合支撑面和 3D OBB 防碰撞打包进同一个总损失同步求导，也就是 All-in-One 策略，优化不但无法收敛，还会把初始位姿推散。后文消融显示，All-in-One 的综合合格率只有 `0.15`，碰撞反而从不优化的 `7.26` 恶化到 `12.49`。

根源在于**非光滑排斥梯度与贴合梯度的冲突**。初始状态下，桌上的笔记本可能同时倾斜、悬空并与相邻显示器交叠。基于分离轴定理（SAT）的 OBB 碰撞损失 $e_{\text{col}}$ 是分段线性的非光滑排斥力。在物体尚未放平时，排斥梯度会顺着斜面把电脑往上顶或强行翻转，直接与“向下拉向桌面”的放置梯度迎面相撞，陷入局部死锁。

![语义感知的分阶段场景布局优化](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig05-layout-optimization.webp)

### 四个阶段的自由度解耦

[`diorama/model/layout_optim.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/layout_optim.py) 通过选择性 `detach` 锁定无关自由度，按四个物理先后阶段依次推进。四个阶段统一使用带动量的 SGD：动量设为 `0.9`，平移与旋转学习率 `0.01`，尺度学习率 `0.001`，每阶段迭代 `200` 步且每 `50` 步衰减 `0.1`。

**朝向阶段**先把倾斜的物体掰正，使接触面法线 $\mathbf n_i^c$ 与父节点支撑面法线 $\mathbf n_j^s$ 平行。同时约束优化后的正面朝向 $\mathbf v_i^*$ 不偏离初始预测 $\mathbf v_i$，防止物体绕法线轴乱转：

$$
e_{\text{align}}=\sum_{(i,j)\in G}\left\lVert \mathbf n_i^c-\mathbf n_j^s\right\rVert_2, \qquad
e_{\text{sem}}=\sum_i\left\lVert \mathbf v_i^*-\mathbf v_i\right\rVert_2.
$$

**放置阶段**专门消灭悬空与陷入。设接触面中心为 $c_i$，父支撑平面法线为 $n_j$、平面参考点为 $x_j$，$e_{\text{place}}$ 把点面垂直距离压向零；成对相对位移项 $e_{\text{rel}}$ 则保住同一桌面上显示器、键盘与水杯的左右前后队形：

$$
e_{\text{place}}=\sum_{(i,j)\in G}\left\lvert\left(c_i-x_j\right)^T n_j\right\rvert, \qquad
e_{\text{rel}}=\sum_{(i,j)}\left\lVert (c_i^*-c_j^*)-(c_i-c_j)\right\rVert_2.
$$

**空间阶段**在所有物体都平正落到支撑面之后再开启排斥。此时碰撞梯度只会沿支撑平面把重叠物体平稳推开，不会把物体顶飞：

$$
E_{\text{space}}=\lambda_{\text{col}}e_{\text{col}}+\lambda_{\text{surf}}e_{\text{surf}}+\lambda_{\text{vol}}e_{\text{vol}}+\lambda_{\text{rel}}e_{\text{rel}}.
$$

其中 $e_{\text{col}}$ 用 SAT 消除 OBB 间及 OBB 与墙面的穿透。$e_{\text{surf}}$ 对应 `support_space_loss`，负责把桌面物件圈在父支撑面的二维多边形内，防止水杯被推出桌边。$e_{\text{vol}}$ 对应 `support_volume_loss`，约束书架隔板或敞开柜内的书本不穿出容纳体积。

**精修阶段**负责最后压实。第三步推开穿模并微调三轴尺度后，部分物体底面会因尺度微缩重新略微离开支撑面。第四步重跑一次放置约束，并附加**贴墙粘附**规则：离墙较近且背朝墙面的落地大件——如书柜、床头、衣柜和电视柜——自动贴紧相邻墙面。

### 阶段消融与非单调收敛

![Diorama 布局优化阶段消融](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table02-layout-ablation.webp)

![all-in-one 与 stage-wise 优化对比](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table08-stagewise-optimization.webp)

上面两组消融勾勒出了四阶段之间的非单调博弈。未优化初值的碰撞为 `7.26`，加上朝向对齐后降到 `6.34`。接着加上放置阶段，把悬空物体全部拍回同一支撑平面，Placement 合格率从 `0.01` 跃升至 `0.94`，但原本上下错开的物体被挤到同一层，碰撞短暂反弹至 `7.61`。

加入空间阶段推开穿模并微调尺度后，碰撞压低到 `5.90`，可尺度缩放又让部分底面离开支撑面，Placement 回落至 `0.54`。直到最后接上精修阶段重新压实接触面并贴合墙壁，碰撞降到最低 `4.43`，Orientation 达 `0.97`、Placement 达 `0.95`，综合合格率升至 **`0.92`**，远高于 All-in-One 的 `0.15`。

## 基准评测与开放场景验证

### SSDB 场景感知对齐与多假设

传统单物体指标只核对每个物体自身位姿，容差通常设为平移 $e_t \le 20\text{ cm}$、旋转 $e_R \le 20^\circ$、尺度 $e_s \le 20\%$。如果书桌和桌上的电脑一起左移 25 厘米，单物体指标会判两者全错，但内部结构完全合理；反之若书桌左移 12 厘米、电脑右移 12 厘米，单物体双双达标，电脑却已经悬空掉出桌外。

作者因此定义了**场景感知对齐指标**：物体 $i$ 除自身达标外，相对场景内其他所有物体 $j\neq i$ 的相对位移、相对旋转与相对尺度误差也必须同时满足 $\Delta t_{ij}\le \tau_t$、$\Delta R_{ij}\le \tau_R$、$\Delta s_{ij}\le \tau_s$。

![SSDB 场景、支撑图与多个 CAD arrangement](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig06-ssdb-results.webp)

![更多 SSDB 场景、场景图与替代 CAD arrangement](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig14-more-ssdb.webp)

在包含二三十个大小物体的 SSDB 密集场景中，如书架、书桌与厨房台面，Fig. 6 与 Fig. 14 并列展示了基于不同检索候选生成的多组 CAD 装配方案 Arrangement 1 / 2 / 3。即便底层换用了尺寸略有差异的替代书架或茶几，四阶段优化器依然能把上层的花瓶、书本和显示器重新安顿在新的支撑面上。

![不同 SSDB 对象组的平均对齐结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table05-object-groups.webp)

按物体可见度与类别拆解的 Table 5 反映了预期的物理规律：完整可见物体的准确率为 `0.34`，高于重度遮挡物体的 `0.25`；大件家具的旋转准确率 rAcc 达 `0.53`，高于细碎日常小件的 `0.44`。

### ScanNet 对比：封闭监督与零样本

在结合 Scan2CAD 标注的真实室内基准 ScanNet 上，零样本 Diorama 与域内全监督模型 **ROCA** 及概率扩散方法 **[DiffCAD](https://arxiv.org/abs/2311.18610)** 进行了对照：

![Diorama、ROCA 与 DiffCAD 的 ScanNet 定性比较](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig07-scannet-comparison.webp)

![Scan2CAD object-focused alignment accuracy](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-table06-scannet-alignment.webp)

结果呈现出明显的闭集专家与开放通才分化。在浴缸、床、垃圾桶、沙发等 9 类闭集主家具上，在 ScanNet 域内训练的 ROCA 取得 `8.72 / 12.87` 的类别与实例准确率，高于零样本 Diorama 的 `3.55 / 5.87`。真实 ScanNet 视频帧伴随较重的运动模糊与残缺视场，原生 DINOv2 零样本块匹配在模糊大件上的鲁棒性不如专门训练的几何特征——这也是后续工作 [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) 重点改进的环节。

但在开放长尾类别 `others` 一列，ROCA 与 DiffCAD 受封闭分类头限制无法输出，Diorama 拿下 `4.76`。从 Fig. 7 渲染也能看到，两个基线漏掉了办公桌上的双显示器、键盘和地面杂物，且办公椅与书桌互相穿透；Diorama 依靠支撑树与四阶段优化保留了桌面小件并理顺了接触关系。

![DiffCAD、ROCA 与 Diorama 使用的 Scan2CAD 评价集合差异](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig13-evaluation-set-differences.webp)

Fig. 13 补充展示了 DiffCAD、ROCA 与 Diorama 在 Scan2CAD 上采用的评价子集差异，跨论文比对数字时需要留意这一测试口径差别。

### 野生照片、文生场景与联动编辑

脱离学术数据集后，Diorama 在未知相机内参的互联网真实照片——来自 Pixabay、Pexels 与 Unsplash——上保持了不错的拆解完整度，能把墙面装饰画、窗帘、桌面绿植和 L 型沙发还原为独立的 CAD 资产组合：

![Diorama 在网络室内图片上的结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig08-in-the-wild.webp)

![更多互联网图片结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig15-more-real-world.webp)

先用文本提示让 Flux-1 生成二维概念图、再交给 Diorama 转为三维场景，构成了一条实用的 Text-to-3D 组合路径。审美构图交给 2D 扩散模型，结构化三维装配交给 Diorama 完成：

![Flux-1 图像生成后接 Diorama 的文本到场景结果](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig09-text-to-scene.webp)

![更多文本到场景案例](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig16-more-text-to-scene.webp)

由于输出是带有支撑树的独立资产集合，在交互编辑中拖动、删除或替换底层书桌时，挂在它节点下的显示器、书本和台灯可以顺着支撑关系联动平移，并重新贴合新桌面：

![Diorama 的对象重排、插入、删除和替换](/images/blog/diorama-zero-shot-single-view-3d-scene-modeling/diorama-fig11-editing.webp)

## 源码组织与坐标系契约

### 分阶段懒加载与缓存主干

把 OWLv2、SAM 2.1、Metric3DV2、DINOv2-L 和 DuoDuoCLIP 同时塞进单卡会直接撑爆显存。官方仓库在基线提交 [`ec54d826`](https://github.com/3dlg-hcvc/diorama/tree/ec54d826cf6b39c6daf88947da897ff9626e5d61) 中，通过 [`run.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/run.py) 与 Hydra 配置 [`config/cfg_wss.yaml`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/config/cfg_wss.yaml) 将全流程设计为按阶段懒加载与磁盘缓存：

| 阶段模块 | 核心源码文件 | 关键实现与容错细节 |
| --- | --- | --- |
| 场景图与 VLM | [`diorama/vlm_agent.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/vlm_agent.py) | `understand_scene`、`generate_scene_graph_from_augment`；内置 `n_trials: 6` 重试应对 JSON 或 ID 校验失败 |
| 开放词汇分割 | [`diorama/vis_agent.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/vis_agent.py) | `detect_objects_w_owlv2`、`segment_objects`、`segment_object_crops_and_pcd`、`augment_image_w_marks`，支持 `SAM2.1 Hiera Large` |
| PlainRecon 空房 | [`diorama/utils/arch_util.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/utils/arch_util.py)、[`scripts/compute_plane_segmentation.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/scripts/compute_plane_segmentation.py) | 串联前景分割、Inpaint-Anything、Metric3DV2、12 种子法线聚类、DBSCAN 与旋转卡壳 |
| 多模态检索 | [`diorama/model/duoduoclip/duoduoclip.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/duoduoclip/duoduoclip.py) | 预计算 FAISS 索引做文本 KNN Top-50 初筛 + 视觉裁剪图 Top-5 重排 |
| 9-DoF 位姿估计 | [`diorama/model/gigazsp/correspondence.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/gigazsp/correspondence.py)、[`diorama/model/gigazsp/gigazsp.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/gigazsp/gigazsp.py) | `dinov2_vitl14` Layer 17、门限 `0.5`、180 视图循环匹配取 Top-50、`solve_umeyama_ransac` 与 `ISTNet` |
| 四阶段布局优化 | [`diorama/model/layout_optim.py`](https://github.com/3dlg-hcvc/diorama/blob/ec54d826cf6b39c6daf88947da897ff9626e5d61/diorama/model/layout_optim.py) | 基于 `SceneSpec` 串联 `place_on_loss`、`support_space_loss`、`support_volume_loss` 与 SAT 碰撞算子 |

### 三条关键三维坐标系约定

把多源视觉模型与跨库 CAD 资产——涵盖 Objaverse、3D-FUTURE、ABO 与 ShapeNet——串成一条三维管线时，绝大多数几何异常都来自坐标系与变换顺序不一致。工程复现必须守住三条约定。

**变换矩阵严格按先缩放、再旋转、后平移排列**。对规范空间点 $p_{\text{cad}}$，各向异性三轴缩放矩阵 $S=\operatorname{diag}(s_x,s_y,s_z)$ 必须先作用在物体自身主轴上，再左乘旋转 $R\in SO(3)$，最后加平移 $t$：

$$
p_{\text{world}}=R(Sp_{\text{cad}})+t, \qquad
T=
\begin{bmatrix}
RS&t\\
0&1
\end{bmatrix}.
$$

一旦写反成 $S(Rp_{\text{cad}})+t$，物体旋转 $45^\circ$ 后再沿世界轴非均匀缩放，方正包围盒会发生剪切形变，变成斜平行四边形。

**跨源资产入库前统一 `canonical_up` 与 `canonical_front`**。不同数据集的原始上方向可能是 $+Y$ 或 $+Z$，正面向可能是 $+X$ 或 $-Z$，原点有的在几何中心、有的在底面中心。若不预先归一化，第一阶段的语义朝向保持项 $e_{\text{sem}}$ 会把错误侧面当作正面锁死。

**接触面法线与支撑面法线同向定义**。朝向对齐损失 $e_{\text{align}}=\lVert \mathbf n_i^c-\mathbf n_j^s\rVert_2$ 中间是减号。源码约定物体底部的接触面法线 $\mathbf n_i^c$ 与桌面顶部的支撑面法线 $\mathbf n_j^s$ 必须方向一致，例如均竖直向上指离表面。不能按封闭网格外法线习惯把底面法线设成朝下，否则优化会把杯子倒扣在桌面上。

## 工程边界与路线互补

从实验数据与系统结构来看，Diorama 有三处明确的工程边界：
- **长链路误差级联**：管线横跨检测、深度、空房修复、支撑树与配准六七个环节。若深度估偏或 VLM 判错父子关系，下游优化器会忠实放大上游错误。
- **检索资产的形似边界**：现成 CAD 网格换来了完整拓扑与可编辑性，但褶皱与局部弧度无法和照片像素级一致，不适合文物数字化或精密逆向测量。
- **免训练背后的推理开销**：单图推理需依次加载七八个视觉模型、遍历 180 张参考图算块匹配，并调商业 GPT-4o API，冷启动与计算成本不低。

与本站精读过的几项相邻三维视觉工作对照，各路线之间的模块化互补关系如下：

| 系统 / 论文 | 核心任务与输入 | 场景表示与机制 | 与 Diorama 的互补关系 |
| --- | --- | --- | --- |
| **Diorama** | 单张室内图恢复可编辑 3D CAD 场景 | PlainRecon 有界平面 + 开放词汇 CAD 检索 + DINOv2 180 视图配准 + 四阶段支撑树优化 | 提供开放世界场景拆解与分阶段防穿模框架，但模糊真实图上的单物体配准精度有限 |
| [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) | 单图零样本高精度 9D CAD 位姿对齐 | 12 数据集 NOC 弱监督 DPT 特征 + 6 视角缓存 + 双向 Top-$k$ + 谱图共识与 SupeRANSAC | 可直接替换第 5 阶段位姿模块：在 ScanNet25k 上以 `0.53s` 将原生 DINOv2 的 `8.7% / 11.3%` 提至 `33.4% / 42.3%` |
| [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) / AssetGen / TripoSG | 单图前馈生成高保真 3D 网格与 PBR 资产 | 结构化稀疏体素潜在空间 O-Voxel / SDF 前馈生成 | 遇到造型特殊的定制家具且检索相似度过低时，可按需生成专属网格接入布局优化 |
| [CompoNeRF](/blog/componerf-text-guided-compositional-nerf-paper-reading/) / [Layout2Scene](/blog/layout2scene-semantic-layout-guided-scene-generation-paper-reading/) | 3D 布局与文本引导生成神经渲染场景 | 多局部 NeRF / 前景 2D Gaussians + 扩散先验蒸馏 | 面向无参考图纯生成并输出神经图元；Diorama 面向单图逆向解析并输出标准 CAD 网格 |
| [Blended-NeRF](/blog/blended-nerf-zero-shot-object-generation-blending-paper-reading/) | 已有 NeRF 场景中的局部 3D ROI 编辑 | 双分支辐射场距离平滑与密度混合 | 在隐式辐射场内局部增删；Diorama 直接修改显式 `SceneSpec` 节点与变换矩阵即可编辑 |

Diorama 没有训练新的端到端场景网络，而是把单图 3D 重建拆成几段职责分明的模块：先擦除家具恢复非曼哈顿建筑外壳，用 Set-of-Mark 把 VLM 收束到离散支撑树推理，用多候选检索与块匹配给出初值，最后靠四阶段自由度解耦让非光滑几何优化稳定收敛。

## 参考资料

- Qirui Wu, Denys Iliash, Daniel Ritchie, Manolis Savva, Angel X. Chang, [Diorama: Unleashing Zero-shot Single-view 3D Scene Modeling](https://arxiv.org/abs/2411.19492v1), arXiv:2411.19492v1（ICCV 2025 Highlight: [Diorama: Unleashing Zero-shot Single-view 3D Indoor Scene Modeling](https://openaccess.thecvf.com/content/ICCV2025/html/Wu_Diorama_Unleashing_Zero-shot_Single-view_3D_Indoor_Scene_Modeling_ICCV_2025_paper.html)）.
- 官方项目页：[3dlg-hcvc.github.io/diorama](https://3dlg-hcvc.github.io/diorama/)；官方开源仓库：[3dlg-hcvc/diorama](https://github.com/3dlg-hcvc/diorama)（源码分析基线 [`ec54d826`](https://github.com/3dlg-hcvc/diorama/tree/ec54d826cf6b39c6daf88947da897ff9626e5d61)）.
- 相关核心文献：[Scan2CAD (CVPR 2019)](https://arxiv.org/abs/1811.11187)、[ROCA (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Gumeli_ROCA_Robust_CAD_Model_Retrieval_and_Alignment_From_a_Single_CVPR_2022_paper.html)、[DiffCAD (SIGGRAPH Asia 2023)](https://arxiv.org/abs/2311.18610)、[Set-of-Mark (arXiv 2023)](https://arxiv.org/abs/2310.11441)、[Metric3D v2 (TPAMI 2024)](https://arxiv.org/abs/2404.15506)、[DuoDuoCLIP (arXiv 2024)](https://arxiv.org/abs/2406.11579)、[GigaPose (CVPR 2024)](https://arxiv.org/abs/2311.14155).
