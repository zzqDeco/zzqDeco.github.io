---
title: "Imaginarium 论文精读：视觉引导、高质量资产库、代码实现与 3D 场景布局生成"
description: "从论文与官方代码双线精读 Imaginarium 如何通过 Flux 图像引导、视觉解析、资产检索、姿态估计、场景图约束和 Blender 物理优化生成高质量 3D 场景布局"
pubDate: "2026-06-26T10:11:20+08:00"
updatedDate: "2026-06-26T10:11:20+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Scene Synthesis"
  - "Computer Vision"
  - "Generative AI"
  - "Graphics"
  - "Code Reading"
draft: false
---

基于 3D-FRONT 与 3D-FUTURE 训练的室内场景生成模型，普遍带着样板间式的空旷感。房间里摆着床、床头柜和椅子，桌面与书架隔层却空无一物，单场景平均只有 `5.09` 个家具。而在游戏关卡或影视布景中，专业美术师耗费 `2.5` 小时搭出的房间往往超过 `31` 个独立物体——书架隔层放满书籍和花瓶，沙发倚着抱枕，茶几铺开托盘与茶具，墙面挂着成组装饰画。

这种落差的根源在于数据供给悬殊。公开的高质量 3D 室内布局只有数千个房间，难以支撑模型直接学出几十件摆件的构图密度与多层支撑关系。反观 2D 图像领域，在海量图文上预训练的 [FLUX.1](https://github.com/black-forest-labs/flux) 早已掌握成熟的透视构图、材质搭配与陈设层次先验。

清华大学、腾讯等团队发表于 SIGGRAPH Asia 2025 & ACM TOG 的 [Imaginarium: Vision-guided High-Quality 3D Scene Layout Generation](https://arxiv.org/abs/2510.15564)（[项目主页](https://ydove0324.github.io/Imaginarium/)、[开源仓库](https://github.com/HiHiAllen/Imaginarium)、[核心数据集](https://huggingface.co/datasets/HiHiAllen/Imaginarium-Dataset)、[派生数据集](https://huggingface.co/datasets/binicey/Imaginarium-3D-Derived-Dataset)）选择先借用 2D 视觉先验，再逆向装配三维资产：上游用自有资产库微调 Flux 生成域对齐引导图，下游通过受控词表场景图、三阶混合姿态估计以及容器子空间与刚体物理优化，还原出高密度且物理可信的 3D 场景。

## 任务形式化与系统管线

给定文本提示 $prompt$ 与预定义三维资产库 $A$，Imaginarium 要输出包含 $n$ 个对象的有序场景配置：

$$
G(O \mid prompt, A)=\{o_1,o_2,\dots,o_n\}, \qquad o_i=\{\text{obj}_i,R_i,t_i,s_i\}.
$$

其中 $\text{obj}_i\in A$ 是选定的 3D 资产模型，$R_i$、$t_i$、$s_i$ 分别是它在世界坐标系下的三维旋转矩阵、平移向量与各向异性缩放因子。

这个映射面临两重矛盾。首先，从一句简短文本到三十多个物体的三维坐标是高度一对多的欠约束问题，需要中间视觉控制面锚定构图。其次，输出资产受限于闭集资产库 $A$。如果 2D 扩散模型自由画出库里不存在的复合家具结构，下游检索只能退而求其次，进而引发穿模。

系统把生成过程解耦为两个独立的命令行脚本：

$$
G(O \mid prompt,A) = \text{I2Layout}\!\big(\text{T2I}(prompt;A),\,A\big).
$$

`run_imaginarium_T2I.py` 调用挂载 LoRA 的 Flux 模型产出 `1024x1024` 引导图。`run_imaginarium_I2Layout.py` 顺序串联 `S0` 至 `S4` 五个子模块完成重建与物理优化。这张 2D 引导图贯穿下游全部五个阶段：S0 用它预测单目度量深度，S1 用它做实例分割与支撑树推理，S2 用裁剪图提取 DINOv2 特征检索 3D 资产与背景贴图，S3 拿裁剪图与 162 个渲染模板做局部匹配恢复姿态，S4 最后拿掩码投影锁住构图不跑偏。

```text
Prompt
  -> [T2I] Flux LoRA 生成 1024x1024 引导图
  -> [S0]  Depth Anything V2 单目深度 + 30/36mm 相机反投影点云
  -> [S1]  受控词表 VLM + Grounding-DINO / SAM 分割 + RANSAC 墙地平面 + 层级场景图
  -> [S2]  点云 OBB + VLM 尺寸校准 + DINOv2 视觉/尺度联合检索 + 背景贴图检索
  -> [S3]  162 视角 AENet 粗匹配 + 单应性 SVD 精排 + OBB 几何主轴融合
  -> [S4]  容器内部子空间对齐 + 预计算体素模拟退火 + Blender 刚体物理下落
```

### 源码阶段划分与工程架构

原论文按算法职责划分为提示扩展、场景图像分析、布局重建与布局优化四块。开源代码在 `core/pipeline.py` 中将其拆为五个落盘契约明确的阶段，便于断点续跑与白盒排错：

| 阶段 | 核心源码 | 关键落盘产物 | 下游用途 |
| --- | --- | --- | --- |
| T2I | `run_imaginarium_T2I.py`、`scripts/flux/train.py` | `generated_images/*.png` | 全局构图、纹理与空间基准 |
| S0 Geometry | `modules/geometry.py` | `depth.png`、`pcd.ply` 调试点云 | S1 墙地拟合、S2 点云 OBB、S3 深度对齐 |
| S1 Parsing | `modules/parsing.py`、`modules/_s1_legacy_functions.py`、`utils/ransac.py` | `masks.pkl`、`floor_walls_pose.json`、`scene_graph_result_final.json` | 裁剪检索、世界系对齐、支撑与分组约束 |
| S2 Retrieval | `modules/retrieval.py`、`modules/_s2_legacy_functions.py`、`utils/obb.py` | `pcd_obb_data.json`、`retrieval_results_final.json`、`texture_retrieval_results.json` | 候选资产、初始尺寸与墙地材质 |
| S3 Pose | `modules/pose.py`、`modules/_s3_legacy_functions.py`、`utils/view_matching.py` | `{scene}_placement_info.json`、`pose_prediction_stitched.png` | 初始 9-DoF 姿态与拼接诊断图 |
| S4 Layout | `modules/layout.py`、`modules/S4_blender_layout_and_corr.py`、`scripts/drop_sim_script.py` | `{scene}_placement_info_s4.json`、`{scene}_render_simu.png`、`.blend` | 物理对齐后的最终三维场景 |

为了稳住十余个深度学习模型与图形学引擎构成的串联管线，官方代码库采用了三项工程隔离措施。

首先是**延迟导入与文件级断点恢复**。`core/pipeline.py` 不在顶层导入重型深度学习包，`core/context.py` 中的 `Context` 统一管理目录树、分级日志、跨阶段字典以及各类模型的按需加载。全流程耗时约 4 分钟且调用外部 VLM API，因此每个阶段启动前会先检查目标文件是否已落盘，存在则直接读取跳过。调试时加上 `--clean` 可强制重跑，加上 `--debug` 会额外导出点云和姿态对比拼接图。

其次是 **Wrapper 与 Legacy 分层**。`parsing.py`、`retrieval.py` 与 `pose.py` 本身只管缓存检查和 `Context` 读写，底层几何算法集中在 `_s1_legacy_functions.py` 至 `_s3_legacy_functions.py`。这样就能在外层轻松挂接性能计时和异常钩子，无需触动几千行底层计算。

最后是 **Blender 子进程隔离**。Blender 4.3.2 自带嵌入式 Python，直接与外部 PyTorch / CUDA 进程混跑容易引发动态库和显存冲突。`LayoutModule.run` 在进入 S4 前会先释放主进程所有视觉模型的 GPU 显存，再通过 `subprocess` 拉起 `blender --background --python modules/S4_blender_layout_and_corr.py`，依靠磁盘 JSON 完成交接。开源版还在论文基础上经 `utils/llm_api.py` 支持了 OpenAI 兼容端点，并补充了背景贴图检索与成套家具分组。

## 域对齐引导图与专业资产库

### Flux LoRA 缩小生成与资产域差

直接用原版 `FLUX.1-dev` 画室内效果图，构图和光影不错，但画出的家具款式过于发散。下游 S2 拿着裁剪图去有限资产库里检索时，常找不到结构相近的网格。原论文消融统计显示，未微调的 Vanilla Flux 下游资产检索 Top-1 命中率仅为 `48.57%`。

作者用自有专业 3D 场景渲染图，按 [DreamBooth](https://arxiv.org/abs/2208.12242) 方式在 `FLUX.1-dev` 的 Transformer 上挂载 LoRA 低秩适配器微调，秩设为 `r=16`、缩放系数 `lora_alpha=16`。`run_imaginarium_T2I.py` 的核心推理结构如下：

```python
transformer = FluxTransformer2DModel.from_pretrained(...)
transformer.add_adapter(LoraConfig(r=16, lora_alpha=16, ...))
set_peft_model_state_dict(transformer, lora_state_dict)
pipeline = FluxPipeline.from_pretrained(..., transformer=transformer)
image = pipeline(prompt, height=1024, width=1024, ...).images[0]
```

默认配置以 `guidance_scale = 7.5`、推理 `50` 步输出 `1024x1024` 方形图，配合 `--num 4` 一次采样多张候选，方便挑出遮挡最少、透视最稳的一张进入下游。

在 `100` 张生成图的人工标注评测中，LoRA 微调把资产检索 Top-1 命中率从 `48.57%` 推高到 **`68.70%`**，Top-3 从 `68.57%` 升至 **`83.21%`**。与此同时，衡量图像多样性的 `DIV LPIPS` 从 `0.5782` 微升至 `0.5901`。微调只把家具形态与风格拉进了资产库分布域，没有让模型背诵那 `147` 个训练房间。

### 高密度资产库与离线派生数据

Imaginarium 能拉高场景陈设密度，离不开由 20 位具备三年以上经验的 3D 美术师搭建的 **Imaginarium Dataset**。与常用学术资产库 3D-FUTURE 相比，数据密度和细粒度不在同一档位：

| 统计维度 | Imaginarium 数据集 | 3D-FUTURE 数据集 |
| --- | --- | --- |
| 独立 3D 资产数 | `2,037` 个精模，含大量小摆件 | 以基础大件家具为主 |
| 细粒度类别数 | `500` 个细类 / `237` 个大类 | `34` 类 |
| 场景功能类型 | 约 `20–21` 类室内外空间 | 卧室、客厅、餐厅等常规房型 |
| 手工搭建布局数 | `147` 套艺术级场景 | — |
| 单场景平均物体数 | **`31.86`** 个 | `5.09` 个 |

工程部署把数据分成两个 Hugging Face 仓库，以离线预计算换取推理速度。核心仓库 [`HiHiAllen/Imaginarium-Dataset`](https://huggingface.co/datasets/HiHiAllen/Imaginarium-Dataset) 存放 `.fbx/.blend` 网格、尺寸类别元数据表、背景墙地贴图，以及专门标注的**容器内部可放置子空间**，提前标出了每个书架和敞开柜体的内部隔层三维包络。

派生仓库 [`binicey/Imaginarium-3D-Derived-Dataset`](https://huggingface.co/datasets/binicey/Imaginarium-3D-Derived-Dataset) 则离线打包了全部资产的 162 视角球面渲染模板、DINOv2 Patch 特征嵌入与预计算体素网格。没有这套派生包，仅本地重渲染 2,037 个资产的 162 视角模板就需要 1–2 天。

## 深度反投影与场景图解析

### 单目深度与 30/36mm 焦距近似

进入 `modules/geometry.py` 后，`GeometryModule.run` 先调用在 Hypersim 室内数据上微调过的 [Depth Anything V2](https://arxiv.org/abs/2406.09414) 权重 `depth_anything_v2_metric_hypersim_vitl.pth`，预测出绝对深度图 `depth.png`。合成引导图没有相机 EXIF，源码直接写了一个线性焦距近似：

```python
def estimate_focal_length(width):
    return int(30 / 36 * width)
```

微调 Flux 所用的 3D 训练渲染图统一采用了接近 Unreal Engine 5 广角镜头的相机设定，即焦距 `30mm`、全画幅传感器宽度 `36mm`。微调后的引导图自然继承了这一视场角。系统据此设定 $f_x=f_y=\frac{30}{36}W$、光心 $(c_x,c_y)=(W/2,H/2)$，由 `create_point_cloud` 反投影出尺度合理的相机系稠密点云。

### 受控词表分割、平面拟合与支撑树

S1 的底层逻辑位于 `modules/_s1_legacy_functions.py`。系统先让 VLM 识别画面中的所有物体，但硬性规定输出类别必须取自资产库预定义词表。经二次核查去重后，类别词交由 [Grounding DINO](https://github.com/IDEA-Research/Grounding-DINO-1.5-API) 定位 2D 检测框，再由 [Segment Anything](https://arxiv.org/abs/2304.02643) 抠出精细掩码 `masks.pkl`。受单张 `1024` 图像的远景分辨率与遮挡所限，大件主家具的检测恢复率达到 `92.31%`，次要小摆件为 `70.41%`。

分离出前景后，`utils/ransac.py` 在背景点云上运行 RANSAC 拟合正交的地面、墙面与天花板平面，持久化为 `floor_walls_pose.json`。这一步既把相机坐标系旋正到以地面为 $XY$ 平面、竖直向上为 $+Z$ 轴的世界系，也为后续靠墙对齐确立了墙面法向量。

构建场景图时，`prompts/used_prompts.py` 不要求 VLM 猜三维坐标，而是用三段受控提示与几何校验把任务收窄到离散拓扑推理。

首先，`SCENE_HIERARCHICAL_TRAVERSAL_PROMPT` 要求 VLM 按**功能区域 $\to$ 父物体 $\to$ 子物体**的树状 JSON 遍历画面。例如先找会客区，再定父物体咖啡桌，最后列出桌面承载的托盘、花瓶与画册，天然把摆件、抱枕与隔层书籍归位到支撑树叶节点。

接着，判定支撑关系 $\text{obj}_a \prec \text{obj}_b$ 时，源码将三维点云高度关系——$b$ 的底面高于 $a$ 且水平投影重叠——与 VLM 视觉确认结合起来。这套双重校验让地面支撑树准确率达到 **`91.95%`**，全局场景图准确率达到 **`93.26%`**。同时，系统为每个物体标出五个布尔属性：`isOnFloor` 是否落地、`isAgainstWall` 是否靠墙及靠哪面墙、`isHangingFromCeiling` 是否吊挂，以及 `isHangingOnWall` 是否墙面挂载。

最后，`analyze_groups_and_facing_relations` 抽取正面相对关系 `directlyFacing` 和**同款成套分组 `Groups`**。围坐餐桌的四把餐椅或床头两侧的床头柜会被编入同一 Group ID，下一阶段强制复用同一检索资产，消除“四把餐椅四个款式”的拼凑感。

### 尺寸校准与视觉-尺度联合检索

进入 S2 后，`modules/_s2_legacy_functions.py` 中的 `cal_pcd_obb_data` 根据实例掩码裁出局部点云并拟合初始带朝向三维包围盒（OBB）。单目深度在物体边缘容易出现飞点，半遮挡物体点云也常残缺，导致初始 OBB 扁平失真。为此，源码在检索前插入 `refine_dimensions_with_vlm`，把点云初算的长宽高与物体图像发给 VLM，借日常尺度常识——例如一把标准餐椅约 $0.5\text{m}\times 0.5\text{m}\times 0.85\text{m}$——修正极端比例偏差。

检索阶段若只比图像外观相似度，容易把双人短沙发错配成三人长沙发。系统用 `dinov2_vitl14.pth` 提取裁剪图特征，与同类别候选资产的 162 视角特征库比对，并在打分里减去三维尺寸差异惩罚项：

$$
score = \text{visual\_similarity} - \alpha \cdot \text{size\_difference}, \qquad \alpha = 0.1.
$$

同一 Group 的多个实例会汇总组内得分，统一指派最优资产 ID。此外，`utils/obb.py` 中的 `TextureRetrieval` 结合图像块特征与颜色直方图，从背景贴图库检索匹配的地板木纹与墙面材质。

## 三阶混合姿态估计

选定 3D 资产 $\text{obj}_i$ 后，S3 迎来全管线几何难度最高的一步。`modules/_s3_legacy_functions.py` 与 `utils/view_matching.py` 要仅凭受遮挡的单视角裁剪图和单目点云，把三维资产旋正到 $5^\circ$ 以内。单独做点云配准如 ICP，单目点云只有迎向相机的一面且带深度畸变，极易发散。单独做 2D 模板匹配，对称家具容易 $180^\circ$ 前后颠倒，离散视角间隔也卡不准 $5^\circ$ 以内的精细朝向。

Imaginarium 因此把视觉局部特征与三维点云几何串成三阶，各管一段误差区间。

### 162 视角粗匹配与单应性精排

第一阶借鉴 [GigaPose](https://arxiv.org/abs/2311.14155) 的密集对应思路。系统离线在单位球面均匀采样 `162` 个视角，用姿态敏感编码器 AENet 预提取了 `[N, 162, 1024, 16, 16]` 的局部特征图。在线推理时，计算待测物体裁剪图 $I_{\mathbf{m}_i}$ 与候选资产第 $v_k$ 个模板渲染图 $I_{\mathbf{m}_i,v_k}^{A}$ 在前景匹配点集 $\mathcal{K}^{v_k}$ 上的局部余弦相似度之和：

$$
\text{sim}_{img}(I_{\mathbf{m}_i,v_k}^{A}, I_{\mathbf{m}_i})
=
\sum_{j\in\mathcal{K}^{v_k}}
\cos\left\langle
F_{ae}(I_{\mathbf{m}_i,v_k}^{A})_{img}(j),\,
F_{ae}(I_{\mathbf{m}_i})_{img}(j)
\right\rangle.
$$

按得分排序锁定粗候选视角集 $V_{can}$ 后，第一阶在粗方向 `mAP@45°` 上能拿到 `67.92%`。但由于它只是把各块相似度直接相加，没有检查匹配点对是否满足二维刚体透视一致性，`mAP@15°` 掉到了 `15.34%`，`mAP@5°` 只有 `4.30%`。

第二阶专门筛除几何错位的伪匹配。源码在 $V_{can}$ 上调用 `compute_homography`，以 RANSAC 从密集匹配点对估计模板图到真实图的二维单应性矩阵 $H_v$，随后对其奇异值分解（SVD）得到正交因子 $U_v, V_v^T$，按 $U_v V_v^T$ 偏离单位矩阵 $I$ 的 Frobenius 范数距离选出前 $k$ 个精排视角：

$$
\{v_i^{vis}\}_{i=1}^{k}
=
\arg\min_{v\in V_{can}}^{(k)}
\left\lVert U_vV_v^T-I \right\rVert_F^2.
$$

如果模板视角 $v$ 与真实朝向吻合，两图间的平面映射应当接近无旋转扭曲的恒等变换，$U_v V_v^T$ 趋近于 $I$；若视角偏转过大或正反颠倒，匹配点对就会剧烈扭曲。加上这一步 SVD 精排后，`mAP@15°` 从 `15.34%` 跃升至 **`59.42%`**。

### 点云 OBB 融合与小物体回退

球面 `162` 个离散模板本身间隔十余度，即便选对最近视角，`mAP@5°` 仍停留在 `5.21%`。单目点云拟合出的 OBB 恰好性质互补：它分不清家具的正脸与后背，存在 $90^\circ/180^\circ$ 对称歧义，但对长沙发、长餐桌这类大件，主轴切线角连续且精度很高。

第三阶在 `find_view_best_match_obb` 中把视觉精排候选 $\{v^{vis}\}$ 与点云 OBB 对称方向候选 $\{v^{obb}\}$ 配对，计算三维旋转矩阵的测地线夹角 $\theta$：

$$
(v_*^{obb},v_*^{vis})
=
\arg\min
\arccos\left(
\frac{\text{Trace}(R^{v^{vis}T}R^{v^{obb}})-1}{2}
\right),
$$

并以 $\tau=\pi/5$（$36^\circ$）为容差阈值做自适应融合或回退：

$$
v_{best}
=
\begin{cases}
v_*^{obb}, & \theta \le \tau, \\
v_1^{vis}, & \theta > \tau.
\end{cases}
$$

当 $\theta \le \pi/5$ 时，点云 OBB 拟合正常，系统用视觉候选 $v_*^{vis}$ 消掉 OBB 的正反面歧义，采纳角度更精细的几何朝向 $v_*^{obb}$。这一步直接把 `mAP@5°` 从 `5.21%` 推升至 **`66.57%`**。当 $\theta > \pi/5$ 或目标是点云稀疏的小摆件时，系统判定 OBB 主轴已被遮挡污染，自动回退到视觉精排第一名 $v_1^{vis}$。最后源码把位姿变换到 Blender 世界系，并对画幅边缘截断物体做平移补偿。

## 容器子空间与物理布局优化

S3 对三十多个物体逐个独立求解，直接放进同一个三维空间必然存在靠墙缝隙、隔层书籍悬浮或相邻穿模。独立 Blender 进程运行 `modules/S4_blender_layout_and_corr.py`，通过 `BlenderManager`、`VoxelManager`、`ObjManager` 与 `RelativePoseManager` 四个管理器依次收口。

### 墙面贴合与容器内部子空间

局部几何修正分两步。第一步处理大件家具贴墙与朝向：带 `isAgainstWall` 标记的柜体或床，背面法线强制对齐 S1 拟合出的墙面法线并平移贴紧；桌椅组合经 `process_directly_facing` 微调，让餐椅正面朝向餐桌。

第二步解决**书架与柜体内部陈设**。传统支撑树优化只把子物体底面高度 $z_{\min}$ 吸附到父物体包围盒顶面 $z_{\max}$，结果书架里的书和花瓶全被挪到了书架顶盖上。Imaginarium 读取资产库预标注的内部可放置子空间（Internal Placement Spaces），先按 S3 初始三维位置找到最近的隔层子空间，把子物体吸附到隔层底板。若子物体略高于隔层净高，系统会自动微调缩放比例 $s_i$，并在隔层内部消解横向碰撞。

### 体素模拟退火与刚体下落仿真

全局平移优化要在消除穿模和悬空的同时，尽量维持 2D 引导图的视觉构图。目标函数由初始位置保真项与参考视角 $v_{ref}$ 下的渲染掩码重合项组成：

$$
\min_{\{t_i^{update}\}}
\sum_i
\lambda_1 \left\lVert t_i-t_i^{update}\right\rVert_2^2
+
\left\lVert
\mathbf{m}_i-
\mathcal{R}_{\mathbf{m}}(\text{obj}_{\mathbf{m}_i},v_{ref})
\right\rVert_2^2, \qquad \lambda_1 = 0.1.
$$

解空间同时受四项物理硬约束：

$$
\text{obj}_{\mathbf{m}_i}\cap \text{obj}_{\mathbf{m}_j}=\emptyset,
\quad
z(\text{obj}_{\mathbf{m}_i})_{max}=t^c,
\quad
d(\text{obj}_{\mathbf{m}_i},\text{obj}_w)=0,
\quad
z(\text{obj}_{\mathbf{m}_j})_{min}=z(\text{obj}_{\mathbf{m}_i})^*.
$$

四项依次要求任意两物体互不穿模、吊挂物体顶面贴合天花板 $t^c$、靠墙物体到墙面 $\text{obj}_w$ 距离为零，以及被支撑子物体底面严格贴合父物体有效支撑面 $z(\text{obj}_{\mathbf{m}_i})^*$。

如果每次位置扰动都在高面数三角网格上算精确布尔交集和可微渲染，耗时会拉到数小时。`VoxelManager` 改用预计算体素网格充当快速碰撞代理，在体素空间内毫秒级评估重叠体积与约束违背度，配合模拟退火 `simulated_annealing` 跳出局部极小。这一步把场景支撑正确率从局部修正后的 `72.86%` 提至 **`90.80%`**，平均穿模物体对数从 `4.43` 对减半至 **`2.21` 对**。

最后，针对沙发抱枕、床头靠垫或斜靠书本等曲面接触，脚本为父支撑物挂上被动刚体、为子物体挂上主动刚体，调用 `scripts.drop_sim_script.run_drop_simulation` 推进重力下落仿真。细微悬空的摆件在重力下自然沉降并贴合曲面，支撑正确率最终升至 **`91.34%`**，平均穿模降至 **`2.20` 对**。

## 实验表现、消融与故障定位

在单张 NVIDIA A100 GPU 上，Imaginarium 生成一套三十余件物体的场景总耗时约 **`240` 秒**。其中 T2I 占 `10 s`，S0 与 S1 合计 `110 s`，S2 与 S3 合计 `60 s`，S4 物理优化 `60 s`，相比美术师平均 `2.5` 小时手工搭建提速近 40 倍。仅跑 `I2Layout` 在 24GB 显存的 RTX 3090 上即可完成。

### 人类评测、姿态基准与关键消融

作者组织了两轮人工评测，对比 [DiffuScene](https://arxiv.org/abs/2303.14207)、[HOLODECK](https://arxiv.org/abs/2312.09067)、[LayoutGPT](https://arxiv.org/abs/2305.15393) 与 [InstructScene](https://openreview.net/forum?id=ELrEzO9DEq)。

第一轮由 `100` 名高年级艺术生在餐厅、客厅、卧室上进行双盲成对比较，表内为 Imaginarium 在合理真实性与审美连贯性上的胜率：

| 对比基线 | 合理性 餐厅 / 客厅 / 卧室 | 合理性 均值 | 审美 餐厅 / 客厅 / 卧室 | 审美 均值 |
| --- | :---: | ---: | :---: | ---: |
| DiffuScene | 75.69% / 82.59% / 79.37% | **79.22%** | 74.86% / 85.57% / 80.72% | **80.38%** |
| HOLODECK | 79.27% / 77.08% / 76.79% | **77.71%** | 82.72% / 72.92% / 74.55% | **76.73%** |
| LayoutGPT | N/A / 76.69% / 76.50% | **76.60%** | N/A / 77.54% / 81.11% | **79.33%** |
| InstructScene | 66.33% / 68.46% / 61.29% | **65.36%** | 69.39% / 75.17% / 72.90% | **72.49%** |

第二轮由 `20` 位资深 3D 艺术家与 GPT-4o 对 `60` 个生成场景做 5 分制独立打分，表内格式为“艺术家 / GPT-4o”：

| 生成方法 | Composition ↑ | Semantic ↑ | Aesthetic ↑ | Overall ↑ |
| --- | :---: | :---: | :---: | :---: |
| **Imaginarium** | **3.35 / 3.16** | **3.29 / 2.86** | **3.37 / 3.16** | **3.34 / 3.06** |
| InstructScene | 2.91 / 3.07 | 2.75 / 2.83 | 2.89 / 3.08 | 2.85 / 2.99 |
| DiffuScene | 2.86 / 3.07 | 2.80 / 2.78 | 2.83 / 3.07 | 2.83 / 2.97 |
| HOLODECK | 2.71 / 2.91 | 2.56 / 2.55 | 2.80 / 2.86 | 2.69 / 2.77 |
| LayoutGPT | 2.42 / 2.97 | 2.26 / 2.83 | 2.35 / 2.97 | 2.34 / 2.92 |

GPT-4o 给五种方法的综合分都挤在 `2.77–3.06` 之间，对穿模和缺少小摆件较宽容。专业 3D 艺术家则明显拉开了档次：LayoutGPT 仅 `2.34`、HOLODECK 为 `2.69`，Imaginarium 拿到最高的 `3.34`。

在 `30` 张真值渲染图的单图重建保真度测试中，主家具恢复率达 `92.31%`、类别保持率 `95.83%`、旋转精度 AUC@60° 达 `74.83%`、平移精度 `AUC@0.5m` 达 `84.32%`。次要装饰物的类别保持率与平移精度也分别达到 `91.67%` 和 `80.40%`。

在作者构建的单图三维旋转基准 **3DF-CLAPE** 上，三阶混合估计在类别级与实例级赛道均显著高于单目位姿基线：

| 姿态估计方法 | Category-level AUC@60° ↑ | Instance-level AUC@60° ↑ |
| --- | ---: | ---: |
| DiffCAD | 26.45% | 25.44% |
| DINOv2 | 31.68% | 31.38% |
| GigaPose | 39.85% | 57.43% |
| AENet | 45.32% | 62.16% |
| SPARC | 52.54% | 61.46% |
| Orient Anything | 56.07% | 56.24% |
| **Imaginarium** | **70.06%** | **81.44%** |

S3 子模块消融显示，视觉匹配与几何主轴各自负责不同的精度段：

| AENet 162 视角 | 单应性 SVD | 点云 OBB 融合 | mAP@5° ↑ | mAP@15° ↑ | mAP@45° ↑ |
| :---: | :---: | :---: | ---: | ---: | ---: |
| ✓ | ✗ | ✗ | 4.30% | 15.34% | 67.92% |
| ✓ | ✓ | ✗ | 5.21% | 59.42% | 76.07% |
| ✓ | ✗ | ✓ | 36.22% | 71.73% | 77.16% |
| **✓** | **✓** | **✓** | **66.57%** | **75.28%** | **80.61%** |

单应性 SVD 专治 $15^\circ$ 级别的离散视角错选，将 `mAP@15°` 从 `15.34%` 提至 `59.42%`。点云 OBB 主轴则在粗方向选对的前提下给出 $5^\circ$ 以内的连续对齐，把 `mAP@5°` 拉到 `66.57%`。同样地，S4 递进消融显示支撑正确率从 S3 原始输出的 `62.45%`（穿模 `5.43` 对）起步，经局部对齐升至 `72.86%`（`4.43` 对），经体素退火升至 `90.80%`（`2.21` 对）。最后叠加上刚体下落仿真，支撑正确率稳定在 **`91.34%`**，平均穿模压至 `2.20` 对。

### 串联管线的故障逆向定位

整条管线串联九个环节。运行 `python run_imaginarium_I2Layout.py demo/demo_0.png --clean --debug` 时，一旦最终渲染图 `{scene}_render_simu.png` 出现异常，不必盲目重跑，可按 `Context` 落盘文件逐层回溯根因：

| 观测症状 | 排查阶段与文件 | 常见失效原因 |
| --- | --- | --- |
| 地板整体倾斜，靠墙家具贴向空气 | S0 / S1：`depth.png`、`floor_walls_pose.json` | 视角过偏或前景占满画面，背景像素不足导致 RANSAC 法线翻转 |
| 引导图里可见的家具在 3D 场景中消失 | S1：`masks.pkl`、`final_detect_items.pkl` | VLM 未归入受控类别表，或 Grounding-DINO 置信度低于阈值 |
| 桌面摆件掉到地上，或四把餐椅款式不一 | S1：`scene_graph_result_final.json` | 支撑树漏判 `parent` 误标为落地，或成套分组漏归同组 |
| 位置大致对，但资产款式怪异或被压扁 | S2：`retrieval_results_final.json`、`pcd_obb_data.json` | 引导图出现资产库缺失的复合拓扑，或遮挡点云 OBB 尺寸失真 |
| 沙发、书架或柜体发生 $180^\circ$ 前后颠倒 | S3：`pose_prediction_stitched.png` | 正背面纹理高度对称导致视觉选错半空间，OBB 夹角落在 $\tau$ 内 |
| 书架隔层书籍穿板或悬浮 | S4：`{scene}_placement_info_s4.json` | 资产内部子空间净高不足，或模拟退火步数不够陷入局部极小 |

## 路线取舍与落地局限

把 Imaginarium 与几条代表性 3D 场景生成和重建路线并排对照，各自在先验来源、资产形态与物理求解上的取舍如下：

| 代表工作 | 核心路径 | 3D 资产与表示 | 关系与物理约束 | 突出特点与局限 |
| --- | --- | --- | --- | --- |
| ATISS / DiffuScene | 3D 布局空间自回归或单阶段扩散 | 3D-FUTURE 检索网格 | 隐式分布学习，少显式物理约束 | 生成快，受限于 3D-FRONT 密度均值约 5 件 |
| LayoutGPT / HOLODECK | LLM 规划 + 规则或优化落位 | 检索资产 | 文本或程序化空间约束 | 文本理解灵活，细粒度摆件与真实物理接触较弱 |
| CasLayout | 户型图 $\to$ 四阶段级联扩散 | OBB + 3D-FUTURE 检索 | 功能区稀疏图 + 双向 Relation VAE + 建筑重建 | 25–41 ms 实时采样且严守门窗净空，以大件主家具为主 |
| Diorama | 单张野外照片 $\to$ 零样本 CAD 装配 | 跨源 60K+ CAD 检索 | 空房平面恢复 + Set-of-Mark 支撑树 + 四阶段 OBB 优化 | 开放词汇泛化强，单图零样本配准受单目深度制约 |
| **Imaginarium** | **文本 $\to$ Flux LoRA 引导图 $\to$ 检索与物理优化** | **自建 2,037 精模库 + 内部子空间 + 预计算体素** | **受控 VLM 场景图 + 三阶混合姿态 + 体素退火与刚体仿真** | **单场景均 31.86 物体，隔层陈设与网格质量高；耗时长且依赖闭集资产库** |

在工程落地上，这套路线需要承担三项现实限制：
- **闭集资产与前期准备成本**：系统强依赖预标注资产库，包含内部子空间、162 视角模板、DINOv2 特征与体素。一旦新增品类或切换美术风格，必须同步补齐离线派生数据并重训 Flux LoRA。
- **单视角遮挡上限**：三维装配的视觉信息全来自单张引导图。被前景遮死的角落或远景小摆件在 S1 就会漏检，次要物体恢复率为 `70.41%`，只能在前置多图采样时挑遮挡更少的候选缓解。
- **串联延迟与外部依赖**：单场景约 4 分钟的耗时加上多轮 VLM API 调用，适合离线资产搭建、原型生成和基于 2D 局部重绘的迭代制作，不适合毫秒级实时交互。

## 参考资料

- Zhu et al., 2025. [Imaginarium: Vision-guided High-Quality 3D Scene Layout Generation](https://arxiv.org/abs/2510.15564).
- Hugging Face Paper Page. [Imaginarium metadata](https://huggingface.co/papers/2510.15564).
- HiHiAllen. [Imaginarium official repository](https://github.com/HiHiAllen/Imaginarium).
- Imaginarium project page. [Vision-guided High-Quality 3D Scene Layout Generation](https://ydove0324.github.io/Imaginarium/).
- Hugging Face Dataset. [HiHiAllen/Imaginarium-Dataset](https://huggingface.co/datasets/HiHiAllen/Imaginarium-Dataset).
- Hugging Face Dataset. [binicey/Imaginarium-3D-Derived-Dataset](https://huggingface.co/datasets/binicey/Imaginarium-3D-Derived-Dataset).
- Paschalidou et al., 2021. [ATISS: Autoregressive Transformers for Indoor Scene Synthesis](https://arxiv.org/abs/2110.03675).
- Tang et al., 2024. [DiffuScene: Denoising Diffusion Models for Generative Indoor Scene Synthesis](https://arxiv.org/abs/2303.14207).
- Lin and Mu, 2024. [InstructScene: Instruction-Driven 3D Indoor Scene Synthesis with Semantic Graph Prior](https://openreview.net/forum?id=ELrEzO9DEq).
- Feng et al., 2024. [LayoutGPT: Compositional Visual Planning and Generation with Large Language Models](https://arxiv.org/abs/2305.15393).
- Yang et al., 2024. [HOLODECK: Language Guided Generation of 3D Embodied AI Environments](https://arxiv.org/abs/2312.09067).
- Dhamo et al., 2021. [Graph-to-3D: End-to-End Generation and Manipulation of 3D Scenes Using Scene Graphs](https://arxiv.org/abs/2108.08841).
- Zhai et al., 2024. [CommonScenes: Generating Commonsense 3D Indoor Scenes with Scene Graphs](https://arxiv.org/abs/2305.16283).
- Nguyen et al., 2024. [GigaPose: Fast and Robust Novel Object Pose Estimation via One Correspondence](https://arxiv.org/abs/2311.14155).
- Yang et al., 2024. [Depth Anything V2](https://arxiv.org/abs/2406.09414).
- Kirillov et al., 2023. [Segment Anything](https://arxiv.org/abs/2304.02643).
- Ren et al., 2024. [Grounding DINO 1.5 API](https://github.com/IDEA-Research/Grounding-DINO-1.5-API).
- Ruiz et al., 2023. [DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242).
- Black Forest Labs. [FLUX.1](https://github.com/black-forest-labs/flux).
