---
title: "Blended-NeRF 论文精读：现有 NeRF 场景中的零样本对象生成、ROI 编辑与体渲染融合"
description: "精读 Blended-NeRF 如何通过 3D ROI、CLIP 引导、双 NeRF 场融合、距离平滑和官方代码实现现有神经辐射场中的对象插入、替换与材质编辑"
pubDate: "2026-06-30T11:58:46+08:00"
updatedDate: "2026-06-30T11:58:46+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "NeRF"
  - "3D Scene Editing"
  - "Text-to-3D"
  - "Computer Vision"
  - "Graphics"
  - "Code Reading"
draft: false
---

在已训练好的神经辐射场（NeRF）场景中做局部编辑，比二维修图困难得多。标准 NeRF 把整个三维世界的体密度与颜色耦合在同一组多层感知机权重里，内部并不存在独立的对象边界。

直接用文本损失微调原网络，梯度会顺着共享权重波及全局，让非编辑区的背景纹理一起退化。若改用 CLIP 这类粗粒度视觉语言模型提供零样本监督，网络还容易在半空中生成只对正面有效的二维扁平贴片。即使额外训练一个新辐射场再拼回原场景，包围盒边界处也会留下生硬的几何与色彩接缝。

耶路撒冷希伯来大学团队提出的 [Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields](https://arxiv.org/abs/2306.12760v2)（[项目主页](https://www.vision.huji.ac.il/blended-nerf/)、[官方代码](https://github.com/orig333/Blended-NeRF)）用双分支辐射场回应了这组矛盾。它冻结原始场保护背景，从原权重克隆出生成分支并限定在 3D ROI 包围盒内积分训练，推理时再在光线采样点层用距离平滑与双模式密度合成完成无缝融合。

## 双分支框架与 ROI 局部隔离

标准 NeRF 将三维坐标 $\mathbf{x}$ 与观察方向 $\mathbf{d}$ 映射为体密度 $\sigma$ 和 RGB 颜色 $\mathbf{c}$，写为 $F_\theta(\mathbf{x}, \mathbf{d}) = (\sigma, \mathbf{c})$。沿相机光线 $\mathbf{r}$ 采集 $N$ 个离散点后，像素颜色由各采样点按不透明度与累计透射率 $T_i$ 积分得到：

$$
\mathbf{C}(\mathbf{r}) =
\sum_{i=1}^{N}
T_i \left(1 - \exp(-\sigma_i \delta_i)\right)\mathbf{c}_i,
\qquad
T_i = \exp\left(-\sum_{j<i}\sigma_j\delta_j\right).
$$

在已有场景里执行局部增删改时，这种全场景耦合表示会带来三个直接限制。第一，前景物体与背景共享同一套网络权重，局部梯度难以隔离。第二，空间中任意一点的密度变化都会改变所有穿过该点的光线透射率 $T_i$，单视角优化容易在其他角度露出破绽。第三，零样本图文编码器只评估整图语义，无法自动把编辑约束在指定局部。

![Fig. 1: Blended-NeRF overview](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig01-overview.webp)

如 Fig. 1 所示，Blended-NeRF 把流程拆为左侧的局部训练阶段与右侧的体渲染融合阶段。系统并行维护两个结构相同的辐射场：原始场 $F^O_\theta$ 全程冻结，负责保存非编辑区与融合基准；生成场 $F^G_\theta$ 从 $F^O_\theta$ 克隆初始化，只负责在用户给定的绿色 3D ROI 包围盒内学习新内容。

训练期，相机围绕包围盒采样光线，且只积分落入盒内的采样点，拼上随机背景后送入 CLIP 计算语义损失。推理期，系统切回正常全局视角发射完整光线。盒外采样点完全查询 $F^O_\theta$，盒内采样点则同时查询 $F^O_\theta$ 与 $F^G_\theta$，在采样点层面混合后再统一沿光线积分。

### 原场景克隆初始化与盒内积分

网络输入沿用标准 NeRF 的高频位置编码，将标量坐标 $x$ 映射到 $L$ 个频段的周期特征：

$$
\gamma(x) =
\left[
\cos(2^l x), \sin(2^l x)
\right]_{l=0}^{L-1}.
$$

在官方源码 `BlendedNeRF/run_BlendedNeRF.py` 的 `create_nerf(args)` 中，系统实例化两套粗细级联网络：`fixed_model` 与 `fixed_model_fine` 对应原始场 $F^O_\theta$，`model` 与 `model_fine` 对应生成场 $F^G_\theta$，两者启动前都加载 `base_weights/` 下的原场景权重。

**从原场景权重克隆初始化，是局部编辑能否稳定收敛的前提。** 如果从随机噪声起步，生成分支在训练初期面对的是一片空白或噪点，缺乏当前场景的坐标原点、尺度比例与光照基调，在粗粒度 CLIP 梯度下极易发散。继承原权重后，生成分支从第 0 步起就具备正确的空间尺度、已有物体骨架与局部色彩分布，优化只需聚焦于将盒内对象改造成目标语义。

| 论文概念 | 官方源码符号 | 职责与数据流 |
| --- | --- | --- |
| 原始辐射场 $F^O_\theta$ | `fixed_model`、`fixed_model_fine` | 冻结梯度，提供盒外背景与盒内融合基准 |
| 生成辐射场 $F^G_\theta$ | `model`、`model_fine` | 从 `base_weights` 克隆初始化，在 ROI 内更新 |
| 3D ROI 包围盒 | `box_points_path`、`box_points` | 定义三维空间中的轴对齐长方体编辑范围 |
| 盒内隔离渲染 | `render_in_box_fn` | 训练期仅积分盒内采样点，输出 RGB、透射率与视差图 |
| 体渲染级融合 | `raw2outputsBlend`、`render_full_frame_fn` | 推理期在采样点层合并双分支输出并渲染整帧 |

为了确保语义监督只作用于编辑区，训练期的局部隔离渲染定义为分段积分：

$$
C(r)=
\begin{cases}
\sum_{\mathbf{x}_i \in B} T_i(1-\exp(-\sigma_i \delta_i))\mathbf{c}_i,
& \exists \mathbf{x}_i \in r \text{ such that } \mathbf{x}_i \in B,\\
0, & \text{otherwise}.
\end{cases}
$$

对于任意训练光线 $r$，系统只积分落在包围盒 $B$ 内部的采样点，盒外采样点一律视为真空。这种做法切断了 CLIP 借助背景上下文走捷径的通道：想在草地上生成草莓，模型不能靠周围绿叶骗分，必须在盒内长出实打实的草莓。同时，盒外空间完全不进入计算图，推理时由冻结的 `fixed_model` 直接接管，保证背景像素不被篡改。

![Fig. 2: Large object replacement](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig02-large-object-replacement.webp)

Fig. 2 的船只场景展示了 3D ROI 作为交互接口的边界效应。用户框住船底与周边海面后，可将原有沙水替换为冰面、草地或岩石，而船体桅杆与缆绳保持不变。这也说明包围盒尺寸需要拿捏：框得过小，新生成的地貌会在盒壁处被裁断；框得过大，生成分支则可能误伤原本希望保留的船身结构。官方仓库为此提供了 `find_3d_box_blender.ipynb`、`find_3d_box_llff.ipynb` 与 `find_3d_box_llff_360.ipynb` 三个交互 Notebook，用于从多视角框定长方体并导出 `.pt` 顶点文件。

## 采样点级距离平滑与双模式密度合成

生成分支训练完成后，如何在渲染全图时将其放回原场景，同时支持“保留原物体并包裹新元素”与“擦除旧物体并原位替换”两类截然不同的编辑，是这套方法的核心所在。

### 距离平滑算子

如果在包围盒内外做非黑即白的硬切换，盒内全用 $F^G_\theta$、盒外全用 $F^O_\theta$，生成分支在盒壁附近的任何残余密度或色差，都会在三维空间里暴露出六个明显切面。Blended-NeRF 没有在 2D 渲染图上做后期羽化，而是将平滑过渡下沉到了三维光线采样点层。

![Fig. 3: Distance Smoothing Operator](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig03-distance-smoothing.webp)

设采样点 $\mathbf{x}$ 到包围盒几何中心的欧氏距离为 $d(\mathbf{x})$，包围盒主对角线长度为 $diag$，距离平滑函数定义为：

$$
f(\mathbf{x}) = 1 - \exp\left(-\frac{\alpha d(\mathbf{x})}{diag}\right),
$$

其中 $\alpha$ 控制过渡带的陡峭程度。在盒内每个采样点上，原始场与生成场的体密度和颜色按 $f(\mathbf{x})$ 做凸组合：

$$
\sigma_{blend}(\mathbf{x}) =
f(\mathbf{x})\sigma_O(\mathbf{x})
+ (1-f(\mathbf{x}))\sigma_G(\mathbf{x}),
$$

$$
\mathbf{c}_{blend}(\mathbf{x}) =
f(\mathbf{x})\mathbf{c}_O(\mathbf{x})
+ (1-f(\mathbf{x}))\mathbf{c}_G(\mathbf{x}).
$$

在包围盒中心处，$d(\mathbf{x}) = 0$ 对应 $f(\mathbf{x}) = 0$，采样点完全采用生成场的内容。越靠近包围盒边缘，$f(\mathbf{x})$ 平滑趋近于 $1$，控制权逐步交还给原始场。Fig. 3 从左到右增大 $\alpha$ 时，金色新松果的边缘逐渐融入原有松果轮廓与周边石板色调，不再出现盒壁硬切痕。

### 激活函数内外的密度代数

仅靠距离平滑还不足以区分所有编辑意图。在空白桌面上插花、让藤蔓缠绕推土机车轮、把石板上的松果换成菠萝，背后对应着不同的几何增删需求。作者通过改变非负激活函数 $\phi(\cdot)$ 在密度合成公式中的括号位置，把“只加不减”和“先擦再建”统一进了同一套体渲染管线。

![Fig. 4: Blending Modes](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig04-blending-modes.webp)

NeRF 末端输出的原始密度值 $\sigma(\mathbf{x}_i) \in (-\infty, +\infty)$ 是可正可负的预激活实数，必须经过 ReLU 或 Softplus 这类非负激活函数 $\phi(\cdot)$，才能转化为合法体密度并计算各自的不透明度权重：

$$
\alpha_O(\mathbf{x}_i)
=
1 - \exp(-\phi(\sigma_O(\mathbf{x}_i))\delta_i),
\qquad
\alpha_G(\mathbf{x}_i)
=
1 - \exp(-\phi(\sigma_G(\mathbf{x}_i))\delta_i).
$$

两分支的采样点颜色按各自不透明度做加权平均，再经 Sigmoid 函数 $S$ 映射到颜色区间：

$$
\mathbf{c}(\mathbf{x}_i)
=
S\left(
\frac{
\mathbf{c}_O(\mathbf{x}_i)\alpha_O(\mathbf{x}_i)
+ \mathbf{c}_G(\mathbf{x}_i)\alpha_G(\mathbf{x}_i)
}{
\epsilon + \alpha_O(\mathbf{x}_i)+\alpha_G(\mathbf{x}_i)
}
\right).
$$

而在合并双分支体密度时，源码 `raw2outputsBlend()` 提供了由布尔参数 `sum_in_act` 控制的两种代数形式：

$$
\sigma_{\text{in}}(\mathbf{x}_i) = \phi(\sigma_O(\mathbf{x}_i)+\sigma_G(\mathbf{x}_i)),
\qquad
\sigma_{\text{out}}(\mathbf{x}_i) = \phi(\sigma_O(\mathbf{x}_i)) + \phi(\sigma_G(\mathbf{x}_i)).
$$

**加号放在激活函数内部还是外部，决定了生成分支是否拥有擦除原有几何的能力。** 当采用激活函数外相加 `sum_in_act=False` 时，$\phi(\sigma_O)$ 与 $\phi(\sigma_G)$ 均为非负数，相加结果绝不会低于原密度。生成分支只能向空间添加新物质，无法抹掉原有物体，正如 Fig. 4 左下角那样，蓝白花朵只能包裹在完好的黑色乐高车轮表面生长。

切换为激活函数内相加 `sum_in_act=True` 后，加法发生在截断激活之前。若原场景某处是实心车轮且 $\sigma_O = +10$，生成分支只需在该点预测 $\sigma_G = -15$，两者相加为 $-5$，再经 ReLU 激活便归零为透明空气。Fig. 4 右下角中，花丛直接侵蚀并改写了部分车轮几何，实现原位替换与深度嵌合。

![Fig. 8: Blending densities inside activation](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig08-blending-densities-inside-activation.webp)

Fig. 8 展示了激活函数内相加在真实前向场景 LLFF Fern 中的应用：生成分支局部消融了部分原有蕨叶密度，把花朵与蘑菇直接嵌入植物丛中。在构建上层交互工具时，区分“添加/包裹”与“替换/改造”两类用户指令，本质上就是映射到 `sum_in_act` 这一开关。

## 用透射率与视差方差约束三维体积

训练期驱动生成分支变形与着色的核心信号来自预训练视觉语言模型，默认使用 `CLIP ViT-B/32` 或 `BLIP`。给定 ROI 局部渲染图 $I_{ROI}$ 与文本提示 $y$，基础语义损失为图文嵌入的负余弦相似度：

$$
\mathcal{L}_{sim} =
-E_{img}(I_{ROI})^T E_{txt}(y).
$$

但单靠 $\mathcal{L}_{sim}$ 优化三维场很快会出现退化。网络倾向于走捷径：要么在盒内生成一团半透明彩雾，要么只在正对镜头的平面上画出没有厚度的二维贴片。从正面看图文相似度很高，镜头稍作偏转就会暴露出薄纸片形态。

Blended-NeRF 在 Dream Fields 与 CLIP-NeRF 经验之上，组合了六项几何与渲染正则约束：

| 防退化约束 | 具体实现 | 抑制的退化问题 |
| --- | --- | --- |
| 包围盒自适应采样 | 按包围盒最大边长计算环绕相机半径 | 避免目标过小或被裁切，防止单视角过拟合 |
| 随机背景合成 | 按透射率掩码在 ROI 后叠加随机颜色或纹理背景 | 防止网络利用固定背景色拼凑目标图案 |
| 视角方位词注入 | 依相机相对角度追加 front/side/top view 提示 | 辅助 2D 编码器区分不同视角下的合理构图 |
| 透射率上限损失 | 惩罚过高的平均光线透射率 | 防止生成稀疏半透明雾气，逼迫形成实心实体 |
| 深度方差损失 | 鼓励局部视差图具有足够大的空间方差 | 击碎二维扁平贴片，促使表面长出三维纵深 |
| 正则项退火调度 | 随训练步数动态调整几何正则权重 | 防止初期过强惩罚压制语义探索 |

其中三项关键公式直接决定了三维实体的成型质量。首先是自适应相机半径 $d$：设包围盒最大边长为 $e_{max}$，相机视场角一半为 $\gamma$，相机以 $d = \frac{e_{max}}{2\tan(\gamma/2)}$ 环绕包围盒中心采样，让目标区域刚好饱满地落入画幅。

其次是透射率损失 $\mathcal{L}_T$。设当前相机位姿 $P$ 下穿过包围盒像素的平均累计透射率为 $\operatorname{mean}(T(P))$，透射率越接近 $1$ 说明盒内越空旷透明。损失采用截断形式，默认阈值 $\tau = 0.88$：

$$
\mathcal{L}_T
=
-\min(\tau, \operatorname{mean}(T(P))).
$$

一旦平均透射率高于 $\tau$，损失就会提供梯度促使体密度抬升，直到盒内长出足够密实的实体。

第三项是抑制平面贴片的深度方差损失 $\mathcal{L}_D$。有厚度的三维物体在局部视差图 $D(P)$ 上会产生明显的近大远小起伏，空间方差 $\sigma^2(D(P))$ 较大；平面纸片的视差图则几乎平坦，方差趋近于零。最大化截断后的视差方差，就能把扁平图案推成立体体积：

$$
\mathcal{L}_D
=
-\min(\rho, \sigma^2(D(P))).
$$

三项叠加构成源码 `optimization/losses.py` 中 `ObjectnessLoss` 的总目标：

$$
\mathcal{L}_{total}
=
\mathcal{L}_{sim}
+ \lambda_T\mathcal{L}_T
+ \lambda_D\mathcal{L}_D.
$$

![Fig. 6: Depth Loss Impact](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig06-depth-loss-impact.webp)

Fig. 6 生成甜甜圈的对比验证了 $\mathcal{L}_D$ 的作用。不加深度方差损失时，左侧彩色图勉强画出了甜甜圈轮廓，但下方的视差图一片平坦，表明三维空间里只有一层薄片；加入 $\mathcal{L}_D$ 后，右侧视差图呈现出环状立体起伏。

## 对比实验、消融与真实场景验证

### 对象替换对比与几何先验消融

在对象替换主实验中，论文在 LLFF Fern 场景下将 Blended-NeRF 与侧重无监督前背景分离的 Volumetric Disentanglement 进行对比，任务是将中央树干分别替换为白杨树与草莓。

![Fig. 5: Comparison to Volumetric Disentanglement for object replacement](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig05-volumetric-disentanglement-comparison.webp)

缺少三维空间锁与独立生成分支的 Volumetric Disentanglement 在替换树干时残留了原物轮廓，同时把后方绿叶和砖墙涂抹失真。Blended-NeRF 则在原位立起了新的白杨树干与草莓，周边叶片与背景砖墙保持原样。

![Table 1: Quantitative Evaluation](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-table01-quantitative-evaluation.webp)

Table 1 量化了这一差距：Blended-NeRF 将背景 LPIPS 失真度从 `0.50` 压低到 **`0.15`**，在 CLIP Direction Similarity（`0.24` 对 `0.14`）与跨视角 CLIP Direction Consistency（`0.89` 对 `0.81`）上也高于基线。

![Fig. 9: Additional views for object replacement comparison](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig09-additional-object-replacement-views.webp)

在 Fig. 9 的更多视角对比中，替换后的白杨树干与草莓在镜头大幅偏转时依然维持了正确的视差与前后遮挡关系。

![Table 2: Ablation study](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-table02-ablation-study.webp)

Table 2 的消融实验以 COCO GT 为理想参照，进一步量化了深度先验与方向提示词的影响。移除深度先验后，CLIP 与 BLIP 的检索准确率 R-Precision 从完整管线的 **`51.2% / 44.1%`** 下降至 `43.5% / 37.8%`，说明三维体积约束直接关系到多视角下的语义可辨识度。

### 空白区域插入与 360 环绕编辑

在原场景的空白三维区域执行对象插入时，生成分支无需擦除旧结构，只需在指定包围盒内凭空构建新物体。Fig. 10 展示了同一编辑场景下两视角对照的玩具车、盆栽与玩偶插入结果，新对象在视角移动时呈现正常的遮挡与透视变化。

![Fig. 10: Object Insertion](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig10-object-insertion.webp)

相比合成数据或前向拍摄的 LLFF，真实 360 环绕场景如室外木甲板 `vasedeck` 与森林石板 `pinecone` 对无缝融合的考验更为严苛，不仅相机要绕行整周，背景也布满自然纹理与杂乱光影。

![Fig. 11: Object insertion in vasedeck 360 scene](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig11-vasedeck-object-insertion.webp)

在 Fig. 11 的花瓶旁插入花瓣案例中，生成分支依托原权重初始化与距离平滑，在 360 度环绕视角下没有破坏周围木甲板与原有花瓶。

![Fig. 12: Object replacement in 360 pinecone scene](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig12-pinecone-object-replacement.webp)

而在 Fig. 12 把松果替换为整颗菠萝的案例中，周边石板裂纹与青苔同样得以保留。但对比原场景物体也能看出，从零生成的菠萝表面细节偏软、略带卡通化，这是纯 CLIP 低频语义监督难以避免的几何上限。

### 冻结密度的零样本材质改色

如果只想更换现有物体的材质而不改动几何轮廓，继续放开体密度 $\sigma$ 的更新容易让 CLIP 梯度把光滑表面啃得坑洼不平。Blended-NeRF 为此设计了冻结密度模式：**锁死生成分支 $F^G_\theta$ 中所有预测体密度 $\sigma$ 的网络层，仅微调末端输出 RGB 颜色的网络层。**

![Fig. 7: Texture Editing](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig07-texture-editing.webp)

由于原场景多视角重建出的松果鳞片与花瓶曲面被完整锁定，生成分支不会产生漂浮噪点或几何坍塌，优化只会在原有三维表面重绘外观。

![Fig. 13: Texture conversion on 360 pinecone scene](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig13-pinecone-texture-conversion.webp)

在 Fig. 13 的真实 360 场景中，松果被转换成燃烧炭火、冰封、粉色毛线与岩石质感，清晰度明显高于前文从零生成几何的菠萝。

![Fig. 14: Texture conversion on 360 vasedeck scene](/images/blog/blended-nerf-zero-shot-object-generation-blending/blended-nerf-fig14-vasedeck-texture-conversion.webp)

Fig. 14 展示了同一策略在 `vasedeck` 花瓶上的多种材质转换。这里也能看到冻结原始场带来的物理边界：把陶瓷花瓶改成燃烧炭火或透明绿玻璃后，因为周围桌面由冻结的 $F^O_\theta$ 渲染，新材质不会在木甲板上投射出相应的火光照明或玻璃折射焦散。

## 源码主干与工程落地边界

官方仓库 [orig333/Blended-NeRF](https://github.com/orig333/Blended-NeRF) 的入口 `main.py` 将解析后的参数直接传入 `BlendedNeRF/run_BlendedNeRF.py` 中的 `train_blended_nerf()`。一次运行由三份本地资产驱动：多视角原始数据集（`nerf_synthetic`、`nerf_llff` 或 `nerf_real_360`）、预训练底模权重 `base_weights/`，以及包围盒顶点张量，例如 `configs/lego.txt` 中指定的 `box_points/lego_exhaust_box.pt`。

二次开发时，源码 `render_rays()` 里有两处实现细节最容易踩坑。第一处是前向场景下的坐标系对齐：LLFF 场景默认在归一化设备坐标 NDC 空间采样光线，而交互 Notebook 框出的 `box_points` 位于世界或相机坐标系。代码为此维护了 `ndc2world` 转换与 `box_points_world` 映射，确保以下轴对齐入盒判定在统一的三维度量空间内执行：

```python
pt_is_in_box = (
    (box_points[:, 0].min() <= pts[..., 0]) &
    (box_points[:, 0].max() >= pts[..., 0]) &
    (box_points[:, 1].min() <= pts[..., 1]) &
    (box_points[:, 1].max() >= pts[..., 1]) &
    (box_points[:, 2].min() <= pts[..., 2]) &
    (box_points[:, 2].max() >= pts[..., 2])
)
```

第二处是采样点融合的发生时机。渲染全图时，`render_rays()` 同时取出 `fixed_model` 的原始输出 `raw_fixed` 与 `model` 的输出 `raw_train`，一并送入 `raw2outputsBlend()`。该函数先依据采样点到盒中心的距离除以对角线 `diag` 计算平滑系数 $f(\mathbf{x})$，再按 `sum_in_act` 决定在 `F.relu` 之前还是之后合并体密度，最后才走标准体渲染的 `cumprod` 累计透射率积分。**把混合放在 `cumprod` 之前，新物体才能与盒内原结构形成正确的遮挡关系并输出一致的融合深度图。**

将 Blended-NeRF 放回 3D 场景生成与编辑的技术谱系中，可以看到它与相邻路线的分工差异：

| 系统 / 论文 | 任务定位 | 输入与控制接口 | 底层表示与核心机制 | 适用场景 |
| --- | --- | --- | --- | --- |
| **Blended-NeRF** | 已有 NeRF 场景的局部零样本编辑 | 已训练 NeRF + 单个 3D ROI + 文本或图像 | 冻结原始场 + 克隆生成场 + 距离平滑 + 激活内外双模式融合 | 已有重建隐式场，需局部增删改或改色且严保背景不动 |
| [CompoNeRF](/blog/componerf-text-guided-compositional-nerf-paper-reading/) | 从零组合生成多物体 NeRF 场景 | 全局与子文本列表 + 多对象 3D Box 布局 | 多局部 Instant-NGP + 跨盒深度重排 + 全局密度残差校准 | 无现成底模，需按布局从头合成多物体并拆解复用组件 |
| [Layout2Scene](/blog/layout2scene-semantic-layout-guided-scene-generation-paper-reading/) | 3D 语义布局引导的完整室内生成 | 房间 3D 语义包围盒布局 + 场景提示词 | 前景 2DGS + 背景多边形 + 先几何 GSDS 后外观 ISD 蒸馏 | 按全屋布局生成 30 FPS 实时漫游且结构规整的室内场景 |
| [Diorama](/blog/diorama-zero-shot-single-view-3d-scene-modeling-paper-reading/) / [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) | 单张照片恢复可编辑 CAD 场景 | 单张室内 RGB 图像 + 三维 CAD 资产库 | 开放词汇分割 + 特征匹配 + 9-DoF 配准 + 防穿模优化 | 需输出拓扑干净、可在工业渲染器中挪动的标准网格场景 |
| [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) / AssetGen | 单物体高保真网格与 PBR 生成 | 单张参考图或文本提示 | 结构化稀疏体素潜在空间前馈生成 PBR 网格 | 需秒级产出可直接进入游戏引擎的独立三维资产 |

回到工程实践，这套方案仍有三项现实局限需要纳入考量：

- **手工 AABB 的形状刚性**：用户必须提前在三维空间里框定轴对齐长方体。面对斜向树枝、细长瓶颈或环形区域，长方体不可避免会囊括大量无关背景，论文也指出球体或圆柱 ROI 会更贴合此类形状。
- **CLIP 监督的几何精度与优化耗时**：视差方差与透射率约束虽拦住了扁平贴片，但 CLIP 生成的几何仍偏平滑色块，弱于后续扩散模型 SDS 或原生 3D 生成；且每次局部编辑仍需单场景迭代训练，无法做到实时交互。
- **隐式场与网格管线的隔阂**：编辑结果仍封装在双分支辐射场内部，难以直接导出为带干净拓扑、UV 贴图与碰撞体的工业网格资产。

把双分支融合下沉到光线采样点层、用激活函数内外切换“只增不减”与“可擦可替”，这两处设计并不绑定在早期 CLIP 监督上，同样适用于后续基于扩散先验的辐射场或高斯场局部编辑。

## 参考资料

- Ori Gordon, Omri Avrahami, Dani Lischinski, [Blended-NeRF: Zero-Shot Object Generation and Blending in Existing Neural Radiance Fields](https://arxiv.org/abs/2306.12760v2), arXiv:2306.12760v2（ICCVW 2023, DOI: `10.1109/ICCVW60793.2023.00316`）.
- 官方项目页：[vision.huji.ac.il/blended-nerf](https://www.vision.huji.ac.il/blended-nerf/)；官方开源仓库：[orig333/Blended-NeRF](https://github.com/orig333/Blended-NeRF).
- 相关核心文献：[NeRF (ECCV 2020)](https://www.matthewtancik.com/nerf)、[Dream Fields (CVPR 2022)](https://arxiv.org/abs/2112.01455)、[CLIP-NeRF (CVPR 2022)](https://arxiv.org/abs/2112.05139)、[Volumetric Disentanglement (ECCV 2022)](https://arxiv.org/abs/2206.02776)、[DreamFusion (ICLR 2023)](https://arxiv.org/abs/2209.14988)、[SJC (CVPR 2023)](https://arxiv.org/abs/2212.00774).
