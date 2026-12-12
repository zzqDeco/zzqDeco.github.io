---
title: "CompoNeRF 论文精读：文本引导多物体组合 NeRF、可编辑 3D 布局与场景重组"
description: "精读 CompoNeRF 如何通过局部/全局文本引导、密度组合、可编辑 3D box layout 与 NeRF 分解重组生成多物体 3D 场景"
pubDate: "2026-06-30T10:49:44+08:00"
updatedDate: "2026-06-30T10:49:44+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Text-to-3D"
  - "NeRF"
  - "Diffusion Models"
  - "3D Scene Generation"
  - "Computer Vision"
draft: false
---

用 2D 扩散模型通过分数蒸馏采样（SDS）生成单个 3D 物体时，单句提示词通常能让神经辐射场（NeRF）顺利收敛。但提示词一旦扩展到多物体场景，例如木桌上的红酒、沙拉与法棍，优化就容易失控：不同物体粘连成畸形混合体，或者部分目标在场景中直接消失。

根源在于单片 NeRF 与全局文本监督之间的结构错配。连续辐射场把整个三维空间耦合在同一组权重里，内部缺乏对象边界；2D 扩散模型的交叉注意力在处理多名词长句时又常出现漏词与属性串位，模糊的全局梯度回传给单个场，只会让不同部位争夺同一团密度。即便勉强收敛，所有物体也已经焊死在一起，无法单独平移、缩放或跨场景复用。

香港科技大学（广州）与 OPPO 研究院等团队提出的 [CompoNeRF: Text-guided Multi-object Compositional NeRF with Editable 3D Scene Layout](https://arxiv.org/abs/2303.13843v3)（[项目主页](https://vlislab22.github.io/componerf/)、[官方仓库](https://github.com/hbai98/Componerf)）用显式 3D 包围盒布局解开了这层耦合。它为每个物体分配独立的局部 Instant-NGP 辐射场，配合局部与全局双层文本监督，并在三维光线积分层引入密度残差校准，让多物体场景同时支持组合生成、拆解缓存与跨场景重组。

## 为什么多物体 SDS 会发生引导坍缩

标准 NeRF 将空间坐标 $\mathbf{x}\in\mathbb{R}^3$ 与视线方向 $\mathbf{d}\in\mathbb{S}^2$ 映射为体密度 $\sigma$ 和颜色 $\mathbf{c}$，记作 $F_\theta: (\mathbf{x}, \mathbf{d}) \mapsto (\sigma, \mathbf{c})$。沿相机光线 $\mathbf{r}$ 采样 $N$ 个离散点后，像素颜色按累计透射率 $T_k$ 积分得到：

$$
\hat{\mathbf{C}}(\mathbf{r}) =
\sum_{k=1}^{N} T_k
\left(1 - \exp(-\sigma_k \delta_k)\right)
\mathbf{C}_k,
\qquad
T_k = \exp\left(-\sum_{p<k}\sigma_p\delta_p\right).
$$

在 SDS 优化中，给定当前视角渲染图 $\mathbf{X}$、加噪步数 $t$ 与文本提示 $T$，预训练 2D 扩散模型 $\epsilon_\phi$ 以预测噪声与所加噪声之差驱动三维参数 $\theta$ 更新：

$$
\nabla_{\theta}\mathcal{L}_{\text{SDS}}(\mathbf{X}_t,T)
=
w(t)\left(
\epsilon_{\phi}(\mathbf{X}_t,t,T)-\epsilon
\right).
$$

当 $T$ 仅含单个物体时，全图像素共同服务于同一个语义目标。但进入多物体长句场景后，单一全局 SDS 与单片 NeRF 会引发**引导坍缩（Guidance Collapse）**。扩散模型只要看到其中一个显著主体就会给出较高的整体匹配度，弱势物体容易被梯度忽略；属性词与名词在空间上也常发生错配，把红色刷到香蕉上。与此同时，文本里的相对方位词难以转化为稳固的三维支撑，所有物体又共用同一套参数 $\theta$，无从谈起对象级编辑。

![Fig. 1: CompoNeRF 总览、compose/decompose/recompose 与 baseline 对比](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig01-overview-editing.webp)

Fig. 1 展示了 CompoNeRF 的整体思路：在连续场外部套上一层显式的 3D 包围盒布局。每个包围盒占好三维槽位并绑定一个子文本，由此支撑起组合生成、组件拆解与跨场景重组三项操作。图右侧底部的对比中，Latent-NeRF 与 SJC 在多物体提示下出现了明显的几何粘连与主体缺失，而 CompoNeRF 将各主体稳定地立在了各自位置上。

![Fig. 2: guidance collapse 与局部/全局引导策略](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig02-guidance-collapse-solutions.webp)

作者在 Fig. 2 中用双物体提示 `"a red apple and a yellow banana"` 拆解了四种优化路径。只划分两个局部槽位却仍用全局长文本监督时，两个槽位分不清各自该认领谁，都会长出混合体。只用各自子文本独立训练再硬拼时，个体形态虽然清楚，但交界处的遮挡与阴影完全割裂。加上全局文本损失却缺少全局校准网络时，局部场仍难以适配全局光照与接触上下文，重叠区出现伪影。

CompoNeRF 采用图右侧虚线框的组合路径：**局部子文本监督各局部场以锁住个体身份，全局校准模块在光线层整合密度与颜色，再由全局长文本监督合成视图以协调上下文。**

## 3D 包围盒解耦与跨盒光线求交

![Fig. 3: editing layout、scene rendering、joint optimization 三阶段框架](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig03-framework-overview.webp)

Fig. 3 描绘了单场景生成的三阶段流水线。首先在场景布局阶段，系统接收全局提示词 $T$ 与 $m$ 个对象元组，每个元组包含子文本 $T_{l,j}$ 与全局坐标系下的 3D 包围盒 $B_j$。CompoNeRF 不负责从纯文本自动推理摆放坐标，而是将 3D 布局作为用户或上游规划器输入的显式接口。

随后进入跨坐标系组合渲染阶段。系统并行维护每个物体专属的局部坐标系与共享的全局坐标系。全局光线发出后，先与全部包围盒做求交测试，将命中区间内的采样点变换回各自局部坐标系查询局部 NeRF，再送入全局组合模块校准密度与颜色并沿光线积分。最后在联合优化阶段，系统同步计算局部 SDS、全局 SDS 与稀疏正则项，更新所有局部场参数与全局校准器参数。

### 局部坐标系映射与空间句柄

包含 $m$ 个对象的可编辑场景可写为集合 $\mathcal{S} = \{(B_j, T_{l,j}, F_{\theta_{l,j}})\}_{j=1}^{m}$。全局空间归一化在立方体 $[-1, 1]^3$ 内，各局部 Instant-NGP 场则定义在独立的标准局部空间中。除了预测局部密度 $\sigma_{l,j}$ 与颜色 $\mathbf{C}_{l,j}$，每个局部场还会输出中间几何外观特征 $\mathbf{h}_{l,j}$ 供全局校准使用：

$$
F_{\theta_{l,j}}(\mathbf{x}_{l,j}, \mathbf{d}_{l,j})
=
(\sigma_{l,j}, \mathbf{C}_{l,j}, \mathbf{h}_{l,j}).
$$

从全局相机原点 $\mathbf{o}_g$ 沿方向 $\mathbf{d}_g$ 发射全局光线 $\mathbf{r}_g(t)=\mathbf{o}_g+t\mathbf{d}_g$ 后，渲染器先执行轴对齐包围盒求交，筛出被光线命中的对象索引集合：

$$
\mathcal{H}(\mathbf{r}_g)=
\{j \in \{1,\dots,m\} \mid \mathbf{r}_g \cap B_j \neq \varnothing\}.
$$

对每个被命中的包围盒 $j$，渲染器在交集段 $[t_{\text{near}}^{(j)}, t_{\text{far}}^{(j)}]$ 内均匀采样 $N$ 个点。设包围盒中心为 $\mathbf{c}_j$、三轴尺度为 $\mathbf{s}_j$，将全局采样点 $\mathbf{x}_g$ 映射到第 $j$ 个局部坐标系的仿射变换为：

$$
\mathbf{x}_{l,j}
=
\mathcal{T}_{g\to l}^{(j)}(\mathbf{x}_g)
=
\frac{\mathbf{x}_g-\mathbf{c}_j}{\mathbf{s}_j}.
$$

若包围盒还带有三维旋转矩阵 $R_j\in SO(3)$，则在平移缩放后左乘逆旋转矩阵，视线方向同步旋转：

$$
\mathbf{x}_{l,j}
=
R_j^{-1}
\frac{\mathbf{x}_g-\mathbf{c}_j}{\mathbf{s}_j},
\qquad
\mathbf{d}_{l,j} = R_j^{-1}\mathbf{d}_g.
$$

**这套坐标映射把空间变换与网络权重解耦开来。** 拖动或缩放第 $j$ 个包围盒时，局部 NeRF 参数 $\theta_{l,j}$ 无需改动，只要更新外层的 $(\mathbf{c}_j, \mathbf{s}_j, R_j)$，全局采样点就会自动落入新位置查询对应物体。

### 跨盒深度重排与透射率竞争

训练期需要同步产出两类视图。局部视图只穿过第 $j$ 个物体自身的局部空间，沿局部光线 $\mathbf{r}_l$ 采样 $N$ 个点即可按标准体渲染积分出 $\hat{\mathbf{C}}_l(\mathbf{r}_l)$：

$$
\hat{\mathbf{C}}_{l}(\mathbf{r}_{l})
=
\sum_{k=1}^{N}
T_{l,k}
\left(1-\exp(-\sigma_{l,k}\delta_k)\right)
\mathbf{C}_{l,k}.
$$

全局组合视图则可能让同一条全局光线先后穿过最多 $m$ 个包围盒，汇总产生最多 $mN$ 个采样点，经全局校准后积分为：

$$
\hat{\mathbf{C}}_{g}(\mathbf{r}_{g})
=
\sum_{k=1}^{mN}
T_{g,k}
\left(1-\exp(-\sigma_{g,k}\delta_k)\right)
\mathbf{C}_{g,k},
\qquad
T_{g,k}
=
\exp\left(
-\sum_{p<k}\sigma_{g,p}\delta_p
\right).
$$

这里的决定性步骤是**跨盒采样点的全局深度重排**。当一条光线先后穿过红酒杯与后方沙拉碗，或穿过木桌与面包相互交叠的区域时，来自不同局部场的采样点必须映射回全局光线 $\mathbf{r}_g(t)$，并严格按深度 $t_1 \le t_2 \le \dots \le t_K$ 从近到远重新排队，重算相邻间距 $\delta_k = t_{k+1} - t_k$。

排好序之后，第 $k$ 个采样点的全局累计透射率 $T_{g,k}$ 由排在它前面的所有物体共同决定。前方高密度实体会迅速衰减透射率以遮挡后方物体，而半透明酒杯则会按剩余透射率透出后方颜色，这正是三维体组合区别于二维图层叠加的根本所在。

## 全局残差校准：密度与颜色的协同

即使有了跨盒深度重排，直接把局部输出 $\sigma_l$ 与 $\mathbf{C}_l$ 原样送入全局积分依然不够。每个局部场在独立训练时并不知道自己摆在反光木桌上或紧邻其他物体，硬拼会在接触面产生悬空缝隙与穿插，也缺乏环境光反射与接触阴影。

![Fig. 5: density-based composition module 细节](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig05-density-composition-detail.webp)

Fig. 5 给出了基于密度的全局组合校准模块。局部场查询出的原始输出一路直接送去算局部渲染，另一路在进入全局积分前，经过两个 4 至 6 层、隐藏宽度为 64 的轻量全局 MLP——密度校准器 $f_{\theta_{g_d}}$ 与颜色校准器 $f_{\theta_{g_c}}$，以残差形式修正全局密度与全局颜色：

$$
\boldsymbol{\sigma}_{g}
=
\alpha_d f_{\theta_{g_d}}(\mathbf{x}_g)
+ \boldsymbol{\sigma}_{l},
\qquad
\mathbf{C}_{g}
=
\alpha_c f_{\theta_{g_c}}(\mathbf{h},\mathbf{d}_g)
+ \mathbf{C}_{l}.
$$

采用残差结构是为了减轻全局网络负担：局部场已经学出了主体形状与基础着色，全局 MLP 只需补齐交界处的接触过渡、倒影与色调统一。输入变量的拆分也遵循物理直觉——某点是否存在实体只取决于空间坐标 $\mathbf{x}_g$，不应随相机方向变化，因此密度校准器只看 $\mathbf{x}_g$；表面高光、反射与阴影则依赖局部材质特征 $\mathbf{h}$ 与全局观察方向 $\mathbf{d}_g$。

### 只改颜色为什么修不好接触面

如果担心全局 MLP 改坏局部几何，锁死密度 $\boldsymbol{\sigma}_g = \boldsymbol{\sigma}_l$ 而只校准颜色 $\mathbf{C}_g = \alpha_c f_{\theta_{g_c}}(\mathbf{x}_g,\mathbf{d}_g) + \mathbf{C}_l$ 是否可行？作者在 Fig. 4 中对比了纯颜色校准与密度校准的近景与收敛表现。

![Fig. 4: density-based 与 color-based 设计影响](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig04-density-vs-color-design.webp)

纯颜色方案在远景下看似色彩鲜艳，拉近镜头后，物体与桌面交界处却充满破碎伪影与半透明重影。原因就藏在全局体渲染公式里：**颜色 $\mathbf{C}_{g,k}$ 对像素的贡献始终乘在体密度不透明度 $1-\exp(-\sigma_{g,k}\delta_k)$ 上。** 如果两物体接缝处局部密度 $\sigma_l = 0$，不透明度也为零，再好的颜色残差乘上零都无法填补空隙；反之若重叠区多出一块边缘毛刺，不借助负密度残差把它消掉，仅靠改色无法让多余几何消失。

![Fig. 12: MLP learning capability 消融](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig12-mlp-learning-capability.webp)

全局校准 MLP 的容量也需要控制在合理区间。Fig. 12 对比了 4 层与 6 层网络在国际象棋场景下的表现：面对高频棋盘格与多枚棋子的复杂交互，4 层网络表达不足导致表面模糊，升至 6 层后纹理与局部身份才站稳。但校准器不能无限加深加宽，一旦容量大到绕过局部场直接在全局空间长出几何，组件解耦性就会被破坏。

## 双层 SDS 与训练主循环

CompoNeRF 的总体优化目标由全局 SDS、局部 SDS 之和与局部体密度二元熵稀疏正则三项构成：

$$
\mathcal{L}
=
\alpha_g
\nabla\mathcal{L}_{\text{SDS}}(\hat{\mathbf{X}}_g,T)
+
\alpha_l
\sum_{j=1}^{m}
\nabla\mathcal{L}_{\text{SDS}}(\hat{\mathbf{X}}_{l,j},T_{l,j})
+
\beta\mathcal{L}_{\text{sparse}}.
$$

三项损失在训练中彼此制衡：

| 损失项与默认权重 | 作用对象与更新参数 | 核心作用 | 权重过大的后果 |
| --- | --- | --- | --- |
| Local SDS，$\alpha_l = 100$ | 局部独立视图，更新 $\theta_{l,j}$ | 隔离跨物体干扰，锁住单个盒内的几何与属性 | 各物体互不妥协，组合交界处割裂生硬 |
| Global SDS，$\alpha_g = 100$ | 全局合成视图，更新 $\theta_g$ 与 $\theta_{l,j}$ | 协调比例、承托关系、统一光照与接触阴影 | 全局语义反噬局部槽位，盒内长出多余杂物 |
| Sparse Loss，$\beta = 5\times 10^{-4}$ | 局部体密度，更新 $\theta_{l,j}$ | 清除盒内半透明雾状漂浮物，防止叠盒挡光 | 过度削蚀体积，抹掉酒杯细杆或叶片等薄结构 |

![Algorithm 1: CompoNeRF Training](/images/blog/componerf-text-guided-compositional-nerf/componerf-algorithm01-training.webp)

参照 Algorithm 1，每次迭代从归一化全局空间外的上半球面随机采样相机，半径在 $1.0\sim 1.5$ 之间抖动，训练视场角在 $40^\circ\sim 70^\circ$ 之间随机采样以兼顾远景与特写，测试期则固定为 $60^\circ$，并依方位角为提示词追加方向后缀。扩散先验采用冻结的 Stable Diffusion v1-4，配合 SJC 的多步扰动平均梯度策略，在单张 NVIDIA RTX 3090 上以 Batch Size 1 运行 Adam 优化器：简单场景约 5,000 步，复杂组合场景约 8,000 步。训练结束后即可把各局部场参数 $\{\theta_{l,j}\}_{j=1}^m$ 序列化为离线组件。

核心训练循环可概括如下：

```python
for step in range(max_steps):
    # 1. 采样随机半球相机与方向提示词 (半径 1.0~1.5, FOV 40~70度)
    cam_pose, dir_prompt = sample_hemisphere_camera(radius_range=(1.0, 1.5), fov_range=(40, 70))
    global_rays = generate_global_rays(cam_pose)

    global_samples = []
    # 2. 跨包围盒求交、局部查询与全局残差校准
    for ray in global_rays:
        hits = intersect_aabb_boxes(ray, boxes)
        for hit in hits:
            pts_global, depths = sample_along_segment(ray, hit.t_near, hit.t_far, num_samples=N)
            pts_local, dir_local = transform_global_to_local(pts_global, ray.dir, hit.box)

            sigma_l, color_l, feat_h = local_nerfs[hit.obj_id](pts_local, dir_local)
            sigma_g = sigma_l + alpha_d * global_mlp_density(pts_global)
            color_g = color_l + alpha_c * global_mlp_color(feat_h, ray.dir)
            global_samples.append((depths, sigma_g, color_g))

    # 3. 按全局深度重排并积分全局视图，同时独立渲染各局部视图
    global_view = volume_render_sorted(sort_by_depth(global_samples))
    local_views = [render_local_object(nerf_j, cam_pose) for nerf_j in local_nerfs]

    # 4. 计算双层 SDS 损失与局部稀疏正则
    loss_g = alpha_g * sds_loss(sd_model, global_view, global_prompt + dir_prompt)
    loss_l = alpha_l * sum(
        sds_loss(sd_model, view_j, subtext_j + dir_prompt)
        for view_j, subtext_j in zip(local_views, subtexts)
    )
    loss_sparse = beta * sum(binary_entropy_density_reg(nerf_j) for nerf_j in local_nerfs)

    optimizer.zero_grad()
    (loss_g + loss_l + loss_sparse).backward()
    optimizer.step()
```

## 多物体生成对比与跨场景重组

### 八大场景对比与定量结果

在对齐 Instant-NGP 骨干网、Stable Diffusion v1-4 权重与相同提示词的前提下，作者在 8 个难度递增的多物体场景上将 CompoNeRF 与 Latent-NeRF、SJC 进行了对比。

![Fig. 6: 多物体文本 prompt 的定性对比](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig06-qualitative-comparison.webp)

Fig. 6 涵盖 3 个双主体场景与 5 个复杂多主体场景。在红苹果配黄香蕉以及埃菲尔铁塔、比萨斜塔与金字塔组合中，基线方法频繁遗漏主体，CompoNeRF 凭借独立 3D 包围盒槽位保住了全部对象。在多色玻璃球场景中，局部子文本的一对一监督避免了颜色互串。每张结果右侧附带的单独渲染小图显示，汽车、宇航员、法棍与铁塔均已独立成型，而非依赖背景涂抹凑数；餐桌上的食物也在全局校准后自然落在了木桌表面。

![Table 2: 不同 3D scene 的 CLIP score 对比](/images/blog/componerf-text-guided-compositional-nerf/componerf-table02-clip-score-scenes.webp)

Table 2 的多视角平均 CLIP Score 印证了视觉趋势：CompoNeRF 在全部 8 个场景中均高于基线，在包含 4 个紧耦合对象的 Case 5 餐桌组合上达到 **`31.95`**，高于 Latent-NeRF 的 `28.59` 与 SJC 的 `26.90`。场景中名词越多、遮挡越复杂，双层解耦的收益越明显。不过 CLIP Score 只衡量二维渲染图与文本的高层语义匹配度，对几何表面光滑度与底面贴合精度并不敏感，仍需结合多视角与消融图检验。

![Fig. 17: 更多多物体结果](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig17-more-qualitative-results.webp)

Fig. 17 补充了更多多物体场景及其拆解后的独立局部组件。

### 组件拆解与跨场景重组微调

per-scene SDS 优化耗时较长，如果每次调整布局都从零重训，实用性会大打折扣。CompoNeRF 支持把收敛后的局部 NeRF 拆解缓存，再装入新布局做跨场景重组。

![Fig. 7: scene editing / recomposition 结果](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig07-scene-editing-outcome.webp)

Fig. 7 从三个不同源场景中分别拆出木桌、酒杯、法棍、卧室台灯以及国际象棋棋盘与棋子，按新 3D 布局填入后进行重组校准，合成出全新的混合桌面场景。

为什么载入现成组件后仍要做一轮重组微调，而不是直接零成本渲染？因为源场景联合训练时，全局 SDS 梯度同样流过局部场，导致组件底面常残留旧桌面的色偏与接触几何；进入新场景后，周边邻居、发光光源与遮挡关系也都变了。微调省去了从随机噪声塑造几何的漫长阶段，只用来清除旧场景残影并重新对齐新环境光影。

![Fig. 11: recomposition finetuning steps](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig11-recomposition-finetuning.webp)

Fig. 11 追踪了重组过程从 `Init` 经 `Iter 1000`、`2000` 到 `5000` 的变化。刚拼入时物体显得生硬，迭代 2,000 至 5,000 步后桌面纹理与阴影过渡逐渐融合。但对于现实中少见的反常组合，微调过久会让全局 SDS 反过来腐蚀局部组件原本清晰的轮廓，实践中需配合早停控制步数。

## 消融分析与失败边界

在卧室组合场景的消融中，Fig. 8 与 Fig. 9 分别检验了核心模块缺失的后果与多视角旋转一致性。

![Fig. 8: global calibration、global text loss、color/density design 消融](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig08-ablation-bedroom.webp)

去掉全局校准器后，床与地面之间缺乏过渡，画面偏干瘪；去掉全局文本损失后，单件家具虽能成形，却失去卧室整体比例与氛围。改用纯颜色校准时，床尾与地面交界处出现块状截断与阴影污染；完整的密度校准方案则在单视角与 Fig. 9 的连续环绕视角下保持了结构连贯。

![Fig. 9: 多视角结果](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig09-multiview-results.webp)

除了架构模块，几个工程旋钮与先验缺陷也直接划定了这套方法的边界。

![Fig. 10: global frame scaling / guidance resolution](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig10-guidance-resolution.webp)

首先是**全局缩放尺度引发的像素梯度饥饿**。在 Fig. 10 中，当全局缩放设为 `0.3` 时，远处小物体在全局图里仅占十几个像素，映射到 Stable Diffusion 的 $64\times 64$ 潜特征图上连两个网格都填不满，拿到的 SDS 梯度微弱，物体糊成一团。将尺度调至 `0.5` 到 `0.7` 后细节迅速清晰，但继续放大又会截断边缘并破坏整体构图。

![Fig. 13: multi-face failure 与 mesh guidance](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig13-multiface-mesh-guidance.webp)

其次是单视角 2D 扩散模型固有的 **Janus 多正面畸变**。Fig. 13 左侧中，相机绕到侧面与背面时，SDS 仍倾向画出辨识度最高的车头，导致一辆车长出多个前脸。右侧展示的补救办法是在局部盒内引入粗糙网格引导锁死朝向，代价是牺牲了纯文本生成的自由度。

![Fig. 14: layout editing 与 floating object](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig14-layout-floating-objects.webp)

第三是**包围盒间隙导致的悬空漂浮**。3D Box 布局只是采样窗口，背后没有重力仿真或碰撞检测。Fig. 14 左侧中，上下两盒之间一旦留出空隙，空白区不参与局部查询，全局校准器也无法跨过真空长出支撑结构。只有在编辑布局时让相邻包围盒适度交叠，增加跨盒采样交互，物体才能如右侧那样真正衔接。

![Fig. 15: scene reconstruction / scene editing failure cases](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig15-failure-cases.webp)

第四是 **2D 扩散先验自身的能力边界**。Fig. 15 左侧的电脑桌包含键盘、鼠标等细碎小件，在全局视图里分辨率过低而发育不全；右侧将宇航员重组到卧室床上时，Stable Diffusion 自身在二维层面就难以合理绘制这类反常组合，依赖其梯度的三维优化也随之失真。

![Fig. 16: 失败案例和局部 NeRF 组件](/images/blog/componerf-text-guided-compositional-nerf/componerf-fig16-failure-color-labeled-nerfs.webp)

最后是局部权重 $\alpha_l$ 与全局权重 $\alpha_g$ 之间的张力。Fig. 16 的局部组件可视化表明，当 $\alpha_g$ 相对过强而 $\alpha_l$ 偏弱时，全局长文本会入侵局部包围盒，逼着局部 NeRF 在自身槽位里顺带长出周边桌面或邻居物体，破坏组件可拆解性；反之 $\alpha_l$ 独大时，组件虽干净独立，合入全局却显得生硬。

## 路线对比与适用边界

![Table 1: 与 text-to-3D / scene editing 相关工作的能力对比](/images/blog/componerf-text-guided-compositional-nerf/componerf-table01-related-work-comparison.webp)

如 Table 1 所示，早期的 DreamFusion、SJC 与 Latent-NeRF 均面向单物体优化，缺乏显式空间句柄与组件复用机制。CompoNeRF 沿用 Instant-NGP 哈希网格并引入 3D Box 布局接口，打通了文本修改、平移、缩放、删除与跨场景重组五项编辑操作。放回更广的三维场景生成与重建谱系中，各路线的工程取舍如下：

| 系统 / 论文 | 任务与输入 | 底层三维表示 | 组合与优化机制 | 相对 CompoNeRF 的取舍 |
| --- | --- | --- | --- | --- |
| **CompoNeRF** | 文本 + 3D Box 布局生成可重组多物体场景 | 多个局部 Instant-NGP + 全局校准 MLP | 跨盒深度重排 + 密度残差校准 + 双层 SDS | 实现局部 NeRF 拆解与重组，但受限于 SD v1-4 SDS 耗时与几何模糊 |
| [Blended-NeRF](/blog/blended-nerf-zero-shot-object-generation-blending-paper-reading/) | 在已有 NeRF 场景中执行局部 ROI 编辑 | 冻结原始 NeRF + 克隆可训练生成分支 | 距离平滑算子 + 激活内外双模式密度混合 + CLIP 引导 | 面向已有隐式场的局部非破坏修图，而非按布局从头构建多物体场景 |
| [Layout2Scene](/blog/layout2scene-semantic-layout-guided-scene-generation-paper-reading/) | 3D 语义布局 + 提示词生成完整室内场景 | 前景 2DGS + 背景多边形与哈希纹理场 | 先几何扩散 GSDS 修法线深度，再三路外观扩散 ISD 生纹理 | 升级为 30 FPS 实时渲染并解耦几何与外观，房间结构更规整 |
| CasLayout | 从户型图与关系约束生成 3D 室内布局 | 家具三维有向包围盒 OBB 参数 | 四阶段级联扩散 + 关系潜在空间建模 | 补齐 CompoNeRF 留白的上游布局自动生成，可充当前置规划器 |
| Imaginarium / [Diorama](/blog/diorama-zero-shot-single-view-3d-scene-modeling-paper-reading/) / [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) | 单图或文本驱动构建可编辑 CAD 场景 | 离散三维 CAD 或 Mesh 资产库 | 视觉解析 + 资产检索 + 9-DoF 配准 + 防穿模优化 | 直接摆放现成网格，拓扑干净且速度快，但受限于资产库覆盖度 |
| [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) / AssetGen | 单物体高保真网格与 PBR 材质生成 | 结构化稀疏体素潜在空间或 SDF | 原生三维流匹配前馈生成 | 秒级生成带完整 PBR 贴图的网格，取代耗时的单物体 SDS 迭代 |

受限于早期 2D SDS 的几何锐度、单场景数千步的迭代成本以及缺少物理支撑约束，CompoNeRF 已经不再是一线生产方案，但它用显式空间槽位隔离个体参数、双层语义分治身份与语境、并在光线积分层校准接触密度的拆解方式，后来在组合式 3DGS 与可编辑场景生成中一直被沿用。

## 参考资料

- Haotian Bai, Yuanhuiyi Lyu, Lutao Jiang, Sijia Li, Haonan Lu, Xiaodong Lin, Lin Wang, [CompoNeRF: Text-guided Multi-object Compositional NeRF with Editable 3D Scene Layout](https://arxiv.org/abs/2303.13843v3), arXiv:2303.13843v3.
- 官方项目页：[vlislab22.github.io/componerf](https://vlislab22.github.io/componerf/)；官方仓库：[hbai98/Componerf](https://github.com/hbai98/Componerf).
- 相关核心文献：[DreamFusion (ICLR 2023)](https://arxiv.org/abs/2209.14988)、[SJC (CVPR 2023)](https://arxiv.org/abs/2212.00774)、[Latent-NeRF (CVPR 2023)](https://arxiv.org/abs/2211.07600)、[Magic3D (CVPR 2023)](https://arxiv.org/abs/2211.10440)、[Set-the-Scene (ICCV 2023)](https://arxiv.org/abs/2303.13450)、[Text2Room (ICCV 2023)](https://arxiv.org/abs/2303.11989).
