---
title: "SF3D 论文精读：0.5 秒 3D Mesh 重建、UV 展开与光照解耦"
description: "精读 SF3D 如何基于 LRM/TripoSR 改造快速单图 3D 重建，通过增强 Transformer、DMTet、快速 UV 展开、材质估计和光照解耦生成可用 textured mesh"
pubDate: "2026-07-09T16:53:35+08:00"
updatedDate: "2026-07-09T16:53:35+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "3D Reconstruction"
  - "Image-to-3D"
  - "3D Generation"
  - "Computer Graphics"
  - "Code Reading"
draft: false
---

以 LRM 和 TripoSR 为代表的前馈式单图三维重建模型，将推理耗时从数十分钟压缩到了半秒左右。但把导出的网格拖进 Blender 或 Three.js 切换光源时，四处缺陷会立刻暴露。

原图的阴影与高光被烤死在表面颜色里，换光源后假阴影纹丝不动。颜色存在顶点上，一减面就会糊成马赛克。低分隐式场用 Marching Cubes 抽出的曲面布满台阶波纹，且缺少粗糙度与金属度参数。

Stability AI 与 UIUC 提出的 [SF3D: Stable Fast 3D Mesh Reconstruction with UV-unwrapping and Illumination Disentanglement](https://arxiv.org/abs/2408.00653)（[PDF](https://arxiv.org/pdf/2408.00653)、[HTML 全文](https://arxiv.org/html/2408.00653)、[项目主页](https://stable-fast-3d.github.io)、[Stability-AI/stable-fast-3d](https://github.com/Stability-AI/stable-fast-3d)、[Hugging Face 权重](https://huggingface.co/stabilityai/stable-fast-3d)），在 0.5 秒前馈预算内打通了标准 GLB 导出。

它的主线由四步构成：双流主干加 PixelShuffle 将三平面推至 $384\times 384$，DMTet 取代 Marching Cubes 后处理，受限球面高斯与 Beta 分布解耦光照和材质，最后用毫秒级箱体投影 UV 完成贴图烘焙。

## 从神经场到标准资产：四类缺陷与整体链路

![SF3D teaser](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig01-teaser.webp)

上图展示了 SF3D 在半秒内交付的资产形态：网格带有独立 UV 贴图、切线空间法线贴图、去光照反照率以及基础 PBR 材质因子，可直接拖入渲染引擎重打光。

在 2023–2024 年的快速单图重建赛道中，LRM、OpenLRM、TripoSR、InstantMesh 和 CRM 验证了前馈预测三维场的可行性，但普遍遗留了四类资产可用性问题：

![SF3D prevalent issues](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig02-current-issues.webp)

对照上图的四行对比，传统快速模型的问题与 SF3D 的对应改法可以归结如下：

| 问题维度 | 传统快速模型做法 | 引擎中的表现 | SF3D 的改法 |
| --- | --- | --- | --- |
| 光照烘焙污染 | 直接对齐渲染 RGB 与原图 | 原图暗部阴影留在贴图里，换光源出现双层假阴影 | Light Net 预测球面高斯环境光 + 白模解调损失，分离干净反照率 |
| 顶点色与减面冲突 | 颜色直接存在网格顶点 | 保纹理必须维持高顶点数，减面后花纹崩塌 | 毫秒级箱体投影 UV 展开 + GPU 烘焙 $1024\times 1024$ 贴图 |
| 等值面台阶伪影 | 低分三平面体渲染 + 推理期 Marching Cubes | 曲面布满锯齿台阶与等高线波纹 | $384\times 384$ 高分三平面 + DMTet 端到端训练与顶点偏移 |
| 缺失物理材质 | 仅输出漫反射 RGB | 金属、陶瓷与塑料在动态光照下无高光差异 | Material Net 预测 Beta 分布，输出粗糙度、金属度与切线法线 |

![SF3D method overview](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig03-method-overview.webp)

整体流程分五步串联。前端由 DINOv2 提取高分辨率视觉 Token 并注入标准相机内外参嵌入。双流 Transformer 融合视觉条件与三平面查询，经 PixelShuffle 输出 $384\times 384$ 高分三平面。

中段在 $160^3$ 四面体网格上通过 DMTet 提取显式网格并预测顶点位移。并行分支由 Light Net 和 Material Net 估计 24 个球面高斯光照波瓣及全局金属度、粗糙度，支撑训练期的可微延迟 PBR 渲染。末端在几十毫秒内完成箱体 UV 展开、GPU 光栅化烘焙与 GLB 打包。

## 高分三平面与 DMTet 显式网格训练

### 双流主干与子像素上采样

三平面（Triplane）用三个正交二维特征平面 $F_{xy}, F_{xz}, F_{yz}$ 替代三维稠密体素，避免 $\mathcal{O}(N^3)$ 显存增长。空间任意三维点 $\mathbf{x}=(x,y,z)$ 只需正交投影到三个平面做双线性插值并拼接特征：

$$
\mathbf{f}(\mathbf{x}) =
\left[
F_{xy}(x,y),
F_{xz}(x,z),
F_{yz}(y,z)
\right].
$$

TripoSR 的三平面分辨率只有 $64\times 64$。遇到细密文字、条纹或锐利折角时，多个相邻三维顶点会落进同一个粗像素格子，形成明显的网格状走样伪影。

![SF3D aliasing issue](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig04-aliasing-issue.webp)

上图中，低分三平面把茶壶盖与壶身图案切成了锯齿方块；分辨率升至 $384\times 384$ 后，走样随之消失。但直接让 Transformer 处理三个 $384\times 384$ 平面会产生 $3\times 384\times 384 = 442,368$ 个 Token，全局自注意力的计算与显存开销都无法承受。

![SF3D enhanced transformer](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig10-enhanced-transformer.webp)

对照源码 `sf3d/models/transformers/backbone.py` 与上图架构，SF3D 用双流解耦绕开了平方级复杂度。Transformer 内部维护一条 $96\times 96$ 的三平面 Token 流和一条更短的紧凑潜变量流。每层先由 `FuseBlock` 通过交叉注意力把视觉条件与三平面信息汇入紧凑潜流，再由 `ComputeBlock` 在紧凑潜流上完成自注意力与前馈计算，最后把更新写回 $96\times 96$ 三平面。

离开主干网络后，`sf3d/models/network.py` 中的 `PixelShuffleUpsampleNetwork` 先用卷积把通道数扩至 `out_channels * 16`，再调用 `nn.PixelShuffle(4)` 将 16 组通道重排为 $4\times 4$ 空间子像素块，零注意力开销地把分辨率推到 **$384\times 384$**。

### 从体渲染切换到 DMTet 显式网格闭环

传统三平面模型在训练期只跑 NeRF 体渲染，推理时才用 Marching Cubes 抽取等值面。由于密度场在表面附近平缓过渡，抽出来的网格容易留下阶梯波纹。

SF3D 在短期体渲染预热稳住粗略几何后，直接把训练闭环切换为基于可微四面体网格提取（DMTet）的显式网格光栅化。`sf3d/system.py` 中的 `triplane_to_meshes()` 集中体现了这一机制：

```python
values = self.query_triplane(grid_vertices, triplane)
decoded = self.decoder(values, include=["vertex_offset", "density"])
sdf = decoded["density"] - self.cfg.isosurface_threshold
deform = decoded["vertex_offset"].squeeze(0)
mesh = self.isosurface_helper(sdf.view(-1, 1), deform.view(-1, 3))
```

模型在预定义的 $160^3$ 四面体网格顶点（`load/tets/160_tets.npz`）上查询三平面特征。解码器一边预测标量 `density` 并减去阈值 `isosurface_threshold` 得到符号距离 `sdf`，一边为每个四面体顶点预测三维微调位移 `vertex_offset`。有了可学习的顶点偏移，网格顶点可以顺着物体曲率贴合真实轮廓，再配合额外预测的法线贴图，从几何位置与表面法线两层消除了离散网格的阶梯感。

## 逆渲染解耦：Beta 材质与球面高斯光照

### 用 Beta 分布众数替代 MSE 回归

Material Net 基于 CLIP 图像特征，从单张照片预测物体的全局粗糙度 $r\in[0,1]$ 和金属度 $m\in[0,1]$。

单图材质估计存在固有歧义：一个深色表面既可能是粗糙塑料（$r=0.9$），也可能是避开了高光角度的光滑金属（$r=0.1$）。如果直接用 MSE 损失回归标量，统计最优解会收敛到条件期望 $\mathbb{E}[m\mid I]$，导致网络面对歧义样本习惯性输出 `0.5` 这类折中值，材质区分度随之坍塌。

SF3D 将标量回归改写为有界区间 $[0,1]$ 上的 Beta 分布估计，让网络输出两个正形状参数 $\alpha(I)>1$ 与 $\beta(I)>1$：

$$
p(m\mid I)=\mathrm{Beta}(m;\alpha(I),\beta(I)) = \frac{m^{\alpha-1}(1-m)^{\beta-1}}{\mathrm{B}(\alpha,\beta)}.
$$

训练期最大化真值材质的对数似然。推理期不取均值，而是取概率密度最高峰对应的**众数**（Mode）：

$$
\hat{m}=\frac{\alpha-1}{\alpha+\beta-2}, \qquad \alpha>1,\ \beta>1.
$$

借助偏态分布的众数输出，网络能够给出明确的金属或哑光估计，最终直接写入导出 GLB 的 `PBRMaterial(roughnessFactor=roughness, metallicFactor=metallic)`。

### 受限球面高斯与白模解调损失

输入照片的像素颜色 $C$ 在物理上近似为物体固有反照率 $A$ 与环境光照着色 $S$ 的乘积：$C \approx A \odot S$。如果不为光照提供显式建模出口，三平面解码出的反照率就会被迫吸收原图阴影。

SF3D 引入 Light Net，用 $K=24$ 个球面高斯基函数（SG）参数化环境光球面。单个波瓣定义为：

$$
G(\omega;\xi,\lambda,\mu)
=
\mu\exp(\lambda(\omega\cdot\xi-1)),
$$

其中 $\omega$ 为入射光方向单位向量，$\xi\in\mathbb{S}^2$ 为波瓣中心轴，$\lambda\in\mathbb{R}_+$ 控制波瓣锐度，$\mu$ 为亮度幅值。

如果不限制光照分支的自由度，逆渲染同样会退化：面对一个红苹果，网络可以把苹果反照率画成纯白，再谎称环境光往上面打了一束红色聚光灯。为此，作者给球面高斯加了三道物理约束：
- **固定方向与锐度**：24 个波瓣的中心轴 $\xi$ 和锐度 $\lambda$ 全部固定并均匀铺满球面，只表达平滑的低频照明。
- **强制灰度幅值**：$\mu$ 仅允许输出单通道灰度标量，禁止环境光改变物体色相。
- **白模解调损失**：训练时将网格替换成纯白反照率白模，放到预测的球面高斯光照下渲染出亮度图，通过 $\mathcal{L}_{Demod}$ 强迫它与原图分离出的低频明暗分布对齐。

![SF3D derendering results](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig08-derendering-results.webp)

上图的解渲染与重光照结果验证了这套解耦机制：从左到右依次为合成渲染、剥离阴影后的漫反射反照率、粗糙度与金属度可视化、切线法线贴图以及三套新环境光下的实时渲染。由于原图暗影已被分离，新光源从不同角度照射时明暗过渡自然。

将像素感知渲染、显式网格正则与逆渲染解耦项合并，端到端网格训练的总损失函数为：

$$
\mathcal{L}
=
\underbrace{\left(\lambda_{MSE}\mathcal{L}_{MSE} + \lambda_{LPIPS}\mathcal{L}_{LPIPS} + \lambda_{Mask}\mathcal{L}_{Mask}\right)}_{\mathcal{L}_{render}\text{（像素、感知与轮廓对齐）}}
+
\underbrace{\left(\lambda_{Lap}\mathcal{L}_{Lap} + \lambda_{NrmCons}\mathcal{L}_{NrmCons} + \lambda_{Offset}\mathcal{L}_{Offset}\right)}_{\mathcal{L}_{mesh}\text{（拉普拉斯平滑、相邻面法线一致与位移幅度约束）}}
+
\underbrace{\left(\lambda_{NrmRepl}\mathcal{L}_{NrmRepl} + \lambda_{NrmSmooth}\mathcal{L}_{NrmSmooth} + \lambda_{Demod}\mathcal{L}_{Demod}\right)}_{\mathcal{L}_{shading}\text{（预测法线贴图对齐、法线平滑与白模光照解调）}}.
$$

## 毫秒级箱体投影 UV 与光栅化烘焙

![SF3D export pipeline](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig05-export-overview.webp)

模型在数百毫秒内完成三平面预测与 DMTet 网格提取后，要把三维特征写成 $1024\times 1024$ 二维贴图，必须先给网格展开 UV。常规工业库 `xatlas` 或 `geogram` 为最小化角度与面积拉伸，需要在整个网格上迭代求解参数化或图块生长，单核 CPU 往往耗时 3～15 秒，会直接破坏 0.5 秒的端到端延迟。

![SF3D UV unwrapping](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig06-uv-unwrapping.webp)

SF3D 在 `uv_unwrapper/uv_unwrapper/unwrap.py` 及配套 C++ 扩展中，实现了一套基于包围盒六面投影与重叠分流的无迭代展开算法：

```text
输入：网格顶点坐标 V, 三角面片索引 F, 顶点法线 N, 物体轴对齐包围盒 B
1. 法线主轴六面分配 (_box_assign_vertex_to_cube_face)：
     对每个三角形面片 f ∈ F，计算面法线 n_f 与包围盒六个主方向 (±X, ±Y, ±Z) 的点积
     直接将面片 f 分配给点积最大（最正对）的那个立方体投影面 c ∈ {0..5}
     取该面片在平面 c 上的二维正交投影坐标 (u, v)，线性归一化至 [0, 1]^2
2. 自遮挡重叠检测与三级图集分流 (_assign_faces_uv_to_atlas_index, C++ 算子)：
     - 第一级（主图集区）：按 3×2 网格排布六个立方体主投影面，直接放入每个方向最外层无遮挡的连通面片
     - 第二级（次级重叠区）：若物体有凹槽或多层结构（例如椅子前腿挡住了后腿，投影到同一个 (u,v) 发生重叠），
       将内层被遮挡的重叠连通块平移缩放到图集下方的次级区域
     - 第三级（右下角碎片网格）：将零散孤立的细小残余面片紧凑排进图集右下角的备用小格子里
3. 切线空间基向量计算：根据最终 UV 与三维顶点坐标解析算出每个顶点的切线 (Tangent) 与副切线 (Bitangent)
```

每个三角形的投影方向可以独立计算，无需全局迭代，整套展开在几十毫秒内即可完成。上图右下角展示了展开后的图集布局：六个主方向的外表面排在上方 $3\times 2$ 网格中，自遮挡内层面片与碎块则顺次归入下方区域。

拿到 UV 坐标后，`texture_baker` 的原生 GPU 核函数分三步把三平面属性烘焙进二维贴图。首先调用 `baker.rasterize` 和 `baker.interpolate` 将 UV 三角形光栅化到 $1024\times 1024$ 画布，按重心坐标插值得到每个有效纹素对应的三维世界坐标 `gb_pos` 与插值法线。

随后拿着 `gb_pos` 直接查询 $384\times 384$ 三平面，解码出无阴影反照率与世界空间法线微扰 $\mathbf{n}_{world}$，再左乘切线标架逆矩阵 $\mathbf{TBN}^{-1}$ 转为标准引擎使用的切线空间法线贴图：

$$
\mathbf{n}_{tan}
=
\mathbf{TBN}^{-1}\mathbf{n}_{world}.
$$

最后调用 `dilate_fill` 对有效掩码 `bake_mask` 外圈的空白像素做形态学外扩填充，避免渲染器做双线性插值或 Mipmap 采样时读到背景黑边导致接缝裂纹。

## 开源实现中的三处关键工程细节

阅读官方仓库 [`Stability-AI/stable-fast-3d`](https://github.com/Stability-AI/stable-fast-3d)，从入口 `run.py` 到核心类 [`sf3d/system.py`](https://github.com/Stability-AI/stable-fast-3d/blob/main/sf3d/system.py) 的完整数据流如下：

```text
输入图片 ──> rembg 去背景 + resize_foreground (默认前景占比 0.85)
  ──> SF3D.prepare_image (用 torch.lerp 将透明背景替换为稳定灰底)
  ──> get_scene_codes (DINOv2 + Enhanced Transformer + PixelShuffle ──> 384×384 Triplane)
  ──> triplane_to_meshes (160^3 四面体顶点查 density & vertex_offset ──> DMTet 提取网格)
  ──> [可选] remesh (triangle / quad CPU 重网格化)
  ──> mesh.unwrap_uv (C++ 箱体六面投影 + 重叠区域三级分流)
  ──> baker.rasterize & interpolate (CUDA/Metal 光栅化 UV 图集，插值三维坐标 gb_pos)
  ──> query_triplane & decoder (在 gb_pos 处解码 albedo, world_normal, roughness, metallic)
  ──> TBN 切线空间法线转换 & dilate_fill 接缝外扩 ──> 封装 PBRMaterial 导出 GLB
```

源码中有三处直接关系到复现与部署稳定性的细节。

第一处是 `SF3D.prepare_image()` 里的背景合成方式：

```python
mask_cond = img_cond[:, :, -1:]
rgb_cond = torch.lerp(background_color, img_cond[:, :, :3], mask_cond)
```

去背景后的 RGBA 图像虽然把透明区域 Alpha 置为 `0`，但底层的 RGB 通道往往仍残留原图背景像素或 `rembg` 切割边缘的半透明噪点。DINOv2 不读取 Alpha 通道，若直接切片取 `img[:, :, :3]`，脏像素会原样进入视觉编码器并导致模型边缘长出毛刺。用 `torch.lerp` 按软掩码过渡到训练期约定的灰底 `background_color`，配合 `resize_foreground(foreground_ratio=0.85)` 留出 15% 边距，才能稳定提取边界特征。

第二处是 `generate_mesh()` 中默认关闭 `estimate_illumination=False`。Light Net 的职责主要在训练期充当“阴影吸收器”，迫使三平面 `diffuse` 分支学会剥离环境光。推理导出 GLB 时，反照率分支本身已输出干净颜色，搭配 `image_estimator` 预测的粗糙度与金属度因子即可封装材质，无需再在线跑一遍光照预测。

第三处是 `texture_baker/csrc/` 的双后端算子设计。除了常规 CUDA 核函数，仓库还用 Objective-C++ 与 `.metal` 着色器实现了 Apple Silicon 原生光栅化与重心插值核函数，统一通过 `torch.ops.texture_baker_cpp` 暴露给 Python，使整套烘焙管线也能在 MacBook 本地运行。

## 基准评测与模块消融

论文在 Google Scanned Objects（GSO）和 OmniObject3D 两个真实扫描物体数据集上，与 ZeroShape、OpenLRM、TripoSR、LGM、CRM 和 InstantMesh 进行了对比。几何指标采用双向 Chamfer 距离与 F-score：

$$
CD(P,Q)
=
\frac{1}{|P|}\sum_{\mathbf{p}\in P}\min_{\mathbf{q}\in Q}\|\mathbf{p}-\mathbf{q}\|_2^2
+
\frac{1}{|Q|}\sum_{\mathbf{q}\in Q}\min_{\mathbf{p}\in P}\|\mathbf{q}-\mathbf{p}\|_2^2,
\qquad
F = \frac{2PR}{P+R}.
$$

![SF3D qualitative comparison](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig07-gso-omni-comparison.webp)

![SF3D 3D metrics comparison](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-table01-3d-comparison.webp)

对比同属半秒阵营的 `TripoSR`（`0.3s`），包含 UV 展开与烘焙导出的 SF3D（`0.5s`）在 GSO 上将 **F-score 从 `0.735` 提升至 `0.822`**，Chamfer 距离从 `0.095` 降至 `0.068`。OmniObject3D 的 F-score 也从 `0.692` 升至 `0.785`。定性样本里的细框眼镜、长筒靴与玩具车表面，TripoSR 常见的阶梯波纹已基本消除。相比先用多步扩散生成 6 视角再重建的 `CRM`（`9.7s`）和 `InstantMesh`（`21.2s`），SF3D 快出 20～40 倍，同时几何指标仍领先。

![SF3D speed quality plot](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-fig09-speed-vs-quality.webp)

![SF3D ablation](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-table02-ablation.webp)

速度-质量分布图与模块消融拆解了增益来源。不换高分主干，仅将 TripoSR 的后处理 Marching Cubes 改为端到端 DMTet 训练与球面高斯解耦（`SF3D without enhanced transformer`），GSO F-score 便从 `0.735` 升至 `0.768`。再引入双流解耦与 PixelShuffle $384\times 384$ 三平面后，F-score 进一步涨至 `0.822`。

![SF3D image metrics](/images/blog/sf3d-stable-fast-3d-mesh-reconstruction/sf3d-table03-mesh-render-comparison.webp)

附录的新视角渲染指标（PSNR、SSIM、LPIPS）呈现了同一趋势：更准确的 DMTet 表面和独立 UV 贴图直接转化为全视角外观保真度的提升。

## 边界与路线对比

SF3D 的架构取舍也划定了它的适用边界：
- **确定性前馈的背面细节上限**：作为单次前向重建模型，面对大面积自遮挡、内部镂空或背面非对称结构时，不可见区域仍偏向平滑模糊。
- **全局标量材质的简化代价**：Material Net 输出整件物体共享的单一粗糙度与金属度，面对“金属刀身加木柄”这类复合材质只能取折中参数。
- **箱体 UV 不便人工重绘**：次级重叠 UV 岛满足机器自动烘焙，但切块较碎，不适合美术师在外部软件中直接手绘修改。
- **权重授权范围**：代码仓库开源，但 Hugging Face 权重遵循 Stability AI Community License，年营收超 100 万美元的商业机构需另行申请许可。

放回本站精读过的三维资产与场景建模工作里，SF3D 的位置很明确：

| 对比维度 | SF3D | 其他代表路线 |
| --- | --- | --- |
| 相对 [AssetGen](/blog/assetgen-deployable-3d-asset-generation-paper-reading/) | `0.5s` 单次前馈先跑通 UV、法线、材质与去光照 | `14～30s` 扩散生成 + GPU 减面与 10 视角贴图，补齐背面细节与严格面数预算 |
| 相对 [TRELLIS.2](/blog/trellis2-native-structured-latents-3d-generation-paper-reading/) / [TripoSG](/blog/triposg-high-fidelity-3d-shape-synthesis-paper-reading/) | 约 6GB 显存、亚秒出图的轻量原型路线 | 4B 级原生潜空间流匹配与数十步采样，面向几何与逐体素 PBR 上限 |
| 相对 [SUFLECA](/blog/sufleca-cad-to-image-alignment-feature-learning-paper-reading/) / [Diorama](/blog/diorama-zero-shot-single-view-3d-scene-modeling-paper-reading/) | 画面出现非标摆件且 CAD 库检索未命中时的 `0.5s` 实时补位生成器 | 已有标准家具 CAD 库时，用 `0.53s` 特征匹配与 9D 配准直接摆放工业网格 |

SF3D 把单图重建的交付目标从“能看的渲染图”改成了“能拖进引擎的 GLB 文件”。在半秒和约 6GB 显存约束下，这套双流三平面、DMTet、受限逆渲染与箱体烘焙的组合，为轻量级交互预览提供了一个完整的基线。

## 参考资料

- Mark Boss, Zixuan Huang, Aaryaman Vasishta, Varun Jampani, [SF3D: Stable Fast 3D Mesh Reconstruction with UV-unwrapping and Illumination Disentanglement](https://arxiv.org/abs/2408.00653), arXiv:2408.00653v1（[PDF](https://arxiv.org/pdf/2408.00653)、[HTML](https://arxiv.org/html/2408.00653)）.
- 官方项目主页、代码与权重：[SF3D Project Page](https://stable-fast-3d.github.io)、[Stability-AI/stable-fast-3d](https://github.com/Stability-AI/stable-fast-3d)、[Hugging Face Model (stabilityai/stable-fast-3d)](https://huggingface.co/stabilityai/stable-fast-3d)
- 前置与基础工作：[TripoSR (arXiv:2403.02151)](https://arxiv.org/abs/2403.02151)、[LRM (ICLR 2024)](https://arxiv.org/abs/2311.04400)、[DMTet (NeurIPS 2021)](https://nv-tlabs.github.io/DMTet/)、[DINOv2 (TMLR 2024)](https://arxiv.org/abs/2304.07193)
