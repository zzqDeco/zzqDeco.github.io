---
title: "LaMa 论文精读：傅里叶卷积、大掩码修复与跨分辨率泛化"
description: "精读 LaMa 如何通过 Fast Fourier Convolution、高感受野感知损失和大掩码训练，在单阶段图像修复中恢复周期结构并泛化到训练未见的高分辨率"
pubDate: "2026-07-20T11:23:18+08:00"
updatedDate: "2026-07-20T11:23:18+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Image Inpainting"
  - "Computer Vision"
  - "Fourier Convolution"
  - "Generative Models"
  - "Code Reading"
draft: false
---

用修图工具抹掉画面中的小斑点或细电线，早期的局部纹理复制算法就能处理妥当。可一旦被遮挡的区域占到画面的 30% 到 50%，情况就完全不同。路人挡住一排铁艺栅栏、一整面百叶窗或透视延伸的砖墙时，普通卷积网络往往会在孔洞中央填出一团灰糊色块，或把栅栏横梁接错半格。更棘手的是，许多在 $256\times 256$ 上表现尚可的模型，一旦直接推理 $1920\times 1536$ 的高分辨率原图，修复区就会出现明显的竖向条带伪影。

三星莫斯科 AI 中心提出的 [Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://arxiv.org/abs/2109.07161v2)（简称 LaMa，发表于 [WACV 2022](https://openaccess.thecvf.com/content/WACV2022/html/Suvorov_Resolution-Robust_Large_Mask_Inpainting_With_Fourier_Convolutions_WACV_2022_paper.html)，[官方代码](https://github.com/advimman/lama)）给出了直接诊断。论文指出，大孔洞修复失败的根源在于**网络在早期层缺乏跨越孔洞的全局有效感受野**。

为此，LaMa 放弃了先预测边缘或语义图、再填色的多阶段流程，改用 27M 参数的单阶段全卷积网络（扩展版 Big LaMa 为 51M）。结合快速傅里叶卷积、高感受野感知损失与大掩码训练，模型只在 $256\times 256$ 裁剪块上训练，就能恢复规则周期结构并直接外推至近 2K 分辨率。

![LaMa teaser：大区域对象移除与结构恢复](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-fig01-teaser.webp)

## 问题建模与感受野困局

设完整 RGB 图像为 $\mathbf{x}\in[0,1]^{H\times W\times3}$，二值缺失掩码为 $\mathbf{m}\in\{0,1\}^{H\times W}$。按官方仓库 [`advimman/lama`](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7) 的约定，$m_{ij}=1$ 表示待重绘的孔洞区域，$m_{ij}=0$ 表示保留的已知背景。生成器输入是将孔洞清零后的可见图像 $\mathbf{x}\odot(1-\mathbf m)$ 与掩码 $\mathbf m$ 拼接成的 4 通道张量。单阶段全卷积网络 $f_\theta$ 一次前向输出预测图 $\hat{\mathbf x}$，再将已知背景像素原样合回最终结果：

$$
\mathbf{x}'=\operatorname{stack}\left(\mathbf{x}\odot(1-\mathbf m),\mathbf m\right)\in\mathbb R^{H\times W\times 4},\qquad \hat{\mathbf x}=f_\theta(\mathbf{x}'),\qquad \mathbf{x}_{out}=\mathbf{x}\odot(1-\mathbf m)+\hat{\mathbf x}\odot\mathbf m.
$$

最后一步合成不仅保证了未涂抹背景零失真，在训练时也与后文的掩码对齐判别器配合，免去了生成器在已知区域浪费容量去复刻原图的负担。

为什么孔洞扩大到画面 30% 至 50% 时，堆叠十几层 $3\times 3$ 卷积的网络会迅速退化？按纸面计算，经过 3 次步长为 2 的下采样和 9 个残差块后，最深层的理论感受野足以覆盖 $256\times 256$ 画幅。但有效感受野（Effective Receptive Field, ERF）的相关研究表明，深度卷积网络真正起作用的梯度集中在感受野中心极小一块，边缘像素的贡献呈高斯衰减。

落到大孔洞修复中，这种衰减会引发三个连锁问题。首先是早期层在洞内盲算：面对直径上百像素的实心孔洞，前几层的 $3\times 3$ 卷积核落在洞中央时，邻域内全是 0，只能靠边界逐层缓慢向内传递信息。其次是周期结构的跨洞相位错位：人物挡住一段铁丝网或一排窗户时，左右两边各自向内顺延纹理，汇合在洞中央往往错开半格。要接严两头，网络必须尽早掌握全局周期频率与两岸相位。最后是高分辨率下的相对视野缩水：在 $256\times 256$ 上勉强能跨过 80 像素孔洞的空间卷积核，放到放大 6 倍的 $1536\times 1536$ 原图上时，同一物体的孔洞宽达 480 像素，卷积核跨度却丝毫未变，洞中心彻底失去上下文约束。

要在不引入 $O((HW)^2)$ 全局注意力的前提下，让网络从第一个残差块起就拿到全图视野，LaMa 选择了借道傅里叶频域。

## 快速傅里叶卷积与频域全局视野

### Fourier Unit 的频域混合

在二维离散傅里叶变换下，空间特征图 $\mathbf x\in\mathbb R^{H\times W}$ 变换得到的复数频谱 $\mathbf X\in\mathbb C^{H\times W}$ 中，每个频率点 $(u,v)$ 都是全图所有像素与正余弦基函数的全局加权和。因此，只要在频域上对每个频率点做一次廉价的跨通道 $1\times 1$ 卷积再逆变换回空间域，**频域里的任何一次更新都会瞬间广播到空间特征图的全部像素**，而计算复杂度仅由快速傅里叶变换决定，为 $O(HW\log(HW))$。

对照源码 [`saicinpainting/training/modules/ffc.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/modules/ffc.py) 中的 `FourierUnit`，输入张量 $\mathbf{x}\in\mathbb{R}^{B\times C\times H\times W}$ 先经实数二维 FFT `torch.fft.rfftn` 变换至频域。利用实数信号的共轭对称性，最后一维只需保留 $\lfloor W/2\rfloor + 1$ 个频率点，得到复数频谱 $\mathbf{X}=\operatorname{rFFT2}(\mathbf{x})$。随后代码将实部与虚部沿通道维拼接，使通道数翻倍为 $2C$：

$$
\mathbf{X}_{ri}=\operatorname{concat}\left(\Re(\mathbf X),\ \Im(\mathbf X)\right)\in\mathbb R^{B\times 2C\times H\times (\lfloor W/2\rfloor+1)}.
$$

接着在拼接张量上依次施加 $1\times 1$ 卷积、批归一化和 ReLU 激活，完成跨通道的实虚部线性混合与非线性变换：

$$
\tilde{\mathbf X}_{ri}=\operatorname{ReLU}\left( \operatorname{BN}\left(W_{1\times1}*\mathbf X_{ri}\right) \right).
$$

最后将 $2C$ 通道拆回实部与虚部拼成复数张量 $\tilde{\mathbf X}$，经 `torch.fft.irfftn` 还原回与输入同尺寸的空间特征 $\mathbf{y}\in\mathbb R^{B\times C\times H\times W}$。

### 双分支残差块与 LFU 配置

![LaMa generator、FFC 与 Spectral Transform](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-fig02-architecture-ffc.webp)

傅里叶基函数是铺满全图的周期正余弦波，擅长捕捉低频轮廓与全局周期节律，却不擅长定位局部锐利边缘和非周期微纹理，纯频域处理也容易在强边缘附近引入振铃伪影。

因此，如 Fig. 2 中间面板所示，LaMa 的快速傅里叶卷积（Fast Fourier Convolution, FFC）残差块 `FFCResnetBlock` 将通道拆为局部分支 $\mathbf x_l\in\mathbb R^{B\times (1-\alpha_{in})C\times H\times W}$ 与全局分支 $\mathbf x_g\in\mathbb R^{B\times \alpha_{in}C\times H\times W}$，通过四条路径交互更新：

$$
\mathbf y_l=f_{l\to l}(\mathbf x_l)+f_{g\to l}(\mathbf x_g),\qquad \mathbf y_g=f_{l\to g}(\mathbf x_l)+f_{g\to g}(\mathbf x_g).
$$

其中 $f_{l\to l}$、$f_{l\to g}$ 与 $f_{g\to l}$ 均采用常规 $3\times 3$ 空间卷积，负责刻画局部边缘并沟通两路信息。只有全局到全局路径 $f_{g\to g}$ 走右侧的 Spectral Transform：先用 $1\times 1$ 卷积将通道减半，经 `FourierUnit` 做全图频域混合并残差相加，再用 $1\times 1$ 卷积恢复通道数。

在官方默认配置 [`configs/training/generator/ffc_resnet_075.yaml`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/configs/training/generator/ffc_resnet_075.yaml) 中，中间残差块的全局通道占比设为 **$\alpha_{in}=\alpha_{out}=0.75$**，即四分之三的通道走频域全局路径，其余四分之一走空间局部路径。

Fig. 2 最右侧的 Spectral Transform 框图里还画有一个虚线分支 LFU，用于将特征图切为 $2\times 2$ 象限再做半尺寸 FFT。翻看官方配置可以看到，实际训练的所有主力模型都显式关闭了这一分支：

```yaml
resnet_conv_kwargs:
  ratio_gin: 0.75
  ratio_gout: 0.75
  enable_lfu: false
```

25% 的空间局部分支配合 75% 的全图 `FourierUnit` 已足以兼顾局部与全局，关闭 LFU 既省去了额外的切块 FFT 开销，也让结构更简洁。整套标准 LaMa-Fourier 生成器包含 3 次下采样、9 个 FFC 残差块和 3 次上采样，总参数量仅 27M。

### 频域如何对齐周期结构

![周期结构修复对比](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-fig04-periodic-structure-comparison.webp)

Fig. 4 对比了写字楼窗格和斜向铁丝网上的大孔洞修复效果。参数量高达 46M 到 74M 的普通卷积基线 LaMa-Regular 在洞中央出现了明显重影与错位，而 27M 参数的 LaMa-Fourier 把横竖窗框和菱形网格从孔洞一侧顺畅地接到了另一侧。

从信号角度看，墙面窗格或铁丝网可以近似为二维空间余弦波 $\cos(2\pi(u_0 h + v_0 w) + \phi)$。在空间域里，大孔洞直接截断了波形，局部卷积核难以从残缺边界反推全局步长。经过 `rFFT2` 进入频域后，整面墙上所有可见窗格的能量都会汇聚到频谱上的同一峰值坐标 $(u_0, v_0)$ 及其谐波点。频域 $1\times 1$ 卷积只需保留这一频率峰的幅值与复数相位角 $\phi$，逆变换 `irFFT2` 回空间域时，对应的周期网格就会自动延展穿过孔洞。

## 感知监督与大掩码训练课程

### 高感受野感知损失 HRFPL

生成器具备全局视野后，训练损失也必须匹配同样宽广的监督尺度。大孔洞内部往往存在多种合理填法，比如抹去沙发前的人物后，靠垫褶皱偏左或偏右几厘米都同样自然。逐像素 $L_1$ 或 $L_2$ 损失强迫输出贴合唯一原图，网络为了在所有可能位置上折中，数学上的最优解反而是一团模糊的平均色块。

传统的 VGG19 感知损失能缓解模糊，却仍有局限。VGG19 在 ImageNet 单主体分类任务上用普通 $3\times 3$ 卷积训练，高层特征偏向局部判别纹理，对整面建筑立面的几何连贯性不够敏感。为此，LaMa 提出了高感受野感知损失（High Receptive Field Perceptual Loss, HRFPL）：

$$
\mathcal L_{\mathrm{HRFPL}}(\hat{\mathbf x},\mathbf x) =\sum_k w_k\left\|\phi_k(\hat{\mathbf x})-\phi_k(\mathbf x)\right\|_2^2.
$$

特征提取器 $\phi_k$ 对应源码 [`training/losses/perceptual.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/losses/perceptual.py) 中的 `ResNetPL`，做了两项调整。其一，将 ResNet50 后部阶段的普通卷积替换为扩张卷积，在不降低空间分辨率的前提下快速扩大监督视野。其二，改用 ADE20K 密集语义分割作为预训练任务，促使四个残差阶段提取的特征关注墙面、窗户、地板和栏杆的全局布局与共现关系。

不同主干网络的特征激活尺度差异较大，作者先在补充材料 Table 5 中为各感知主干标定了各自的最优权重——HRFPL 取 `30`，分类 ResNet 取 `1`，VGG19 取 `0.1`。

![感知损失权重](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-table05-perceptual-loss-weights.webp)

在此基础上，主文 Table 3 在固定相同生成器与大掩码训练的条件下做了逐步消融：

![感知损失消融](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-table03-perceptual-loss-ablation.webp)

从 VGG19（FID `6.29`）换成分类 ResNet50 后 FID 降至 `6.00`，引入扩张卷积后降至 `5.87`，再将预训练任务换成 ADE20K 语义分割后达到最佳的 **`5.69`**（LPIPS `0.059`）。生成器的全局感受野需要监督端同样具备大尺度结构感知，二者缺一不可。

### 掩码对齐判别器与联合目标

感知损失稳住了宏观结构，高频微纹理则交给 5 层卷积构成的 PatchGAN 判别器 $D_\xi$ 补足，每个输出网格点对应原图的一块局部感受野：

```python
NLayerDiscriminator(
    Conv2d(3, 64, kernel_size=4, stride=2, padding=2), LeakyReLU(0.2),
    Conv2d(64, 128, kernel_size=4, stride=2, padding=2), BatchNorm2d(128), LeakyReLU(0.2),
    Conv2d(128, 256, kernel_size=4, stride=2, padding=2), BatchNorm2d(256), LeakyReLU(0.2),
    Conv2d(256, 512, kernel_size=4, stride=1, padding=2), BatchNorm2d(512), LeakyReLU(0.2),
    Conv2d(512, 1, kernel_size=4, stride=1, padding=2),
)
```

在设计对抗监督时，LaMa 引入了掩码对齐局部标签。由于修复图 $\mathbf{x}_{out}$ 中 $m=0$ 的区域本就来自真实原图，若像常规 GAN 那样把生成图的所有 Patch 一律标为 Fake，判别器会对已知背景施加多余梯度。源码 [`training/losses/adversarial.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/losses/adversarial.py) 将二值掩码下采样到判别器输出网格，**只把感受野与孔洞 $m=1$ 有交集的 Patch 标为 Fake**，完全落在已知背景中的 Patch 仍按 Real 处理。跨孔洞边缘的 Patch 同时覆盖真背景与生成区，正好承担了消除接缝突变的角色。

为稳定对抗训练，总目标还加入了判别器中间层的 $L_1$ 特征匹配损失 $\mathcal L_{\mathrm{DiscPL}}$ 和真实图像梯度惩罚 $R_1=\mathbb E_{\mathbf x}[\|\nabla_{\mathbf x}D_\xi(\mathbf x)\|_2^2]$：

$$
\mathcal L_{final} =\kappa\mathcal L_{Adv} +\alpha\mathcal L_{\mathrm{HRFPL}} +\beta\mathcal L_{\mathrm{DiscPL}} +\gamma R_1, \qquad (\kappa=10,\ \alpha=30,\ \beta=100,\ \gamma=0.001).
$$

### 掩码几何宽度与大掩码采样

![LaMa mask policies](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-fig03-mask-policies.webp)

Fig. 3 对比了四类掩码形态。像 DeepFillv2 这类早期工作习惯用细笔刷随机游走生成掩码，哪怕密密麻麻占了 30% 的画面面积，每根线条宽度往往只有十几像素。洞内任意缺失像素离最近可见像素都不超过 10 像素，优化器即便装上了 FFC，也只需靠局部插值就能压低训练损失。

为了刻画缺失区域离已知边界的真实距离，论文用**掩码几何宽度**替代单纯的面积占比，即对孔洞 $\Omega_{mask}$ 内每个像素 $p$ 计算到已知区 $\Omega_{known}$ 的最短欧氏距离再求均值：

$$
d(p)=\min_{q\in\Omega_{known}}\|p-q\|_2,\qquad w(\mathbf m)=\frac{1}{|\Omega_{mask}|} \sum_{p\in\Omega_{mask}} d(p).
$$

在训练数据管线 [`saicinpainting/training/data/masks.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/data/masks.py) 中，`MixedMaskGenerator` 以 50% 对 50% 的概率交替生成两类宽掩码，单图最大遮挡面积上限为 50%。一路是 `RandomIrregularMaskGenerator`，在 $256\times 256$ 上单笔最大宽度拉到 100 像素、单段最大长度 200 像素，最多叠加 5 段折线。另一路是 `RandomRectangleMaskGenerator`，随机采样边长 30 到 150 像素的矩形，最多叠加 4 个。具体采样超参见补充材料 Table 4：

![随机 mask 参数](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-table04-mask-generator-parameters.webp)

下方两幅分布统计对比了 256 与 512 分辨率下不同策略的几何宽度。DeepFillv2 的红色虚线几乎全部挤在左侧窄区，而 LaMa 的绿色实线平缓覆盖到了极宽区间，迫使网络必须调用远距离频域通道。

![256 分辨率 mask 统计](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig04-mask-statistics-256.webp)

![512 分辨率 mask 统计](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig05-mask-statistics-512.webp)

在评测集构建上，作者按几何宽度划分出 Narrow、Medium 和 Wide 三档随机测试集，Places 每档各含 30,000 对图像与掩码。此外，团队还用 Detectron2 抠出人物、车辆与家具轮廓，构造了约 4,000 对贴近真实消除场景的 Segmentation Masks 测试集：

![Segmentation mask examples](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig03-segmentation-masks.webp)

## 基准对比、消融与跨分辨率外推

### 主基准与盲测用户研究

标准 LaMa-Fourier 包含 9 个 FFC 块、27M 参数；扩展版 Big LaMa 包含 18 个 FFC 块、51M 参数，在 450 万张 Places-Challenge 全集上以 `batch_size=120` 用 8 张 V100 训练约 240 小时。两个版本均**只在从约 $512\times 512$ 图像随机裁剪的 $256\times 256$ 图块上训练**，生成器学习率 $10^{-3}$，判别器学习率 $10^{-4}$，跑满 100 万步。

![LaMa 主结果](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-table01-main-results.webp)

主文 Table 1 对比了各类主流方案。27M 参数的单阶段模型 LaMa-Fourier 在 Places（$512\times 512$）的 Narrow、Segmentation 以及 CelebA-HQ 全部切分上，均优于 109M 参数的 CoModGAN 和 85M 参数的多阶段模型 MADF，其中 Places Narrow 与 Segmentation 的 FID 分别达到 `0.63` 与 `5.35`。

在 Places Wide 极宽掩码上，CoModGAN 的分布距离 FID 略占优势（`1.82` 对 LaMa 的 `2.21`）。这是因为 CoModGAN 引入了类似 StyleGAN 的随机潜码调制，擅长在超大孔洞里自由合成新纹理；而在衡量与原图结构一致性的成对距离 LPIPS 上，确定性的 LaMa 仍以 `0.135` 领先 CoModGAN 的 `0.147`。

补充材料 Table 2 与 Table 3 进一步拆出了遮挡面积达 40% 至 50% 的最困难子集完整指标，整体排序与主表保持一致：

![Places 完整指标](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-table02-places-full-metrics.webp)

![CelebA-HQ 完整指标](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-table03-celebahq-full-metrics.webp)

由于自动指标未必完全对应人眼观感，作者额外设计了两组盲测用户研究：并排偏好测试（RP）要求受试者在两张修复图中选择更自然的一张，盲找掩码测试（Spot-the-mask Acc）则要求受试者点出画面中被修补的区域，准确率越低说明越难被看穿。

![Side-by-side 用户研究界面](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig01-user-study-side-by-side.webp)

![Spot-the-mask 用户研究界面](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig02-user-study-spot-mask.webp)

下方补充材料 Table 1 汇总了盲测结果。面对 Narrow 掩码修复图，人类受试者只有 `34%` 的概率点中修补区；即便在遮挡严重的 Wide 掩码下，盲找准确率也停留在 **`54%`**，在除 CoModGAN 外的全部基线中表现最优。

![LaMa 用户研究结果](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-table01-user-study.webp)

### 架构与宽掩码消融

Table 2 拆解了生成器骨架的贡献，排除了“单纯靠参数量或层数取胜”的猜测：

![LaMa 架构消融](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-table02-architecture-ablation.webp)

在窄洞 Narrow 上，46M 的普通卷积 `Base Regular`（FID `0.60`）甚至略优于 27M 的 `Base Fourier`（`0.63`），因为紧邻边界的像素已足够支撑局部插值。但到了 Wide 测试集，`Base Regular` 的 FID 退化到 `3.51`，而参数少 40% 的 `Base Fourier` 保持在 `2.21`。即便把普通卷积堆到 15 个残差块、74M 参数的 `Deep Regular`，Wide FID 也只降到 `2.62`，反而不如仅 6 个残差块、19M 参数的 `Shallow Fourier`（`2.31`）。

Table 4 则检验了宽掩码训练策略迁移到其他模型时的表现：

![宽 mask 训练消融](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-table04-mask-training-ablation.webp)

将宽掩码策略移植给 LaMa-Regular、RegionWise、DeepFillv2 和 EdgeConnect 后，四个模型在 Wide 集上的 FID 全部大幅改善，其中 LaMa-Regular 从 `5.41` 降至 `3.51`。但窄洞一列出现了分化：单阶段的 LaMa-Regular 和 RegionWise 同步改善，而两阶段的 EdgeConnect 在窄洞上的 FID 反而从 `1.33` 恶化到 `2.78`。原因在于其第一阶段边缘预测器消化不了超大孔洞的跨距，连带拖累了第二阶段上色。激进的数据课程仍需要能承接远距离信息的网络结构配合。

### 跨分辨率外推机理

所有 LaMa 变体在训练阶段只见过 $256\times 256$ 图块，推理时不做任何网格切块，直接输入 $640\times 512$ 乃至 $1920\times 1536$ 原图：

![LaMa 跨分辨率修复](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-fig05-high-resolution-transfer.webp)

![FID 与 LPIPS 随分辨率变化](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-fig06-resolution-metrics.webp)

在 $640\times 512$ 下，普通卷积和傅里叶卷积差距尚小。分辨率推高到 $1920\times 1536$ 后，LaMa-Regular 与 18 层的 Big Regular 在孔洞中央出现彩色竖条纹与大面积模糊，而 LaMa-Fourier 和 Big LaMa-Fourier 仍能连贯还原墙体与桌椅结构。Fig. 6 的曲线同样表明，从 256 到 2048 分辨率，Fourier 变体的 FID 与 LPIPS 上升斜率远比普通卷积和扩张卷积平缓。

这种零样本跨分辨率外推来自三个结构特性。第一，`rfftn` 始终对整张特征图做全局变换，无论输入边长放大几倍，相对视野覆盖率恒定为 **100%**，不会像固定核卷积或固定扩张卷积那样随尺寸放大而视野缩水。第二，自然图像等比放大后，决定墙面、窗格和桌面轮廓的低频基频与谐波能量排布保持稳定，学到的全局协调能力得以跨尺寸复用。第三，`FourierUnit` 在频域使用的是 $1\times 1$ 卷积，权重矩阵 $W_{1\times 1}\in\mathbb R^{2C\times 2C}$ 只作用于通道维，与频谱图空间尺寸 $(H, \lfloor W/2\rfloor+1)$ 完全解耦，可以无缝适配任意输入分辨率。

## 能力边界、端侧替代与工程落地

### Big LaMa 正反例与跨域边界

![Big LaMa 正例](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig06-big-lama-positive.webp)

![Big LaMa 失败案例](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig07-big-lama-negative.webp)

对比补充材料 Fig. 6 与 Fig. 7，可以划清频域修复的能力边界。当被遮挡背景近似平行于相机平面时——例如建筑立面、规则百叶窗、斑马线、摩天轮辐条或连续水面与地面——全局频谱峰值平稳集中，Big LaMa 面对接近半幅画面的掩码也能自然衔接。

但在四类场景下模型容易失效：

- **强透视收缩的非平稳网格**：如图 Fig. 7 左上的倾斜铁丝网，近大远小导致网格空间频率沿画面连续变化，全局 FFT 将不同位置的频率混在一起，补出的网眼尺寸与倾角会脱节。
- **多层深度交错背景**：路人背后同时叠着近处栏杆、中景立柱和远处招牌时，纯 2D RGB 网络缺少三维遮挡顺序先验，容易把不同深度的结构揉混。
- **浅景深散焦光斑**：大光圈虚化背景上，生成器有时会在模糊区域中央补出一块偏锐利的纹理。
- **大型前景主体内部缺失**：当掩码盖住半张人脸或复杂机械时，LaMa 不具备大型扩散模型的语义生成常识，只能靠周边颜色拼凑。

补充材料 Fig. 8 与 Fig. 9 还测试了用自然场景训练的 Big LaMa 零样本修补声谱图、组织病理切片、遥感航拍、油画、游戏画面、图像外扩以及脑部 MRI。

![频谱图、病理、遥感、绘画和游戏画面的跨领域修复](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig08-domain-transfer.webp)

![Outpainting 与 MRI 示例](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig09-more-domain-transfer.webp)

低层纹理和频率连续性让这些跨域输出在观感上相当平滑，但此类统计补全绝不能用于临床医学影像诊断或司法物证处理，因为它可能抹去真实病灶或虚构出看似合理的组织形态。

### 无 FFT 替代与推理耗时

在手机 NPU、车载芯片或部分 TensorRT、CoreML 后端上，复数算子 `rFFT2 / irFFT2` 往往缺乏硬件加速，甚至回退到 CPU 执行。为此，作者在补充材料 Fig. 10 中给出了纯空间卷积的替代架构 **LaMa-Dilated**，把每个残差块的输入通道均分为 4 组，分别经过扩张率为 `1, 2, 4, 8` 的四路 $3\times 3$ 卷积再求和融合。

![LaMa-Dilated 架构](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig10-dilated-architecture.webp)

如前文 Table 2 所示，46M 参数的 LaMa-Dilated 在 Places Wide 上拿到 `2.30` 的 FID，接近 LaMa-Fourier 的 `2.21`，且全部由标准空间卷积组成，端侧编译和量化都更顺畅。

推理耗时方面，补充材料 Fig. 11 在 GTX 1080Ti（`batch_size=100`）上对比了各变体的平均耗时：

![LaMa 推理时间曲线](/images/blog/lama-resolution-robust-large-mask-inpainting/lama-supp-fig11-inference-time.webp)

参数量更少并不意味着推理更快。27M 的 LaMa-Fourier 虽然比 46M 的 LaMa-Regular 少了四成参数，但每过一层 `FourierUnit` 都要执行频域变换、实虚部重排与逆变换，**平均推理耗时反而比 LaMa-Regular 慢了约 20%**。不过与需要几十步迭代去噪的扩散模型相比，单次前向的 LaMa 依然处在数十至百毫秒级区间。

### 源码结构与部署注意

对照官方仓库 [`advimman/lama@786f5936`](https://github.com/advimman/lama/tree/786f5936b27fb3dacd2b1ad799e4de968ea697e7)，将模型接入实际服务时需要注意四项实现细节：

| 核心模块 | 源码路径与核心类 | 部署与集成要点 |
| --- | --- | --- |
| FFC 生成器 | [`saicinpainting/training/modules/ffc.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/modules/ffc.py)（`FourierUnit`, `FFCResnetBlock`） | 生成器含 3 次步长为 2 的下采样，推理前需用镜像填充将宽高对齐到 **8 的整数倍**，前向后再裁回原尺寸 |
| 掩码预处理 | [`saicinpainting/training/data/masks.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/training/data/masks.py) / [`bin/predict.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/bin/predict.py) | 送入第 4 通道的必须是适度形态学膨胀后的硬边二值掩码 `{0, 1}`，不要喂抗锯齿灰度软掩码；软掩码只用于最后贴回原图时的边缘 Alpha 羽化 |
| 高分辨率策略 | [`configs/training/big-lama.yaml`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/configs/training/big-lama.yaml) | 避免直接按固定网格切块跑 FFC，切块会破坏全图频谱相位一致性并留下拼接缝；超大图像应围绕掩码外扩充足上下文窗口推理后再贴回 |
| 可选多尺度精化 | [`saicinpainting/evaluation/refinement.py`](https://github.com/advimman/lama/blob/786f5936b27fb3dacd2b1ad799e4de968ea697e7/saicinpainting/evaluation/refinement.py)（`refine_predict`） | 测试时基于图像金字塔用梯度下降多步优化潜特征，耗时与显存是单次前向的十倍以上，仅适合离线导出，不宜放进实时交互链路 |

今天，Stable Diffusion Inpainting、Flux Fill 等扩散模型已经能按文本提示在画布上凭空生成复杂物体，但 27M 到 51M 参数的 LaMa 依然活跃在 IOPaint、移动端相册消除笔和工业视觉管线里。两类模型各有分工：需要凭空生成语义主体时，扩散模型更具优势；而多数路人消除、杂物擦除和水印抹除任务，要的是几十毫秒内确定、忠于周边纹理与几何线条的背景延展，不希望模型在空地上多画出一个多余物体。

在视觉网络设计上，LaMa 展示的是一种协同匹配思路：面对大跨度空间依赖时，单改网络算子往往不够，生成器的早期全局视野、损失函数的感受野尺度与训练数据的几何跨度需要同步对齐。

## 参考资料

- Roman Suvorov, Elizaveta Logacheva, Anton Mashikhin, Anastasia Remizova, Arsenii Ashukha, Aleksei Silvestrov, Naejin Kong, Harshith Goka, Kiwoong Park, Victor Lempitsky, [Resolution-robust Large Mask Inpainting with Fourier Convolutions](https://arxiv.org/abs/2109.07161v2), WACV 2022, pp. 2149–2159（[CVF Open Access](https://openaccess.thecvf.com/content/WACV2022/html/Suvorov_Resolution-Robust_Large_Mask_Inpainting_With_Fourier_Convolutions_WACV_2022_paper.html)）.
- 官方开源仓库：[advimman/lama](https://github.com/advimman/lama)
- 相关核心文献：[Fast Fourier Convolution (NeurIPS 2020)](https://proceedings.neurips.cc/paper/2020/hash/2fd5d41ec6cfab47e32164d5624269b1-Abstract.html)、[Effective Receptive Field (NeurIPS 2016)](https://proceedings.neurips.cc/paper/2016/hash/c8067ad1937f728f51288b3eb986afaa-Abstract.html)、[LPIPS (CVPR 2018)](https://arxiv.org/abs/1801.03924)、[DeepFillv2 (ICCV 2019)](https://openaccess.thecvf.com/content_ICCV_2019/html/Yu_Free-Form_Image_Inpainting_With_Gated_Convolution_ICCV_2019_paper.html)、[CoModGAN (ICLR 2021)](https://openreview.net/forum?id=sSjqmfsk95O)、[MAT (CVPR 2022)](https://openaccess.thecvf.com/content/CVPR2022/html/Li_MAT_Mask-Aware_Transformer_for_Large_Hole_Image_Inpainting_CVPR_2022_paper.html).
