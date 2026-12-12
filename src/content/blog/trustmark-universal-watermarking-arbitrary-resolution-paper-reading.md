---
title: "TrustMark 论文精读：任意分辨率图像水印、频谱损失与可重水印工作流"
description: "精读 TrustMark 如何通过 MUNIT 嵌入器、ResNet50 提取器、可微扰动、焦点频率损失、分辨率缩放和 TrustMark-RM 实现高质量鲁棒图像水印"
pubDate: "2026-08-24T11:22:25+08:00"
updatedDate: "2026-08-24T11:22:25+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Image Watermarking"
  - "Content Provenance"
  - "Computer Vision"
  - "Generative AI"
  - "Code Reading"
draft: false
---

生成式图像进入创作与商业分发后，内容溯源面临一连串工程难题。EXIF 或 C2PA JUMBF 这类文件头元数据虽然能完整记录创作者身份与密码学签名，却很容易在社交平台转码、聊天转发或截图中被剥离。被动式 AI 检测器只能给出分布层面的概率判断，无法把具体图像绑定到资产记录；传统的 LSB 或 DWT/DCT/SVD 频域水印又容易在裁切、缩放和有损压缩的复合冲击下失效。

更现实的矛盾在于分辨率与算力的错位。深度水印网络通常在 $256\times256$ 这类固定小图上训练，而摄影原片和商业海报动辄达到 2K 甚至 4K，长宽比和纹理统计也差异悬殊。

Adobe Research 与萨里大学提出的 TrustMark（[arXiv:2311.18297](https://arxiv.org/abs/2311.18297v1)，后续扩展录用于 ICCV 2025，代码见 [`adobe/trustmark`](https://github.com/adobe/trustmark/tree/0ed40cbe8188f664fd9cbbeacd969807de27440a)）给出了一套可落地的方案。它用去归一化编码器配合焦点频率损失抑制空频域伪影，用低分辨率残差缩放解耦固定网络与任意高画幅，再通过专用移除网络 TrustMark-RM 与 BCH 纠错码补齐多轮重写和 C2PA 软绑定接口。

## 系统定位与整体架构

实用化的不可见水印始终在四个维度间做权衡：载荷容量、视觉不可见性、抗扰动鲁棒性以及跨尺寸部署成本。在与 [C2PA](https://c2pa.org/) 内容凭证配合时，TrustMark 并不替代非对称密码学签名，而是充当耐久的软绑定检索键。一旦文件头清单在分发途中被剥离，验证端可以凭像素里幸存的短随机 ID 去托管注册表查回原始声明，再由外部密码学完成防伪校验。

这也界定了系统的安全模型。论文主要针对良性分发中的缩放、裁切、压缩和色彩滤波退化。由于编码器、解码器与移除器权重全部公开且无私钥门控，任何持有模型的人都能向任意图像写入合法比特包。面对恶意移除、伪造、跨图转移或载荷替换时，单凭解码出合法比特流无法证明来源真实，必须结合服务端发行记录与内容哈希二次核验。工作点调节则分为两层：训练期通过视觉质量损失上限 $\alpha_{\max}$ 产出 `TrustMark-B`、`TrustMark-Q`、`TrustMark-C` 与 `TrustMark-P` 四个变体，推理期通过残差缩放系数 $\lambda$（源码中为 `WM_STRENGTH`）按单图纹理微调强度。

![TrustMark 嵌入、扰动、提取与移除架构](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig01-architecture.webp)

如架构图所示，系统分为两个独立训练阶段。左侧联合训练水印嵌入器 $E$、可微噪声模拟层 $N$ 与提取器 $X$；右侧冻结 $E$ 与 $X$，单独训练水印移除网络 $R$，即 TrustMark-RM。

在内部固定的 $256\times256$ 分辨率下，设归一化到 $[-1,1]$ 的宿主图像为 $\mathbf x\in\mathbb R^{256\times256\times3}$，长度为 $l=100$ 的二进制载荷为 $\mathbf w\in\{0,1\}^{l}$，前向链路依次执行嵌入、加噪与提取：

$$
\mathbf y=E(\mathbf x,\mathbf w), \qquad \tilde{\mathbf y}=N(\mathbf y), \qquad \bar{\mathbf w}=X(\tilde{\mathbf y})\in[0,1]^l.
$$

提取器末端经 Sigmoid 输出各位取 1 的概率 $\bar{\mathbf w}$，评测以 0.5 为阈值二值化统计单比特准确率。单比特准确率与整包无错恢复率之间存在指数差距：即使各位独立且单比特准确率达到 $97\%$，无纠错保护时 100 位全对的概率也只有 $0.97^{100}\approx 4.8\%$。论文主表汇报无纠错的原始比特准确率以度量底层物理信道，生产环境则叠加后文的 BCH 纠错封装。

## 编解码网络与噪声模拟

### 早期融合与去归一化编码器

把一维离散比特向量无痕织入二维像素，第一个问题是注入位置。如果只在 U-Net 最深层瓶颈处拼接比特，特征图分辨率已大幅缩小，网络很难贴合局部边缘精细分配残差幅值。

TrustMark 改用早期空间融合。在 [`unet.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/unet.py#L239-L251) 的 `Secret2Image` 中，预处理网络 $E_{\mathrm{pre}}$ 先用全连接与 Reshape 将 100 位向量映射到 $16\times16\times3$，再上采样到 $256\times256\times3$ 与原 RGB 图像拼接成 6 通道输入：

$$
E_{\mathrm{pre}}(\mathbf x,\mathbf w) \in\mathbb R^{256\times256\times d}.
$$

编码器从第一层卷积就能同时看见像素纹理与目标信号，得以在平坦区域压低幅值、在复杂纹理处加大冗余，并把信息分散到全图以抵御局部裁切。

主干网络 [`Unet1`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/unet.py#L254-L308) 基于 MUNIT 架构做了三处关键修改。第一是**彻底移除所有通道与实例归一化**（`norm='none'`）。风格迁移靠实例归一化洗掉原图统计，而不可见水印恰好藏在微弱的幅值与跨通道统计偏移里，保留归一化会抹除早期注入的比特信号并诱发全局色偏。作者因此去掉全部归一化层，换用平滑的 SiLU 激活，同时加深层数、收窄通道宽度，使参数量约为原始 MUNIT 的一半。

第二是在四级解码回到 $256\times256$ 时，把最初的 6 通道图文拼接张量再次拼入末端特征，避免深层上采样丢失宿主纹理基底。第三是在输出端追加逐像素后处理头 $E_{\mathrm{post}}$，由两层 $1\times1$ 卷积、SiLU 与 $\tanh$ 组成。若直接用 $3\times3$ 卷积出图，空间邻域混合会引入高频模糊；$1\times1$ 卷积只在单像素通道维重组特征，不向邻域扩散。后文表 4 的消融表明，仅加 $E_{\mathrm{post}}$ 一项就把 PSNR 从 36.30 dB 提高到 37.91 dB。

### ResNet50 提取器与可微噪声

解码侧采用带残差快捷连接的 ResNet50，仅将末端分类头换为 $l$ 维 Sigmoid 输出。受强画质约束压制后的水印残差幅值很低，无残差连接的普通 CNN 经过多层下采样后梯度容易消失，在课程训练中无法收敛；ResNet50 的快捷通路让微弱的中高频证据得以跨层汇聚，在体积与解码精度间取得平衡。

为了让嵌入器把信号写进耐受真实分发的频段，训练时在 $E$ 与 $X$ 之间串联了全可微噪声层 $N$。每次前向都会先施加 3 项必选几何变换：随机水平翻转、随机裁切与随机缩放。随后网络再从 15 类光度与滤波退化中随机抽取 2 项叠加，涵盖可微 JPEG 近似、亮度、色相、对比度、锐化、色彩抖动、RGB 通道偏移、饱和度、灰度化、高斯模糊、中值模糊、方框模糊、运动模糊、高斯噪声与色调分离。测试期则切换为真实的 `PIL` 不可微 JPEG 编解码，避免训练近似带来虚高结果。

补充材料表 6 与图 14 给出了 Low、Medium 与 High 三档噪声的参数区间和对应退化效果：

![TrustMark 低中高三档噪声模拟参数](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-table06-noise-severity.webp)

![TrustMark 训练时不同噪声来源的视觉示例](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig14-noise-examples.webp)

## 频谱损失与四阶段课程训练

### 四重视觉约束与焦点频率损失

端到端训练目标在画质损失 $\mathcal L_{\mathrm{quality}}$ 与恢复损失 $\mathcal L_{\mathrm{recovery}}$ 之间动态平衡：

$$
\mathcal L_{\mathrm{total}} = \alpha\mathcal L_{\mathrm{quality}}(\mathbf x,\mathbf y) + \mathcal L_{\mathrm{recovery}}(\mathbf w,\bar{\mathbf w}),
$$

恢复项为逐比特二元交叉熵：

$$
\mathcal L_{\mathrm{recovery}} = -\frac1l\sum_{j=1}^{l} \left[w_j\log \bar w_j+(1-w_j)\log(1-\bar w_j)\right], \qquad \operatorname{Acc}_{\mathrm{bit}} = \frac1l\sum_{j=1}^{l} \mathbb 1\left[(\bar w_j>0.5)=w_j\right].
$$

仅靠 RGB 均方误差容易在天空或皮肤等平坦区域留下色斑与周期网格。TrustMark 将画质约束拆为四项互补损失，默认权重 $\beta_{\mathrm{YUV}}=1.5,\ \beta_{\mathrm{LPIPS}}=1,\ \beta_{\mathrm{FFL}}=1.5,\ \beta_{\mathrm{GAN}}=1$：

$$
\mathcal L_{\mathrm{quality}} = \beta_{\mathrm{YUV}}\mathcal L_{\mathrm{YUV}} + \beta_{\mathrm{LPIPS}}\mathcal L_{\mathrm{LPIPS}} + \beta_{\mathrm{FFL}}\mathcal L_{\mathrm{FFL}} + \beta_{\mathrm{GAN}}\mathcal L_{\mathrm{GAN+GP}}.
$$

YUV 均方误差 $\mathcal L_{\mathrm{YUV}} = \left\|\operatorname{YUV}(\mathbf x)-\operatorname{YUV}(\mathbf y)\right\|_2^2$ 利用人眼对亮度敏感、对色度迟钝的特性，引导残差避开亮度边缘。LPIPS 借助预训练特征距离引入视觉掩蔽效应，允许毛发与树叶等高纹理区承载更高能量，同时收紧纯色背景的误差容忍度。WGAN-GP 对抗损失则从全局统计分布约束自然度：

$$
\mathcal L_{\mathrm{GAN+GP}}(\mathbf x,\mathbf y) = \mathbb E_{\mathbf y\sim\mathbb P_E}[D(\mathbf y)] - \mathbb E_{\mathbf x\sim\mathbb P_{\mathrm{real}}}[D(\mathbf x)] + \lambda_{\mathrm{GP}} \mathbb E\left[\left(\left\|\nabla D(\cdot)\right\|_2-1\right)^2\right].
$$

四项中对画质提升幅度最大的是焦点频率损失（Focal Frequency Loss, FFL）。卷积上采样和周期载波容易在二维傅里叶频谱的特定方向激发出尖峰，落回空域就是贯通全图的细密十字网格。FFL 直接在二维频域 $f(\mathbf x), f(\mathbf y)$ 上施加动态加权距离：

$$
\mathcal L_{\mathrm{FFL}}(\mathbf x,\mathbf y) = \rho_{f(\mathbf x),f(\mathbf y)} \left\|f(\mathbf y)-f(\mathbf x)\right\|_2, \qquad \rho_{f(\mathbf x),f(\mathbf y)} \in\mathbb R^{256\times256\times3}.
$$

频谱权重矩阵 $\rho$ 与当前频率误差幅值成正比，偏离原图越严重的频点梯度惩罚越重。补充材料图 9 对比了 MetFace 上加入 FFL 前后的平均频谱残差：未加 FFL 时水平与垂直十字轴上留有清晰亮斑，加入 FFL 后这些方向性尖峰被明显削平，单独这一项就贡献了 1.86 dB 的 PSNR 增益。

![TrustMark 加入 FFL 前后的平均频谱残差](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig09-frequency-ffl.webp)

### 破解冷启动的四阶段状态机

去掉归一化、又同时引入强噪声与高画质权重后，联合训练在第 0 步会遭遇冷启动死锁。初始提取器权重完全随机，回传给嵌入器的比特梯度近乎无向噪声；此时若画质权重 $\alpha$ 较大或判别器已启动，**嵌入器会直接退化为恒等映射 $\mathbf y=\mathbf x$ 以拿满零画质损失**，导致信号归零，提取器永远停在 50% 的随机猜测水平。

![TrustMark 四阶段训练调度](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-table05-training-stages.webp)

补充材料表 5 与源码 [`model.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/model.py#L31-L133) 的 `bit_acc_thresholds=[0.9, 0.95, 0.98]` 用一套由验证集比特准确率自动推进的状态机解开了死锁：

| 阶段 | 切换触发条件 | 数据批次 | 噪声与对抗开关 | 画质权重 $\alpha$ | 阶段目标 |
| --- | --- | --- | --- | --- | --- |
| Stage 0 | 训练起步 | Fixed Batch | 关闭 $N$ 与 GAN | 固定 `0.05` | 固定宿主图只换载荷，几百步内打通信道 |
| Stage 1 | 验证准确率 `> 0.90` | Random Batch | 关闭 $N$ 与 GAN | 固定 `0.05` | 切入全量随机图像，摆脱样本记忆 |
| Stage 2 | 验证准确率 `> 0.95` | Random Batch | 开启 3+2 噪声 $N$ | 固定 `0.05` | 在低画质惩罚下建立抗几何与滤波鲁棒性 |
| Stage 3 | 验证准确率 `> 0.98` | Random Batch | 开启 $N$ 与 WGAN-GP | 10,000 步线性升至 $\alpha_{\max}$ | 在保住解码通道的前提下把残差压至不可见 |

由于前三阶段目标单纯，`TrustMark-B` 通常只需约 800 步即可走完 Stage 0 到 Stage 2。随后的 Stage 3 在 10,000 步内将 $\alpha$ 线性拉升至上限，`TrustMark-B` 取 `20`，`TrustMark-Q` 取 `27.5`，在不击穿通信信道的前提下逐步把可见纹理压缩进人眼盲区。

## 任意分辨率缩放与可逆重水印

### 残差分辨率缩放

面对一张 $3840\times2160$ 的 4K 原图，如果先缩放到 $256^2$ 过网络再直接把带水印小图放大回 4K，原图中高于 $256^2$ 采样率的发丝、织物和细小文字会在下采样时永久损毁。

![TrustMark 任意分辨率残差缩放算法](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-algorithm01-resolution-scaling.webp)

算法 1 给出的残差分辨率缩放（Residual Resolution Scaling）抓住了原图与水印的频率差异：**宿主图像富含不可压缩的高频细节，而水印本身是叠加在图像上的平滑低幅调制残差**。因此无需重建高分辨率原图，只需将原图 $\mathbf x$ 下采样为 $\bar{\mathbf x}=\operatorname{Resize}(\mathbf x,256,256)$，在低分辨率下计算嵌入或移除残差：

$$
\mathbf r_{\mathrm{enc}} = E(\bar{\mathbf x},\mathbf w)-\bar{\mathbf x}, \qquad \mathbf r_{\mathrm{rm}} = R(\bar{\mathbf x})-\bar{\mathbf x}.
$$

在源码 [`trustmark.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/trustmark.py#L465-L507) 的 `encode()` 实现中，还会先按 RGB 通道减去残差的空间均值以防整图偏色，随后仅把残差双线性插值回原始画幅 $\mathbf r_{H,W}=\operatorname{Resize}(\mathbf r,H,W)$，乘上强度旋钮 $\lambda\in[0.75,1.50]$ 后加回未经降质的原图：

$$
\mathbf y = \operatorname{clamp}\left(\mathbf x + \lambda\mathbf r_{H,W},\ -1,\ 1\right).
$$

这一拆解让模型在 512 像素到 8K 画布上都保持恒定的神经网络算力与显存开销。解码时只需将大图缩回 $256\times256$（或按变体缩至 $245^2$、$224^2$）送入提取器，插值放大的残差会在逆向缩放中还原回训练时的空间频率。遇到极端长宽比画布或使用 `P` 变体时，开源库会截取中心合规区域嵌入，再沿边界施加 1% 宽度、上限 50 像素的线性羽化贴回原图，避免波形单向过度拉伸与拼缝。

补充材料图 10 与图 11 验证了这一策略从 $256^2$ 放大到 DIV2K 2K 原尺寸时的表现。整图双线性或双三次放大的 PSNR 会从 40 dB 滑落到 26 dB 左右，而仅插值残差的蓝线在整个跨度上 **PSNR 波动不到 0.1 dB**，比特准确率仅比双三次整图插值低约 1 个百分点；同一特性在移除网络 TrustMark-RM 上同样成立。

![TrustMark 水印在不同目标分辨率下的插值比较](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig10-resolution-scaling-watermarking.webp)

![TrustMark-RM 在不同目标分辨率下的插值比较](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig11-resolution-scaling-removal.webp)

顺带值得留意的是补充材料图 16 揭示的评测口径偏差：把高分辨率带水印图先下采样再测画质，相当于施加了一次低通滤波平滑掉高频残差，同一张 `dwtDctSvd` 图像在 $256^2$ 下测出的 PSNR 比原尺寸虚高了 **4.7 dB**。画质评测必须在最终输出分辨率上直接计算。

![水印图像 PSNR 随评测分辨率变化](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig16-psnr-resolution-dependence.webp)

推理期系数 $\lambda$ 的连续调节曲线见补充材料图 15：在不重训模型的前提下，在 $[0.75,1.50]$ 区间线性调节残差幅值，即可按单图需求平滑交换 PSNR 与解码准确率。

![TrustMark 运行时残差系数对 PSNR 与 bit accuracy 的影响](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig15-inference-strength.webp)

### TrustMark-RM 与多轮重写

数字资产经摄影师、修图师、代理商流转到平台时，往往需要逐环节写入新的溯源标识。如果直接在带水印图像上反复调用 $E$ 覆盖写入，历次残差会层层叠加，拖垮画质。

论文基于图像恢复网络 [KBNet](https://arxiv.org/abs/2303.02881) 训练了专用移除器 **TrustMark-RM**，记为 $R$。训练时冻结预训练的 $E$ 与 $X$，为每张宿主图随机采样 $n=3$ 个不同水印向量生成 $\mathbf y_i=E(\mathbf x,\mathbf w_i)$，促使 $R$ 学习该编码器族的共性残差统计而非过拟合单一载荷。联合目标由三项组成：

$$
\mathcal L_{\mathrm{MSE}}^R = \left\|R(\mathbf y)-\mathbf x\right\|_2^2, \qquad \mathcal L_{\mathrm{GAN+GP}}^R, \qquad \mathcal L_X^R = \left\|X(R(\mathbf y))-X(\mathbf x)\right\|_2^2.
$$

像素项与对抗项负责还原画质，提取器响应对齐项 $\mathcal L_X^R$ 则要求净化图在冻结提取器上的输出 logits 贴近无水印原图 $X(\mathbf x)$，而不是强行翻转比特，避免引入反向伪影。借此，多轮流转按“先擦除、再编码”迭代：

$$
\mathbf y^{(k+1)} = E\left(R(\mathbf y^{(k)}),\ \mathbf w_{k+1}\right).
$$

由于嵌入包含非线性激活与截断，$R$ 学到的是条件期望意义下的近似逆映射，每轮仍会残留细微恢复偏差。在能访问无水印母版的集中式媒资系统里，仍应优先从母版派生新副本；只有下游拿不到母版时，才启用移除再写入链路。

## 实验结果、消融与边界

### 主基准与独立噪声协议

模型使用 MIRFlickr-1M 的 10 万张图像训练、1,000 张验证。单张 RTX 3090 训练 TrustMark 150 个 epoch 约 48 小时，推理平均编码耗时 125 ms、解码 25 ms；基于 KBNet 的 TrustMark-RM 在 A100 上训练 100 个 epoch 约需两周。测试覆盖 CLIC、DIV2K 与 MetFace 三个基准，其中 DIV2K 包含 800 张训练图和 100 张验证图，代表 2K 高频复杂场景。

![TrustMark 与五个 baseline 的主结果](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-table01-main-benchmarks.webp)

表 1 在原始高分辨率下统一为各固定尺寸深度学习基线套用残差缩放，对比 100 bits 载荷下的画质与鲁棒性。传统频域方法 `dwtDctSvd` 与 `SSL Watermarking` 在 CLIC 和 DIV2K 上虽有 38.02 到 42.74 dB 的高 PSNR，但遇上复合扰动后比特准确率分别跌至 `0.51`～`0.52` 和 `0.57`～`0.70`。潜空间方案 `RoSteALS` 保住了 `0.93`～`0.94` 的含噪准确率，PSNR 却落到 27.95 到 33.77 dB。`StegaStamp`（35.87～39.35 dB，含噪 `0.70`～`0.72`）与 `RivaGAN`（约 41.0 dB，含噪 `0.78`～`0.82`）同样难以两全。

相比之下，**`TrustMark-B` 在三个数据集上均拿到了全表最高的 `0.97` 含噪比特准确率**，同时保持高画质：CLIC 达到 41.53 dB，DIV2K 为 40.20 dB，MetFace 为 43.87 dB，SSIM 均 $\ge 0.99$。偏重画质的 `TrustMark-Q` 仅让渡 1% 到 2% 含噪准确率至 `0.95`～`0.96`，就把三组 PSNR 推高到 43.26 dB、42.39 dB 与 45.34 dB。

![TrustMark 与 baseline 的定性水印和残差比较](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig02-qualitative-comparison.webp)

图 2 的 20 倍放大残差给出了空域解释：`RoSteALS` 和 `StegaStamp` 在平坦背景与轮廓处留出低频色块和光晕，而 TrustMark 将残差紧贴在前景边缘纹理上，平坦区扰动极弱。

为排除表 1 噪声协议与训练可微噪声同源的偏差，表 2 切换到 `RoSteALS` 使用的 ImageNet-C 独立噪声协议，并在 $256^2$ 原生分辨率下关闭残差缩放进行同条件对比（$\alpha_{\max}=15$）：

![TrustMark 在 ImageNet-C 噪声配置下的对比](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-table02-imagenet-c.webp)

在外部协议下，TrustMark 仍取得 **38.87 dB PSNR 与 `0.95` 含噪准确率**，领先 `RoSteALS` 的 32.68 dB / `0.94` 和 `StegaStamp` 的 31.26 dB / `0.88`。

### 压力测试与多轮移除评估

![TrustMark payload 长度、噪声强度和对抗攻击三面板](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig04-payload-noise-adversarial.webp)

图 4 测出了容量、噪声档位与白盒攻击的三条边界。左图显示载荷从 32 bits 增至 200 bits 时，PSNR 从约 44.5 dB 回落约 7.5 dB，含噪准确率下降约 11%，这也解释了为何默认载荷锚定在 100 bits。中图显示无噪声训练能拿到 53.2 dB PSNR 但一碰退化就崩溃；切到 High 档噪声后牺牲约 13 dB 画质、稳在 40.2 dB，换来高强度扰动下仅约 3% 的准确率衰减。右图测试了持完整提取器权重、步长 $\epsilon=8/255$ 的 I-FGSM 白盒迭代擦除：无噪模型在 50 步内全部失效，而 High 档噪声训练的 TrustMark 有 **32% 的样本需要超过 3,000 次梯度迭代**才跌破阈值。

![TrustMark 对十五类单独扰动的恢复率](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig05-individual-perturbations.webp)

图 5 拆解了 15 类单项扰动。除高斯噪声与方框模糊略低于牺牲逾 12 dB 画质的 `RoSteALS` 外，`TrustMark-Q` 在其余几何与色彩变换上均居首位，没有出现 `dwtDctSvd` 遭遇 RGB 通道偏移即跌至 `0.50` 这类单点失守。工业验收时同样需要按目标平台的实际转码链路做分项回放，不能只看平均准确率。

![TrustMark-RM 水印移除结果](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-table03-removal.webp)

表 3 在 DIV2K 针对 `TrustMark-B` 编码图对比了水印擦除表现。I-FGSM 虽将准确率压到 `0.629`，却把画质毁至 23.48 dB PSNR 与 `0.613` SSIM。相比之下，**TrustMark-RM 将准确率压低至 `0.553`，同时保持了 48.48 dB PSNR 与 `0.997` SSIM**。残余的 `0.053` 偏差逼近 `0.50` 完全擦除极限，源于高分辨率残差插值留下的极微弱低频统计痕迹。

![有无 TrustMark-RM 时多轮重水印曲线](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig03-rewatermarking-curves.webp)

![TrustMark 一次、五次和十次重水印示例](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig07-rewatermarking-example.webp)

图 3 与图 7 记录了连续 20 轮写入不同随机载荷的累积效应。无论是否经过移除，最新一轮水印都能以接近 `1.0` 的准确率读出。但直接覆写的绿线会让 PSNR 在 20 轮内从 43 dB 跌破 32 dB；每轮先经 TrustMark-RM 清除旧残差的红线，在 5 到 10 轮流转内将画质衰减斜率压平了一半以上，第 10 轮重水印图在肉眼下仍保持干净。

### 消融、激活分析与纹理局限

![TrustMark 架构与损失消融](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-table04-ablation.webp)

表 4 在 DIV2K、$\alpha_{\max}=20$ 下拆解了各组件与提取器骨干的贡献。关闭 WGAN-GP、FFL 与 $E_{\mathrm{post}}$ 时，基线为 36.30 dB 与 `0.955`。单独开启三者分别把 PSNR 拉升至 36.99 dB、38.16 dB 和 37.91 dB。**三者同时开启时，PSNR 跃升 4.0 dB 达到 40.30 dB，含噪准确率也同步升至 `0.977`**——抑制模糊和周期伪影反而让提取器更容易分离有效信号。

提取端方面，无残差连接的普通 CNN 训练发散，VGG16 停在 35.69 dB / `0.934`，ResNet18 为 38.58 dB / `0.956`，ResNet50 的 40.30 dB / `0.977` 与更重的 ResNet101（40.35 dB / `0.976`）基本持平。

![TrustMark 训练损失权重对 PSNR 与恢复率的影响](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig06-quality-robustness-tradeoff.webp)

图 6 扫描了 $\alpha_{\max}\in(0,30)$ 的连续权衡曲线：PSNR 提升超过 8 dB 的区间内，含噪准确率回落不足 5%，`B` 与 `Q` 正是曲线上的两个代表锚点。

打开中间特征，补充材料图 12 展示了 $E_{\mathrm{pre}}$ 提取物体轮廓与全局低幅载波、再经 $E_{\mathrm{post}}$ 调制成自适应残差的过程；图 13 在纯色块、棋盘格和条纹等合成控制图上均拿到 100% 无噪恢复，证实模型依赖的是底层空频调制规律，而非自然图像语义特征。

![TrustMark 嵌入器预处理与后处理激活图](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig12-activation-maps.webp)

![TrustMark 在纯色、几何纹理和条纹控制图上的结果](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-supp-fig13-control-images.webp)

图 8 展示了方法的典型退化场景：在浓密毛发、繁茂植被或密集细线等高频杂波图像上，宿主图自身剧烈的高频能量与水印争夺同一频段，构成强背景噪声，迫使编码器抬高残差并造成局部提取准确率下滑。

![TrustMark 在密集纹理和杂乱图像上的局限](/images/blog/trustmark-universal-watermarking-arbitrary-resolution/trustmark-fig08-limitations-clutter.webp)

## 开源实现与工程部署边界

相比 arXiv v1 论文，官方仓库 [`adobe/trustmark`](https://github.com/adobe/trustmark/tree/0ed40cbe8188f664fd9cbbeacd969807de27440a)（commit `0ed40cbe`）补齐了多变体模型、BCH 数据层、长宽比保护和跨语言运行时。推理调用链如下：

```text
TrustMark(...)
  -> DataLayer(secret_len=100, encoding_type=...)
  -> check_and_download(): 按需拉取 YAML/ckpt 并校验 MD5 摘要
  -> encode(): 业务载荷 -> 100-bit BCH 数据包 -> U-Net 编码 -> 通道零均值校正与残差缩放 -> 边缘羽化贴回 PIL
  -> decode(): 区域裁剪/可选旋转或 bbox 定位 -> ResNet 解码 logits -> BCH 纠错 -> 还原业务载荷
  -> remove_watermark(): KBNet 预测反向残差 -> 残差缩放 -> 贴回 PIL
```

在代码组织上，[`trustmark.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/trustmark.py#L73-L527) 封装了完整编解码接口与 [`check_and_download()`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/trustmark.py#L28-L67) 权重下载校验。[`encode()`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/trustmark.py#L465-L507) 实现了按通道零均值校正、`WM_MERGE` 插值放大、`WM_STRENGTH` 调节及 1% 边缘羽化贴回。[`model.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/model.py#L31-L133) 中的 `TrustMark_Arch` 基于 PyTorch Lightning 管理四阶段课程与双优化器。生产加载时调用 `load_model(..., part='encoder')`，会把解码器、判别器、损失函数与噪声层替换为 `Identity`，直接从联合 `.ckpt` 中剥离出轻量推理子图。

开源库在 `B`、`Q` 之外新增了紧凑版 `C` 与高感知版 `P`，四个变体权重互不兼容，解码必须指定同一模型族：

| 模型变体 | 论文 v1 覆盖 | 典型 PSNR | 架构与预处理特性 |
| --- | :---: | :---: | --- |
| **B** Balanced | 是 | ~41 dB | ResNet50 解码器，输入 $245^2$，$\alpha_{\max}=20$，偏重抗噪鲁棒性 |
| **Q** Quality | 是 | ~43 dB | ResNet50 解码器，输入 $245^2$，$\alpha_{\max}=27.5$，开源仓库默认变体 |
| **C** Compact | 否，后续新增 | ~39 dB | ResNet18 轻量解码器，面向低算力与边缘端快速解码 |
| **P** Perceptual | 否，后续新增 | ~48 dB | 解码器输入 $224^2$，强化感知损失，强制中心方形裁剪且默认强度乘 $1.25$ |

数据打包层 [`datalayer.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/python/trustmark/datalayer.py#L14-L100) 将底层 100 bits 划分为 4 bits 版本模式头（2 位保留、2 位 Schema 标识）和 96 bits 数据校验区，解码端读出头部即可自动匹配 BCH 档位：

| BCH Schema | 有效业务比特数 | 7-bit ASCII 字符数 | BCH 校验比特数 | 最大可纠翻转位 $t$ | 版本头取值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BCH_SUPER` | 40 bits | 5 字符 | 56 bits | 8 bits | `0` |
| `BCH_5` 默认 | 61 bits | 8 字符 | 35 bits | 5 bits | `1` |
| `BCH_4` | 68 bits | 9 字符 | 28 bits | 4 bits | `2` |
| `BCH_3` | 75 bits | 10 字符 | 21 bits | 3 bits | `3` |

源码文本模式使用 `ord(t) & 127` 按 7-bit ASCII 截断打包，生产中应统一用二进制模式写入随机非透明 ID，不要直接写入 UTF-8 文本或用户隐私字段。

仓库同时提供 Python、JavaScript 与 Rust 三套运行时，并通过 [`c2pa_watermark_example.py`](https://github.com/adobe/trustmark/blob/0ed40cbe8188f664fd9cbbeacd969807de27440a/c2pa/c2pa_watermark_example.py) 演示与 C2PA 凭证的衔接：

| 能力维度 | Python 参考实现 | JavaScript `onnxruntime-web` | Rust Crate `ort` |
| --- | --- | --- | --- |
| 水印写入 | 完整支持，含文本/二进制与区域羽化 | 不支持 | 支持二进制子集 |
| 水印提取 | 完整支持，含旋转重试与 bbox 定位 | 支持 WebGPU / WASM | 支持 |
| 水印移除 | 完整支持 KBNet | 不支持 | 不支持 |
| 模型格式与依赖 | PyTorch `.ckpt`，运行时按需下载 | ONNX | ONNX |

跨语言部署“服务端写入、浏览器端提取”时，需用黄金测试图对齐三端的 Resize 插值核、RGB 通道顺序、`P` 变体 $224^2$ 中心裁剪及 BCH 比特序。接入 C2PA 后的完整信任链条为：

```text
图像像素 -> TrustMark 解码器 -> 61-bit 随机标识符 -> 检索可信 Manifest 仓库 -> 验证密码学签名与证书链 -> 确认溯源声明
```

把 TrustMark 真正接入生产溯源管线，还需要守住几条工程与安全边界。首先是供应链与色彩契约：镜像构建期预先固化权重并校验 SHA-256，避免线上请求触发 `urlretrieve` 阻塞。写入前统一处理 EXIF 旋转以及 CMYK、16-bit、RGBA 到 8-bit sRGB 的转换，并在最终 JPEG 或 WebP 字节流上做一次回读校验，确认 BCH 纠错余量未被击穿。

其次是防 Oracle 擦除与假阳性控制。公开查询接口只返回验证结果与绑定 Manifest 摘要，不暴露逐比特原始 Sigmoid 概率，防止黑盒梯度擦除。同时遍历多模型变体、多角度或多裁剪框会抬高无水印图的假阳性概率，需配合 logits 置信度阈值与内容哈希过滤。

隐私与能力边界同样明确。像素里只存无意义的随机 ID，用户申请删除或撤权时只需注销服务端映射，不必依赖有损的 TrustMark-RM 召回全网历史图。在算法本身上，内部 $256^2$ 网格面对极端长宽比或局部拼贴仍需外围裁剪检测；迁移到医学影像、线稿动漫、UI 截图或广色域 HDR 资产前需要独立标定；若图像经过扩散模型图生图重绘或 VAE 重编码，这类像素级后处理残差仍会被大幅洗掉。

在工程体系里，TrustMark 并不试图靠像素水印独立完成密码学防伪，而是把自身限定为 C2PA 凭证的耐久软绑定检索键，再借残差缩放和 BCH 纠错把 $256^2$ 模型稳定接到 4K 生产流转链路里。

## 参考资料

- [TrustMark arXiv abstract, v1](https://arxiv.org/abs/2311.18297v1)
- [TrustMark arXiv PDF, v1](https://arxiv.org/pdf/2311.18297v1)
- [TrustMark arXiv TeX source, v1](https://arxiv.org/e-print/2311.18297v1)
- [TrustMark ICCV 2025 paper page](https://openaccess.thecvf.com/content/ICCV2025/html/Bui_TrustMark_Robust_Watermarking_and_Watermark_Removal_for_Arbitrary_Resolution_Images_ICCV_2025_paper.html)
- [adobe/trustmark official repository](https://github.com/adobe/trustmark)
- [Pinned source commit `0ed40cbe`](https://github.com/adobe/trustmark/tree/0ed40cbe8188f664fd9cbbeacd969807de27440a)
- [TrustMark on PyPI](https://pypi.org/project/trustmark/)
- [C2PA specification and ecosystem](https://c2pa.org/)
- [HiDDeN: Hiding Data With Deep Networks](https://arxiv.org/abs/1807.09937)
- [StegaStamp: Invisible Hyperlinks in Physical Photographs](https://arxiv.org/abs/1904.05343)
- [RoSteALS: Robust Steganography using Autoencoder Latent Space](https://arxiv.org/abs/2304.03400)
- [Focal Frequency Loss for Image Reconstruction and Synthesis](https://arxiv.org/abs/2012.12821)
- [KBNet: Kernel Basis Network for Image Restoration](https://arxiv.org/abs/2303.02881)
