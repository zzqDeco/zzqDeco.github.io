---
title: "神经网络损失景观中的坏局部极小值：从 Backpropagation 到过参数化理论"
description: "梳理 BP、深度线性网络、宽网络、NTK 与过参数化视角下坏局部极小值问题的理论脉络"
pubDate: "2026-06-10T12:46:13+08:00"
updatedDate: "2026-06-10T12:46:13+08:00"
tags:
  - "Deep Reading"
  - "Deep Learning"
  - "Optimization"
  - "Loss Landscape"
  - "Theory"
draft: false
---

在经典数值优化的经验里，目标函数一旦失去凸性，一阶局部梯度算法就容易跌进次优的局部极小值。现代深度学习却给出了相反的日常现象：参数量高达数亿甚至数千亿、由多层矩阵连乘与非线性激活嵌套而成的神经网络，单靠反向传播（Backpropagation, BP）和随机梯度下降（SGD），就能稳定地把训练损失压到接近零。

“目标函数高度非凸”为什么没有导致“梯度下降必然卡死在次优解”？从 1989 年的早期线性网络分析，到近年的过参数化与神经正切核理论，三十余年的研究逐步把这个问题拆开了。

深度本身并不制造坏局部极小值，真正筑起局部陷阱的是欠参数化宽度与非线性截断的耦合；而在高维空间里，高损失驻点绝大多数是可逃离的鞍点，宽网络、残差跳连与合适的初始化又进一步打通了下降通道，压缩了次优盆地的体积。本文按时间与机制两条线索，梳理这套损失景观理论的推导脉络与适用边界。

## 反向传播与临界点的二阶分类

给定训练集 $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{n}$，记输入矩阵为 $X\in\mathbb{R}^{d_0\times n}$、标签矩阵为 $Y\in\mathbb{R}^{d_L\times n}$。在样本级凸损失 $\ell(\cdot,\cdot)$ 下，经验风险写作：

$$
L(\theta)=\frac{1}{n}\sum_{i=1}^{n}\ell(f_{\theta}(x_i),y_i),
$$

其中 $L$ 层前馈网络由参数 $\theta=\{W_\ell,b_\ell\}_{\ell=1}^L$ 组成：

$$
f_\theta(x)=W_L\sigma(W_{L-1}\sigma(\cdots\sigma(W_1x+b_1)\cdots)+b_{L-1})+b_L.
$$

即便外部损失 $\ell(\hat y, y)$ 关于预测值 $\hat y$ 严格凸，参数 $\theta$ 仍要经过多层矩阵乘法与非线性激活 $\sigma$ 复合，经验风险 $L(\theta)$ 在参数空间 $\mathbb{R}^D$ 中依然高度非凸。

早期文献常把三个概念混在一起说，分析前需要先分开。反向传播本身只是一种利用链式法则计算精确一阶梯度 $\nabla_\theta L(\theta)$ 的算法。前向算出每层激活 $a^\ell = \sigma(W_\ell a^{\ell-1} + b_\ell)$，反向回传误差信号 $\delta^\ell = (W_{\ell+1})^\top \delta^{\ell+1} \odot \sigma'(z^\ell)$，最后给出权重梯度 $\frac{\partial L}{\partial W_\ell} = \delta^\ell(a^{\ell-1})^\top$。正如 [Baldi & Sadowski 2016][baldi-sadowski-2016] 所讨论的，BP 只提供深层信用分配所需的逆向信息通道，并不决定参数怎么走。

真正决定参数轨迹的是基于梯度的优化动力学，包括离散梯度下降 $\theta_{t+1}=\theta_t-\eta\nabla_\theta L(\theta_t)$、连续时间梯度流 $\frac{d\theta_t}{dt}=-\nabla_\theta L(\theta_t)$，以及带小批量采样噪声的 SGD。因此，[Gori & Tesi 1992][gori-tesi-1992]、[Yu 1992][yu-1992] 和 [Yu & Chen 1995][yu-chen-1995] 等 90 年代论文追问“BP 学习是否会陷入局部极小值”，实质上是在问：由 BP 提供梯度的一阶局部搜索，会不会被高于全局最小值的局部盆地永久困住。

设 $L(\theta)$ 二阶连续可微，在任意点 $\theta^\star$ 附近做二阶泰勒展开：

$$
L(\theta^\star + \Delta\theta)
= L(\theta^\star)
+ \nabla L(\theta^\star)^\top \Delta\theta
+ \frac{1}{2}\Delta\theta^\top \nabla^2 L(\theta^\star)\Delta\theta
+ O(\|\Delta\theta\|_2^3).
$$

梯度为零的点称为临界点或驻点。在临界点处，局部几何由海森矩阵 $H(\theta^\star) = \nabla^2 L(\theta^\star) \in \mathbb{R}^{D\times D}$ 的特征值谱决定：

| 临界点类型 | 一阶与二阶条件 | 一阶优化后果 |
| --- | --- | --- |
| 全局极小值 | $\nabla L(\theta^\star)=0$，且 $\forall \theta,\ L(\theta^\star) \le L(\theta)$ | 处于最低能级 $L_{\min}$；过参数化下常连成连续流形 |
| 坏局部极小值 | 存在邻域内 $L(\theta^\star)\le L(\theta)$，且 $L(\theta^\star) > L_{\min}$ | 局部四周上坡，无噪梯度下降落入即无法逃离 |
| 严格鞍点 | $\nabla L(\theta^\star)=0$，且 $\lambda_{\min}(H) < 0$ | 沿负特征向量二阶严格下降，随机初始化或加噪 GD 可逃离 |
| 退化鞍点 | $\nabla L(\theta^\star)=0,\ \lambda_{\min}(H) = 0$，但高阶项可下降 | 二阶曲率退化为零，会拖出漫长的训练平台期 |
| 局部极大值 | $\nabla L(\theta^\star)=0$，且 $\lambda_{\max}(H) \le 0$ | 四周下坡，正向梯度下降会排斥该点 |

理论论文中常说的“**没有坏局部极小值**”，严格含义是所有局部极小值都等于全局最小值：

$$
\forall \theta^\star \in \{\theta : \theta \text{ is a local minimum of } L\},\qquad L(\theta^\star) = \inf_{\theta} L(\theta).
$$

这个性质远弱于凸性。一个高度非凸、充满弯曲山谷和分离盆地的函数，照样可以满足每个盆地底部都在同一全局高度。同时，没有坏局部极小值也不代表训练轻松——退化鞍点的平坦高原、病态条件数与梯度消失依然会让一阶优化停滞数万步。

## 早期争论：饱和陷阱与满秩条件

20 世纪 90 年代初围绕 BP 误差曲面的讨论，同时拉开了两条路线：一边构造确有局部陷阱的反例，一边寻找保证无坏极小值的宽度条件。

### 欠参数化与激活饱和陷阱

[Gori & Tesi 1992][gori-tesi-1992] 通过构造两层 Sigmoid 和 $\tanh$ 网络的反例，说明多层感知机的误差曲面并非天然没有陷阱。

症结在于非线性激活的导数衰减与有限宽度的叠加。反向传播时，梯度必须乘上激活导数 $\sigma'(z)$。当隐藏层宽度不足、训练集又包含几何冲突的样本簇时，一部分样本会把隐层神经元推入深度饱和区（$|z| \gg 1,\ \sigma'(z) \approx 0$），切断它们对底层权重的梯度拉力；剩余未饱和样本的梯度又恰好在当前次优参数处相互抵消，满足 $\sum_{i\in\text{active}} \nabla\ell_i = 0$。此时总误差远未归零，但微小扰动既唤不醒饱和神经元，又会抬高活跃样本的损失，于是在非零损失处形成封闭的局部极小值。

### 隐藏层满秩与零误差驻点

同一时期，[Yu 1992][yu-1992] 与 [Yu & Chen 1995][yu-chen-1995]（技术细节由 [1996 年勘误][yu-chen-correction] 补全）转向了正面条件。对于包含 $P$ 个互不重合输入样本的两层网络，他们证明：**只要隐藏层有 $P-1$ 个非线性神经元，连同偏置共提供 $P$ 个自由度，误差曲面上的每个局部极小值都是零误差全局极小值**。

写成矩阵形式，证明的代数结构并不复杂。记隐层在全部 $P$ 个样本上的激活输出矩阵为 $H(W_1) \in \mathbb{R}^{P\times P}$，网络输出为 $\hat Y = W_2 H(W_1)$。对输出权重 $W_2$ 求偏导，驻点满足：

$$
\frac{\partial L}{\partial W_2} = (\hat Y - Y) H(W_1)^\top = 0.
$$

当隐层宽度达到样本数 $P$ 时，Sigmoid 这类实解析激活作用在互异样本上生成的矩阵 $H(W_1)$ 在几乎所有 $W_1$ 处都满秩可逆。上式两边右乘 $(H(W_1)^\top)^{-1}$，立刻迫使残差 $\hat Y - Y = 0$。这已经触及了后来过参数化理论的核心直觉：宽度跨过样本数决定的秩门槛后，满秩特征空间会把次优局部盆地抹平。

## 深度线性网络：深度与鞍点平台

为了分清“网络变深”和“非线性激活”各自在损失景观里扮演什么角色，研究者先剥离了非线性，专门解剖多层矩阵连乘构成的深度线性网络：

$$
f_\theta(x)=W_LW_{L-1}\cdots W_1x, \qquad L(W_1,\dots,W_L) = \frac{1}{2n}\|W_L W_{L-1}\cdots W_1 X - Y\|_F^2.
$$

### 深度不制造坏局部极小值

在函数空间里，深度线性网络只表达一个线性变换 $W_{\text{prod}} = W_L \cdots W_1$。但在参数空间里，经验风险是高达 $2L$ 次的非凸多项式，还带有无穷多连续重缩放对称流形。对任意可逆矩阵 $G_\ell$，做变换 $W_{\ell+1} \mapsto W_{\ell+1}G_\ell^{-1}$ 和 $W_\ell \mapsto G_\ell W_\ell$ 完全不改变网络输出。

最早的完整解析来自 [Baldi & Hornik 1989][baldi-hornik-1989]。他们研究隐层宽度 $r < d_0$ 的两层线性自编码器，证明误差曲面只有一组全局极小值，对应输入协方差矩阵 $\Sigma_{XX}$ 的前 $r$ 个主成分张成的 PCA 子空间；其余所有对应次要特征向量的临界点无一例外都是严格鞍点，沿未入选的更大特征值方向做微小扰动即可严格降损。

2016 至 2018 年，[Kawaguchi 2016][kawaguchi-2016]、[Lu & Kawaguchi 2017][lu-kawaguchi-2017] 与 [Yun, Sra & Jadbabaie 2018][yun-2017] 把这一结论推广到任意深度 $L$ 与任意各层宽度 $\{d_0, d_1, \dots, d_L\}$。在平方损失与数据协方差满秩（$\Sigma_{XX} \succ 0$）条件下，连同 [Haeffele & Vidal 2015][haeffele-vidal-2015] 从正齐次分解角度得到的结果，可以确认两件事：无论层数多深、中间有没有窄瓶颈层，任何局部极小值对应的连乘矩阵 $W_L^\star \cdots W_1^\star$ 必然达到秩约束 $r_{\max} = \min_\ell d_\ell$ 下的全局最小损失（由 Eckart-Young-Mirsky 定理唯一确定）；其余所有高于全局最小值的临界点都是鞍点，原因要么是连乘矩阵秩亏，要么是对齐了次优奇异向量，利用双线性结构总能在核空间里找到局部下降方向。

不过，当深度达到 $L \ge 3$ 时会出现新麻烦。两层线性网络的所有鞍点都是二阶严格鞍点；但在 $L \ge 3$ 的深层网络里，一旦连续多层权重同时秩亏——比如在原点 $W_1 = \dots = W_L = 0$ 处——一阶梯度和二阶海森矩阵全为零，直到第 $L$ 阶导数才非零，这就产生了海森半正定但高阶可下降的**退化鞍点**。深度本身的代数效应可以浓缩为一行对照：

$$
\text{Depth alone} \implies \text{Algebraic Non-convexity \& Degenerate Saddles}, \qquad \text{Depth alone} \centernot\implies \text{Bad Local Minima}.
$$

### 高阶退化鞍点与逃逸时间

既然深度线性网络不存在坏局部极小值，为什么没加归一化和残差的极深网络依然很难训动？[Saxe, McClelland & Ganguli 2013][saxe-2013] 通过精确求解连续时间梯度流给出了动力学解释。

在输入白化（$\frac{1}{n}XX^\top = I$）且各层初始奇异向量对齐的设定下，设输入输出交叉协方差 $\Sigma_{YX} = \frac{1}{n}YX^\top$ 的第 $\alpha$ 个奇异值为 $s_\alpha$，连乘矩阵对应模态的有效奇异值为 $u_\alpha(t)$。各模态演化彼此解耦，各自服从同一非线性常微分方程：

$$
\tau \frac{d u_\alpha}{dt} = L \, u_\alpha^{2 - 2/L}\left(s_\alpha - u_\alpha\right),
$$

其中 $\tau$ 与学习率成反比。右侧因子 $u_\alpha^{2 - 2/L}$ 直接暴露了深度的动力学代价。当 $L=1$ 时，方程退化为线性衰减，误差按 $\exp(-t/\tau)$ 迅速下降，没有平台期。当 $L=2$ 时，方程变成逻辑斯蒂增长，从微小初始值 $u_\alpha(0) = \epsilon \ll s_\alpha$ 逃离零鞍点只需对数级时间 $O\big(\frac{1}{s_\alpha}\ln(s_\alpha/\epsilon)\big)$。

当 $L \ge 3$ 时，零点变成了 $L$ 阶退化鞍点。积分可得，从微小随机初始化逃离零点附近平坦高原的潜伏时间会涨到幂律发散级：

$$
T_{\text{escape}}(L) \propto \frac{1}{s_\alpha \, \epsilon^{1 - 2/L}}.
$$

**静态景观里没有坏局部极小值，只保证时间趋于无穷时不会卡死**。在有限步数内，深层连乘在零点附近拉出的退化鞍点高原，才是拖慢训练的主因。这也解释了为什么正交初始化和残差连接对极深网络如此关键——前者能把初始有效奇异值 $u_\alpha(0)$ 稳在 $1$ 附近，直接避开零鞍点。

## 高维鞍点、残差平滑与模态连通

回到一般高维非凸曲面与真实非线性网络，随机矩阵理论、统计物理模型与高维拓扑探测共同补全了几何图景。

### 高维空间中的鞍点分层

低维玩具函数里，局部极小值和鞍点似乎旗鼓相当。但 [Dauphin et al. 2014][dauphin-2014] 与 [Choromanska et al. 2015][choromanska-2015] 借助高维高斯随机场和球面 $p$-自旋玻璃模型指出，维度 $D$ 足够大时，临界点会按损失高度剧烈分层。

设临界点 $\theta^\star$ 的海森矩阵负特征值占比为指标 $\alpha \in [0, 1]$。只有当全部 $D$ 个特征值非负、即 $\alpha = 0$ 时才是局部极小值；只要 $\alpha > 0$，就是带 $\alpha D$ 个下降维度的鞍点。按随机矩阵理论中的 Wigner 半圆律，大型对称随机矩阵的谱密度落在 $[-2\sqrt{D}\sigma, 2\sqrt{D}\sigma]$ 上，而谱分布的中心与损失高度 $L(\theta^\star)$ 负相关。

当临界点处于高损失区域时，谱中心靠近零点甚至偏负。此时要求全部 $D$ 个特征值同时落在正半轴，属于极小概率的大偏差事件，其概率随维度呈指数衰减：

$$
\Pr\big(\lambda_{\min}(H(\theta^\star)) \ge 0 \ \big|\ L(\theta^\star) > L_{\min} + \Delta\big) \sim \exp\left(-c(\Delta) D^2\right).
$$

只有当损失降到紧贴全局最小值的狭窄低能带以内，特征值谱才会整体右移到正半轴，临界点才真正变成局部极小值。

配合非凸优化的动力学结果，一阶方法面对严格鞍点并不被动。[Lee et al. 2016][lee-2016] 用动力系统中的稳定流形定理证明，会收敛到任意严格鞍点的初始点集在 $\mathbb{R}^D$ 中勒贝格测度为零，随机初始化的梯度下降几乎必然绕开严格鞍点。[Jin et al. 2017][jin-2017] 进一步证明，梯度停滞时注入微小各向同性噪声，就能在 $O(\operatorname{polylog}(D)/\epsilon^2)$ 步内逃离所有严格鞍点。

### 滤波器归一化与连通山谷

高维低能带里的众多极小值，究竟是彼此隔绝的孤岛，还是连成一片的山谷？几项实证工作陆续改写了早期的孤岛想象。

[Goodfellow, Vinyals & Saxe 2015][goodfellow-2015] 沿着初始点 $\theta_0$ 到 SGD 收敛解 $\theta^\star$ 的直线段 $\theta(\alpha) = (1-\alpha)\theta_0 + \alpha\theta^\star$ 扫描损失，发现沿途单调下降，并未翻越明显能量壁垒。[Li et al. 2018][li-2018] 进一步指出，直接用随机高斯方向画二维切片会被各层权重尺度扭曲。改用按卷积核范数归一化的方向 $d_{i,j} \leftarrow \frac{d_{i,j}}{\|d_{i,j}\|_F}\|w_{i,j}\|_F$ 后，无残差的 VGG-56 景观确实布满破碎沟壑，而加上残差跳跃连接的 ResNet-56 切片则化作平滑宽阔的大碗。

更直接的拓扑证据来自**模态连通性**（Mode Connectivity）。取两个由不同随机种子独立训出的极小值 $\theta_1$ 和 $\theta_2$，它们之间的直线中点损失往往很高；但 [Garipov et al. 2018][garipov-2018] 与 [Draxler et al. 2018][draxler-2018] 独立发现，只要放宽成带单个控制点 $\theta_c$ 的二次贝塞尔曲线：

$$
\phi_{\theta_c}(t) = (1-t)^2 \theta_1 + 2t(1-t)\theta_c + t^2 \theta_2, \qquad t\in[0,1],
$$

最小化路径积分损失 $\int_0^1 L(\phi_{\theta_c}(t))\,dt$ 找出的拐点，几乎总能在 $\theta_1$ 与 $\theta_2$ 之间架起一条全程低训练损失、低测试错误率的平坦通道。过参数化网络里的所谓“多个局部极小值”，在几何上其实连成了一张高维连通的低损耗山谷流形。

## 非线性网络的正面消解机制

引入 ReLU 或 Sigmoid 后，深度线性网络依赖的矩阵结合律失效了。为了在含非线性的网络中证明无坏极小值或全局收敛，理论研究发展出三条不同的结构路线。

### 宽金字塔层的满秩通道

第一条路线延续了 Yu & Chen 的满秩思路。[Nguyen & Hein 2017][nguyen-hein-2017] 研究实解析严格递增激活与凸可微损失下的 $L$ 层全连接网络。设网络中某一隐层宽度满足 $d_k \ge n$，且其后各层呈非递增的金字塔结构 $d_{k+1} \ge d_{k+2} \ge \dots \ge d_L$。只要临界点处第 $k$ 层激活矩阵 $F_k \in \mathbb{R}^{n\times d_k}$ 行满秩，且所有后续权重矩阵 $W_\ell$ 都满秩，该临界点就必然是全局极小值。

违反满秩条件的参数集合测度为零，所以宽金字塔网络几乎所有局部极小值都全局最优。几何机理在于，宽层满秩让样本特征张成了整个 $\mathbb{R}^n$ 空间，后续非递增满秩层又不丢回传维度，只要残差 $\hat Y - Y \neq 0$，梯度就不可能归零。[Soudry & Carmon 2016][soudry-carmon-2016] 在分段线性网络上的平滑分析，以及 [Lederer 2020][lederer-2020] 对宽深网络经验风险的统一界，也验证了同一满秩消解机制。

### 恒等残差与单跳连神经元

如果不把某层拉宽到超过样本数，改变拓扑连接也能打开逃逸通道。

[Hardt & Ma 2016][hardt-ma-2016] 分析了残差网络的恒等参数化 $h_\ell = (I + W_\ell) h_{\ell-1}$。普通前馈连乘 $\prod_\ell W_\ell$ 在原点 $W_\ell = 0$ 处严重秩亏，形成高阶退化鞍点；残差形式 $\prod_\ell (I + W_\ell)$ 在原点恰恰是满秩的恒等映射 $I$。只要各层残差矩阵满足 $\|W_\ell\|_2 < 1$，连乘映射全程可逆且条件数有界，不仅拆掉了零点附近的鞍点高原，也在参数量超过样本数时能以小权重范数精确拟合有限样本集。

[Liang et al. 2018][liang-2018] 给出了另一类构造性结果：对任意普通神经网络 $g_w(x)$，无论它内部藏了多少局部陷阱，只要额外并联一个直连输出层的指数或多项式跳连神经元：

$$
f_\theta(x) = g_w(x) + a \exp(b^\top x + c) \quad \text{或} \quad g_w(x) + \sum_{j=1}^m a_j (b_j^\top x + c_j)^p,
$$

并配合温和正则项，新目标的每个局部极小值都会变成全局极小值。证明思路靠反证：只要当前点残差非零，利用指数函数族 $\{\exp(b^\top x_i)\}$ 在互异样本上的线性无关性（Vandermonde 行列式非零），总能微调 $(a, b, c)$ 在局部构造出与残差呈负内积的严格下降方向，把原本封闭的次优盆地改造成可逃离的鞍点。

### 神经正切核与全局线性收敛

第三条路线不再静态排查整个参数空间，而是直接追踪极宽网络从初始化 $\theta_0$ 出发的梯度下降轨迹。这一方向的代表工作包括 [Jacot, Gabriel & Hongler 2018][jacot-2018] 提出的**神经正切核**（Neural Tangent Kernel, NTK），以及 [Allen-Zhu, Li & Song 2018/2019][allen-zhu-2018] 和 [Nitta 2018/2022][nitta-2018] 建立的有限宽过参数化收敛理论。

考虑平方损失 $L(\theta) = \frac{1}{2}\|u(\theta) - y\|_2^2$，其中 $u(\theta) = [f_\theta(x_1),\dots,f_\theta(x_n)]^\top \in \mathbb{R}^n$ 为网络预测向量。记预测向量对参数的雅可比矩阵为 $J(\theta) = \nabla_\theta u(\theta) \in \mathbb{R}^{n\times D}$。在连续梯度流 $\frac{d\theta_t}{dt} = -J(\theta_t)^\top(u(\theta_t) - y)$ 下，预测向量 $u_t$ 在函数空间中的演化满足：

$$
\frac{d u_t}{dt} = J(\theta_t)\frac{d\theta_t}{dt} = -\underbrace{J(\theta_t) J(\theta_t)^\top}_{\Theta_t \in \mathbb{R}^{n\times n}} (u_t - y) = -\Theta_t (u_t - y),
$$

其中 $\Theta_t$ 的第 $(i, j)$ 个元素就是经验神经正切核：

$$
(\Theta_t)_{i,j} = \big\langle \nabla_\theta f_{\theta_t}(x_i),\ \nabla_\theta f_{\theta_t}(x_j) \big\rangle.
$$

对损失 $L(t) = \frac{1}{2}\|u_t - y\|_2^2$ 求时间导数，直接得到：

$$
\frac{d L(t)}{dt} = (u_t - y)^\top \frac{d u_t}{dt} = -(u_t - y)^\top \Theta_t (u_t - y) \le -2\,\lambda_{\min}(\Theta_t)\,L(t).
$$

**只要沿训练轨迹，核矩阵 $\Theta_t$ 的最小特征值始终有正下界**（如 $\lambda_{\min}(\Theta_t) \ge \frac{\lambda_0}{2} > 0$），训练损失就会按指数级直线收敛到零：

$$
L(t) \le \exp(-\lambda_0 t)\,L(0) \xrightarrow{t\to\infty} 0.
$$

过参数化靠两条性质锁住这个正下界。一是样本互不平行且宽度 $m$ 足够大时，高斯初始化下的初始核 $\Theta_0$ 高概率贴近严格正定的极限核 $\Theta^\infty$，满足 $\lambda_{\min}(\Theta_0) \ge \lambda_0 > 0$。二是当宽度达到多项式级 $m \ge \operatorname{poly}(n, L, \delta^{-1})$ 且配以 $\frac{1}{\sqrt{m}}$ 缩放时，把残差降到零分摊到每个参数上的位移极小。整个训练停留在**惰性训练区**（Lazy Training），雅可比矩阵几乎贴着初始切平面不动，保证 $\|\Theta_t - \Theta_0\|_2 \le \frac{\lambda_0}{4}$，最小特征值全程不退化。

## 有限宽非线性网络的坏极小值

正面理论需要严格的宽度、解析激活或跳连前提。一旦退回宽度有限、没有特殊跳连的常规 ReLU 网络，坏局部极小值不仅存在，在恰好参数化时还很容易撞上。

### 两层 ReLU 中的错配陷阱

为排除数据病态或容量不足的干扰，[Safran & Shamir 2018][safran-shamir-2018] 选用了干净的教师-学生无噪设定。输入服从标准高斯分布 $x \sim \mathcal{N}(0, I_d)$，标签由含 $k$ 个正交单位权重 $\{v_1,\dots,v_k\}$ 的教师两层 ReLU 网络生成。学生网络也恰好有 $k$ 个 ReLU 神经元，优化总体平方风险：

$$
L(w_1,\dots,w_k) = \frac{1}{2}\mathbb{E}_{x\sim\mathcal{N}(0,I_d)}\left[\left(\sum_{i=1}^{k}\max\{0, w_i^\top x\} - \sum_{j=1}^{k}\max\{0, v_j^\top x\}\right)^2\right].
$$

高斯输入下 ReLU 核有解析闭式解：

$$
\mathbb{E}_{x\sim\mathcal{N}(0,I_d)}\big[\max\{0, u^\top x\}\max\{0, v^\top x\}\big] = \frac{\|u\|_2\|v\|_2}{2\pi}\big(\sin\theta_{uv} + (\pi - \theta_{uv})\cos\theta_{uv}\big),
$$

其中 $\theta_{uv} = \arccos\frac{u^\top v}{\|u\|_2\|v\|_2}$。当学生神经元逐一匹配教师向量时，全局最小损失严格为零。

但 Safran & Shamir 借助区间算术与计算机辅助证明得出：**只要 $k \ge 6$ 且 $d \ge k$，该总体风险曲面上必然存在海森严格正定且损失严格大于零的坏局部极小值**（$\lambda_{\min}(\nabla^2 L) > 0,\ L > 0$）。

陷阱来自对称性破缺后的神经元错配。以 $k=6$ 为例，如果随机初始化后有 2 个学生神经元同时塌缩到同一个教师方向 $v_1$ 上，各自承担 $\frac{1}{2}v_1$，剩下的 4 个神经元就不得不去分摊其余 5 个正交教师方向。由于 ReLU 在零点处的半空间截断，单个神经元试图跳出当前折中构型去补未覆盖方向时，局部二阶邻域内误差会立刻反弹，整组参数被正定势垒锁死在次优解里。

配套实验显示，当学生宽度恰好等于教师宽度（$m = k = 10$）时，标准随机初始化运行梯度下降落入坏极小值的失败率超过 `90%`。一旦把学生宽度放宽到轻度过参数化（$m = 2k = 20$），冗余神经元让每个教师方向都能被至少一个学生单元捕获，错配盆地随之瓦解，收敛到零误差的成功率立刻升至接近 `100%`。

### 静态陷阱与动态吸引域分离

静态景观里存在坏局部极小值，是否就意味着有限宽网络无法用梯度下降学好？[Du et al. 2018][du-2018] 分析了带共享卷积核 $w \in \mathbb{R}^d$ 和池化权重 $a \in \mathbb{R}^k$ 的单隐层非重叠 ReLU 卷积网络 $f_{w,a}(x) = \sum_{j=1}^k a_j \max\{0, w^\top x_{[j]}\}$，把“静态存在性”和“动态吸引域”拆了开来。

一方面，在高斯输入与真实教师参数 $(w^\star, a^\star)$ 下，损失曲面上确实存在位于 $-w^\star$ 附近的坏局部极小值。另一方面，只要对卷积核引入**权重归一化**，将方向 $v = \frac{w}{\|w\|_2}$ 与模长解耦，再配合对称随机初始化，参数空间就会被一条分水岭隔开。坏极小值的吸引域被压在特定象限，随机初始化至少有 `1/4` 的常数概率直接落进通往全局最优的盆地；独立重启几次取最低训练损失，就能以 $1 - (3/4)^R$ 的概率收敛到全局最优。

把这两项研究合在一起看，结论变成了一道定量几何题：有限宽 ReLU 网络里坏局部极小值确实存在，但轻度过参数化靠冗余自由度打通了下降路径，归一化与初始化则把次优陷阱的吸引域体积压小了。

## 机制对照与平坦极小值争议

### 四类消解机制边界

汇总三十余年来的正面理论，坏局部极小值消失或失效的数学根源可分为四类，每一类都有明确的适用边界：

| 机制类型 | 核心数学原理 | 代表工作 | 局限与边界 |
| --- | --- | --- | --- |
| 代数矩阵分解 | 多层线性乘积虽非凸，但因子分解冗余保证了非全局驻点皆可下降 | [Baldi & Hornik 1989][baldi-hornik-1989]、[Kawaguchi 2016][kawaguchi-2016]、[Lu & Kawaguchi 2017][lu-kawaguchi-2017]、[Haeffele & Vidal 2015][haeffele-vidal-2015] | 局限于线性网络或特定正齐次假设，不直接覆盖一般有限宽 ReLU |
| 宽层满秩插值 | 某隐层宽度 $d_k \ge n$ 时激活满秩，下游金字塔层无阻碍消零残差 | [Yu & Chen 1995][yu-chen-1995]、[Soudry & Carmon 2016][soudry-carmon-2016]、[Nguyen & Hein 2017][nguyen-hein-2017]、[Lederer 2020][lederer-2020] | 需要极宽层与解析激活假设，只保训练误差，不给泛化界 |
| 跳连与恒等参数化 | 恒等路径拆掉零点退化鞍点，或借直连特殊神经元注入下降方向 | [Hardt & Ma 2016][hardt-ma-2016]、[Liang et al. 2018][liang-2018] | 依赖残差范数约束或特殊构造的指数/多项式跳连单元 |
| 初始化邻域核化 | 极宽网络进入惰性训练区，一阶线性化全程成立并呈指数收敛 | [Jacot et al. 2018][jacot-2018]、[Allen-Zhu et al. 2018][allen-zhu-2018]、[Nitta 2018/2022][nitta-2018] | 要求多项式级宽度，无法刻画真实大模型中的显著特征学习 |

### 重参数化与曲率悖论

当过参数化让优化器顺利滑进训练误差为零的全局极小值连通流形后，问题便从“能不能找到全局最优”转向了“流形上无穷多个零训练误差解，为什么测试泛化天差地别”。

[Keskar et al. 2016][keskar-2016] 提出过一个流传很广的经验解释：小批量 SGD 的内生梯度噪声会把参数推出曲率陡峭的尖锐极小值，送进海森特征值平缓的平坦极小值，而后者对分布偏移更稳健。

但 [Dinh et al. 2017][dinh-2017] 用一个简洁的构造指出，**脱离重参数化不变性去谈欧氏空间的海森曲率，结论并不成立**。考虑两层无偏置 ReLU 网络 $f_{(W_1, W_2)}(x) = W_2 \max\{0, W_1 x\}$。由于 ReLU 满足正齐次性，对任意 $\alpha > 0$ 做层间尺度重参数化：

$$
T_\alpha : (W_1, W_2) \longmapsto (\tilde W_1, \tilde W_2) = (\alpha W_1,\ \alpha^{-1} W_2).
$$

对输入空间中任意样本 $x$，变换前后网络的输出函数逐点恒等：

$$
f_{T_\alpha(W_1,W_2)}(x) = (\alpha^{-1} W_2)\max\{0, \alpha W_1 x\} = W_2\max\{0, W_1 x\} = f_{(W_1,W_2)}(x).
$$

两个网络定义的是完全相同的函数，训练损失与真实测试泛化误差自然完全一致。但记缩放对角阵为 $D_\alpha = \operatorname{diag}(\alpha I_{d_1}, \alpha^{-1} I_{d_2})$，由链式法则算出变换点 $\tilde\theta = T_\alpha(\theta^\star)$ 的海森矩阵，却变成了合同变换：

$$
\nabla^2_{\tilde\theta} L(\tilde\theta) = D_\alpha^{-1}\,\nabla^2_{\theta} L(\theta^\star)\,D_\alpha^{-1}.
$$

关于 $W_1$ 的二阶块缩小为 $\alpha^{-2}\nabla^2_{W_1} L$，关于 $W_2$ 的二阶块则放大为 $\alpha^2 \nabla^2_{W_2} L$。只要原极小值点处 $\nabla^2_{W_2} L \neq 0$，令 $\alpha \to +\infty$ 就能在不改动函数一丝一毫的前提下，把海森矩阵的迹与最大特征值推到任意大，把“平坦极小值”改写成任意“尖锐”的参数点。

因此，要用几何平坦度解释泛化，不能直接看裸欧氏海森特征值。更合理的路径是改用具备重参数化不变性的相对曲率度量，例如归一化锐度 $\frac{\|\theta\|_2^2 \lambda_{\max}(\nabla^2 L)}{L}$、Fisher 信息度规或 PAC-Bayes 体积；或者跳过静态曲率，直接追踪有限步长 SGD、归一化层与权重衰减在函数空间施加的隐式正则化偏置。

从 1989 年到过参数化时代，关于“坏局部极小值”的讨论已经从非黑即白的静态存在性判断，转移到了更贴近实际训练的动力学问题。深度本身不造局部陷阱，有限宽非线性网络里虽确有错配盆地，但宽度冗余、残差连接与恰当初始化足以把吸引域压小并打通连通流形。

当下真正尚未完全闭合的问题，已经落在更靠后的环节：在有限宽且走出惰性 NTK 区的真实大模型里，特征学习过程如何穿越高阶退化鞍点平台，以及优化器怎样在庞大的零误差山谷流形上挑出泛化最好的那片区域。

## 参考资料

- [Pierre Baldi and Kurt Hornik, 1989. *Neural networks and principal component analysis: Learning from examples without local minima*.][baldi-hornik-1989]
- [Marco Gori and Alberto Tesi, 1992. *On the Problem of Local Minima in Backpropagation*.][gori-tesi-1992]
- [Xiao-Hu Yu, 1992. *Can backpropagation error surface not have local minima?*][yu-1992]
- [Xiao-Hu Yu and Guo-An Chen, 1995. *On the local minima free condition of backpropagation learning*.][yu-chen-1995]
- [Yu and Chen, 1996. Correction note.][yu-chen-correction]
- [Andrew Saxe, James McClelland and Surya Ganguli, 2013. *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks*.][saxe-2013]
- [Yann Dauphin et al., 2014. *Identifying and attacking the saddle point problem in high-dimensional non-convex optimization*.][dauphin-2014]
- [R. Haeffele and René Vidal, 2015. *Global Optimality in Tensor Factorization, Deep Learning, and Beyond*.][haeffele-vidal-2015]
- [Anna Choromanska et al., 2015. *The Loss Surfaces of Multilayer Networks*.][choromanska-2015]
- [Ian Goodfellow, Oriol Vinyals and Andrew Saxe, 2015. *Qualitatively characterizing neural network optimization problems*.][goodfellow-2015]
- [Pierre Baldi and Peter Sadowski, 2016. *A Theory of Local Learning, the Learning Channel, and the Optimality of Backpropagation*.][baldi-sadowski-2016]
- [Jason Lee et al., 2016. *Gradient Descent Only Converges to Minimizers*.][lee-2016]
- [Kenji Kawaguchi, 2016. *Deep Learning without Poor Local Minima*.][kawaguchi-2016]
- [Nitish Keskar et al., 2016. *On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima*.][keskar-2016]
- [Daniel Soudry and Yair Carmon, 2016. *No bad local minima: Data independent training error guarantees for multilayer neural networks*.][soudry-carmon-2016]
- [Moritz Hardt and Tengyu Ma, 2016. *Identity Matters in Deep Learning*.][hardt-ma-2016]
- [Haihao Lu and Kenji Kawaguchi, 2017. *Depth Creates No Bad Local Minima*.][lu-kawaguchi-2017]
- [Laurent Dinh et al., 2017. *Sharp Minima Can Generalize For Deep Nets*.][dinh-2017]
- [Chi Jin et al., 2017. *How to Escape Saddle Points Efficiently*.][jin-2017]
- [Quynh Nguyen and Matthias Hein, 2017. *The Loss Surface of Deep and Wide Neural Networks*.][nguyen-hein-2017]
- [Chulhee Yun, Suvrit Sra and Ali Jadbabaie, 2017/2018. *Global optimality conditions for deep neural networks*.][yun-2017]
- [Itay Safran and Ohad Shamir, 2018. *Spurious Local Minima are Common in Two-Layer ReLU Neural Networks*.][safran-shamir-2018]
- [Simon Du et al., 2018. *Gradient Descent Learns One-hidden-layer CNN: Don't be Afraid of Spurious Local Minima*.][du-2018]
- [Hao Li et al., 2018. *Visualizing the Loss Landscape of Neural Nets*.][li-2018]
- [Timur Garipov et al., 2018. *Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs*.][garipov-2018]
- [Felix Draxler et al., 2018. *Essentially No Barriers in Neural Network Energy Landscape*.][draxler-2018]
- [Arthur Jacot, Franck Gabriel and Clément Hongler, 2018. *Neural Tangent Kernel: Convergence and Generalization in Neural Networks*.][jacot-2018]
- [Shiyu Liang et al., 2018. *Adding One Neuron Can Eliminate All Bad Local Minima*.][liang-2018]
- [Zeyuan Allen-Zhu, Yuanzhi Li and Zhao Song, 2018/2019. *A Convergence Theory for Deep Learning via Over-Parameterization*.][allen-zhu-2018]
- [Tohru Nitta, 2018/2022. *Spurious Local Minima of Deep ReLU Neural Networks in the Neural Tangent Kernel Regime*.][nitta-2018]
- [Johannes Lederer, 2020. *No Spurious Local Minima: on the Optimization Landscapes of Wide and Deep Neural Networks*.][lederer-2020]

[baldi-hornik-1989]: https://www.sciencedirect.com/science/article/pii/0893608089900142
[gori-tesi-1992]: https://doi.org/10.1109/34.107014
[yu-1992]: https://doi.org/10.1109/72.165604
[yu-chen-1995]: https://doi.org/10.1109/72.410380
[yu-chen-correction]: https://dblp.dagstuhl.de/rec/journals/tnn/YuC96.html
[saxe-2013]: https://arxiv.org/abs/1312.6120
[dauphin-2014]: https://arxiv.org/abs/1406.2572
[haeffele-vidal-2015]: https://arxiv.org/abs/1506.07540
[choromanska-2015]: https://arxiv.org/abs/1412.0233
[goodfellow-2015]: https://arxiv.org/abs/1412.6544
[baldi-sadowski-2016]: https://arxiv.org/abs/1506.06472
[lee-2016]: https://proceedings.mlr.press/v49/lee16.html
[kawaguchi-2016]: https://arxiv.org/abs/1605.07110
[keskar-2016]: https://arxiv.org/abs/1609.04836
[soudry-carmon-2016]: https://arxiv.org/abs/1605.08361
[hardt-ma-2016]: https://arxiv.org/abs/1611.04231
[lu-kawaguchi-2017]: https://arxiv.org/abs/1702.08580
[dinh-2017]: https://arxiv.org/abs/1703.04933
[jin-2017]: https://proceedings.mlr.press/v70/jin17a.html
[nguyen-hein-2017]: https://proceedings.mlr.press/v70/nguyen17a.html
[yun-2017]: https://arxiv.org/abs/1707.02444
[safran-shamir-2018]: https://arxiv.org/abs/1712.08968
[du-2018]: https://proceedings.mlr.press/v80/du18b.html
[li-2018]: https://arxiv.org/abs/1712.09913
[garipov-2018]: https://arxiv.org/abs/1802.10026
[draxler-2018]: https://proceedings.mlr.press/v80/draxler18a.html
[jacot-2018]: https://arxiv.org/abs/1806.07572
[liang-2018]: https://arxiv.org/abs/1805.08671
[allen-zhu-2018]: https://arxiv.org/abs/1811.03962
[nitta-2018]: https://arxiv.org/abs/1806.04884
[lederer-2020]: https://openreview.net/forum?id=EZ8aZaCt9k
