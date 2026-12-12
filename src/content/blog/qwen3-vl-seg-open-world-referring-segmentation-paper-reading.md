---
title: "Qwen3-VL-Seg 论文精读：开放世界指代分割、Box-Guided Decoder 与 SA1B-ORS"
description: "精读 Qwen3-VL-Seg 如何将 Qwen3-VL 的开放世界框定位先验转成像素级掩码，并通过轻量解码器、SA1B-ORS 和 ORS-Bench 扩展开放世界指代分割"
pubDate: "2026-07-10T10:26:59+08:00"
updatedDate: "2026-07-10T10:26:59+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Computer Vision"
  - "Multimodal LLM"
  - "Referring Segmentation"
  - "Visual Grounding"
  - "Qwen"
draft: false
---

让视觉模型在照片里找出所有狗，和让它分出“绿橙相间小船上戴米色帽子的那个人”或“从底部数第二个瓶子”，难度差异很大。后者需要同时完成复杂空间关系、序数逻辑与外观属性的跨物体消歧，并沿发丝、衣角或瓶颈描出像素级二值掩码。

构建这类开放世界指代分割（Open-World Referring Segmentation, ORS）系统长期存在路线分歧。一类做法串联多模态大模型与外部 SAM，由语言模型输出提示点或框再交给 SAM 抠边缘，但线上必须同时常驻两套大模型，且 SAM 接过框后缺乏细粒度语言约束；另一类做法让多模态模型直接自回归输出多边形顶点或离散掩码 Token，架构紧凑，但长序列生成延迟高，坐标量化也容易在复杂镂空处留下锯齿。

阿里通义实验室提出的 [Qwen3-VL-Seg: Unlocking Open-World Referring Segmentation with Vision-Language Grounding](https://arxiv.org/abs/2605.07141) 走了单栈原生解码路线。它在 4B 规模的 Qwen3-VL 主干旁仅增加一个 **17M 参数的框引导掩码解码器**，将开放世界框定位转成贯穿查询锚定与浅层纹理门控的结构先验，并配套 299 万样本的 SA1B-ORS 数据引擎与两阶段训练配方，在拉高边界精度的同时保住通用推理能力。

## 任务边界与主流技术路线

视觉-语言定位下的几个常见任务在输出形式和容错空间上各不相同：

| 任务范式 | 输入形式 | 输出形式 | 评估容错度与难点 |
| --- | --- | --- | --- |
| 指代框定位 REC | 图像与指代表达式 | 单个二维边界框 `bbox_2d` | 框与真值 $\text{IoU}>0.5$ 即通过，不考核内部镂空与边缘毛刺 |
| 经典指代分割 RES | 图像与指代表达式 | 单个像素级二值掩码 | 要求像素贴合，辐条、椅腿空隙与背景混入会直接压低 IoU |
| 广义指代分割 GRES | 图像与表达式 | 零个、一个或多个掩码 | 引入无目标拒识与多实例集合预测 |
| 开放词汇分割 OVS | 图像与开放类别名词 | 该类别对应全部区域 | 侧重长尾词表泛化，不涉及复杂空间关系与同物消歧 |
| 开放世界指代分割 ORS | 图像与不受限属性或关系描述 | 一个或多个实例级掩码 | 同时要求长尾词汇、多实例枚举、复杂空间序数推理与分布外鲁棒性 |

把擅长画框的多模态大模型改造成画掩码，难点在于视觉表征的固有矛盾。为了压缩 Token 长度并对齐语言空间，ViT 编码器会对图像做 Patch 合并与深层抽象。越靠近顶层，Token 越懂“左边戴红项圈的狗”这类语义，但毛发边缘与腿间空隙等高频空间细节早已被下采样抹平。

把 Qwen3-VL-Seg 放回主流多模态分割路线里对比，可以看到它的定位取舍：

| 技术路线与代表工作 | 语言推理开放度 | 边缘精细度 | 在线依赖 | 优势与工程代价 |
| --- | --- | --- | --- | --- |
| MLLM 加外部分割器：LISA、GSVA、SegAgent+SAM | 高 | 高 | MLLM 加 SAM 双大模型 | 复用 SAM 边缘先验，但显存与延迟翻倍，框提示难以传递细粒度语义约束 |
| 自回归多边形或离散掩码码本 | 高 | 中 | 单一 MLLM | 无需额外解码头，但顶点序列长、推理慢，量化阶梯明显且难表达孔洞 |
| MLLM 加轻量原生解码器：PixelLM、UFO、**Qwen3-VL-Seg** | 高 | 中至高 | MLLM 加 17M 解码头 | 端到端联合优化、单栈部署紧凑，但需读取多层内部特征且依赖高质量数据 |
| 分割基础模型：SAM、SAM2、SAM3 | 中至高 | 极高 | 专用视觉分割大模型 | 单纯名词概念下的全图多实例覆盖强，缺乏长句语法与多跳空间关系推理 |
| 视觉通才模型：Florence-2、Grounding DINO | 中 | 任务相关 | 统一编解码器 | 短语定位与检测快，但缺少通用多轮对话、OCR 与复杂知识推理 |

Qwen3-VL-4B 已经具备较强的开放世界框定位能力，因此论文没有再堆外部分割器，而是用仅占基座 `0.4%` 参数量的 `17M` 原生解码器把预测框先验利用起来。

## 17M 参数的框引导原生解码器

![Qwen3-VL-Seg architecture](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig01-architecture.webp)

系统保留了 Qwen3-VL 原生的 ChatML 对话接口。面对指代分割指令，语言模型自回归输出确定性的 JSON 结构：

```json
[
  {
    "bbox_2d": [210, 45, 890, 520],
    "label": "dog",
    "mask": "<mask_start><mask_token><mask_end>"
  }
]
```

这一接口契约把符号推理与密集像素预测拆开了。面对 `"Locate and segment every dog"` 这类多实例指令，模型在数组里依次输出多个对象，每个对象携带独立的 `bbox_2d` 与 `<mask_token>`，不会因塞入上千个多边形顶点撑爆上下文。解码每遇到一个 `<mask_token>`，系统就提取该位置的语言隐藏状态 $T_{\mathrm{seg}}$，连同对应预测框 $B_{\mathrm{box}}$、ViT 各中间层特征 $\{F_{\mathrm{vis}}^l\}_{l=1}^{L}$、顶层多模态视觉嵌入 $T_{\mathrm{mm}}$ 和原图 $I$ 一起送入解码器 $\mathcal D$：

$$
\hat M=\mathcal D\!\left( \{F_{\mathrm{vis}}^l\}_{l=1}^{L},\ T_{\mathrm{mm}},\ T_{\mathrm{seg}},\ B_{\mathrm{box}},\ I \right).
$$

线上若遇到掩码置信度过低或显存紧张，上游业务仍可直接读取 JSON 里的 `bbox_2d` 与 `label` 做降级展示。

![Qwen3-VL-Seg mask decoder](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig02-mask-decoder.webp)

展开 `17M` 解码器内部，四条支路按如下流向协同工作：

```text
多层 ViT 中间特征 {F_vis^l} ──> 空间适配器 (近零初始化 DWConv) ──┐
                                                                 ├─> 解码器记忆 F_mem
多模态顶层视觉嵌入 T_mm ─────────────────────────────────────────┘

分割语义特征 T_seg + 对数傅里叶框编码 E_box ──> 初始查询 Q^(0) ──> Transformer 解码 ──> Q^(1)

原始图像 I ──> 浅层 CNN 主干 ──> 15% 扩框软门控 M(x,y) ──┐
                                                        ├─> 高分辨率像素特征 F_pixel
多尺度融合特征 F_fuse ──> 两级 PixelShuffle 上采样 ─────┘

Q^(1) + F_pixel ──> 第 1 轮粗掩码 M^(1) ──> 掩码加权像素池化 F_tar ──> 精化查询 Q^(2) ──> 最终掩码 M^(2)
```

为了把参数量压在 `17M` 内，解码器不在高分辨率特征图上反复跑多头交叉注意力，而是先在紧凑的全局记忆 $F_{\mathrm{mem}}$ 上更新查询向量，只在最后的动态卷积核内积阶段接入高分辨率特征 $F_{\mathrm{pixel}}$。

### 近零初始化多尺度空间记忆

顶层视觉嵌入 $T_{\mathrm{mm}}$ 语义对齐好，但高频轮廓已平滑丢失。解码器从 ViT 多个中间层抽出特征图 $F_{\mathrm{vis}}^l$，先经 $1\times 1$ 卷积统一通道得到 $X_0^{(l)}=\operatorname{Conv}_{1\times1}(F_{\mathrm{vis}}^l)$，再通过深度可分离卷积分支注入局部空间偏置，并将多层结果融合为 $F_{\mathrm{fuse}}$：

$$
\tilde F_l=X_0^{(l)}+ s\cdot\operatorname{GELU}\!\left( \operatorname{DWConv}\!\left( \operatorname{GroupNorm}(X_0^{(l)}) \right)\right), \qquad F_{\mathrm{fuse}}= \phi_{\mathrm{fuse}}\!\left( \tilde F_1\oplus\cdots\oplus\tilde F_{L-1}\oplus\tilde F_L \right).
$$

**可学习标量 $s$ 的初始值被显式设为 $10^{-3}$。** 训练刚启动时 `DWConv` 权重是随机的，直接以 1:1 注入会扰乱预训练 ViT 的特征分布；近零初始化让分支起步时近似恒等映射，随着训练推进再逐步放大 $s$，平稳唤醒中间层的边缘信息。

随后将投影重排回二维网格的顶层特征 $T'_{\mathrm{mm}}=\operatorname{Reshape}(W_{\mathrm{mm}}T_{\mathrm{mm}})$、多尺度特征 $F_{\mathrm{fuse}}$ 与可学习二维位置编码 $P_{\mathrm{mem}}$ 相加，构成 Transformer 解码器的键值记忆：

$$
F_{\mathrm{mem}}= T'_{\mathrm{mm}}+F_{\mathrm{fuse}}+P_{\mathrm{mem}}.
$$

语义、局部结构与二维坐标由此汇入同一张特征图。

### 对数傅里叶框编码与双锚定查询

如果只把 `<mask_token>` 的隐状态 $T_{\mathrm{seg}}$ 作为目标查询，遇到 `"segment every person"` 这类指令时，多个同类实例的语义向量相近，解码器容易把左右人物混为一谈。模型于是把自回归给出的预测框 $B_{\mathrm{box}}=(x_1,y_1,x_2,y_2)$ 编码进初始查询。令宽 $w=x_2-x_1$、高 $h=y_2-y_1$，借傅里叶位置编码 $\gamma(\cdot)$ 构造几何嵌入：

$$
E_{\mathrm{box}}= \gamma(x_1)\oplus\gamma(y_1) \oplus\gamma(0.2\log w+0.5) \oplus\gamma(0.2\log h+0.5).
$$

宽高先取对数再编码，对应视觉尺度的相对比例规律：小目标宽度从 10 像素增至 20 像素是翻倍变化，大目标从 500 像素增至 510 像素只差 2%，映射到对数域后不同尺度的目标才能获得均匀的特征分辨率。

几何嵌入 $E_{\mathrm{box}}$ 与语义向量 $T_{\mathrm{seg}}$ 融合归一化得到初始查询 $Q_{\mathrm{seg}}^{(0)}$，再经 Transformer 解码器与记忆交互生成 $Q_{\mathrm{seg}}^{(1)}$：

$$
Q_{\mathrm{seg}}^{(0)}= \operatorname{LayerNorm}\!\left( \operatorname{MLP}_{\mathrm{box}}(E_{\mathrm{box}}) +W_{\mathrm{seg}}T_{\mathrm{seg}} \right),\qquad Q_{\mathrm{seg}}^{(1)}= \operatorname{Decoder}(Q_{\mathrm{seg}}^{(0)},F_{\mathrm{mem}}).
$$

### 扩边软门控与两轮掩码精化

受限于 ViT 的 Patch 下采样步长，仅上采样 $F_{\mathrm{fuse}}$ 仍难抠清细绳、锯齿叶片和毛发边缘。模型从原图 $I$ 旁接一路轻量浅层卷积主干提取高分辨率特征 $F_{\mathrm{cnn}}=\operatorname{Stem}(I)$。

浅层卷积对纹理敏感却缺乏语义判断，全图拼接会把砖缝、树影等背景高频响应一并混入；但如果按预测框 $B_{\mathrm{box}}$ 做硬裁剪把框外全清零，只要语言模型预测的框稍微紧缩切掉了狗尾或车轮外沿，浅层纹理就永久丢失了。

作者因此设计了**扩边 15% 的可微软边界框门控**（Soft Box Gate）：先把预测框在宽高方向各外扩 `15%` 得宽松边界 $(x'_1,y'_1,x'_2,y'_2)$，再用四个 Sigmoid 乘积构造平滑门控图 $M(x,y)$，锐度系数取 $\alpha=20$：

$$
M(x,y)= \sigma\!\left(\alpha(x-x'_1)\right) \sigma\!\left(\alpha(x'_2-x)\right) \sigma\!\left(\alpha(y-y'_1)\right) \sigma\!\left(\alpha(y'_2-y)\right).
$$

扩框内门控接近 1，保留浅层细节；扩框外迅速衰减为 0，屏蔽杂乱背景；多目标指令下对各框门控图取逐像素最大值构成并集。将 $F_{\mathrm{fuse}}$ 经两级 PixelShuffle 上采样得 $F_{\mathrm{up}}$ 后，只对浅层分支施加门控再通道拼接：

$$
F_{\mathrm{pixel}}= F_{\mathrm{up}}\oplus \left(M(x,y)\odot F_{\mathrm{cnn}}\right).
$$

这种非对称设计让主语义分支 $F_{\mathrm{up}}$ 保持全图视野，仅将高频纹理分支约束在目标邻域内。

生成掩码时，动态卷积头 $\Psi$ 先由 $Q_{\mathrm{seg}}^{(1)}$ 与 $F_{\mathrm{pixel}}$ 内积产出第一轮粗掩码 $M_{\mathrm{logit}}^{(1)} = \Psi(Q_{\mathrm{seg}}^{(1)},F_{\mathrm{pixel}})$。面对紧邻同类干扰物或遮挡边界，$Q_{\mathrm{seg}}^{(1)}$ 只见过低分辨率记忆，尚未接触高分辨率前景响应。模型随即把软掩码概率 $\sigma(M_{\mathrm{logit}}^{(1)})$ 作为空间权重，从 $F_{\mathrm{pixel}}$ 中池化出目标区域表征 $F_{\mathrm{tar}}$，残差回流更新查询并完成第二轮预测：

$$
F_{\mathrm{tar}}= \frac{ \sum_{h,w} \left( \sigma(M_{\mathrm{logit}}^{(1)}) \odot F_{\mathrm{pixel}} \right) }{ \sum_{h,w}\sigma(M_{\mathrm{logit}}^{(1)})+\epsilon }, \qquad Q_{\mathrm{seg}}^{(2)}= \operatorname{LayerNorm}\!\left( Q_{\mathrm{seg}}^{(1)}+ \phi_{\mathrm{ref}}(F_{\mathrm{tar}}) \right).
$$

其中 $\epsilon=10^{-6}$ 用于防除零。最终由 $M_{\mathrm{logit}}^{(2)} = \Psi(Q_{\mathrm{seg}}^{(2)},F_{\mathrm{pixel}})$ 插值回原图尺寸输出 $\hat M$，同时由 $Q_{\mathrm{seg}}^{(2)}$ 过线性头 $\hat s_{\mathrm{IoU}}=W_{\mathrm{IoU}}Q_{\mathrm{seg}}^{(2)}$ 预测掩码期望 IoU 分值，供下游拒识或排序使用。

## SA1B-ORS 数据引擎与评测基准

只靠基于早期 COCO 的 RefCOCO/+/g 训练，词表和句式都太窄，撑不起开放世界泛化。Meta 开源的 SA-1B 虽然边缘精细，却缺少语义标签和自然语言描述，而且掩码高度碎片化——一辆自行车往往被拆成车轮、车架、车把十几个局部块。

![SA1B-ORS examples](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig03-sa1b-ors-examples.webp)

团队从 SA-1B 抽取 200 万张原图，用自动数据引擎构建了 **299 万样本的 SA1B-ORS**，拆成两个互补子集：含 `105 万` 样本的类别导向子集 SA1B-CoRS，覆盖单实例与多实例开放类别指令；以及含 `194 万` 样本的描述性消歧子集 SA1B-DeRS，专门训练细粒度属性、姿态与上下文指代。

### SA1B-CoRS 碎片缝合

![SA1B-CoRS pipeline](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig04-sa1b-cors-pipeline.webp)

SA1B-CoRS 的核心是把零散碎片拼回语义完整的对象掩码。管线先用图像打标模型 RAM++ 提取开放词汇，滤掉纯颜色和抽象词，只保留高优先级词表或沿 WordNet 上位词路径归入 `person`、`vehicle`、`animal`、`artifact`、`clothing`、`food`、`structure` 七大实体根节点的词汇。定位模型生成候选框后执行**层级化 NMS**：若同一位置同时框出 `animal`、`dog`、`golden retriever`，按上下位关系保留最细粒度标签，得到候选实体集 $\mathcal O=\{(l_i,b_i)\}_{i=1}^{N}$。

随后 Qwen3-VL-Plus 给出定位框，SAM2 据此产出整体语义完整的粗掩码 $m_p$。为了把 SA-1B 边缘更锐利的局部碎片 $\{m_f^k\}$ 吸收进 $m_p$，论文没有使用标准交并比 IoU——自行车脚踏板面积不到整车 `2%`，以整车并集作分母算出的 IoU 仅约 `0.02`，会被直接滤掉。管线改用**碎片重叠率**（Intersection over Fragment, IoF），把分母换成碎片自身面积：

$$
\operatorname{IoF}(m_p,m_f^k)= \frac{\lvert m_p\cap m_f^k\rvert}{\lvert m_f^k\rvert}.
$$

只要碎片绝大部分落入粗掩码 $m_p$ 内部，即被判定为目标组件并入并集，再做漏区补全、孔洞填充与连通域去噪，若合并后面积异常缩水则回退至粗掩码。最后把原图、蓝色高亮叠加图和类别名送给 Qwen3-VL-Plus 核查五项条件——类别匹配、主体完整、不吞背景、掩码不碎、不漏显眼同类实例——五项全过才入库。

### SA1B-DeRS 盲测反向验证

![SA1B-DeRS pipeline](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig05-sa1b-ders-pipeline.webp)

大模型看图自由写描述时，常写出有歧义的句子：画面里有三名白衣路人，却只给左侧人物写 `"a person wearing a white shirt"`。

SA1B-DeRS 引入**盲测反向定位闭环**来拦截歧义样本。第一步将原图、目标高亮掩码和真值框交给 Qwen3-VL-Plus，要求从类别名、外观属性、状态动作、相对空间位置与上下文关系五个维度写出区分性描述。第二步撤掉高亮图，只把干净原图和刚生成的描述重新喂给 Qwen3-VL-Plus 做盲测框定位：若反找出的框与真值框 $\operatorname{IoU} < 0.8$，直接作废；只有通过 `0.8` 阈值且面积达标的显著实例才收录入库。

![SA1B-ORS statistics](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig06-sa1b-ors-statistics.webp)

统计分布显示，SA1B-ORS 的类别覆盖与长尾跨度明显宽于 LVIS 和 RefCOCO 系列，其中 `64.8%` 为复杂描述指令，高频出现 `left`、`above`、`foreground` 等方位与状态词。

配套评测基准 **ORS-Bench** 全部经人工核验，分为两套测试集。ORS-ID-Bench 包含 `9,055` 个分布内样本，细分为单实例类别 `2,465`、多实例类别 `1,823`、短语指代 `2,946` 和复杂描述 `1,821` 四个子桶。ORS-OOD-Bench 涵盖罕见类别、极端大小面积、含否定或疑问隐喻的复杂指令、重度遮挡、恶劣光照以及医疗与自动驾驶风险敏感场景共 6 类分布外桶，每桶约 `200` 样本。

![ORS-OOD-Bench examples](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig07-ors-ood-bench.webp)

## 两阶段协同训练与组件消融

训练联合优化自回归文本损失 $\mathcal L_{\mathrm{text}}$ 与逐像素分割损失，后者组合了二元交叉熵与抑制前景面积失衡的 Dice 损失：

$$
\mathcal L= \mathcal L_{\mathrm{text}}+ \lambda_{\mathrm{seg}}\left(\lambda_{\mathrm{BCE}}\mathcal L_{\mathrm{BCE}}+ \lambda_{\mathrm{Dice}}\mathcal L_{\mathrm{Dice}}\right), \qquad \mathcal L_{\mathrm{Dice}}= 1- \frac{2\sum_p \hat y_p y_p+\epsilon}{\sum_p \hat y_p+\sum_p y_p+\epsilon}.
$$

直接用百万级分割数据全量微调多模态大模型，往往会出现通用能力回退：分割 IoU 涨上去了，VQA、文档 OCR 和数学推理却往下掉。论文为此拆出两阶段协同配方：

| 训练阶段 | 模块冻结与解冻策略 | 步数与学习率 | 数据配比与意图 |
| --- | --- | --- | --- |
| Stage 1 分割适配 | 冻结 LLM 原权重并挂 `rank=32` LoRA；**解冻 ViT 与 17M 解码器** | `10,000` 步；主学习率 $1\times 10^{-4}$，ViT 取 `0.01x`（$1\times 10^{-6}$） | `100%` 分割数据；小步长温和调整 ViT 唤醒边缘感知，让新解码器快速收敛 |
| Stage 2 能力重平衡 | 合并 LoRA 后**全量微调 4B LLM** 与解码器；彻底冻结 ViT | `5,000` 步；全局 $7\times 10^{-7}$ 余弦衰减 | 分割、通用多模态与推理按 `3 : 1 : 2` 混合，含原版模型生成的 STEM 蒸馏样本 |

两阶段切换的边界很明确。Stage 1 用 `0.01x` 差分学习率微调 ViT，既补足原生视觉编码器偏粗的边界，又不至于以大步长冲毁预训练视觉流形。进入 Stage 2 后反手锁死已调好的 ViT，防止通用 VQA 与数学题冲淡像素敏感度，再放开 4B LLM 做极低学习率全量微调，修复被单一 JSON 格式压抑的通用对话与推理能力。

![General multimodal benchmark results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-table04-general-multimodal.webp)

Table 4 追踪了基座 `Qwen3-VL-4B Instruct`、Stage 1 与 Stage 2 在通用基准上的波动。仅跑完 Stage 1 时，MMMU Val 从 `67.4` 跌至 `63.4`，InfoVQA 从 `80.3` 跌至 `75.2`，MathVision 从 `51.6` 跌至 `47.9`。经 Stage 2 的 `3:1:2` 重平衡后，**MMMU 恢复到 `66.8`，InfoVQA 升至 `81.4` 反超基座**，RealWorldQA 达 `71.2`，CharXiv-RQ 达 `45.2`，只在 AI2D（`79.7` 对 `84.1`）与 MMStar（`67.7` 对 `69.8`）等少数项留有小幅折损。

![Mask decoder ablation](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-table05-ablation.webp)

Table 5 的消融在要求 $\text{IoU}>0.90$ 的严格边界指标 `P@0.9` 上检验了各模块权重。若直接把同一个 Qwen3-VL 的预测框喂给外部 SAM（`Qwen box + SAM`），RefCOCO Val 的 `P@0.9` 仅为 `39.6%`；**端到端训练的 17M 原生解码器达到 `50.2%`，高出 `10.6` 个百分点**。若训练全程冻结视觉编码器（`freeze vit`），`P@0.9` 跌至 `44.1%`，下滑 `6.1` 个百分点，印证了 Stage 1 以 `0.01x` 学习率微调 ViT 的必要性。撤掉多层 ViT 注入（`w/o multivit`）或受软门控保护的浅层 CNN 分支（`w/o image`），三个数据集的 cIoU 与 `P@0.9` 均同步下滑。

## 基准对比与 OOD 安全边界

在标准 RefCOCO/+/g 上，像素分割 cIoU 与框定位 Prec@0.5 呈现出双向增益。

![Referring Expression Segmentation results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-table01-res.webp)

在 8 个标准分割切分里，4B 规模的 Qwen3-VL-Seg 拿下 6 项第一，RefCOCO Val/TestA/TestB 分别达到 `82.3 / 83.7 / 79.1`。对比外挂 SAM 的 LISA，它在 RefCOCO Val 高出 `7.4` 个百分点，在禁用方位词、纯靠外观消歧的 RefCOCO+ TestB 上高出 **`12.7` 个百分点**，也全面高于 SegAgent+SAM 与 SAM3。

![Referring Expression Comprehension results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-table02-rec.webp)

像素监督还反向拉高了框定位精度。同样只评估输出的 `bbox_2d`，联合分割训练后的 Qwen3-VL-Seg 在全部 8 个切分上都高于原始基座 `Qwen3-VL-4B`；在最难的 RefCOCO+ TestB 上，**框定位准确率从 `75.6%` 涨到 `82.2%`，净增 `+6.6` 个百分点**。逐像素掩码损失迫使视觉表征更清楚地剥离前景与紧邻背景，反过来修正了语言模型画框的边界准星。

### 与 SAM3 的分桶对照

![ORS-ID-Bench results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-table03-ors-id-bench.webp)

在 `9,055` 样本的 ORS-ID-Bench 上，Qwen3-VL-Seg 与闭源旗舰、同类原生分割模型及专用分割模型 SAM3 同台对比。表中唯一的失分单元格与后面两列的大幅领先，恰好划清了两条路线的能力边界。

在多实例纯类别分割上，SAM3 的累计像素 cIoU 为 `94.6%`，略高于 Qwen3-VL-Seg 的 `93.2%`，尽管样本级达标率 P@0.5 上 Qwen3-VL-Seg 以 `91.6%` 略超 SAM3 的 `91.4%`。当指令只是 `"car"` 或 `"person"` 且画面里有十几处目标时，专用视觉基座 SAM3 擅长一次性全图扫描；Qwen3-VL-Seg 则需由语言模型在 JSON 数组里逐一枚举框坐标，漏掉远处一两个小实例就会折损累计 cIoU。

一旦进入短语指代与复杂描述桶，格局彻底反转。遇到 `"从底部数第二个瓶子"` 或 `"绿橙小船上戴米色帽子的那个人"` 这类指令，SAM3 的 cIoU 跌至 `66.6%` 与 `75.5%`，Gemini-2.5-pro 在复杂描述上仅 `44.6%`；**Qwen3-VL-Seg 在两项分别达到 `82.8% / 94.3%` 与 `91.0% / 91.3%`**，cIoU 领先最强基线 `16.2` 与 `15.5` 个百分点。涉及序数、状态与多物交互时，先由语言模型完成关系消歧再锚定预测框，差距会直接拉大。

以下三组定性样例分别对应单实例类别、多实例类别与复杂描述场景。在单实例场景中，相比商业大模型常见的折线多边形锯齿或粗块膨胀，软门控浅层分支能贴合大象腿间空隙等细长边界：

![Single-instance category results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig08-single-instance-results.webp)

在多实例类别下，JSON 数组中每个对象独立对应不同颜色的实例掩码，密集人群也能逐个切开：

![Multiple-instance category results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig09-multiple-instance-results.webp)

在短语与复杂描述下，模型能够定位并抠出“消防车上抬起的水炮”这类细长且依赖语义关系界定的局部目标：

![Phrasal and descriptive results](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig10-phrasal-descriptive-results.webp)

### 分布外场景的三级分化

![ORS-OOD cIoU comparison](/images/blog/qwen3-vl-seg-open-world-referring-segmentation/qwen3-vl-seg-fig11-ood-ciou-comparison.webp)

在六类分布外压力测试中，Qwen3-VL-Seg 虽在每一项都高于对比模型，但绝对分值呈现出明显的三级分化。

语言变形与常规视觉干扰下表现稳健：隐去类别名、使用否定排除或疑问隐喻的 `Instruction OOD` 达 `86.22%`，重度遮挡 `Occlusion OOD` 为 `83.45%`，夜间逆光 `Lighting OOD` 为 `78.90%`。

到了极端尺度与罕见长尾类别，指标明显回落：目标面积占比小于 `0.002` 或大于 `0.7` 的 `Area OOD` 降至 `59.30%`，训练频率低于 $10^{-4}$ 的 `Category OOD` 降至 `53.49%`。极小目标退化直接呼应了 SA1B-DeRS 过滤噪声时剔除极小面积实例的数据取舍。

高风险专业域则接近不可用：涵盖临床医学影像与自动驾驶复杂街景的 `Risk-sensitive scene` 仅得 **`8.64%`**。医学 CT/MRI 与车载鱼眼成像在物理机制和标注规范上与日常照片差距过大，未经垂直域微调与校准绝不能直接用于医疗或车端安全决策。

## 工程取舍与部署边界

回到实际系统设计，Qwen3-VL-Seg 的每项核心机制都有对应代价：

| 核心机制 | 针对问题 | 带来的收益 | 引入的风险与代价 |
| --- | --- | --- | --- |
| 预测框双重注入 | 单 `<mask_token>` 在多实例场景下指向模糊 | 将 LLM 框先验直接转化为像素锚点 | 框误差会被二次放大，细长目标一旦超出 `15%` 扩框，Query 与浅层门控同步失效 |
| 多层 ViT 加浅层 CNN | 顶层视觉 Token 分辨率低、边缘模糊 | 仅增 `17M` 参数就把 `P@0.9` 推高 10 个百分点 | 需侵入修改 MLLM 前向图保留多层特征，高分辨率拼接增加激活显存 |
| 两轮掩码池化精化 | 单次动态卷积在遮挡与紧邻边界易失误 | 无需重跑 LLM，解码器内一次回流即可校准 | 若第一轮粗掩码完全选错物体，池化出的 $F_{\mathrm{tar}}$ 可能放大误判 |
| SA1B-ORS 自动引擎 | 百万级掩码与长句描述人工标注成本高 | 自动产出 `299 万` 长尾与低歧义样本 | 依赖同家族教师模型审验带来风格偏好，剔除小碎片限制极小目标精度 |
| 两阶段协同训练 | 强分割微调导致 VQA 与数学推理退化 | 保住并部分提升通用推理与文档 OCR | `17M` 仅是推理增量，Stage 2 仍需全量微调 4B LLM，训练门槛不低 |

结构化的中间产物——JSON 标签、预测框、第一轮粗掩码、第二轮精化掩码与 IoU 置信度分——让线上排错不再是黑盒，可以直接归因到 6 类故障桶：

```text
F0 协议解析故障：JSON 截断，或 bbox_2d 与 <mask_token> 数量不匹配
F1 语言逻辑故障：否定排除、序数计数或空间方位误读，锁定错误对象
F2 框定位故障：语义正确，但预测框偏移过大或漏枚举多实例
F3 边缘解码故障：预测框准确，但掩码边缘锯齿或镂空粘连
F4 二轮精化退化：第 2 轮掩码 IoU 低于第 1 轮粗掩码
F5 领域越界故障：输入落入医疗、车载等未校准高风险专业域
```

在工业级修图、数据标注平台或具身感知流水线中，更务实的落地方式是将 Qwen3-VL-Seg 放在前端充当**开放世界语言路由器与默认原生分割引擎**：

```text
图像 + 自然语言指令
        │
        ▼
Qwen3-VL-Seg 单栈推理（label + bbox_2d + 原生掩码 + IoU 置信度）
        │
        ├─> 常规场景且置信度达标 ──> 直接返回 17M 解码器低延迟原生掩码
        ├─> 精细发丝或半透明抠图 ──> 以预测框与粗掩码为提示，按需路由外部 Matting / SAM3 精修
        ├─> 医疗或车载高风险域   ──> 领域门禁拦截，转交垂直域专用分割模型
        └─> 交互式标注平台       ──> 同屏展示预测框与掩码多边形供人工微调
```

把多模态大语言模型留在最擅长的高层关系推理与框定位上，把高频像素边界还原交给 `17M` 参数的框引导原生解码器，再用明确的结构化 JSON 与置信度接口衔接下游，这条单栈路线在延迟、显存与开放语义能力之间找到了稳妥的工程平衡。

## 参考资料

- Yuan Yao, Qiushi Yang, Humen Zhong, Jiangning Wei, Yifang Men, Shuai Bai, Miaomiao Cui, Zhibo Yang, [Qwen3-VL-Seg: Unlocking Open-World Referring Segmentation with Vision-Language Grounding](https://arxiv.org/abs/2605.07141), arXiv:2605.07141.
- 基座模型报告：Qwen Team, [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631), arXiv:2511.21631.
- 相关核心文献：[LISA (CVPR 2024)](https://arxiv.org/abs/2308.00692)、[GSVA (CVPR 2024)](https://arxiv.org/abs/2312.10103)、[GRES (CVPR 2023)](https://arxiv.org/abs/2306.00968)、[Segment Anything (ICCV 2023)](https://arxiv.org/abs/2304.02643)、[SAM 2 (2024)](https://arxiv.org/abs/2408.00714)、[RAM (CVPR 2024)](https://arxiv.org/abs/2306.03514)、[Florence-2 (CVPR 2024)](https://arxiv.org/abs/2311.06242).
