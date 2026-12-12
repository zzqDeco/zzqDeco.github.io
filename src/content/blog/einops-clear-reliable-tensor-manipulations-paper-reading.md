---
title: "Einops 论文精读：Einstein-like Pattern Language、张量形状语义与跨框架执行"
description: "从 ICLR 2022 论文与 einops 0.8.2 源码双线精读 rearrange、reduce、repeat、pack、einsum、Pattern Parser、Transformation Recipe 与多后端执行机制"
pubDate: "2026-07-13T11:04:11+08:00"
updatedDate: "2026-07-13T11:04:11+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Python"
  - "Deep Learning"
  - "Tensor Programming"
  - "Einops"
  - "Code Reading"
draft: false
---

在深度学习实现中，隐蔽的 Bug 常藏在 `reshape`、`view`、`permute` 和 `repeat` 里。把形状为 `(batch, channels, height, width)` 的特征图重排成序列时，一旦漏写 `permute(0, 2, 3, 1)` 而直接调 `x.view(b, -1, c)`，程序仍会正常跑通。输出的形状、数据类型和设备全都匹配，Loss 也照常下降，只是验证精度低一截——元素总数恰好相等，框架静默放行，像素与通道却已经交错打乱。

Alex Rogozhnikov 在 ICLR 2022（Oral）发表的 [Einops 论文](https://openreview.net/forum?id=oapKSVM2bcj)正是为了解决这种“形状合法但结构损坏”的问题。它不引入新数学算子，也不写底层 CUDA Kernel，仅凭一套命名轴模式语言和两阶段编译器，便成了 PyTorch、JAX 与多模态模型代码的常见基础设施。

下文结合论文与 [`einops v0.8.2`](https://github.com/arogozhnikov/einops/tree/8e911db71f2e693a0c434b041180388c685ed06f) 源码，拆解模式语法与三原语集合不变量、典型架构重构、静态配方编译器与缓存实现，以及多后端惰性分发、`torch.compile` 适配和内存视图边界。

## 位置下标的盲区与语言目标

![Einops paper title and abstract](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-title-abstract.webp)

### 裸 reshape 为何静默破坏结构

在 NumPy、PyTorch 和 TensorFlow 中，传统多维数组操作依赖整数位置下标 `0, 1, 2, ...` 来指代维度。

![Mainstream tensor operations in the paper](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-mainstream-tensor-operations.webp)

这类接口贴近底层数组内存，却把维度的业务含义全部留给代码阅读者心算。论文开篇给了一个例子：输入图像批次 `x` 形状为 `(b, c, h, w)`，目标是把批次 `b` 与宽度 `w` 合并，输出 `(h, b * w, c)`：

```python
# 两行代码的输出 shape 均为 (h, b * w, c)，且全程不报任何错误！
y1 = x.transpose(2, 0, 3, 1).reshape(h, b * w, c)
y2 = x.transpose(2, 3, 0, 1).reshape(h, b * w, c)
```

两行代码都能跑通，输出形状分毫不差，但其中一行已经把图像的空间像素切碎了。论文对带有 `"einops"` 字样的图像张量施加了不同的转置与 `reshape` 序列，呈现了这种静默损坏的后果：

![Breaking tensor structure with reshape](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-figure1-broken-tensor-structure.webp)

根源在于给定输入形状 $(n_1, n_2, \dots, n_m)$ 与目标形状 $(n'_1, n'_2, \dots, n'_k)$ 时，原生 `reshape` 或 `view` **只检验总元素个数守恒**：

$$
\prod_{i=1}^{m} n_i = \prod_{j=1}^{k} n'_j
$$

只要乘积相等，框架就按线性内存重新切分步长，完全不关心新维度由哪些旧轴按什么顺序拼成。工程中常用的补救方式是加注释：

```python
# x: [batch, heads, seq, dim]
x = x.permute(0, 2, 1, 3).contiguous().view(batch, seq, -1)
```

注释不会在运行时生效。一旦上游重构把输入改成 `[batch, seq, heads, dim]`，这行代码仍会静默执行，甚至在 `heads == seq` 时连输出形状都不会变化。

### 五项设计目标与概念边界

为了让形状意图直接变成可执行的运行时契约，Einops 确立了五项语言目标：

| 设计准则 | 针对的传统缺陷 | 在 Einops 中的体现 |
| --- | --- | --- |
| Semantic Information | 下标 `0, 2, 1, 3` 脱离上下文，需向上回溯维度定义 | 用 `batch`、`heads`、`seq`、`dim` 等标识符就地声明输入与输出 |
| Runtime Checks | `view(b, -1, c)` 在维度错位或无法整除时缺少精细断言 | 自动校验 Rank、基本轴集合守恒、已知轴长匹配与复合轴整除性 |
| Strictly Determined Result | 多步 `reshape` 与 `transpose` 的中间布局难以心算 | 给定输入形状、Pattern 与显式轴长，输出布局唯一确定 |
| Uniformity | `squeeze`、`stack`、`concat`、`tile`、`repeat` 参数各异 | 统一收拢为 `rearrange`、`reduce`、`repeat` 及后续 `pack` / `einsum` |
| Framework Independence | NumPy `transpose` 与 PyTorch `permute` 等接口不统一 | 同一条 Pattern 在 NumPy、PyTorch、JAX、TensorFlow、MLX 行为一致 |

本文所称的 Tensor 遵循深度学习工程惯例，指代携带 `shape`、`dtype`、`device` 与自动微分图的多维数组，而非物理学中的协变/逆变张量。Einops 借鉴了爱因斯坦求和约定“用命名轴符号替代位置下标”的思路，并将其拓展到任意重排、池化归约与广播复制。ICLR 2022 论文奠定了三大核心原语、两阶段配方编译器与 `EinMix` 层。之后社区陆续补齐了多字符 `einsum`（`v0.5`）、异构秩 `pack / unpack`（`v0.6`）、Python Array API 与 `torch.compile` 适配（`v0.7`），以及 `tinygrad` 和 Apple `MLX` 后端（`v0.8.2`）。

## Pattern 语法与三原语不变量

### 命名轴、复合轴与 C-order

标准的 Einops Pattern 由左侧输入轴、箭头 `->` 和右侧输出轴组成：

```python
from einops import rearrange

# 输入形状: (batch=8, channel=3, height=32, width=32)
# 输出形状: (batch=8, height=32, width=32, channel=3)
y = rearrange(x, 'batch channel height width -> batch height width channel')
```

表达式中，空格分隔各个物理维度：左侧有几项就断言输入张量的秩（Rank）是几。合法的 Python 标识符表示不可再分的基本轴，圆括号 `(...)` 则表示将多个基本轴合并为一个复合轴，或将一个输入物理维拆解为多个基本轴。

![Einops pattern language](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-pattern-language.webp)

复合轴 `(axis1 axis2 axis3)` 严格遵循 **C-order 行优先词典序**——括号内最右侧的基本轴变化最快。设三个基本轴坐标为 $(i_1, i_2, i_3)$、轴长为 $(n_1, n_2, n_3)$，合并后的线性下标 $i \in [0, n_1 n_2 n_3 - 1]$ 为：

$$
i = ((i_1 \cdot n_2) + i_2) \cdot n_3 + i_3
$$

这条规则直接决定内存排列。在 `'b c h w -> b (h w) c'` 中，`(h w)` 表示 `w` 变化最快，即按图像行从左到右展开；若写成 `(w h)`，输出形状相同，像素顺序却变成了按列从上到下扫描。

当圆括号出现在箭头左侧做拆轴时，例如要把长度为 196 的序列拆成 `(h w)`，单靠乘积无法唯一确定因子分解。因此 **Einops 规定每个输入复合轴中最多只能存在一个未知长度的基本轴**，其余轴长必须通过关键字参数显式传入：

```python
# x.shape == (8, 196, 768)，显式传入 h=14 后，编译器唯一解出 w = 196 // 14 = 14
grid = rearrange(x, 'b (h w) c -> b h w c', h=14)
```

若传入的 `h=15` 不能整除 `196`，或漏传 `h` 导致存在两个未知轴，编译器在触碰底层算子前就会直接抛出 `EinopsError`。

### 匿名轴、单位轴与省略号

除命名轴外，Pattern 还支持三类常用语法糖。其一是大于 1 的整数匿名轴，适合按固定常数拆轴而又不想多写关键字参数的场景，例如把融合的 QKV 通道按常数 `3` 拆到首维：

```python
# 直接将通道维按常数 3 拆至首维: (b, n, 3*d) -> (3, b, n, d)
q, k, v = rearrange(qkv, 'b n (3 d) -> 3 b n d')
```

其二是数字 `1` 或空括号 `()` 表示的单位轴。在维度乘积里乘以 1 不改变元素总数，因此任何长度为 1 的物理维都可视作不含基本轴的空复合轴，`squeeze` 与 `unsqueeze` 也随之退化为 `rearrange` 的特例：

```python
# 等价于 unsqueeze：在首尾插入长度为 1 的物理维度 (h, w) -> (1, h, w, 1)
y = rearrange(x, 'h w -> 1 h w 1')

# 等价于带安全断言的 squeeze(0)：若第 0 维实际长度不为 1，立即报错拦截！
y = rearrange(x, '() h w -> h w')
```

其三是省略号 `...`，用于匹配零个或多个未命名的前置批次维，使工具函数同时兼容 `(h, w)`、`(b, h, w)` 与更高秩输入：

```python
# 保持前置所有批次维度原封不动，仅合并末尾的 heads 与 dim
y = rearrange(x, '... heads dim -> ... (heads dim)')
```

### 三原语集合不变量

Einops 刻意把基础接口拆成 `rearrange`、`reduce`、`repeat` 三个函数，而不是提供一个全能的 `transform()`。设箭头左右两侧的基本轴集合分别为 $A_L$ 与 $A_R$（不含单位轴），三个函数在编译入口各自强制一条互斥的集合不变量：

| 核心原语 | 集合不变量 | 代数语义 | 自动拦截的常见失误 |
| --- | --- | --- | --- |
| `rearrange` | $A_L = A_R$ | 元素双射重排，总数守恒 | 轴名拼写错误或遗漏某个维度 |
| `reduce` | $A_R \subset A_L$ | 沿 $A_L \setminus A_R$ 聚合归约 | 归约时误引入新轴，或漏消窗口轴 |
| `repeat` | $A_L \subset A_R$ | 沿 $A_R \setminus A_L$ 复制扩展 | 未给新增轴 $a \in A_R \setminus A_L$ 显式传长度 |

依靠这三条约束，NumPy 和 PyTorch 中分散的 `transpose`、`reshape`、`flatten`、`squeeze`、`stack`、`concatenate`、`split`、`tile` 与池化操作被收拢到了同一套表达中。

![Correspondence between mainstream operations and einops](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-mainstream-operations.webp)

## 核心原语实战与网络层封装

### 三大原语的常见工程惯用法

当 `rearrange` 的首个参数是张量列表 `list[Tensor]` 时，列表本身会被视作左侧第 0 个逻辑轴。不需要再纠结调 `stack` 还是 `cat`：列表轴在右侧独立存在就是堆叠，并入括号就是拼接：

```python
# 1) 列表轴 views 独立保留 -> 等价于 stack 后再交换维度: 4 个 (b, c, h, w) -> (b, 4, c, h, w)
multi_view = rearrange([x1, x2, x3, x4], 'views b c h w -> b views c h w')

# 2) 列表轴 views 并入通道括号 (views c) -> 等价于沿通道维 concat: 4 个 (b, c, h, w) -> (b, 4*c, h, w)
concat_channels = rearrange([x1, x2, x3, x4], 'views b c h w -> b (views c) h w')
```

`reduce` 接收内置归约名（`'sum'`、`'mean'`、`'max'`、`'min'`、`'prod'`、`'any'`、`'all'`），也支持形如 `Callable[[Tensor, tuple[int, ...]], Tensor]` 的自定义归约函数。它按 $y_{A_R} = \rho_{A_L \setminus A_R}(x_{A_L})$ 消去右侧未出现的轴。配合左侧拆轴，可以一行写出池化与分组统计：

```python
from einops import reduce

# 1) 全局平均池化 (Global Average Pooling): 消去 h 和 w，(b, c, h, w) -> (b, c)
gap = reduce(x, 'b c h w -> b c', 'mean')

# 2) 2x2 步长为 2 的最大池化 (MaxPool2d): 将高宽拆为网格 (h, w) 与核窗口 (kh, kw)，消去 (kh, kw)
max_pooled = reduce(x, 'b c (h kh) (w kw) -> b c h w', 'max', kh=2, kw=2)

# 3) GroupNorm / InstanceNorm 组内均值统计：用 1 保留空间与组内通道单位轴，便于后续直接广播相减
group_mean = reduce(
    x,
    'b (groups group_c) h w -> b (groups 1) 1 1',
    'mean',
    groups=32,
)
```

`repeat` 则借圆括号内的 C-order 顺序直接区分元素原地重复（`repeat_interleave`）与整段平铺（`tile`）。新增轴 `r` 放右侧 `(w r)` 时 `r` 变化最快，每个元素原地连续重复；放左侧 `(r w)` 时则是整段循环平铺：

```python
from einops import repeat

# 1) 新增轴 r 在右侧 (w r)，r 变化最快 -> 每个元素原地连续重复 r 次: [a, a, b, b, c, c]
interleaved = repeat(x, 'h w -> h (w r)', r=2)

# 2) 新增轴 r 在左侧 (r w)，w 变化最快 -> 整段序列整体平铺 r 遍: [a, b, c, a, b, c]
tiled = repeat(x, 'h w -> h (r w)', r=2)

# 3) 2x 最近邻图像上采样 (Nearest-Neighbor Upsampling): 高和宽方向同时原地重复 2 次
upsampled = repeat(img, 'b c h w -> b c (h 2) (w 2)')
```

### 多模态 pack 与多字符 einsum

在多模态 Transformer 中，输入常混杂不同秩的张量，例如 `(b, c)` 的全局 `cls_token`、`(b, h, w, c)` 的视觉特征图和 `(b, t, c)` 的文本序列。传统做法需要手写 `reshape`、记录切片长度并在 Attention 结束后逐段切回。`pack` 用 `*` 匹配除首尾共享轴外的任意中间维度，展平拼接为总长 $P = \sum_i \prod_j n_{i,j}$ 的统一序列，同时返回各张量原始中间形状 `packed_shapes` 供 `unpack` 无损还原：

```python
from einops import pack, unpack

# 输入形状分别为: (b, c), (b, h, w, c), (b, t, c)
# pack 自动计算出 packed_shapes = [(), (h, w), (t,)]，并输出统一序列 (b, 1 + h*w + t, c)
sequence, packed_shapes = pack([cls_token, image_grid, text_tokens], 'b * c')

# 统一送入标准 Transformer 层做跨模态自注意力交互
sequence = transformer_block(sequence)

# 前向结束后，直接传入同批次生成的 packed_shapes，一行无损还原各自的 2D / 4D / 3D 形状！
cls_out, image_out, text_out = unpack(sequence, packed_shapes, 'b * c')
```

原生 `torch.einsum('bqhd,bkhd->bhqk', q, k)` 限制每个轴只能用单字母，在高维缩并时容易写串。`einops.einsum` 支持多字符单词轴名，并将 Pattern 字符串置于参数末尾：

```python
from einops import einsum

# 1) 多头注意力 QK^T 缩并: s_{b,h,q,k} = \sum_d q_{b,q,h,d} \cdot k_{b,k,h,d}
scores = einsum(
    q, k,
    'batch query head dim, batch key head dim -> batch head query key',
)

# 2) 支持省略号多态的批量矩阵映射与方阵求迹 (Trace)
projected = einsum(weight, x, 'out_dim in_dim, ... in_dim -> ... out_dim')
matrix_trace = einsum(square_mat, 'idx idx ->')
```

### 模块封装与 EinMix 线性层

在 `nn.Sequential` 中嵌入维度变换或池化时，可直接使用 `einops.layers.torch` 中的 `Rearrange` 和 `Reduce`。针对 MLP-Mixer 这类需要在特定维度（如空间 Token 维或分组通道维）执行线性投影的结构，框架还提供了带可学习权重的 `EinMix` 层：

```python
from torch import nn
from einops.layers.torch import Rearrange, Reduce, EinMix

# 1) 将维度重排与池化直接嵌入 nn.Sequential
patch_embed = nn.Sequential(
    Rearrange('b c (h ph) (w pw) -> b (h w) (ph pw c)', ph=16, pw=16),
    nn.LayerNorm(16 * 16 * 3),
    nn.Linear(16 * 16 * 3, 768),
)

# 2) 使用 EinMix 一行实现 MLP-Mixer 的跨 Token 空间混合层 (无需手写 transpose + Linear + transpose)
token_mixer = EinMix(
    'b tokens channels -> b mixed_tokens channels',
    weight_shape='tokens mixed_tokens',
    bias_shape='mixed_tokens',
    tokens=196,
    mixed_tokens=196,
)
```

从 [`einops/layers/_einmix.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/layers/_einmix.py) 可以看到，`EinMix` 在初始化时根据 `weight_shape` 与 `bias_shape` 计算扇入度，完成均匀分布初始化。前向则编译为三步管线：前置拆轴 `rearrange`、底层单字母 `einsum` 缩并，以及后置合轴 `rearrange` 加偏置广播。

## 经典网络架构重构案例

### 视觉特征重排与通道混洗

Vision Permutator 需要分别沿高度和宽度方向对分段通道特征做线性混合。原始实现使用了两段独立的下标置换与 `reshape`；改写为 Einops 后，两个方向的代码只差 Pattern 中 `h` 与 `w` 的互换。

![Vision Permutator case study](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-vision-permutator-case-study.webp)

```python
# 沿高度方向 (h) 混合分段特征: 将 h 并入线性层作用的最后一维 (h s)
x_h = rearrange(x, 'b h w (n s) -> b n w (h s)', s=s)
x_h = rearrange(proj_h(x_h), 'b n w (h s) -> b h w (n s)', s=s)

# 沿宽度方向 (w) 混合分段特征: 仅需交换上面两行中的 h 与 w
x_w = rearrange(x, 'b h w (n s) -> b n h (w s)', s=s)
x_w = rearrange(proj_w(x_w), 'b n h (w s) -> b h w (n s)', s=s)
```

ShuffleNet 的通道混洗需要把通道维拆为 `groups × channels_per_group`、转置后再展平。对比原生 PyTorch 四步调用与 Einops 单行声明：

```python
# 原生 PyTorch 写法：需手动计算整除、记忆维度下标 1 和 2，并显式处理 contiguous
batch, channels, height, width = x.shape
x_old = x.view(batch, groups, channels // groups, height, width)
x_old = x_old.transpose(1, 2).contiguous().view(batch, channels, height, width)

# Einops 写法：将 (groups c_per_group) 翻转为 (c_per_group groups)
x_new = rearrange(
    x,
    'b (groups c_per_group) h w -> b (c_per_group groups) h w',
    groups=groups,
)
```

### 可逆空间变换与 C-order 陷阱

在流模型 Glow 的 `squeeze`（Space-to-Depth）与 `unsqueeze`（Depth-to-Space）中，原生写法的正逆 `transpose` 分别是 `(0, 1, 4, 2, 5, 3)` 和 `(0, 3, 4, 1, 5, 2)`，仅靠肉眼很难验证两者是否互逆。用 Einops 表达时，**逆变换只需把箭头左右两侧的字符串直接对调**。

![Glow reversible squeeze and unsqueeze](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-glow-reversible-rearrangement.webp)

```python
def space_to_depth(x, factor=2):
    # 正向：把 2x2 空间子块 (fh, fw) 折叠进通道维
    return rearrange(x, 'b c (h fh) (w fw) -> b (c fh fw) h w', fh=factor, fw=factor)

def depth_to_space(y, factor=2):
    # 逆向：直接将箭头左右两侧对调，保证代数可逆
    return rearrange(y, 'b (c fh fw) h w -> b c (h fh) (w fw)', fh=factor, fw=factor)
```

ViT 的 Patchify 与 Unpatchify 同样满足这种对称性：

```python
# Patchify: (b, 3, 224, 224) -> (b, 14*14, 16*16*3) = (b, 196, 768)
patches = rearrange(
    images,
    'b c (grid_h patch_h) (grid_w patch_w) -> b (grid_h grid_w) (patch_h patch_w c)',
    patch_h=16, patch_w=16,
)

# Unpatchify: 交换箭头两侧，将生成的 Patch 序列无损拼回完整图像
restored = rearrange(
    patches,
    'b (grid_h grid_w) (patch_h patch_w c) -> b c (grid_h patch_h) (grid_w patch_w)',
    grid_h=14, grid_w=14, patch_h=16, patch_w=16, c=3,
)
```

加载开源预训练 ViT 或 MAE 权重时，务必核对末尾括号写的是 `(patch_h patch_w c)` 还是 `(c patch_h patch_w)`。两者维度长度都是 768，但前者按像素 RGB 交错，后者按通道平面排列；如果与预训练线性投影层的权重顺序不一致，运行期不会报错，提取出的特征却会完全错位。

### 多头注意力全链路重构

论文附录对比了多头注意力的原生写法与 Einops 重构版本。

![Multi-head attention case study](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-multi-head-attention-case-study.webp)

组合 `rearrange` 与 `einsum`，拆头、点积、加权聚合与并头可以写成五步直白的代码：

```python
from einops import einsum, rearrange

# 1) 拆头：将融合通道维拆解为显式的 head 与 dim 轴
q = rearrange(q, 'b query (head dim) -> b head query dim', head=heads)
k = rearrange(k, 'b key   (head dim) -> b head key   dim', head=heads)
v = rearrange(v, 'b key   (head dim) -> b head key   dim', head=heads)

# 2) 沿 dim 轴点积缩并，得到注意力矩阵 (b, head, query, key)
scores = einsum(q, k, 'b head query dim, b head key dim -> b head query key') / (q.shape[-1] ** 0.5)
attn = scores.softmax(dim=-1)

# 3) 沿 key 轴加权聚合 Value，并将 head 与 dim 重新合并回特征维
out = einsum(attn, v, 'b head query key, b head key dim -> b head query dim')
out = rearrange(out, 'b head query dim -> b query (head dim)')
```

## 两阶段编译器源码精读

### 词法解析与 AnonymousAxis

无论是 `rearrange`、`reduce` 还是 `repeat`，在 [`einops/einops.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py) 中都会汇总到同一条两阶段编译管线：

```text
用户调用: reduce(x, 'b c (h kh) (w kw) -> b h w c', 'mean', kh=2, kw=2)
  │
  ├─► Stage 0: get_backend(x) ──► 识别框架后端 (如 TorchBackend)，获取输入秩 ndim = 4
  │
  ├─► Stage 1 [静态编译，一级 LRU 缓存 (maxsize=256)]:
  │     _prepare_transformation_recipe(pattern, operation='mean', axes_names=('kh','kw'), ndim=4)
  │       ├── ParsedExpression(left) & ParsedExpression(right) 词法扫描与括号语法树解析
  │       ├── 校验集合不变量 (A_R ⊂ A_L) 与单复合轴最多 1 个未知因子约束
  │       └── 产出与具体图像分辨率无关的静态配方 TransformRecipe
  │
  ├─► Stage 2 [运行时形状解算，二级 LRU 缓存 (maxsize=1024)]:
  │     _reconstruct_from_shape(recipe, shape=(8, 64, 32, 32), axes_dims=(2, 2))
  │       ├── 解出全部 6 个基本轴长度: b=8, c=64, h=16, kh=2, w=16, kw=2
  │       └── 代数化简产出五步算子参数: (init_shapes, axes_reordering, reduced_axes, added_axes, final_shapes)
  │
  └─► Stage 3 [后端原语执行]:
        _apply_recipe(backend, x, ...) ──► 依次调用 backend.reshape / transpose / reduce
```

管线起点是 [`einops/parsing.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/parsing.py#L10-L133) 中的 `ParsedExpression`。它对箭头两侧分别做单趟扫描，产出基本轴集合 `identifiers` 和二维嵌套列表 `composition`。外层列表对应物理维，内层列表记录构成该维的基本轴顺序，空列表 `[]` 代表单位轴：

```python
left.composition = [
    ['b'],          # 第 0 维：单一基本轴 b
    ['c'],          # 第 1 维：单一基本轴 c
    ['h', 'kh'],    # 第 2 维：复合轴 (h kh)
    ['w', 'kw'],    # 第 3 维：复合轴 (w kw)
]
```

在 [`parsing.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/parsing.py#L10-L24) 中处理大于 1 的整数匿名轴有一个细节：如果把 `reduce(x, 'b (h 2) (w 2) -> b h w', 'max')` 里的两个 `2` 直接存成整数或字符串，集合校验会误判单侧出现重复轴名。解析器因此为每个大于 1 的整数新建独立的 `AnonymousAxis("2")` 实例，且故意不重写 `__eq__`，让 Python 按对象内存地址 `id` 比较身份。于是两个匿名轴各自拥有长度 `2`，既不冲突，也不会被错误配对转置。

### 静态 TransformRecipe 推演

拿到左右两个 `ParsedExpression` 后，[`einops/einops.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py#L290-L459) 的 `_prepare_transformation_recipe()` 开始构建静态 [`TransformRecipe`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py#L114-L152)。以 `reduce(x, 'b c (h kh) (w kw) -> b h w c', 'mean', kh=2, kw=2)` 为例，编译步骤如下。

编译器先扫描左侧基本轴并分配连续编号：`0: b`、`1: c`、`2: h`、`3: kh`、`4: w`、`5: kw`。接着对照关键字参数 `('kh', 'kw')`，将每个输入物理维拆分为已知轴和未知轴列表。第 0、1 维各自只有 1 个未知轴，第 2 维 `(h kh)` 记为 `known=[3], unknown=[2]`，第 3 维 `(w kw)` 记为 `known=[5], unknown=[4]`。每个物理维都满足最多 1 个未知轴的约束。

随后编译器对照右侧 `'b h w c'` 重排基本轴。需要保留的输出轴 `[0, 2, 4, 1]` 放在前面，待归约轴 `[3, 5]` 统一移到末尾。由此产出置换数组 `axes_permutation = [0, 2, 4, 1, 3, 5]` 与归约起始点 `first_reduced_axis = 4`。归约消去末尾两维后，剩余 4 个轴直接对应输出物理维 `output_composite_axes = [[0], [1], [2], [3]]`。

汇总后的 [`TransformRecipe`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py#L114-L152) 七个静态属性如下：

| `TransformRecipe` 属性 | 物理含义 | 本例编译值 |
| --- | --- | --- |
| `elementary_axes_lengths` | 基本轴静态长度或未知占位 | `[Unknown, Unknown, Unknown, Arg(kh), Unknown, Arg(kw)]` |
| `axis_name2elementary_axis` | 关键字参数名到基本轴编号映射 | `{'kh': 3, 'kw': 5}` |
| `input_composition_known_unknown` | 各输入物理维的 `(已知轴, 未知轴)` | `[([], [0]), ([], [1]), ([3], [2]), ([5], [4])]` |
| `axes_permutation` | 拆轴后重排为“输出序 + 尾部归约序” | `[0, 2, 4, 1, 3, 5]` |
| `first_reduced_axis` | 置换后尾部待归约轴起始下标 | `4`（对应 `kh` 与 `kw`） |
| `added_axes` | `repeat` 新增广播轴位置映射 | `{}`（本例非 `repeat`） |
| `output_composite_axes` | 归约或广播后各输出物理维包含的轴 | `[[0], [1], [2], [3]]` |

### 运行时解算与五步执行流水线

当真实形状 `x.shape = (8, 64, 32, 32)` 且 `kh=2, kw=2` 进入 [`_reconstruct_from_shape_uncached()`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py#L155-L225) 时，求解器对每个物理维 $d$ 计算已知轴乘积 $P_{\text{known}} = \prod_{i \in K_d} n_i$ 并校验整除性。物理维 2 的长度为 32，除以已知 `kh = 2` 解出 `h = 16`，同理得全部 6 个基本轴长度 `[8, 64, 16, 2, 16, 2]`。

随后 [`_apply_recipe()`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py#L230-L252) 执行最多五步的通用后端流水线：

```python
def _apply_recipe(backend, tensor, reduction_type, axes_dims):
    init_shapes, axes_reordering, reduced_axes, added_axes, final_shapes, n_axes_w_added = (
        _reconstruct_from_shape(recipe, backend.shape(tensor), axes_dims)
    )
    if init_shapes is not None:                       # Step 1. 初次 reshape：把输入复合轴拆成基本轴
        tensor = backend.reshape(tensor, init_shapes)
    if axes_reordering is not None:                   # Step 2. transpose：按目标顺序重排，并把归约轴移到末尾
        tensor = backend.transpose(tensor, axes_reordering)
    if len(reduced_axes) > 0:                         # Step 3. reduce：一次性对尾部待消去轴执行归约
        tensor = _reduce_axes(tensor, reduction_type=reduction_type, reduced_axes=reduced_axes, backend=backend)
    if len(added_axes) > 0:                           # Step 4. add_axes：插入单位轴并 expand/tile 广播 (repeat)
        tensor = backend.add_axes(tensor, n_axes=n_axes_w_added, pos2len=added_axes)
    if final_shapes is not None:                      # Step 5. 最终 reshape：将基本轴合并为目标输出复合轴
        tensor = backend.reshape(tensor, final_shapes)
    return tensor
```

编译期同时内置了代数化简。上述例子在第 3 步归约完尾部 `(4, 5)` 维后，形状已经是 `(8, 16, 16, 64)`，因此编译器直接将 `final_shapes` 设为 `None`，省去最后一次 `reshape`。对于 `rearrange(x, 'a b c d -> (a b) (c d)')` 这类不改变相对顺序的操作，相邻同序轴会被合并，`init_shapes` 与 `axes_reordering` 均为 `None`，最终坍缩为单次 `backend.reshape`。

## 缓存、惰性后端与图编译

### 两级 LRU 缓存与开销实测

为了避免高频训练循环反复解析字符串，[`einops/einops.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/einops.py) 在两个阶段分别挂了 `@functools.lru_cache`。一级缓存修饰 `_prepare_transformation_recipe`，上限 `256`，键为 `(pattern, operation, axes_names_tuple, ndim)`。同一条 Pattern 在进程生命周期中只编译一次。二级缓存修饰 `_reconstruct_from_shape`，上限 `1024`，键为 `(recipe, shape_tuple, axes_dims_tuple)`。在固定 Batch 与分辨率的训练步中，框架直接查表跳过解算，直达后端原语。

论文附录在极小 NumPy 数组上测量了缓存加速比，并统计了重构流行视觉仓库后的代码精简效果：

![Einops caching and applicability study](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-caching-and-flexibility.webp)

构造 10,000 个互不相同的 Pattern 击穿缓存时，总耗时 `663 ms`；在命中缓存的真实训练路径下，10,000 次调用仅耗 **`37.1 ms`**，单次调度开销约 `3.7 微秒`，加速接近 18 倍。

### 惰性后端分发与最小契约

`pip install einops` 不附带任何深度学习框架依赖，却能在运行时直接操作 PyTorch、JAX、TensorFlow、CuPy、Paddle、tinygrad 与 Apple MLX 张量。秘密在于 [`einops/_backends.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/_backends.py) 的惰性分发器 `get_backend`：

```python
_type2backend: Dict[type, AbstractBackend] = {}

def get_backend(tensor) -> AbstractBackend:
    _type = type(tensor)
    result = _type2backend.get(_type, None)
    if result is not None:
        return result

    for framework_name, backend in list(_loaded_backends.items()):
        if backend.is_appropriate_type(tensor):
            _type2backend[_type] = result = backend
            return result

    # 仅遍历那些 framework_name 已经存在于 sys.modules 中的 AbstractBackend 子类！
    for BackendSubclass in AbstractBackend.__subclasses__():
        if BackendSubclass.framework_name in sys.modules:
            backend = BackendSubclass()
            _loaded_backends[BackendSubclass.framework_name] = backend
            if backend.is_appropriate_type(tensor):
                _type2backend[_type] = result = backend
                return result
```

`import einops` 从不主动导入重型框架，只在目标框架已进入 `sys.modules` 时才实例化对应子类。识别完成后，框架将 `type(tensor) -> backend` 缓存在 `_type2backend` 字典中，实现 $O(1)$ 热路径查表。面对各框架迥异的原生接口，`AbstractBackend` 只定义了 `shape`、`reshape`、`transpose`、`reduce`、`add_axes`、`stack_on_zeroth_dimension`、`concat`、`einsum` 等 9 个最小方法。新增 `MLXBackend` 这类适配器，通常只需几十行代码。

![Backend API comparison](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-backend-api-comparison.webp)

针对实现了 `__array_namespace__()` 的 Python Array API 标准数组库，[`einops/array_api.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/array_api.py) 也提供了标准命名空间直连实现。

### PyTorch 编译图与动态形状

在 PyTorch 2.x 中使用 `rearrange` 不会导致 `torch.compile` 出现图断裂。[`einops/_torch_specific.py`](https://github.com/arogozhnikov/einops/blob/8e911db71f2e693a0c434b041180388c685ed06f/einops/_torch_specific.py) 针对不同版本做了两层适配。在 PyTorch 2.0～2.7 中，`allow_ops_in_compiled_graph()` 将核心原语注册进 `torch._dynamo.allow_in_graph`。从 PyTorch 2.8 起，Dynamo 原生支持追踪 `@lru_cache` 与内部字典，可直接穿透 `_apply_recipe` 把 `reshape` 与 `permute` 捕获进 FX Graph，交由 TorchInductor 与前后算子融合。

开启 `torch.compile(dynamic=True)` 时，动态维度在 `tensor.shape` 中表现为符号整数 `torch.SymInt`。`_reconstruct_from_shape_uncached()` 用 `isinstance(length, int)` 区分静态常数与符号维。对符号维跳过仅适用常数的取模断言，直接构造符号整除 `length // known_product`，保持动态形状计算图完整。

## 内存视图、边界与测试规范

### View 与 Copy 的步长判定条件

`rearrange` 返回零拷贝视图（View）还是触发物理内存拷贝（Copy），取决于张量的步长连续性。对于形状 $(d_0, \dots, d_{k-1})$、步长 $(s_0, \dots, s_{k-1})$ 的 PyTorch 张量，相邻维度 $i$ 与 $i+1$ 能免拷贝合并的充要条件是：

$$
s_i = d_{i+1} \cdot s_{i+1}
$$

以连续 NCHW 张量 `x = torch.randn(2, 3, 4, 5)`（初始步长 `(60, 20, 5, 1)`）为例，四种常见模式的行为区别如下：

| 调用表达式 | 生成的底层算子序列 | 输出 Stride | 是否拷贝 |
| --- | --- | --- | --- |
| `rearrange(x, 'b c h w -> b h w c')` | `x.permute(0, 2, 3, 1)` | `(60, 5, 1, 20)` | 零拷贝（View）：仅交换元数据下标 |
| `rearrange(x, 'b c h w -> b c (h w)')` | `x.reshape(2, 3, 20)` | `(60, 20, 1)` | 零拷贝（View）：$s_2 = 5 = 5 \times 1$ 连续 |
| `rearrange(x, 'b c h w -> b (h w) c')` | `x.permute(0, 2, 3, 1).reshape(2, 20, 3)` | `(60, 1, 20)` | 零拷贝（View）：转置后 `h`、`w` 步长仍连续 |
| `rearrange(x, 'b c h w -> b h (w c)')` | `x.permute(0, 2, 3, 1).reshape(2, 4, 15)` | `(60, 15, 1)` | 触发物理 Copy：转置后 `w`、`c` 步长为 `1` 和 `20` 不连续 |

论文在 Multi-Head Attention、Vision Permutator 与 Glow Unsqueeze 上对比了原生手写代码与 Einops 在 CPU、GPU 和 JIT 模式下的吞吐表现：

![Einops performance comparison](/images/blog/einops-clear-reliable-tensor-manipulations/einops-paper-performance-table.webp)

常规训练批次下，由于两级缓存抹平了 Python 调度开销，且生成的底层算子序列与手写版本一致，两者性能处于同一水平。

### 互质素数与 arange 单元测试

当特征图是正方形 $H = W = 14$ 或批次与头数相等时，把两个等长轴写反不会引发形状报错。编写模型重构测试时，**应使用两两互不相同的素数作为基本轴长，并用递增序列 `np.arange` 校验元素级等价性与正逆可逆性**：

```python
import numpy as np
import pytest
from einops import EinopsError, einsum, pack, rearrange, reduce, repeat, unpack

def test_einops_structural_invariants_and_roundtrip():
    # 1) 使用两两互质的轴长 (b=2, c=3, h=5, w=7) + arange，确保任何两轴写反都会导致数值断言失败
    x = np.arange(2 * 3 * 5 * 7).reshape(2, 3, 5, 7)
    np.testing.assert_array_equal(rearrange(x, 'b c h w -> b h w c'), x.transpose(0, 2, 3, 1))
    np.testing.assert_array_equal(reduce(x, 'b c h w -> b c', 'sum'), x.sum(axis=(2, 3)))
    np.testing.assert_array_equal(
        repeat(x, 'b c h w -> b copies c h w', copies=11),
        np.repeat(x[:, None], 11, axis=1),
    )

    # 2) 使用非对称网格 (h=3 != w=2, ph=5 != pw=7) 验证 Patchify / Unpatchify 的严格可逆性
    images = np.arange(2 * 3 * (3 * 5) * (2 * 7)).reshape(2, 3, 15, 14)
    patches = rearrange(images, 'b c (h ph) (w pw) -> b (h w) (ph pw c)', ph=5, pw=7)
    restored = rearrange(patches, 'b (h w) (ph pw c) -> b c (h ph) (w pw)', h=3, w=2, ph=5, pw=7, c=3)
    np.testing.assert_array_equal(restored, images)

    # 3) 验证异构 Rank 的 pack / unpack 无损还原与多字符 einsum 缩并精度
    inputs = [np.zeros((2, 5)), np.ones((2, 3, 5)), np.full((2, 4, 7, 5), 2.0)]
    packed, ps = pack(inputs, 'b * c')
    for before, after in zip(inputs, unpack(packed, ps, 'b * c')):
        np.testing.assert_array_equal(before, after)

    q = np.random.default_rng(0).normal(size=(2, 5, 3, 7))
    k = np.random.default_rng(1).normal(size=(2, 11, 3, 7))
    np.testing.assert_allclose(
        einsum(q, k, 'batch query head dim, batch key head dim -> batch head query key'),
        np.einsum('bqhd,bkhd->bhqk', q, k),
    )

    # 4) 验证破坏整除契约时精准抛出 EinopsError
    with pytest.raises(EinopsError):
        rearrange(np.zeros((2, 197, 8)), 'b (h w) c -> b h w c', h=14)
```

### 运行时边界与生态取舍

Einops 的运行时检查只作用于单次调用的局部契约，清楚它能拦住和拦不住的范围同样关键：

| 错误类型 | 能否拦截 | 说明 |
| --- | --- | --- |
| 输入 Rank 不符 | 能 | 3D 张量传入 `'b c h w -> ...'` 时立即报错 |
| 基本轴丢失或未传新增轴长 | 能 | 编译入口按集合不变量拦截 |
| 复合轴无法整除 | 能 | 含 `[CLS]` 的 197 维按 `h=14` 拆解时报错 |
| 两个等长轴写反（$H = W$） | 不能 | 乘积与整除均合法，会静默通过 |
| 调用点写错输入布局语义 | 不能 | 上游是 NHWC 却声明为 `'b c h w'`，只要可整除就继续执行 |
| 跨函数边界的轴标签漂移 | 不能 | Einops 不在 Tensor 对象上持久化保存轴名 |

放回 Python 张量编程生态来看，Einops 并不替代所有维度工具，而是与其他方案互补：

| 工具 | 作用位置 | 解决的问题 | 协作与取舍 |
| --- | --- | --- | --- |
| 原生位置 API | 算子内部 | 简单单步维度操作 | `x.T` 或 `x.mean(-1)` 保持原生更简洁；多步拆合与转置改用 Einops |
| `jaxtyping` + `beartype` | 函数签名边界 | 用类型注解检查入参与返回值形状契约 | 用 `jaxtyping` 守函数边界，用 Einops 写函数体内部变换 |
| `xarray` / NamedTensor | 对象生命周期 | 将轴名作为元数据绑定在数组对象上 | 适合地学与表格分析；密集深度算子链中侵入性偏高 |
| `einx` | 算子内部 | 将类 Einstein 语法扩展到广播加减、Gather 与 `vmap` | 表达力更广；Einops 保持更小的正交原语集以降低学习与维护成本 |

使用 Einops 需要注意两条工程边界。其一，对二维转置或末尾单轴求和等简单操作不必强行改写，过度封装反而拉低局部可读性；其二，由于 Pattern 本质上是单点字符串契约，跨模块接口仍需要借助 `jaxtyping` 注解与非对称素数单测来补齐静态与语义防线。在这些边界内，把隐式下标收拢成可校验的轴语义声明，带来的代码可读性与重构安全性远高于它微秒级的调度开销。

## 参考资料

- Alex Rogozhnikov, [Einops: Clear and Reliable Tensor Manipulations with Einstein-like Notation (ICLR 2022 Oral)](https://openreview.net/forum?id=oapKSVM2bcj)
- [Einops Official Documentation & Tutorials](https://einops.rocks/)
- [`arogozhnikov/einops` GitHub Repository (`v0.8.2`, commit `8e911db`)](https://github.com/arogozhnikov/einops/tree/8e911db71f2e693a0c434b041180388c685ed06f)
- Alex Rogozhnikov, [Retrospective thoughts on einops](https://arogozhnikov.github.io/2023/07/13/retrospective-thoughts-on-einops.html), 2023
- [Python Array API Standard](https://data-apis.org/array-api/latest/)
- [einx: Universal Tensor Operations in Einstein-Inspired Notation (ICLR 2026)](https://openreview.net/forum?id=QqvQ3iAdpC)
