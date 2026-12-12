---
title: "OpenSPG KAG 论文精读：知识增强生成、逻辑形式推理与专业领域问答"
description: "从 KAG 论文与 OpenSPG/KAG v0.8.0 源码双线精读 LLMFriSPG、知识-文本互索引、语义对齐、逻辑形式引导混合推理和专业知识服务工程实现"
pubDate: "2026-07-13T16:33:46+08:00"
updatedDate: "2026-07-13T16:33:46+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Knowledge Graph"
  - "RAG"
  - "Knowledge Augmented Generation"
  - "OpenSPG"
  - "Code Reading"
draft: false
---

在通用文档检索或简单问答中，基于切块与向量相似度的 Naive RAG 通常够用。进入医疗指南、政务政策、金融尽调或法律合规等专业场景后，单靠向量距离找片段会频繁失效。

政策条款里常出现“A 类补贴适用于年营收低于 2000 万元的科技型中小企业，但软件外包企业除外”这类结构，向量空间里“适用”与“除外”距离极近，检索器很容易把相反条款一并捞回。面对跨文档多跳问题，单步向量检索连中间实体是什么都不知道，无法召回下一跳证据；涉及年份差值或集合交并时，语言模型在自由文本里心算也容易出错。

蚂蚁集团与浙江大学提出的 [KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation](https://arxiv.org/abs/2409.13731v3)（开源仓库 [OpenSPG/KAG](https://github.com/OpenSPG/KAG) 与 [OpenSPG](https://github.com/OpenSPG/openspg)）将符号知识工程接入大模型推理链。在 HotpotQA、2WikiMultiHopQA 与 MuSiQue 上，KAG 相比同基座 IRCoT + HippoRAG 分别取得 **`+12.5`、`+19.1` 和 `+12.2` 个百分点**的 F1 提升。本文结合论文与 `v0.8.0` 源码，拆解其三层互索引、概念对齐与逻辑形式求解机制。

## 系统全景与工程分层

![KAG framework](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig01-framework.webp)

专业知识问答需要在三项互相牵制的目标之间做平衡。知识准确性要求把否定条件、适用范围和业务约束从概率模糊性中剥离出来。信息完整性要求保留文档里的前置定语和例外但书，避免压成三元组后丢失原文语境。逻辑严密性则要求多跳步骤间有明确的变量依赖和确定性数值计算。收紧专家 Schema 会拖慢建库并丢掉长尾事实，放开文本召回会引入噪声，增加反思轮次又会拉高在线延迟。

KAG 将系统拆为离线构建 KAG-Builder、在线求解 KAG-Solver 与模型能力增强 KAG-Model 三个子系统。KAG-Builder 接收领域文档、结构化数据、专家 Schema 与概念规则，完成语义切块、实体事件关系抽取、概念挂载与消歧融合，写入图存储和向量索引。KAG-Solver 接收提问后，先由 Planner 编译成带变量绑定的逻辑形式序列，再由 Reasoner 调度图检索、混合检索或算术逻辑算子，将中间结论沉淀到全局 Memory。若 Judge 判定证据不足，系统生成补充查询进入下一轮，直到满足终止条件后由 Generator 输出答案。KAG-Model 则从 NLU、NLI、NLG 三个维度强化开源基座，同时服务离线构图与在线求解。

在代码仓库层面，固定到 [`OpenSPG v0.8`](https://github.com/OpenSPG/openspg/tree/ceeb3ef549df79ca4c4878e7ff452c73584991f3) 与 [`KAG v0.8.0`](https://github.com/OpenSPG/KAG/tree/de777280584fec0c3d888804eaafa86f169f13db) 来看，两者的系统分层如下：

```text
KAG Builder / Solver (kag/*)
      |
      | SPGServerBridge / knext client
      v
OpenSPG Server :8887 (openspg/*)
  |          |          |
MySQL      Neo4j      MinIO
metadata   graph      objects
```

OpenSPG 是底层的可编程知识图谱服务。单机环境由 `:8887` 服务端、保存元数据的 MySQL、承载图数据的 Neo4j 以及对象存储 MinIO 组成。KAG 通过 [`SPGServerBridge`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/bridge/spg_server_bridge.py) 和 `knext` 客户端接入 OpenSPG，在上层实现互索引构建链、六类索引管理器 `KAGIndexManager` 以及静态与迭代求解管线。

## LLMFriSPG 与三层互索引

### 混合约束模型与三类属性

领域知识图谱构建长期困在两个极端之间。全靠专家预定义 Schema 结构干净、适合规则推理，但建模周期长，文档中大量未预先建模的长尾信息会被直接丢弃。完全放手让大模型做无约束开放抽取（OpenIE）自动化程度高，抽出的关系名和概念粒度却杂乱无章，难以执行稳定的图查询。

为了把专家约束与开放覆盖揉进同一张图，论文提出 LLMFriSPG，将其形式化为四元组：

$$
M=\{T,\rho,C,L\}.
$$

其中 $T$ 是包含 `EntityType`、`EventType` 等定义的类型集合，$\rho$ 是属性与关系的声明契约，$C$ 是独立于具体文档的领域概念集合与上下位语义树，$L$ 是可执行逻辑规则。

![LLMFriSPG](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig02-llmfriendly-spg.webp)

具体到任意类型 $t \in T$，其属性与关系集合拆分为三个互补子集 $p_t=\{p_t^c,p_t^f,p_t^b\}$。专家预定义静态属性 $p_t^c$ 负责药品批准文号、禁忌人群或法定办理时限等强约束字段，支撑精确过滤和 DSL 规则推理。运行时动态属性 $p_t^f$ 在抽取阶段由大模型按需补充，承接专家未枚举的长尾事实。

系统内建属性 $p_t^b$ 则是衔接图谱与大模型的桥梁，强制每个实例节点和关系维护四项元数据。`supporting_chunks` 记录产出该节点的原文块 ID 列表；`description` 在类型级解释领域定义，在实例级结合段落生成消歧描述。`summary` 汇总实例在当前段落的核心事实；`belongTo` 将具体实例如 `Chamber` 向上挂载到概念图中的标准概念如 `Legislative Body`。

### 三层表征与双向互索引

![Three-layer knowledge representation](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig03-knowledge-layering.webp)

围绕这套属性契约，KAG 将知识空间划分为三个层次，并在图数据库如 Neo4j、TuGraph 与向量存储如 Milvus、ElasticSearch 之间建立双向互索引（Mutual Indexing）：

| 知识层级 | 记法 | 承载内容 | 在线求解分工 |
| --- | --- | --- | --- |
| 强约束专业图谱层 | $KG_{cs}$ | 遵循预定义 Schema 的实体、标准属性与逻辑规则 | 业务规则校验、精确属性过滤与高置信度路径推理 |
| 开放信息图谱层 | $KG_{fr}$ | 开放抽取的实体、事件、动态三元组及概念语义边 | 跨段落长尾关联与基于 `belongTo` / `isA` 的概念导航 |
| 原始文本分块层 | $RC$ | 语义切分的原始文档段落、表格与章节树 | 完整保留原始措辞与例外条件，在图覆盖不足时回退核验 |

在线检索游标可以在三层间双向穿行：

```text
正向下钻（从结构到原文）：
  Query Mention -> Concept (C) -> Instance/Event (KG_cs / KG_fr) -> SPO Path -> supporting_chunks -> Raw Chunk (RC)

反向升维（从原文到结构）：
  Query Embedding -> Raw Chunk (RC) -> Extracted Entities -> Concept / 1-hop Neighboring Facts (KG_fr / KG_cs)
```

只建单向的 `Entity -> Chunk` 时，口语化提问一旦未能直接命中图实体，就无法先借向量召回原文再转入图谱做多跳扩展。反过来若只有 `Chunk -> Entity`，图谱推导出多跳路径后也无法拉回原始段落核查前置条件。**双向互索引配合跨版本稳定的 `chunk_id`**，把结构化推理与原文证据闭环连在了一起。

## 离线构建与概念图对齐

![KAG Builder pipeline](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig04-builder-pipeline.webp)

### 声明式构建链与级联抽取

在 [`KAG v0.8.0`](https://github.com/OpenSPG/KAG/tree/de777280584fec0c3d888804eaafa86f169f13db) 源码中，[`BuilderMain`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/builder/main_builder.py) 与 [`default_chain.py`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/builder/default_chain.py) 用操作符重载组织离线构建流水线：

```python
pipeline = (
    reader
    >> splitter
    >> extractor
    >> vectorizer
    >> postprocessor
    >> writer
)
pipeline.invoke(input_data)
```

源码预置三条主链：面向结构化表的 `DefaultStructuredBuilderChain`、面向非结构化文档的 `DefaultUnstructuredBuilderChain` 以及导入先验本体和概念树的 `DomainKnowledgeInjectChain`，由 `ThreadPoolExecutor` 并发执行。

切块质量直接决定后续抽取和溯源的准确性。按固定字符数切分容易把表格表头与表体劈开，或把“除非存在以下情形”与列举项拆进不同片段，导致抽出的条件方向完全相反。`kag/builder/component/splitter` 提供了 `outline`、`semantic`、`pattern` 与 `length` 组合策略，并为每个 Chunk 生成绑定文档 ID、章节路径 `title_path` 与确定性哈希的 `chunk_id`，避免文档局部修订时全量图的 `supporting_chunks` 引用悬空。

拿到语义完整的 Chunk 后，KAG 采用“实体 $\rightarrow$ 事件 $\rightarrow$ 关系”的三阶段级联抽取，而不是一步让模型吐出所有三元组。第一阶段识别命名实体与专业术语集 $E$，同步生成实例级 `description`、`summary` 和 `semanticType`。第二阶段以这些实体为锚点抽取事件集 $EV$ 及其时间、地点与角色要素。第三阶段在实体与事件候选对间迭代抽取关系集 $R$，并把当前 `chunk_id` 写入所有产出节点和边的 `supporting_chunks`。

![Builder example](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig05-builder-example.webp)

以美国政治历史文档的抽取网络为例，人物、政党、议会和历史事件落为底层实例节点，向上经 `belongTo` 连向 `Political Party`、`Legislative Body`、`Government Agency` 等概念节点，向下经 `supporting_chunks` 连回原段落。`v0.8.0` 的 `kag/builder/component/extractor` 进一步拆分出 `schema_constraint_extractor.py`、`schema_free_extractor.py`、`atomic_query_extractor.py`、`knowledge_unit_extractor.py`、`table_extractor.py` 和 `outline_extractor.py`，按文档形态生成不同粒度的索引单元。

### 六类语义关系与双阶段对齐

未经对齐的开放图谱在多跳查询上往往表现不佳，主要卡在三类错位上。向量相似度天然对称（$\cos(A,B) = \cos(B,A)$），区分不了 `wheel isPartOf car` 与反向表述的语义方向。不同文档把同一对象写成“美国众议院”“下议院”或“立法机构”，OpenIE 会建成彼此孤立的节点，导致跨文档路径中断。通用模型也不了解特定行业的政策分类层级，比如某地医保目录里“视觉障碍补贴”与“晶状体混浊手术”的归属关系。

![Semantic relations](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table02-semantic-relations.webp)

KAG 在概念图中引入六类有向语义关系补齐方向感与层级骨架。`synonym` 表示同语义域下的严格同义等价，区别于宽泛相关；`isA` 从下位概念指向更宽泛的上位概念。`isPartOf` 与 `contains` 互为逆向的整体与部件包含关系；`belongTo` 负责具体文档实例向抽象概念的归纳映射；`causes` 从原因事件指向结果状态，支撑故障诊断与病理因果链。

离线对齐按三步增强图谱。第一步结合一跳邻居与实例级 `description` 预测同义候选集 $E_{syn}$，避免只按名字字符串把水果“苹果”和科技公司误合并。选定目标实体 $e_{tar}$ 后，系统归并其余冗余节点的属性、边与 `supporting_chunks`。第二步为每个实体和事件 $e_i$ 写入 $\langle e_i,\ \text{belongTo},\ c_j\rangle$ 挂载到标准概念。第三步借助模型推理或领域词表补齐上位概念 `isA` 链，例如 `Legislative Body -> isA -> Government Agency -> isA -> Organization`，把散落各文档的实例在概念树顶层连通。

在线查询时，概念图则承担受控语义桥接。文档库里政策条款针对的是“视障人士”（`visually impaired`），而用户提问的是“白内障患者能享受什么政策”。精确实体匹配查不到直接连边，无约束改写又容易放大噪声。KAG 识别出查询核心概念 `Cataract Patient` 后，顺着概念图中的有向边推导 `Cataract -> causes -> Visual Impairment` 或沿 `isA`、`belongTo` 回溯到 `Visually Impaired`，经由可解释的方向路径定位目标实例子图与原文块。

## 逻辑形式引导的混合求解

![Logical form execution](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig06-logical-form-execution.webp)

### 状态机主循环与五类算子

IRCoT 等“边想边搜”方法把规划和推理全押在自然语言思维链上，缺乏变量作用域和算子契约：模型在第二跳生成的自然语言查询容易遗漏第一跳设定的年份或排除条件，拿到数字后也容易算错。KAG-Solver 把多跳问答建模为由逻辑形式（Logical Form）驱动的显式状态机，在每轮维护当前子问题、符号函数列表、变量绑定字典 `variable_bindings`、已召回证据和历史子答案。

![Logical Form Solver algorithm](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-algorithm01-logical-form-solver.webp)

按 Algorithm 1 的执行流程，系统先初始化空的全局记忆 `memory` 并令 `query_cur = query`，随后在最多 $n$ 轮反思循环内推进。每轮先由 `LFPlanner(query_cur)` 将问题拆成带拓扑依赖的逻辑步骤列表 $lf_{list}$，每步拆出自然语言子问题 $lf_{subquery}$ 与符号函数 $lf_{func}$。接着由 `Reasoner` 逐一执行、收集证据与子答案并更新变量绑定，记录进 `history`。整套子计划跑完后由 `Memory` 去重归并，交由 `Judge` 检验现有证据是否足以无歧义作答。若 `is_solved` 为假，则由 `SupplyQuery` 针对缺口生成下一轮补充查询；一旦解决或触及轮次上限，即交由 `Generator` 输出最终回答。

![Logical form functions](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table01-logical-form-functions.webp)

符号函数共分五类。`Retrieval` 按主体 `s`、谓词 `p`、客体 `o` 及属性条件从图谱或文本索引取值并绑定变量。`Sort` 对已绑定候选集按指定属性排序并截断 Top-$N$；`Math` 将计数 $\lvert A\rvert$、求和与差值交给确定性计算器执行。`Deduce` 处理蕴含判断以及 `greater`、`less`、`equal`、`and`、`or` 比较逻辑；`Output` 指定最终输出变量。

以论文里的多跳数值题“C 罗在 2011 年效力的足球俱乐部，在当时已经成立了多少年？”为例，Planner 将其编译为四步程序：

```text
Step 1: Retrieval(
  s=s1:Person["Cristiano Ronaldo"],
  p=p1:playFor,
  o=o1:SportsTeam,
  p.playForYear=2011
)
Step 2: Retrieval(s=s2:SportsTeam[o1], p=p2:foundedAt, o=o2:Year)
Step 3: Math(math1 = 2011 - o2)
Step 4: Output(math1)
```

第一步把时间条件 `p.playForYear=2011` 挂在边属性上，将查出的 `Real Madrid` 绑定至变量 `o1`。第二步直接引用 `o1` 读取成立年份属性并绑定至 `o2`（`1902`）。第三步由 `Math` 算子执行确定性减法 `2011 - 1902 = 109`，把数值推理从概率生成中剥离出来。

### 图优先检索与记忆蒸馏

![Logical Form Reasoner algorithm](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-algorithm02-logical-form-reasoner.webp)

单步 `Reasoner` 拿到子问题与逻辑函数后，按 Algorithm 2 执行“**图检索优先、混合检索回退**”策略。它先解析实体、类型与关系约束在 $KG_{cs}$ 与 $KG_{fr}$ 上运行 `GraphRetrieval`，精确模板未命中时触发在线概念对齐扩展。如果图谱返回结果的置信分跨过充分性门限 `score > threshold`，就直接采纳结构化事实并跳过文本召回，减少上下文干扰。只有当图覆盖不足或置信分偏低时，才回退到 `HybridRetrieval`，以已定位图节点为锚点顺着 `supporting_chunks` 拉回关联原文，并结合向量与 BM25 检索补充文档块，综合图与文本证据生成子答案。

多轮反思若把每轮召回的长段落全量拼进 `history`，上下文很快会被挤满。Global Memory 因此负责跨轮蒸馏。它将已确认的实体、数值及对应 Chunk ID 存入 `facts`，把首轮证据模糊的原因记入 `hypotheses`。同时把尚未查明的缺口收拢进 `unresolved`，并用 `visited_queries` 防止下一轮 `SupplyQuery` 重复发起无效查询。

## KAG v0.8.0 源码架构

论文对应 KAG `0.5` 原型，后续发布的 [`KAG v0.8.0`](https://github.com/OpenSPG/KAG/tree/de777280584fec0c3d888804eaafa86f169f13db) 对索引与求解层做了彻底模块化重构，并预留了接入独立复杂推理模型 [KAG-Thinker](https://arxiv.org/abs/2506.17728) 的扩展路径。

### KAGIndexManager 索引配对

[`kag/indexer/kag_index_manager.py`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/indexer/kag_index_manager.py) 把离线建索引的 Extractor 和在线查索引的 Retriever 封装在同一个 `KAGIndexManager` 派生类里成对产出。应用层只需在 YAML 配置里选定管理器名称，构建与检索两侧的数据契约便自动对齐，省去人工配对出错的隐患。`v0.8.0` 内置六类梯度分明的索引管理器：

| IndexManager 实现 | 离线构建对象 | 在线配对 Retriever | 适用场景 | 成本梯度 |
| --- | --- | --- | --- | --- |
| `ChunkIndexManager` | 文本 Chunk 与稠密向量 | Vector / Text Chunk Retriever | 单跳事实问答、通用短 FAQ | 最低 |
| `AtomicIndexManager` | 从 Chunk 派生的原子问题 | Atomic Query + Chunk Retriever | 口语提问与正式文档表述差异大 | 中低 |
| `TableIndexManager` | 表格行列 Schema 与摘要 | Table Retriever | 财报、统计表、规格参数对比 | 中 |
| `SummaryIndexManager` | 段落与文档级层次摘要 | Summary Chunk Retriever | 长文档宏观主题与全局概览 | 中 |
| `OutlineIndexManager` | 章节标题层级树 | Outline Chunk Retriever | 规章手册、法律法规等结构化文档 | 低 |
| `KAGHybridIndexManager` | 实体、事件、SPO、概念与 Chunk | KG + Free-text Hybrid Retrievers | 跨文档多跳推理与强约束专业问答 | 最高 |

这种分级组合允许工程团队按成本渐进启用：结构规整的内部制度手册先配 `OutlineIndexManager` 加 `TableIndexManager` 即可解决大部分问题，确有跨文档实体链路需求时再开启重型的 `KAGHybridIndexManager`。

### 静态与迭代双求解管线

在求解入口 [`SolverMain`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/main_solver.py) 下，`v0.8.0` 提供两条应对不同延迟约束的管线：

```text
1. KAGStaticPipeline（静态 DAG 并发管线）：
   Query -> Planner (一次性生成完整 DAG) -> [Executor A || Executor B] -> Dependent Executor C -> Generator

2. KAGIterativePipeline（动态迭代反思管线）：
   Query -> Plan 1 Step -> Execute -> Update Context & Memory --(Unresolved & iter < max)--> Plan Next Step
                                                              --(Solved)-------------------> Generator
```

[`KAGStaticPipeline`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/pipeline/kag_static_pipeline.py) 让 Planner 首轮一次生成完整的有向无环图 DAG，无依赖分支并发调度，LLM 调用次数有硬上界、延迟可预测，适合对响应 SLA 敏感且问法稳定的线上服务，代价是初始计划猜偏后无法中途改道。[`KAGIterativePipeline`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/pipeline/kag_iterative_pipeline.py) 每轮只规划并执行当前最紧迫的一步，根据已取回的实体再决定下一步方向，内置 `MaxIterationsReachedError` 熔断上限，擅长处理前序实体未知的探索型问题，但串行轮次会推高尾延迟。

### 优先级分组短路执行器

[`KAGHybridRetrievalExecutor`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/executor/retriever/kag_hybrid_retrieval_executor.py) 将论文中的图优先回退逻辑抽象为通用的优先级分组调度：

```python
groups = group_by_priority(self.retrievers)
for priority in sorted(groups.keys()):
    outputs = run_concurrently_in_threadpool(groups[priority], query, context)
    merged_output.merge(outputs)
    if merged_output.is_sufficient():
        break
return merged_output
```

跨优先级组按整数 `priority` 从小到大串行推进，高优先级组如精确图路径检索一旦满足充分性判定即立刻 `break` 短路，跳过昂贵的低优先级检索；同一优先级组内的互补检索器如向量 Chunk 与 BM25 则交由线程池并发拉取以压低等待时间。整条求解链路通过任务级 `Context` 和 `Reporter` 留痕，并由 [`kag_mcp_server.py`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/mcp/server/kag_mcp_server.py) 封装为标准 MCP 服务供外部 Agent 调用。

## 模型能力增强与单任务验证

![KAG model capabilities](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig07-kag-model-capabilities.webp)

早期 NLP 流水线把实体识别、实体链接、关系抽取、查询解析与生成分摊给多个独立小模型，链路冗长且误差逐级累积。KAG 把离线构建与在线求解的原子任务收敛到大模型的三项共享能力上。NLU 承担分类、实体关系事件抽取和 Logical Form 编译；NLI 承担实体消歧、`belongTo` / `isA` 挂载及 `Deduce` 蕴含判断；NLG 承担实例摘要生成和受证据约束的回答生成。

![NLU results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table03-nlu-results.webp)

在 NLU 侧，论文通过指令重构把多样理解任务改写为多指令监督微调数据。覆盖 C3、WSC、XSum、Lambda、L-CSTS、RACE 六项基准的评测显示，`KAG-Qwen2` 平均分从原生 Qwen2 的 `56.86` 升至 **`61.21`**，`KAG-Llama2` 从 `48.47` 升至 **`53.59`**，其中长文本提炼类的 XSum 与 L-CSTS 增益最大。

![NLI results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table04-nli-results.webp)

![Hypernym discovery results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table05-hypernym-results.webp)

在决定知识对齐质量的 NLI 与概念层级任务上，团队基于超过 2 万个概念节点与 7 类语义关系构造训练语料。在 CMNLI、OCNLI、SIQA 三项通用推断基准上，`KAG-Llama3` 分别取得 `49.52`、`44.31`、`65.81`，明显高于原生 Llama3 的 `35.14`、`32.1` 与 `44.27`。在 SemEval2018-Task9 上位概念发现评测中，`KAG-Llama3` 在 1A 通用英语和 2B 音乐子集分别达到 `38.26` 和 `30.16` MRR，而在依赖专业术语体系的 2A 医疗子集上，MRR 从原生模型的 `24.26` 提高到 **`55.14`**。

![Medical generation results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table06-medical-generation.webp)

![OneGen results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table07-onegen-results.webp)

生成端则引入 K-LoRA 与基于知识图谱反馈的对齐方法 AKGF，将生成结果 $y$ 相对问题 $x$ 与子图 $KG$ 的奖励拆为三项：

$$
r(y\mid x,KG)=
\lambda_k r_{\mathrm{knowledge}}+
\lambda_q r_{\mathrm{quality}}+
\lambda_f r_{\mathrm{format}},
$$

分别约束事实一致性、表达完整性与格式规范。在 CMedQA 与 BioASQ 医疗问答上，`KAG-Llama2` 的 Rouge-L / BLEU 达到 `15.44 / 3.46` 与 `24.21 / 7.79`，高于 ChatGPT-3.5 与原生 Llama2。同期探索工作 OneGen 则在自回归序列中穿插检索 Token，让单模型在一次前向传播内兼做自检索与生成，在 2WikiMultiHopQA 上将 Llama3.1-7B 推至 `75.88 EM / 79.60 F1`。

## 多跳基准、消融与行业落地

### 主实验与低召回高 F1 现象

端到端多跳评测从 HotpotQA、2WikiMultiHopQA 和 MuSiQue 验证集中各抽样 1000 题，以精确匹配率 EM、词级 F1 以及支撑段落召回率 Recall@2、Recall@5 衡量效果：

$$
\mathrm{EM}=\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[\hat y_i=y_i],\qquad
\mathrm{F1}=\frac{1}{N}\sum_{i=1}^{N}\frac{2P_iR_i}{P_i+R_i}.
$$

![Main QA results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table08-main-qa-results.webp)

![Retrieval results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table09-retrieval-results.webp)

在统一使用 DeepSeek-V2 作为基座的对比中，完整配置 `KAG + LFSH, ref3` 在三个数据集上的 F1 达到 **`76.2 / 76.2 / 48.7`**，相比强基线 `IRCoT + HippoRAG` 的 `63.7 / 57.1 / 36.5`，绝对提升分别为 `+12.5`、`+19.1`、`+12.2` 个百分点，相对提升为：

$$
\Delta_{\mathrm{Hotpot}}^{\mathrm{rel}}=\frac{76.2-63.7}{63.7}\approx 19.6\%,\qquad
\Delta_{\mathrm{2Wiki}}^{\mathrm{rel}}=\frac{76.2-57.1}{57.1}\approx 33.5\%,\qquad
\Delta_{\mathrm{MuSiQue}}^{\mathrm{rel}}=\frac{48.7-36.5}{36.5}\approx 33.4\%.
$$

把主表与紧随其后的检索召回表对照着看，会出现一个值得深究的数据分化。在 2WikiMultiHopQA 上，KAG 的 Recall@2 为 `65.4%`、Recall@5 为 `91.9%`，反而低于 `IRCoT + HippoRAG` 的 `75.8%` 与 `93.9%`。但最终答案 F1 却高出整整 `19.1` 个百分点。

原因落在两处机制差异。一方面，2WikiMultiHopQA 包含大量规整的实体属性对比与两跳关系题，如比较两位导演的出生年份或父母国籍。KAG 的 `GraphRetrieval` 直接在图谱上命中三元组算出子答案并触发充分性短路，**根本没有去捞原始文本块**。由于 Recall@K 只统计有没有召回标注的原文段落 ID，靠图答对的题在这项指标里反而计作未召回。另一方面，`IRCoT + HippoRAG` 虽然把 `93.9%` 的相关段落送进上下文，却一并夹带了大量同名干扰段落，且靠自然语言比较年份与做逻辑交并容易出错。KAG 借助精炼三元组和确定性算子提高了证据利用率。

### 消融、耗时与连通度变化

![Generation ablation](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table10-generation-ablation.webp)

![Retrieval ablation](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table11-retrieval-ablation.webp)

逐层消融指明了各组件贡献的主次。仅启用互索引的 `M_Indexing + CR_ref3` 在 2WikiMultiHopQA 上 F1 为 `56.0`。加入离线与在线知识对齐后的 `K_Alignment + CR_ref3` 升至 **`72.5`**，单模块带来 `16.5` 个百分点涨幅，说明打通同义实体与概念层级是跑通多跳检索的前提。随后把常规推理切换为纯图逻辑形式求解 `LFS`，三数据集继续上涨，检索表中 `LFS_ref1` 与 `LFS_ref3` 因完全不召回文本块而将 Chunk Recall 记为 `/`。在此基础上叠加图-文混合回退 `LFSH` 与三轮反思 `ref3` 补齐长尾事实，拿到最高分。

![Execution time profiling](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig08-execution-time.webp)

![Knowledge-alignment connectivity](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-fig09-knowledge-alignment-connectivity.webp)

高精度的代价同样直接体现在耗时与图拓扑变化上。在 20 并发跑完 1000 题的压测中，从基础 ReSP 切到 `LFS` 再到包含模糊概念检索的 `LFS_fuzzy`，HotpotQA 总耗时从 70 余分钟增至 160～180 分钟，MuSiQue 从约 95 分钟增至 165～195 分钟。多步规划与反思带来的成倍调用开销，正是 `v0.8.0` 引入 `KAGStaticPipeline` 与优先级短路执行器的现实动因。

图连通度曲线则从结构侧印证了知识对齐的作用：相比对齐前的 `M_Indexing`，加入 `K_Alignment` 后一至三跳节点度数分布整体向高阶右移，如 MuSiQue 两跳峰值对数度数从 `1.18` 升至 `1.34`，三跳从 `1.30` 升至 `1.72`，孤立连通分量明显减少。不过工程部署中也要反向防范顶层泛化概念演变为挂接数万节点的超级 Hub，避免多跳扩展时发生召回失控。

### 反思案例与政务医疗落地

![Reflection example](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table13-reflection-example.webp)

![Logical-form cases](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table14-logical-form-cases.webp)

以 Table 13 的多轮反思追踪为例，问题询问《D 大调小提琴协奏曲（RV 208）》作曲家的出生地经历过多少次瘟疫。首轮 Planner 拆出三步，依次定位作曲家 Antonio Vivaldi 与出生地 Venice，但在第三步召回的段落里只提到 14 世纪中叶威尼斯发生过灾难性瘟疫，并未给出总次数。Judge 识别出“发生过”不等于“次数已知”，判定未解决并由 SupplyQuery 发起针对性追问；第二轮保留已锁定的实体 `Venice` 专查爆发总次数，命中记载 22 次瘟疫的段落并给出准确结果 `22 times`。Table 14 进一步展示了逻辑算子如何准确区分日常提问中容易混淆的“包含蔬菜或水果”与“同时包含蔬菜和水果”。

![E-Government results](/images/blog/openspg-kag-knowledge-augmented-generation/openspg-kag-table12-egovernment-results.webp)

在蚂蚁集团内部的两个垂直行业验证中，这套架构表现出了贴近高约束场景的收益。政务办事问答覆盖约 11,000 份政策文档和 492 个真实评测样本，KAG 将 Precision 从 NaiveRAG 的 `66.5%` 提升到 **`91.6%`**，Recall 从 `52.6%` 提升到 **`71.8%`**。医疗健康服务构建了约 180 万实体、40 万标准术语、500 万以上关系及 700 余条可执行 DSL 规则的知识库，采样总体 Precision 为 `81.32%`、Recall 为 `60.67%`，疾病科普与化验指标解读准确率分别超过 `94%` 与 `93%`。

落地到医疗、政务或金融生产环境时，仍须守住两条约束。一是政策与指南的时效管理，需要显式维护条款生效期与废止期，防止过期规程参与当前推理。二是高风险场景的 Fail-Closed 边界，核心结论必须锚定权威指南与 DSL 规则，证据不足时应直接拒答或转交人工，禁止生成模型凭预训练记忆自行补全。

## 生态对比与选型边界

将 KAG 放进当前 RAG、Agent 记忆与图数据库的整体版图中对比，各路线的工程取舍如下：

| 技术方案 | 核心索引与存储 | 在线查询与推理 | 擅长场景 | 主要代价与边界 |
| --- | --- | --- | --- | --- |
| Naive RAG | 扁平 Chunk + 向量/BM25 | 单步相似度召回 + 生成 | 单跳事实问答、通用检索 | 缺乏多跳依赖、方向约束与确定性计算 |
| IRCoT | 扁平 Chunk | 自然语言 CoT 与检索交替 | 开放域多跳文本问答 | 无显式图结构与符号算子，易受长文噪声干扰 |
| Microsoft GraphRAG | 实体图 + 层次社区摘要 | Local 检索 + 社区 Global 归纳 | 静态语料的宏观主题总结 | 离线聚类与摘要成本高，非逻辑符号求解器 |
| HippoRAG / LightRAG | 轻量开放实体图 + 文本索引 | 个性化 PageRank 或双层检索 | 开放域跨段落关联召回 | 缺少强 Schema、概念对齐与算术逻辑算子 |
| Graphiti / Zep | 三层子图 + 四维双时态边 | 无 LLM 的 Cosine + BM25 + BFS | Agent 流式动态记忆与历史失效 | 侧重事件流状态演进，不含多步符号规划器 |
| Neo4j | 定长记录 + 邻接链 + 树/HNSW 索引 | Cypher 成本优化 + 事务执行 | 底层属性图高可靠读写与多跳遍历 | 只负责图存储与查询执行，不负责上游抽取规划 |
| **OpenSPG KAG** | $KG_{cs}+KG_{fr}+RC$ + 概念互索引 | Logical Form 编译 + 图优先检索 | 高严谨度、强规则的专业多跳问答 | 离线建图与对齐链路重，在线多步调用需控延迟 |

结合 [Graphiti / Zep](https://github.com/getzep/graphiti) 与 [Neo4j](https://github.com/neo4j/neo4j) 的职责边界来看，三套系统分别落在企业级知识栈的不同平面。Neo4j 负责底层属性图存储、免索引邻接遍历与事务一致。Graphiti 处理随时间演化的流式对话与用户双时态记忆。OpenSPG KAG 则面向静态权威文档、行业规程和复杂多跳数值计算。如果业务主要是单跳 FAQ 或非结构化资料速查，引入 KAG 的离线构图、概念对齐与多步规划开销反而过重；只有当领域规则严谨、误答代价高且多跳逻辑成为常态时，这套重型符号混合求解体系才真正划算。

## 参考资料

- Lei Liang et al., [KAG: Boosting LLMs in Professional Domains via Knowledge Augmented Generation](https://arxiv.org/abs/2409.13731v3), arXiv:2409.13731v3, 2024.
- 官方开源仓库：[OpenSPG/KAG](https://github.com/OpenSPG/KAG)（[`v0.8.0` 源码基线](https://github.com/OpenSPG/KAG/tree/de777280584fec0c3d888804eaafa86f169f13db)）与 [OpenSPG](https://github.com/OpenSPG/openspg)（[`v0.8` 核心源码](https://github.com/OpenSPG/openspg/tree/ceeb3ef549df79ca4c4878e7ff452c73584991f3)）、[OpenSPG 官方文档](https://openspg.github.io/v2/docs_en).
- 核心源码入口：[`BuilderMain`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/builder/main_builder.py)、[`default_chain.py`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/builder/default_chain.py)、[`KAGIndexManager`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/indexer/kag_index_manager.py)、[`SolverMain`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/main_solver.py)、[`KAGStaticPipeline`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/pipeline/kag_static_pipeline.py)、[`KAGIterativePipeline`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/pipeline/kag_iterative_pipeline.py)、[`KAGHybridRetrievalExecutor`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/solver/executor/retriever/kag_hybrid_retrieval_executor.py)、[`SPGServerBridge`](https://github.com/OpenSPG/KAG/blob/de777280584fec0c3d888804eaafa86f169f13db/kag/bridge/spg_server_bridge.py).
- 相关领域工作：[IRCoT](https://arxiv.org/abs/2212.10509)、[HippoRAG](https://arxiv.org/abs/2405.14831)、[Microsoft GraphRAG](https://arxiv.org/abs/2404.16130)、[RAPTOR](https://arxiv.org/abs/2401.18059)、[Think-on-Graph](https://arxiv.org/abs/2307.07697)、[KAG-Thinker](https://arxiv.org/abs/2506.17728).
