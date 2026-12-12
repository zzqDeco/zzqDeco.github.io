---
title: "Graphiti / Zep 论文精读：双时态知识图谱、Agent 长期记忆与混合检索"
description: "从 Zep 论文与 Graphiti v0.29.2 源码双线精读三层记忆图、双时态事实、增量知识抽取、混合检索、重排策略和 Agent 长期记忆工程"
pubDate: "2026-07-16T18:33:25+08:00"
updatedDate: "2026-07-16T18:33:25+08:00"
tags:
  - "Deep Reading"
  - "Paper Reading"
  - "Agent Memory"
  - "Knowledge Graph"
  - "Graphiti"
  - "Zep"
  - "Code Reading"
draft: false
---

上下文窗口已经扩张到数十万乃至百万 Token，但持续运行的 AI Agent 并不会自动拥有可靠的长期记忆。

以服务数月的个人助理为例：用户 1 月提到住在巴黎、在 Acme 做后端；3 月说上周搬去柏林；6 月 CRM 事件又把账号升级为企业版。把几个月积累的对话与事件原样塞进 Prompt，延迟和费用会线性增长，新旧矛盾并存也会让模型拿过期事实回答当前问题。套用面向静态文档的向量 RAG 或 GraphRAG 同样吃力——新消息推翻旧状态时，缺乏时间建模的图谱要么堆积冲突边，要么重跑昂贵的全图聚类。

Zep AI 在论文 [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956v1) 中提出动态时态知识图谱引擎 [Graphiti](https://github.com/getzep/graphiti)。在平均历史长度 `115k` Tokens 的 LongMemEval 上，基于 Graphiti 的 Zep 服务将输入上下文压至 **`1.6k` Tokens**，延迟降至 2.58～3.20 秒，GPT-4o 准确率从 `60.2%` 升至 `71.2%`。结合论文与 [Graphiti `v0.29.2`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe) 源码，核心思路是把 LLM 抽取与双时态冲突闭合留在异步写入侧，在线查询侧彻底去 LLM 化。

## 传统记忆方案的边界与生态分层

工程上把历史存进数据库只算日志留存，真正的长期记忆需要同时处理状态演化、跨会话关联和低延迟召回。常见替代方案面对动态事件流各有局限：

| 记忆方案 | 核心工作机制 | 面对流式动态事件的局限 |
| --- | --- | --- |
| **全量长上下文** | 将历史会话与业务事件原样拼进 Prompt | Prefill 延迟与成本随历史线性增长；长文注意力退化，新旧矛盾并存时难以判断哪条仍有效 |
| **静态向量 RAG** | 将对话切块嵌入，按相似度召回 Top-$k$ 片段 | 向量距离无法表达时间先后与状态覆写，“喜欢拿铁”和“戒咖啡改喝茶”会被同时高分召回，跨会话实体链断裂 |
| **递归摘要记忆** | 每隔若干轮用 LLM 把历史压缩为一段总结 | 信息不可逆坍缩，摘要器无法预知数月后会追问哪个细节，早期日期或否定词一旦丢失便无法复原 |

![Zep paper title and abstract](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-paper-title-abstract.webp)

长期记忆最难处理的是“**某条事实曾经正确，但现在已经失效**”。客户去年签约基础版、今年升级旗舰版，问当前权限必须只看旗舰版，财务审计问去年 10 月的套餐又必须能调出归档记录。这正是引入时态知识图谱（Temporal Knowledge Graph）的直接动因。

阅读源码与论文前，先区分生态里的三个名字。开源引擎 [Graphiti](https://github.com/getzep/graphiti) 采用 Apache-2.0 协议，当前基线为 `v0.29.2`，负责图构建、双时态维护与混合检索，可插拔 Neo4j、FalkorDB、Amazon Neptune 等图后端并附带 MCP Server 与 FastAPI 封装。论文评测的 Zep 系统以 Graphiti 为内核，外层配合异步摄取队列与上下文拼装服务。商业托管平台 Zep Context Lake 则在其上叠加专有存储优化、多租户隔离与 SLA 保障。整个组件位于上游事件流与下游 Prompt 之间，持续把非结构化事件编译为带时间区间的图记忆，再按需逆向合成为精简文本。

## 三层记忆图与原文溯源

论文将记忆图形式化为带关联函数的有向多图：

$$
\mathcal{G} = (\mathcal{N}, \mathcal{E}, \phi),
$$

其中 $\mathcal{N}$ 是节点集，$\mathcal{E}$ 是边集，$\phi: \mathcal{E}\rightarrow \mathcal{N}\times\mathcal{N}$ 为每条有向边指派源节点和目标节点。底层必须是多图，因为同一对实体间除了多种业务关系，同一种关系在不同时间段也会沉淀出多条带独立时间戳的平行边，比如用户多次迁居或反复复购同一商品。

在此之上，Graphiti 把 $\mathcal{G}$ 自底向上拆成三个互相咬合的子图：

$$
\mathcal{G}_e \subseteq \mathcal{G},\qquad
\mathcal{G}_s \subseteq \mathcal{G},\qquad
\mathcal{G}_c \subseteq \mathcal{G}.
$$

![Three-tier temporal memory graph](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-diagram01-three-tier-graph.svg)

拆成三层的根本原因，是原文保真、细粒度关系计算和宏观主题导航三种需求对应的图粒度彼此冲突，无法塞进单一节点类型里。

### 原始事件子图与无损溯源

最底层的原始事件子图 $\mathcal{G}_e$ 保存所有进入系统的 `EpisodicNode`。论文支持对话消息 `message`、自由文本 `text` 和结构化数据 `json` 三种输入；`v0.29.2` 源码进一步加入了直写确定性三元组的 `fact_triple` 以及自定义 `metadata`。每个节点记录原始正文、来源描述、逻辑分区 `group_id`，以及代表现实发生时刻的基准时间 `reference_time`，严格区别于入库时间。

既然已经抽出实体和关系，再把原文节点存进图库并连上双向溯源边，主要带来三项实际作用。第一是**允许重放纠错**：大模型抽取并非零失误，若只留三元组而扔掉原文，一旦某句话理解反了，错误就会固化；保留 $\mathcal{G}_e$ 后，无论是修复误抽、调整领域本体还是更换更强模型，都能从原始事件重建上层语义图。第二是原文回退：遇到“他当时原话怎么评价这个方案”这类追问，压缩后的摘要与三元组缺少细节，检索器可顺着溯源边直接拉回原始文本。第三是交叉印证：`EntityEdge` 上维护着 `episodes: list[str]`，记录所有支撑该事实的事件 UUID，在十次对话中被反复提及的长期偏好与闲聊中提过一次的信息，在重排时能据此区分权重。

### 语义实体层与社区增量维护

中间层的语义实体子图 $\mathcal{G}_s$ 承载提炼出的结构化知识。`EntityNode` 表示人物、组织、地点、产品或工单，保存名称、标签、1024 维向量和动态更新的 `summary`。`EntityEdge` 连接源与目标实体，除关系谓词 `name` 如 `WORKS_AT` 外，还携带一句自然语言事实 `fact` 如 `"Alice works at Acme Corp as a Staff Engineer"`、1024 维事实向量和四个双时态时间戳。这种“谓词 + 自然语言事实句”的混合字段兼顾了图遍历与语义保真，避免了传统本体把复杂修饰语切碎的问题。

顶层的社区子图 $\mathcal{G}_c$ 用于回答宏观归纳问题，例如总结过去半年围绕 Atlas 迁移项目的全部进展。仅靠几条零散事实边难以拼出全局，Graphiti 在 $\mathcal{G}_s$ 上运行标签传播算法（Label Propagation Algorithm, LPA），顺着高密度连边把紧密关联的实体聚合成 `CommunityNode`，再由 LLM 汇总社区主题与综述。

面对流式写入，如果像静态 GraphRAG 那样频繁重跑全图 Leiden 聚类，写入开销会难以承受。Graphiti 采用“**局部多数投票增量扩展 + 周期性全量刷新**”双轨机制。新实体写入 $\mathcal{G}_s$ 时，系统直接查看它刚连上的一跳邻居分别属于哪个社区，将其归入邻居占多数的现有社区，只增量刷新该单个社区的摘要。等累积变动达到一定规模，再在后台低峰期跑一次全图 LPA 消除聚类漂移。

## 双时态模型与局部增量写入

### 双时间轴与四类时间查询

常规数据库里的 `created_at` 和 `updated_at` 应付不了 Agent 记忆，因为现实事件的发生时间与系统得知它的时间常常错位。设想用户 2025 年 2 月 1 日从巴黎搬到柏林，2 月 10 日才在对话里告知系统；6 月 1 日又搬去罗马，6 月 5 日告知系统。这里存在两条独立时间轴：

- **有效时间轴 $T$**：事实在现实中生效的时刻 $t_{\mathrm{valid}}$ 与失效的时刻 $t_{\mathrm{invalid}}$。
- **事务时间轴 $T'$**：事实写入系统的时刻 $t'_{\mathrm{created}}$ 与被新证据归档的时刻 $t'_{\mathrm{expired}}$。

![Bitemporal fact lifecycle](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-diagram02-bitemporal-lifecycle.svg)

对照上图与 [`edges.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/edges.py) 中的 `EntityEdge` 定义，四个时间戳配合事件的 `reference_time`，可以无歧义回答四类时间问题：

| 时间追问类型 | 典型场景 | 图谱上的时间戳判定条件 |
| --- | --- | --- |
| 当前有效状态 | “用户现在住在哪座城市？” | 筛选 `invalid_at IS NULL` 且 `expired_at IS NULL` 的活动边，命中“罗马” |
| 现实历史回溯 | “2025 年 2 月 3 日用户实际住在哪里？” | 在有效时间轴 $T$ 上检查 `valid_at <= 2025-02-03 < invalid_at`，命中“柏林” |
| 系统认知审计 | “为什么 2 月 8 日给用户推荐了巴黎餐厅？” | 在事务时间轴 $T'$ 上检查 `created_at <= 2025-02-08 < expired_at`，还原当时认知仍停留在“巴黎” |
| 迟到乱序补录 | 7 月补录 4 月签署的补充协议 | 以签署日作为 `reference_time` 推导 `valid_at`，7 月时刻记作 `created_at`，嵌入历史而不覆写现态 |

为了解析“上周三”“三个月前”这类相对时间，抽取阶段会把当前 Episode 的 `reference_time` 作为锚点一起送给大模型。对于“Alice 喜欢喝手冲咖啡”这类没有明确起止日期的习惯，源码让区间端点保持 `None`，避免强行编造伪精确日期。

### 四步局部增量维护链路

新事件到来时，系统必须在不扫全图的前提下完成抽取、消歧和冲突闭合。对照论文与 [`graphiti_core/utils/maintenance/`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/utils/maintenance) 源码，单次写入按四个局部阶段推进。

第一步是带滑动窗口与反思的实体抽取。日常对话充斥代词和省略，只看“她同意下周接手那个迁移项目了”根本无法还原指代对象。Graphiti 会先拉取同分区下前 $n=4$ 条历史 Episode 拼入上下文，同时注入发言人实体，并在首轮抽取后追加一轮 Reflection Prompt 检查是否有遗漏实体。

第二步是双路粗召回与 LLM 局部消歧。抽出临时实体如 `Acme` 后，需要判断图里是否已有 `Acme Corp.`。拿新实体和十万个老节点逐一调模型比对成本过高；只靠单一余弦相似度阈值又容易在缩写如 `IBM` 与全称间漏合并，或在编号相近的工单 `INC-101` 与 `INC-102` 间误合并。Graphiti 先用 1024 维向量余弦相似度与实体名 BM25 全文检索，在毫秒内捞出极少数候选老节点，再把新实体与候选节点的名称、上下文和已有 `summary` 打包进一次 Prompt，由模型决定复用 UUID 还是新建节点，同时增量合并实体摘要。

第三步把事实去重与冲突检测严格收束在同一对端点之间。节点定型后，系统在已消歧的实体间抽取事实边与有效时间。**一条连接 $(u, v)$ 的新事实，只可能与原本就挂在 $(u, v)$ 这对节点间的旧边发生重复或直接矛盾**。因此系统只读取源与目标落在 $(u, v)$ 集合内的已有边，通常只有寥寥几条，把单次写入复杂度锁在了局部常数级。

第四步是语义矛盾判定与非破坏性失效。将新事实 $e_{\mathrm{new}}$ 如“Alice 跳槽去了 Beta Inc”与该实体对间的活动旧边 $e_{\mathrm{old}}$ 如“Alice 在 Acme 工作”一起比对，若模型判定新事实推翻了旧状态且旧边 `invalid_at` 仍为空，系统不执行物理删除，而是闭合旧边的有效时间窗口：

$$
t_{\mathrm{invalid}}(e_{\mathrm{old}}) \leftarrow t_{\mathrm{valid}}(e_{\mathrm{new}}), \qquad t'_{\mathrm{expired}}(e_{\mathrm{old}}) \leftarrow t'_{\mathrm{now}}.
$$

一次赋值同时完成两件事：旧边自动退出当前有效视图，而这段关系的存续区间与终结时刻仍完整留在历史图谱中。

## 去 LLM 化的混合检索与重排

写入侧充分使用大模型把图维护好之后，在线读取侧的目标切换为低延迟和高信息密度。论文将在线检索写为三个算子的复合：

$$
f(\alpha)=\chi\bigl(\rho(\varphi(\alpha))\bigr)=\beta,
$$

其中 $\alpha$ 为查询文本，$\varphi$ 负责多路候选召回，$\rho$ 执行重排，$\chi$ 将图元素拼装为最终上下文 $\beta$。整条查询路径**不调用生成式大模型**，检索耗时稳定在百毫秒级。

召回阶段 $\varphi(\alpha)$ 针对 `EntityEdge`、`EntityNode` 和 `CommunityNode` 并行发起三路检索。第一路是 1024 维余弦相似度检索 $\operatorname{cos}(q,x)=\frac{q\cdot x}{\lVert q\rVert_2\lVert x\rVert_2}$，负责捕捉语义改写，比如用“平时爱喝什么”命中 `"Alice prefers decaf oat latte"`。第二路是 Lucene / BM25 全文检索，专门弥补稠密向量在精确工单号 `TICKET-8848`、生僻人名或错误码上的词面盲区。第三路是从前两路命中的核心实体或调用方指定的 `center_node_uuid` 出发，向外做 $k$ 跳广度优先遍历（BFS），把字面和问题不重合、但在图结构上紧邻主角的多跳周边事实收入候选池。

![Graphiti search pipeline](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-diagram04-search-rerank-constructor.svg)

三路召回返回的分数量纲互不相同：余弦相似度落在 $[-1, 1]$，BM25 分数无上界，BFS 只有整数跳数。[`graphiti_core/search/`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/search) 在重排阶段 $\rho(\cdot)$ 提供了五种可组合策略：

| 重排策略 | 排序依据或数学形式 | 适用场景 | 主要短板 |
| --- | --- | --- | --- |
| 倒数排名融合 RRF | $\operatorname{RRF}(d)=\sum_{r\in R}\frac{1}{k+\operatorname{rank}_r(d)}$ | 无需调参即可无量纲融合语义、BM25 与 BFS 名次，多路共同命中项靠前 | 只看名次不看内容，难以去除 Top-$k$ 内的近义重复 |
| 最大边缘相关 MMR | $\lambda\operatorname{Rel}(d,q)-(1-\lambda)\max_{d'\in S}\operatorname{Sim}(d,d')$ | 兼顾相关性与多样性，抑制近义事实占满候选位 | 多样性权重过高时可能挤掉关键补充事实 |
| 来源提及频次 | 按支撑该事实的 `len(edge.episodes)` 降序 | 突出跨多场会话反复确认的稳定用户画像 | 刚发生且只提过一次的关键状态变更排名偏低 |
| 中心节点图距离 | 按候选到 `center_node` 的最短图跳数排序 | 强主体围绕型查询，如检索当前接待客户的关联事实 | 依赖中心节点选准，且高度数 Hub 节点易混入无关边 |
| 交叉编码器精排 | 将 $(q, d)$ 成对输入 BGE-M3 等模型打分 | 细粒度语义判别最强，对否定词与条件匹配更敏感 | 计算开销随候选数线性增长，延迟高于代数融合 |

筛出 Top-$k$ 后，线性上下文构造器 $\chi(\cdot)$ 将图结构转回自然语言模板。

![Zep sample context template](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-paper-context-template.webp)

模板分成 `<FACTS>` 和 `<ENTITIES>` 两个主区块。`<FACTS>` 中每条事实末尾紧跟显式有效期区间 `(Date range: t_valid - t_invalid)`，仍有效的事实写作 `present`，下游模型按行阅读就能理清事件先后，无需解析额外图语法。`<ENTITIES>` 及可选社区区块则附上核心实体的名称与聚合摘要 `entity_summary`，为零散事实补全人物与项目背景。

## Graphiti v0.29.2 源码拆解

![Graphiti repository simple graph](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-official-simple-graph.svg)

对照固定基线 [`Graphiti v0.29.2`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe) 的 `graphiti_core/` 目录，可以看到论文模型如何拆分为可插拔模块。

### add_episode 主链与类型扩展

入口类 [`graphiti_core/graphiti.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/graphiti.py) 通过依赖注入接收五个核心组件：`graph_driver`、`llm_client`、`embedder`、`cross_encoder` 与 `tracer`。调用 [`add_episode()`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/graphiti.py) 写入新事件时，内部按八步异步流水线依次执行：

```text
add_episode(name, episode_body, source_description, reference_time, source, group_id, ...)
  -> 1. retrieve_episodes()             # 拉取同 group_id 下最近 n 条历史 Episode 作为共指消解上下文
  -> 2. EpisodicNode(...)               # 创建或加载当前原始事件节点
  -> 3. extract_nodes()                 # 调用 LLM 从当前事件+上下文窗口抽取候选 EntityNode（含 Reflection）
  -> 4. resolve_extracted_nodes()       # 向量+全文双路召回已有节点，LLM 消歧合并 UUID 并更新实体 Summary
  -> 5. extract_edges()                 # 在已消歧的实体间抽取候选 EntityEdge 及相对有效时间
  -> 6. resolve_extracted_edges()       # 在同一实体对 (u, v) 的已有边集合内执行去重、合并 episodes 列表与矛盾失效判定
  -> 7. embed & save nodes/edges        # 批量生成节点与边的 1024 维 Embedding，持久化写入图库并建立 Episodic 溯源边
  -> 8. update_communities() [可选]      # 按邻居多数投票将新实体并入现有社区并刷新社区摘要
```

![Graphiti episode ingestion pipeline](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-diagram03-ingestion-pipeline.svg)

单条 Episode 内部必须保持阶段串行：第 5 步抽边依赖第 4 步消歧后的节点 UUID，第 6 步判断哪条旧边该设置 `invalid_at` 又依赖第 5 步产出的新事实与时间区间。若两条关联消息并发进入写入链路，可能同时新建同一个重复实体；生产部署通常按 `group_id` 将写入任务投递到有序异步队列，例如仓库 `mcp_server/` 内置的分区串行队列，或外部 Kafka、Celery 分区队列。

论文阶段的实体属性以自由文本为主，`v0.29.2` 在 [`ontology_utils/`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/utils/ontology_utils) 中加入了基于 Pydantic `BaseModel` 的自定义类型扩展，支持传入 `entity_types`、`edge_types` 与 `excluded_entity_types`：

```python
class Customer(BaseModel):
    customer_id: str
    tier: str | None = None

class SupportTicket(BaseModel):
    ticket_id: str
    severity: str | None = None
```

引擎会自动将这些模型字段注入抽取 Prompt 的 JSON Schema 约束，同时拦截与系统保留属性冲突的字段名，让开放抽取与业务强字段得以共存。针对初始化导入大批量历史工单的场景，`v0.29.2` 还提供了批处理接口 `add_episode_bulk()`，以及跳过自然语言抽取、直接将上游可信三元组写入双时态图的 `add_triplet()`，对应 `EpisodeType.fact_triple`。

### SagaNode、检索配方与多后端驱动

![Graphiti temporal graph walkthrough](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-official-temporal-walkthrough.gif)

![Graphiti v0.29.2 code architecture](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-diagram05-v0292-code-architecture.svg)

除了论文原有的三类节点，[`nodes.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/nodes.py) 在 `v0.29.2` 新增了第四类节点 **`SagaNode`**。如果说 `CommunityNode` 是在关系拓扑上把联系紧密的实体聚成空间簇，`SagaNode` 则是沿时间叙事线，把属于同一场长周期业务过程的多个 Episode 串成时序链，如一次跨两周的故障排查或单季度销售跟单，并支持调用 `summarize_saga()` 生成过程复盘。

检索入口方面，[`search_config_recipes.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/search/search_config_recipes.py) 预置了十余套 `SearchConfig` 配方，如 `COMBINED_HYBRID_SEARCH_RRF`、`COMBINED_HYBRID_SEARCH_MMR`、`COMBINED_HYBRID_SEARCH_CROSS_ENCODER` 与 `EDGE_HYBRID_SEARCH_NODE_DISTANCE`。调用方可用 `await graphiti.search(query, center_node_uuid=...)` 走默认混合检索，也可用底层 [`search.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/search/search.py) 暴露的 `search_(query, config=..., search_filter=...)` 同时取回边、节点、Episode 与社区对象。

存储适配层 [`graphiti_core/driver/`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/driver) 通过 `GraphDriver` 屏蔽了图数据库方言差异，主力支持 Neo4j、FalkorDB 与 Amazon Neptune 加 OpenSearch，早期实验性的 Kuzu 驱动已在 `v0.29.2` 标为 deprecated。过滤模块 [`search_filters.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/search/search_filters.py) 对属性名、标签和时间条件执行严格字符校验与参数化绑定，防止用户输入直接拼入 Cypher 语句引发查询注入。

![Structured and unstructured ingestion in Graphiti](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-official-structured-unstructured.gif)

## 评测结果与回退归因

论文在 DMR 与 LongMemEval 两套基准上验证了系统表现。所有实验统一使用 `gpt-4o-mini-2024-07-18` 构建图谱、BGE-M3 执行向量嵌入与重排，生成端分别测试 `gpt-4-turbo`、`gpt-4o-mini` 和 `gpt-4o`。

### DMR 与 LongMemEval 对比

![DMR results](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-table01-dmr.webp)

在 Deep Memory Retrieval 基准上，传统递归摘要准确率只有 `35.3%`，会话级摘要在 `gpt-4-turbo` 与 `gpt-4o-mini` 上停留在 `78.6%` 和 `88.0%`，印证了纯文本压缩的细节流失。Zep 在两个模型上分别拿到 **`94.8%`**（高于 MemGPT 的 `93.4%`）和 **`98.2%`**，但只比 `Full-conversation` 高出 `0.4` 和 `0.2` 个百分点，对应 `94.4%` 与 `98.0%`。原因在于 DMR 每段对话仅有 60 条短消息、总长不过几千 Token，大模型直接全量阅读没有负担，也缺少跨月状态覆盖，这项测试主要证明了构图过程没有造成信息损失。

真正拉开差距的是贴近真实长会话的 `LongMemEval_s`，每段历史平均长达 `115,000` Tokens，混杂大量日常寒暄和多次状态更新。

![LongMemEval overview](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-table02-longmemeval-overview.webp)

这里同时出现了三组变化。上下文长度从 `115k` 压到 **`1.6k` Tokens**，缩减比例为：

$$
1-\frac{1.6}{115}\approx 98.61\%.
$$

在少看 `98.6%` 原文的情况下，问答准确率反而明显反超全量上下文。`gpt-4o-mini` 从 `55.4%` 升至 `63.8%`，绝对提高 `8.4` 个百分点，相对提升 $\frac{63.8-55.4}{55.4}\approx 15.2\%$；`gpt-4o` 从 `60.2%` 升至 **`71.2%`**，绝对提高 `11.0` 个百分点，相对提升 $\frac{71.2-60.2}{60.2}\approx 18.3\%$。省去 `115k` 超长 Prompt 的 Prefill 计算后，端到端延迟也下降约 `90%`：`gpt-4o-mini` 从 `31.3 s` 降至 `3.20 s`，`gpt-4o` 从 `28.9 s` 降至 `2.58 s`，四分位距同步缩小一个数量级。因为原文中绝大部分是无关噪音和已失效状态，提前完成去噪与有效期筛选比硬塞全量文本更利于生成。

从成本结构看，这套架构把在线读取的重复 Prefill 开销前移为写入期的一次性构图开销：

$$
C_{\mathrm{total}}=C_{\mathrm{ingest}}+N_q\bigl(C_{\mathrm{retrieve}}+C_{\mathrm{rerank}}+C_{\mathrm{answer}}\bigr).
$$

一段记忆写入后若只被查询一两次，离线抽取的 Token 成本并不划算；当后续会话反复检索复用、查询次数 $N_q$ 足够大时，`115k` 降至 `1.6k` 省下的在线推理费用才会迅速覆盖构图投入。

### 六类题型涨跌与回退原因

![LongMemEval breakdown](/images/blog/graphiti-zep-temporal-knowledge-graph-agent-memory/graphiti-zep-table03-longmemeval-breakdown.webp)

分题型拆解暴露了图记忆的真实能力边界。收益最集中的是隐性偏好归纳与时态推理：`single-session-preference` 在 `gpt-4o` 上从 `20.0%` 升至 **`56.7%`**，绝对提升 `+36.7 pp`、相对增幅 `183.5%`，在 `gpt-4o-mini` 上也从 `30.0%` 升至 `53.3%`。`temporal-reasoning` 在两个模型上分别从 `36.5%` 升至 `54.1%` 和从 `45.1%` 升至 `62.4%`，均提高超过 `17` 个百分点，直接受益于 `<FACTS>` 模板附带的起止时间区间。`multi-session` 与 `single-session-user` 在 `gpt-4o` 上也分别取得 `44.3% -> 57.9%` 和 `81.4% -> 92.9%` 的增长。

但 `single-session-assistant` 却出现了明显回退：`gpt-4o-mini` 从 `81.8%` 跌到 `75.0%`，降幅 `6.8 pp`；`gpt-4o` 从 `94.6%` 跌到 `80.4%`，降幅 **`14.2 pp`**。此外 `knowledge-update` 在 `gpt-4o-mini` 上也小幅回落 `2.5 pp`，而在更擅长解析时间区间的 `gpt-4o` 上则上涨 `5.1 pp`。

`single-session-assistant` 考的是“助手之前给过什么建议或写过哪些具体内容”。Graphiti 的抽取模板默认围绕用户及外部实体关系建模，当助手在一轮里输出了长段方案、代码列表或条理分析，将其拆成零碎的 `(Entity)-[Fact]->(Entity)` 三元组会丢失原有篇章结构与细节。因此在工程落地时，**遇到追问助手过往原话或方案细节的意图，检索层应顺着溯源边直接拉回对应的 `EpisodicNode` 原文**，不能只投喂零散事实边。

## 工程边界与生态定位

把双时态记忆图投入生产环境，需要额外处理四类长期运行风险。

第一是消歧误差的级联扩散。如果 LLM 误把两个同名的不同客户合并到同一个 `EntityNode` UUID，两人的地址、订单和偏好会混进同一段 `summary`，后续消歧又会拿这段受污染的摘要继续判断。对具备确定业务主键的对象，如 `user_id`、`account_id`、`ticket_id`，应通过确定键或 `add_triplet()` 锚定节点，只把模糊的 LLM 消歧留给对话中出现的非结构化外部实体。

第二是历史边膨胀。双时态模型用闭合 `invalid_at` 与 `expired_at` 替代物理删除，长期运行后核心用户节点周围会积累大量失效边，拖慢同一实体对上的去重比对并放大 BFS 扇出。系统需要定期将超过保留窗口的陈旧失效边归档至冷存储，并在热查询里默认按活动边索引过滤。

第三是多租户边界与合规擦除。源码中的 `group_id` 只是逻辑命名空间，不具备 RBAC 鉴权能力。若放任前端或大模型在工具参数里自行填写 `group_id`，一次 Prompt 注入就可能跨租户读到他人记忆。生产部署必须由服务端网关依据已认证会话强制注入 `group_id`。执行 GDPR 擦除时，也必须顺着 `EpisodicNode -> EntityEdge -> EntityNode -> CommunityNode / SagaNode` 级联清理派生摘要与向量索引。

第四是与权威业务主库的分工。记忆图本质上是概率模型从事件流提炼出的认知缓存，适合承载偏好、背景和沟通过程；遇到账户实时余额、库存扣减或合同法律状态，仍必须走实时业务数据库的强一致接口。

把 Graphiti / Zep 放回相关系统矩阵，并对照本站的 [OpenSPG KAG](/blog/openspg-kag-knowledge-augmented-generation-paper-reading) 与 [Neo4j 源码精读](/blog/neo4j-graph-database-cypher-storage-engine-source-reading)，各组件的分工边界如下：

| 系统 / 框架 | 解决的核心问题 | 图与时间建模 | 在线执行方式 | 架构定位 |
| --- | --- | --- | --- | --- |
| MemGPT / Letta | 有限上下文窗口的自治换页 | 无显式图谱，分 Core / Archival 存储 | Agent 经工具调用自主读写 | 工作记忆控制器 |
| Microsoft GraphRAG | 静态大语料的宏观归纳问答 | 单时态实体图 + Leiden 层次社区 | Local 邻域 + 社区 Map-Reduce | 静态语料全局主题分析 |
| OpenSPG KAG | 专业领域多跳与数值逻辑问答 | 三层互索引 $KG_{cs}+KG_{fr}+RC$ + 概念对齐 | Logical Form 编译 + 图优先检索 + 反思 | 权威领域规程求解平面 |
| **Graphiti / Zep** | 流式对话与业务事件的长期记忆 | 三层子图 + 四维双时态边 | 无 LLM 的 Cosine + BM25 + BFS + 5 种重排 | 跨会话用户状态与动态记忆 |
| Neo4j | 属性图的高并发事务存储与遍历 | 定长记录 + 免索引邻接链 + WAL | Cypher 成本规划 + Slotted / Pipelined | 承载图数据的底层 ACID 引擎 |

如果业务场景以静态规章和严谨逻辑计算为主，应优先评估 KAG 一类的符号混合求解架构；如果核心诉求是跟踪持续变化的个体状态、历史演进与百毫秒级召回，Graphiti 才对得起它在写入期投入的抽取成本与运维复杂度。

## 参考资料

- Preston Rasmussen et al., [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956v1), arXiv:2501.13956v1, 2025.
- 官方开源仓库与文档：[getzep/graphiti](https://github.com/getzep/graphiti)（[`v0.29.2` 源码基线](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe)）、[Graphiti 官方文档](https://help.getzep.com/graphiti/getting-started/overview)、[Zep vs Graphiti 架构对比](https://help.getzep.com/zep-vs-graphiti).
- 核心源码入口：[`graphiti.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/graphiti.py)、[`nodes.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/nodes.py)、[`edges.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/edges.py)、[`maintenance/`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/utils/maintenance)、[`search.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/search/search.py)、[`search_config_recipes.py`](https://github.com/getzep/graphiti/blob/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/search/search_config_recipes.py)、[`driver/`](https://github.com/getzep/graphiti/tree/ff7e29ccd127d8d9721b5cbb2163a6407ef915fe/graphiti_core/driver).
- 相关领域工作：[MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)、[Microsoft GraphRAG](https://arxiv.org/abs/2404.16130)、[LoCoMo](https://arxiv.org/abs/2402.17753)、[LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory](https://arxiv.org/abs/2410.10813).
