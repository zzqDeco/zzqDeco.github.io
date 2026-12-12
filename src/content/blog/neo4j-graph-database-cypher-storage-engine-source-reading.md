---
title: "Neo4j 源码精读：属性图、Cypher 查询引擎、事务存储与图数据库工程"
description: "从 Neo4j 2026.06.0 Community 源码与 Cypher 论文双线精读属性图模型、查询编译执行、事务日志、页缓存、索引、Bolt 协议和 Community/Enterprise 边界"
pubDate: "2026-07-20T15:05:56+08:00"
updatedDate: "2026-07-20T15:05:56+08:00"
tags:
  - "Deep Reading"
  - "Neo4j"
  - "Graph Database"
  - "Cypher"
  - "Database Internals"
  - "Knowledge Graph"
  - "Code Reading"
draft: false
---

在关系型数据库里查一层外键关联开销很小，但一旦在金融反欺诈、供应链溯源或知识图谱问答里写到四跳以上自连接，延迟往往从几毫秒跳到几十秒。根源在于底层物理布局：B+Tree 关系表里不存在实体间的直接指针，每一跳都必须拿外键 ID 重查全局索引树，把局部遍历开销和全表历史总量绑在了一起。

纯内存邻接表虽然跳转快，却绕不开数据库的几道硬约束：断电恢复、并发修改双向链表、百万边超级节点扫描，以及声明式图模式的低成本编译。Neo4j 的做法是把邻接指针做成磁盘物理存储的一等公民，再在其上补齐查询优化器、预写日志、堆外页缓存和 ACID 事务内核。

本文结合 [Neo4j Community `2026.06.0`](https://github.com/neo4j/neo4j/tree/2026.06.0) 源码（commit [`eccd584a`](https://github.com/neo4j/neo4j/tree/eccd584a64d468af3daeab421478fe78567c518f)）、SIGMOD 2018 论文 [Cypher: An Evolving Query Language for Property Graphs](https://doi.org/10.1145/3183713.3190657) 与 [Neo4j 2026.06 官方技术手册](https://neo4j.com/docs/)，从属性图形式语义一路拆解到查询运行时、定长物理存储与事务索引。

## 属性图模型与免索引邻接

![Neo4j property graph model](/images/blog/neo4j-graph-database-cypher-storage-engine/neo4j-doc-fig01-property-graph-model.webp)

### 带标签属性图形式化

Neo4j 选择带标签属性图（Labeled Property Graph）而非传统语义网 RDF 三元组，核心考量在于关系本身需要挂载属性。在 RDF 里，一条边只是一个裸谓词 URI，若要记录“Alice 自 2022 年起在 Acme 担任高级工程师且置信度为 0.95”，不得不借助具体化拆出多个辅助节点与三元组；而在属性图中，关系拥有独立 ID、类型以及键值属性。

SIGMOD 2018 论文将属性图定义为七元组：

$$
G=(N,R,\operatorname{src},\operatorname{tgt},\iota,\lambda,\tau),
$$

其中 $N$ 和 $R$ 是互不相交的有限节点 ID 与关系 ID 集合，对应底层 64 位长整型内部 ID。全函数 $\operatorname{src}:R\to N$ 与 $\operatorname{tgt}:R\to N$ 指定每条有向关系的源节点与目标节点。有限偏函数 $\iota:(N\cup R)\times\mathcal K\rightharpoonup\mathcal V$ 将节点或关系与属性键映射到值，未设定的属性在求值时自然返回 `null`。$\lambda:N\to 2^{\mathcal L}$ 为节点分配有限标签集合，单个节点可携带多个标签；$\tau:R\to\mathcal T$ 为每条关系指派唯一类型。

该定义允许同一对节点间并存多条不同 ID、类型或属性的平行边。图上的路径则是节点与关系交替衔接的序列：

$$
p=n_1r_1n_2\cdots n_{m-1}r_{m-1}n_m,
$$

满足对每个 $1\le i < m$，有 $\operatorname{src}(r_i)=n_i \land \operatorname{tgt}(r_i)=n_{i+1}$ 或 $\operatorname{src}(r_i)=n_{i+1} \land \operatorname{tgt}(r_i)=n_i$，分别对应正向和反向遍历。

![Cypher paper example property graph](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig01-example-property-graph.webp)

![Neo4j graph traversal example](/images/blog/neo4j-graph-database-cypher-storage-engine/neo4j-doc-fig02-graph-traversal.webp)

### 免索引邻接的复杂度边界

以第二张图中的查询“谁导演了 Tom Hanks 参演的电影”为例，引擎先经索引定位 `Tom Hanks`，再沿 `:ACTED_IN` 跳至多部电影节点，最后沿 `:DIRECTED` 反向跳至导演节点。

对比关系型数据库 B+Tree 外键连接与免索引邻接（Index-Free Adjacency）在 $d$ 跳遍历上的开销，差异落在全局规模因子上。设关联表总边数为 $M$、B+Tree 扇出为 $B$、每跳平均匹配出 $b$ 条边，关系型数据库每次都要重新查一次 $O(\log_B M)$ 的索引树，总查找成本为：

$$
T_{\mathrm{RDBMS}}(d) = O\left(\sum_{i=1}^{d} b^{i-1} \cdot \log_B M\right).
$$

随着全库历史边数 $M$ 增至百亿级，$\log_B M$ 会乘在每一跳的每个中间节点上，且相邻关系的记录散落在不同叶子页里，导致频繁随机 I/O。

在免索引邻接模型下，找到起点后，顺着物理指针跳向邻居的单步寻址成本为常数 $O(1)$，与全库总规模 $M$ 无关。设第 $i$ 跳经类型与方向过滤后的有效分支因子为 $b_i$，则 $d$ 跳遍历访问的候选状态数为：

$$
\lvert C_d\rvert \approx \prod_{i=1}^{d} b_i, \qquad T_{\mathrm{Neo4j}}(d) = O\left(\prod_{i=1}^{d} b_i\right).
$$

这里存在一条必须看清的边界：**免索引邻接消除了单步查找里的 $\log_B M$ 全局惩罚，却不会消除多跳扩展的 $\prod_{i=1}^{d} b_i$ 组合扇出**。一旦路径撞上拥有百万条边的超级节点，或查询写了不设上界的 `[:KNOWS*]`，候选状态依旧会迅速膨胀。后续的成本优化器与密集节点存储结构，都是在围绕这条边界做控制。

### 社区版与企业版内核边界

自 2025 年起 Neo4j 主线改用 `YYYY.MM` 日历版本号，与 `5.26 LTS` 并行维护，默认查询语言已演进至 Cypher 25。本文走读的 [`neo4j/neo4j` Community `2026.06.0`](https://github.com/neo4j/neo4j/tree/eccd584a64d468af3daeab421478fe78567c518f) 基于 Java 21、Scala 2.13.17、Lucene 10.4.0 与 Netty 4.2.15 构建，与商业闭源 Enterprise / Aura 版的内核边界对照如下：

| 内核维度 | Community Edition（本文源码范围） | Enterprise Edition / Aura |
| --- | --- | --- |
| 底层存储格式 | `aligned` 定长记录格式，基于 [`RecordStorageEngine`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/record-storage-engine/src/main/java/org/neo4j/internal/recordstorage/RecordStorageEngine.java) | 默认 `block` 分块存储格式，紧打包相邻数据并支持原生 `VECTOR` 类型列 |
| 物理运行时 | `slotted` runtime，槽位数组上的流式迭代器 | 额外提供按块融合管线的 `pipelined` 与多核只读 `parallel` runtime |
| 完整性约束 | 节点与关系属性的 `IS UNIQUE` 唯一性约束 | 额外支持 `IS NOT NULL`、`IS :: TYPE` 与组合键 `NODE/RELATIONSHIP KEY` |
| 拓扑与高可用 | 单业务库加 `system` 系统库，单机部署 | 多数据库实例、Composite Database 联邦查询与 Raft 集群读写分离 |
| 安全治理 | 基础身份认证与密码策略 | 细粒度 RBAC、按标签/关系/属性拦截的访问控制与 SSO/Kerberos 审计 |

## Cypher 形式语义与多集代数

Cypher 用 `(r:Researcher)-[:SUPERVISES]->(s:Student)` 这样的字符画直接描绘子图形状，省去了 SQL 里反复手写外键连接的负担。但语法之外，引擎仍需要严密的代数定义来规定 `MATCH`、`OPTIONAL MATCH`、`WITH` 与 `UNION` 组合后的精确结果。

### 变量绑定多集表与 WITH 屏障

下面这条出自 SIGMOD 2018 论文的查询，统计每位研究员指导的学生人数及其论文累计被多少篇不同论文直接或间接引用：

```cypher
MATCH (r:Researcher)
OPTIONAL MATCH (r)-[:SUPERVISES]->(s:Student)
WITH r, count(s) AS studentsSupervised
MATCH (r)-[:AUTHORS]->(p1:Publication)
OPTIONAL MATCH (p1)<-[:CITES*]-(p2:Publication)
RETURN r.name, studentsSupervised,
       count(DISTINCT p2) AS citedCount
```

![Cypher variable bindings](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig02-variable-bindings.webp)

查询每一步的输出都是一张由变量绑定记录构成的多集表（Bag of Records）。每当一条子路径满足模式，就生成一条从变量名到图元素或标量值的映射记录 $u$，如 $u = \{r \mapsto n_6, s \mapsto n_7\}$。

中间表之所以采用允许重复行的多集而非集合，是因为在执行 `count(*)` 或 `sum(x.price)` 等聚合前，不同路径常会投影出相同的剩余变量组合；若默认去重，不仅每步都要支付哈希去重成本，还会抹掉来自不同分支的有效计数。

这段查询中间插入 `WITH r, count(s) AS studentsSupervised` 同样是为了控制基数。如果某位研究员指导了 3 名学生并发表了 4 篇论文，省掉中间聚合直接连写两次 `MATCH`，第一阶段产出的 3 行会在第二阶段各自乘出 4 篇论文，中间表膨胀到 $3 \times 4 = 12$ 行，`count(s)` 也会变成错误的 12。**`WITH` 充当了显式的作用域与基数屏障**，只有被导出的变量才能进入下一阶段，在下一轮一对多扩展前把每位研究员重新收拢为一行。

### 模式语法与边唯一性约束

论文为 openCypher 与后续 ISO GQL 规范化了完整的符号体系与路径模式语法：

![Cypher notation table](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-table01-notation.webp)

![Cypher pattern syntax](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig03-pattern-syntax.webp)

路径模式 $\pi$ 由节点模式 $\chi = (a, L, P)$ 与关系模式 $\rho = (a, d, T, I, P)$ 交替拼接而成：

$$
\pi = \chi_1\,\rho_1\,\chi_2\cdots\chi_{m-1}\,\rho_{m-1}\,\chi_m.
$$

节点模式限定变量名 $a$、必含标签集 $L$ 和属性条件 $P$；关系模式限定变量名 $a$、方向 $d\in\{\rightarrow,\leftarrow,\leftrightarrow\}$、允许类型集 $T$、跳数区间 $I$ 和属性条件 $P$。图中的具体路径 $p$ 在已有绑定 $u$ 下满足模式 $\pi$，记作 $(p, G, u) \models \pi$。面对可变长关系如 `-[e:KNOWS*1..3]->`，形式语义通过刚性展开将其等价为长度为 1、2、3 的定长路径模式之并，关系变量 $e$ 绑定为路径上的关系列表。

![Students and teachers property graph](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig04-students-teachers-graph.webp)

在包含双向边和环路的图上，模式匹配语义的选择直接决定查询能否终止。若采用不做限制的纯同态匹配，遍历器从 `a` 走到 `b` 后可以顺着同一条边原路退回 `a` 来回震荡；若在另一端强制要求路径上所有节点互异的节点同构，又会导致 `(a)-[:KNOWS]->(b)-[:KNOWS]->(c)-[:KNOWS]->(a)` 这类闭环检测模式永远无法命中。

Cypher 取了中间方案，采用**边唯一性约束（Edge Isomorphism）**：在单条 `MATCH` 匹配的实例路径 $p = n_1 r_1 n_2 \cdots r_{m-1} n_m$ 中，同一节点允许重复出现以支持环路匹配，但同一条物理关系 $r_i$ 绝不允许经过两次，即 $i \neq j \implies r_i \neq r_j$。由于有限图的物理边总数 $\lvert R\rvert$ 有上界，哪怕写下无界可变长匹配 `[:KNOWS*]`，合法路径集合在数学上也必定有限。

### 子句复合与三值逻辑

整条 Cypher 查询 $Q$ 的语义统一定义为输入表到输出表的函数复合：

$$
\operatorname{output}(Q,G)=\llbracket Q\rrbracket_G(T_0), \qquad T_0 = \{()\}.
$$

执行前引擎先构造仅含一行空绑定的种子表 $T_0$，后续的 `MATCH`、`WHERE`、`WITH`、`UNWIND`、`RETURN` 都以多集表为输入并产出新的多集表。论文用下面两张图分别给出了核心语法与查询级求值规则：

![Core Cypher syntax](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig05-core-syntax.webp)

![Formal semantics of Cypher queries](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig06-query-semantics.webp)

记记录 $u$ 在多集表 $T$ 中的出现次数为 $\operatorname{mult}_T(u)$，`UNION ALL` 将两表重数相加：

$$
\operatorname{mult}_{T_1\uplus T_2}(u) = \operatorname{mult}_{T_1}(u)+\operatorname{mult}_{T_2}(u),
$$

而 `UNION` 再把所有正重数截断为 $1$。具体到单条子句的语义规则见下图：

![Formal semantics of Cypher clauses](/images/blog/neo4j-graph-database-cypher-storage-engine/cypher-paper-fig07-clause-semantics.webp)

对已有绑定 $u$，普通 `MATCH` 在找不到邻居（$\operatorname{match}(u, \pi) = \varnothing$）时直接丢弃该行，等价于内连接；`OPTIONAL MATCH` 对应左外连接，匹配失败时保留原行并把新引入的自由变量 $\operatorname{free}(\pi)$ 置为 `null`：

$$
\operatorname{optional}(u,\pi)=
\begin{cases}
\operatorname{match}(u,\pi), & \operatorname{match}(u,\pi)\neq\varnothing,\\
\{u\cup\{x\mapsto\text{null}\mid x\in\operatorname{free}(\pi)\}\}, & \text{otherwise}.
\end{cases}
$$

结合三值逻辑求值规则，`WHERE` 所在位置会彻底改变外连接语义。由于 `WHERE` 只放行严格求值为 `true` 的行，在下面的写法中，`WHERE p.category = 'Book'` 隶属于 `OPTIONAL MATCH` 的连接条件，从未买过书的用户仍会被保留下来，其 `p` 为 `null`，`count(p)` 正确返回 `0`：

```cypher
MATCH (u:User)
OPTIONAL MATCH (u)-[r:PURCHASED]->(p:Product)
WHERE p.category = 'Book'
RETURN u.id, count(p)
```

若在 `OPTIONAL MATCH` 后先写 `WITH u, p` 再单独写 `WHERE p.category = 'Book'`，未购书用户的 `p.category = 'Book'` 会求值为 `null` 而被过滤掉，外连接随之退化为内连接。演进到 Neo4j 2026.06 的 Cypher 25 后，这套函数复合模型保持不变，并在其上扩展出了量化路径模式如 `((a)-[:TRANSFERRED]->(b WHERE b.riskScore > 0.8)){1,5}`、`EXISTS / COUNT / COLLECT` 标量子查询以及向量检索子句 `SEARCH`。

## 查询编译、成本规划与运行时

客户端发出一条 Cypher 语句后，在 `2026.06.0` 内核中会经过从网络协议到存储游标的五段处理：

```text
Application / Official Driver
        |
        v  1. TCP / WebSocket + 4-byte Magic (60 60 B0 17)
BoltServer (community/bolt) -> PackStream 编解码与连接状态机 (HELLO / RUN / PULL n)
        |
        v  2. ExecutionEngine.scala
Cypher Front-End (community/cypher/front-end) -> AST 解析、变量作用域校验与规范化重写
        |
        v  3. QueryCache 查表 (命中则直接跳至第 5 步，统计偏移超阈值则触发 Replanning)
CypherPlanner.scala -> 读取 Count Store 与索引统计，基于 IDP 算法搜索最优 LogicalPlan
        |
        v  4. Runtime 编译映射
Slotted / Pipelined Runtime -> 分配槽位偏移数组，生成可执行算子流水线 (ExecutableQuery)
        |
        v  5. KernelTransactionImplementation
StorageEngine SPI -> 合并内存 TransactionState 与底层 RecordStorageEngine / Index 游标
```

![Cypher query lifecycle](/images/blog/neo4j-graph-database-cypher-storage-engine/neo4j-doc-fig03-cypher-query-lifecycle.webp)

### Bolt 协议与流式背压

Neo4j 在 `7687` 端口提供自研二进制协议 Bolt，入口位于 [`BoltServer.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/bolt/src/main/java/org/neo4j/bolt/BoltServer.java)。除了用紧凑的 PackStream 编码省去 JSON 序列化开销外，其核心设计在于把执行拆分为两个独立原语。客户端发送 4 字节魔数 `0x60 0x60 0xB0 0x17` 完成握手后，先发 `RUN <query> <parameters> <metadata>` 触发规划并打开顶层游标，服务端此时并不急于算完所有结果；随后客户端按消费节奏发送 `PULL {"n": 1000}` 或 `DISCARD` 分批拉取记录。

当下游消费变慢或 TCP 缓冲区写满时，Netty 通道暂停读取，服务端算子树随之挂起，不再继续推进页缓存遍历。这条端到端背压链路避免了大结果集查询瞬间耗尽服务端堆内存。

### IDP 成本规划与核心扩展算子

查询文本进入 [`ExecutionEngine.scala`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/cypher/src/main/scala/org/neo4j/cypher/internal/ExecutionEngine.scala) 后，前端 `community/cypher/front-end` 执行词法语法解析、作用域检查和字面量参数化重写。若 [`QueryCache.scala`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/cypher/src/main/scala/org/neo4j/cypher/internal/QueryCache.scala) 未命中该 AST 指纹，或底层数据规模较上次编译漂移超过重规划阈值，便交由 [`CypherPlanner.scala`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/cypher/src/main/scala/org/neo4j/cypher/internal/planning/CypherPlanner.scala) 生成逻辑计划。

考虑一条两跳查询：

```cypher
MATCH (u:User {country: 'CN'})-[:PURCHASED]->(p:Product {sku: 'SKU-9981'})
RETURN u.id
```

语句只声明了匹配形状，未指定执行方向。从左往右先扫出 500 万个 `country = 'CN'` 的用户再逐一扩展购买边，代价会达到千万级读取。先走唯一索引 `NodeUniqueIndexSeek` 命中 `sku = 'SKU-9981'` 的单个商品节点，再沿入边反向拉出几十名买家并过滤国籍，只需几十次记录读取。两头分别定位后再做哈希或探测连接也是可行选项。

`CypherPlanner` 把 AST 转成查询图后，依靠三套机制选出低代价方案。首先是内核维护的 Counts Store 与选择率估计：存储层实时记录各标签节点数、各类型关系数以及单端带标签的关系数，结合索引采样的属性分布算出谓词选择率 $s_k \in [0, 1]$，按乘积估算输出基数：

$$
\lvert R_{\mathrm{out}}\rvert \approx \lvert R_{\mathrm{in}}\rvert \cdot \prod_{k} s_k.
$$

其次是迭代动态规划（Iterative Dynamic Programming, IDP）。当模式包含七八个节点与关系时，连接顺序数量呈阶乘级增长；IDP 在受控大小的子图块内跑自底向上动态规划，选出局部最优子计划后折叠查询图再进入下一轮迭代，在几毫秒编译预算内兼顾计划质量与搜索开销。

落地到图扩展算子，计划树主要由三类算子协作。`Expand(All)` 从已知一端顺着关系链扫出所有未绑定邻居。`Expand(Into)` 用于关系两端均已绑定的场景如闭环检测或双锚点汇合，引擎自动挑度数较小、优先非密集的那一端顺链探测，省去全量枚举邻居再连接。`NodeHashJoin` 则在左右两个独立子模式都较大时，为左子树建哈希表再流式探测右子树，打破深层嵌套循环。

### Slotted 运行时与执行诊断

如果物理算子每产出一行都分配一个 `Map[String, AnyValue]` 存变量绑定，百万行查询会制造大量短命堆对象并触发频繁 GC。社区版默认的 [`Slotted Runtime`](https://github.com/neo4j/neo4j/tree/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/slotted-runtime) 在编译期遍历逻辑计划，为每个变量静态分配双数组槽位下标。`long[] longSlots` 直接用原生 64 位 `long` 存放节点 ID、关系 ID 和布尔标记，实现零装箱；`AnyValue[] refSlots` 存放字符串、数组、路径等引用值。运行期间算子仅传递槽位偏移，真正访问 `u.name` 等属性时才凭 `longSlots` 中的 ID 延迟读取存储层。企业版的 Pipelined Runtime 进一步将相邻算子融合进同一循环，按约 1024 行槽位的 Morsel 块在 CPU 缓存内流转，并支持只读查询的多核并行分片。

排查慢查询时，在语句前加 `PROFILE` 可得到每个算子的真实执行指标：

![Neo4j query plan parts](/images/blog/neo4j-graph-database-cypher-storage-engine/neo4j-doc-fig04-query-plan-parts.webp)

诊断计划树时重点盯四项信号。一是 `Estimated Rows` 与实际 `Rows` 的落差，相差数个数量级通常说明谓词强相关或统计过时导致选错起点。二是 `DB Hits` 暴增的算子，往往对应超级节点无过滤扫边或缺失索引的全量属性读取。三是 `Page Cache Hits / Misses`，大量 Miss 意味着热工作集超出 `server.memory.pagecache.size` 正在触发磁盘随机读。四是计划中出现的 `Eager` 算子：读写混合语句若存在后续写入影响前面扫描的万圣节问题，或存在全局排序与无键聚合，引擎会插入 `Eager` 把上游全部结果一次性物化进 JVM 堆内存，常直接引发 `MemoryPoolOutOfMemoryError`。

## 定长记录存储与堆外页缓存

### 定长记录与双向关系链

为了解耦事务内核与底层文件布局，`community/kernel-api` 定义了 [`StorageEngine.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel-api/src/main/java/org/neo4j/storageengine/api/StorageEngine.java) SPI；开源社区版在 [`community/record-storage-engine`](https://github.com/neo4j/neo4j/tree/eccd584a64d468af3daeab421478fe78567c518f/community/record-storage-engine) 下提供 [`RecordStorageEngine.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/record-storage-engine/src/main/java/org/neo4j/internal/recordstorage/RecordStorageEngine.java)，对应 `aligned` 格式。

节点可能没有属性，也可能带着几十个属性甚至大段文本。为了维持数组级 $O(1)$ 寻址，Neo4j 将**拓扑骨架与变长属性分离**，把节点、关系和属性分别存进定长二进制文件：

```text
neostore.nodestore.db (定长 15 Bytes/条, aligned 格式按页对齐)
+--------+----------------+----------------+----------------+------------+
| in_use | next_rel_id    | next_prop_id   | inline_labels  | extra_flag |
+--------+----------------+----------------+----------------+------------+
    |            |                 \-------------------------------+
    |            v  O(1) 算术偏移跳转                               |
    |     neostore.relationshipstore.db (定长 34 Bytes/条)          v
    |     +--------+--------+--------+------+-----------+-----------+-----------+-----------+
    |     | in_use | first  | second | type | first_prev| first_next| sec_prev  | sec_next  |
    |     |        | node   | node   | id   | rel_id    | rel_id    | rel_id    | rel_id    |
    |     +--------+--------+--------+------+-----------+-----------+-----------+-----------+
    |                                                                             |
    +-----------------------------------------------------------------------------+
                                                                                  v
                                                 neostore.propertystore.db (定长 41 Bytes/条)
                                                 +--------+-----------+-----------+-------------------+
                                                 | in_use | prev_prop | next_prop | 4x8B prop_blocks  |
                                                 +--------+-----------+-----------+-------------------+
                                                                                          | (超长溢出)
                                                                                          v
                                                                               Dynamic String/Array Store
```

因为 `NodeStore` 与 `RelationshipStore` 记录长度严格固定，且 `aligned` 格式保证记录不跨内存页边界，根据内部 ID 计算物理字节偏移只需一次乘法和加法，无需查询任何 ID 映射树：

$$
\operatorname{offset}(id)=\operatorname{headerSize}+id\cdot\operatorname{recordSize}.
$$

节点记录仅占 15 字节基础结构，保存 `inUse` 标志、第一条关联关系指针 `nextRelId`、第一条属性记录指针 `nextPropId` 和 5 字节 `labels` 字段。标签不超过 4 个时，标签 Token ID 直接内联编码在这 5 字节内，超出才外溢至 Dynamic Label Store。

关系记录占 34 字节基础结构，同时连接源节点 `firstNode` 与目标节点 `secondNode`。为了让单份关系记录同时支持两端遍历和 $O(1)$ 摘除，每条记录内部嵌入了两套独立的双向链表指针。`firstPrevRelId` 与 `firstNextRelId` 串起属于 `firstNode` 的关系链，`secondPrevRelId` 与 `secondNextRelId` 串起属于 `secondNode` 的关系链。遍历节点 $u$ 的邻居时，读出首条关系后判断 $u$ 位于哪一端，即可沿对应链表的 `next` 指针向前推进。删除中间关系时，也只需改写前后相邻记录的指针。

属性记录单条 41 字节，内置 4 个 8 字节的 `PropertyBlock`。布尔、整数、浮点、时间乃至短 UTF-8 字符串和短数组通过位编码直接内联存放在这些槽位里，单次页读即可取出多达 4 个属性；超长字符串和大数组才指向外部的 `DynamicStringStore` 或 `DynamicArrayStore`。

### 密集节点与关系组拆链

单条合并链表在度数极不均衡的节点上会失效。假设大 V 节点挂着 100,000 条 `:FOLLOWS` 入边和 2 条 `:WORKED_AT` 出边，若全部混在一条双向链表中，查询 `MATCH (u)-[:WORKED_AT]->(company)` 也得扫遍十万条无关粉丝边。

`RecordStorageEngine` 对此实现了密集节点自动分桶。节点度数低于阈值 `db.relationship_grouping_threshold = 50` 时保持稀疏形态，直接指向单条关系链以节省空间；度数突破 50 后，内核将节点 `dense` 标志置 `1`，把 `nextRelId` 改指向 `RelationshipGroupStore` 中的分组记录链。每个分组记录对应一种关系类型 `type`，内部拆出 `firstOut`、`firstIn`、`firstLoop` 三个独立链表头。此后查询上述大 V 的 `:WORKED_AT` 出边，只需在少量类型分组里定位对应记录，沿 `firstOut` 两跳即可取完目标边。

### MuninnPageCache 与乐观读

定长存储文件与原生索引文件由堆外页缓存 [`MuninnPageCache.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/io/src/main/java/org/neo4j/io/pagecache/impl/muninn/MuninnPageCache.java) 统一调度，文件按 8 KiB 切页常驻堆外内存。

放弃操作系统 `mmap` 自行实现页缓存主要基于两点。第一是掌控刷盘顺序：操作系统可能随时在后台把 `mmap` 脏页刷入磁盘，一旦脏页先于 WAL 落盘并发生断电，数据文件将无法恢复；自管页缓存能精确控制每页何时刷盘。第二是隔离 JVM GC：数百 GB 图缓存驻留堆外内存，不会增加垃圾回收器扫描负担。

在并发读写控制上，图遍历每秒执行上千万次 `PageCursor` 跳转，若每次读 15 字节记录都加 `ReentrantReadWriteLock`，多核间的锁缓存行争抢会严重拖慢吞吐。`MuninnPageCache` 为读游标实现了基于页头版本号的无锁乐观读协议：

```java
// 读线程读取定长记录的标准乐观重试循环范式
do {
    readRecord(cursor, record);
} while (cursor.shouldRetry());
```

写线程改页时递增页头版本号；读线程无锁读取字节，仅通过 `cursor.shouldRetry()` 检查期间页版本是否变动或页面被驱逐。绝大多数读取无冲突一次通过，偶发并发撕裂读则在原地重读即可。配合 Clock-Sweep 替换策略，记页缓存命中数为 $H$、缺页中断数为 $M$，有效访问速度直接受限于命中率 $\operatorname{hitRatio}=\frac{H}{H+M}$。

## 事务、WAL 日志与多维索引

### 事务叠加视图与并发锁

执行一条 `CREATE (a)-[:KNOWS]->(b)` 并不只是在关系文件末尾追加记录，还必须同时改写节点 `a`、`b` 以及原链头关系的多个双向链表指针。[`KernelTransactionImplementation.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel/src/main/java/org/neo4j/kernel/impl/api/KernelTransactionImplementation.java) 将单次读写事务的执行收口为六步：

```text
1. beginTransaction() -> 分配事务快照与空 TransactionState (JVM Heap)
2. 事务内读写执行:
   - 写操作: 获取目标节点/关系的排他锁 (Exclusive Lock)，将变更记录在私有 TransactionState 中 (此时不改 MuninnPageCache)
   - 读操作: 内核 Cursor 自动将 [底层 MuninnPageCache 页面] + [当前事务私有 TransactionState] 实时合并为叠加视图 (Read-Your-Own-Writes)
3. prepare & validate -> 校验唯一性约束，将内存态 TransactionState 编译为物理 StorageCommands (NodeCommand, RelationshipCommand, PropertyCommand...)
4. TransactionLogWriter -> 将事务 Command 列表顺序追加写入 WAL 日志文件并执行 fsync/force 持久化边界
5. StorageEngine.apply() -> 将 Commands 真正写入 MuninnPageCache 内存页、Counts Store 与各类索引
6. close / releaseLocks() -> 递增已提交事务水位，释放持有的所有实体锁与 Schema 锁
```

把未提交修改暂存在事务私有堆内存 `TransactionState` 里、提交时再物化进共享页缓存，同时解决了两件事。其他并发读事务自然只能看到已提交状态，满足 Read Committed 隔离级别。若事务中途回滚，只需丢弃内存中的 `TransactionState` 并放锁，不必把改到一半的双向链表指针逐一逆向还原。

因为增删关系必须改写端点链表头，内核需要对端点节点获取排他锁，尽管密集节点并发加边已做了细粒度锁优化。当两个事务以相反顺序请求节点 `a` 和 `b` 的锁形成等待环路时，Forseti Lock Manager 会立即检测到死锁并中止其一。随后内核抛出归类为 `TransientError` 的 `DeadlockDetectedException`，官方驱动的 `session.executeWrite(...)` 会按指数退避自动重试。

### WAL 预写日志与崩溃恢复

事务提交时并不直接把散落在不同位置的 8 KiB 脏页随机刷盘，而是由 [`TransactionLogWriter.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel/src/main/java/org/neo4j/kernel/impl/transaction/log/TransactionLogWriter.java) 将带有 `before` 和 `after` 镜像的 `StorageCommand` 打包顺序追加到日志末尾并执行 `fsync` 或 Group Commit，把多次随机 I/O 合并为单次顺序 I/O。

日志落盘必须严格早于对应脏页落盘，即 WAL 顺序不变量：

$$
\operatorname{durable}(\text{log record}) \prec \operatorname{durable}(\text{data page}).
$$

后台线程定期执行 Checkpoint，将截至已提交事务 $t_c$ 的所有脏页刷盘并在日志中写下检查点标记。若实例在最后一条落盘事务 $t_d$ 后突发断电，重启时只需顺序重放半开区间 $(t_c, t_d]$ 内的 `StorageCommand`，无需从头扫描历史日志。

### GBPTree 与 Lucene 混合索引

免索引邻接解决找到锚点后的多跳遍历，定位起始锚点则依赖六类索引子系统：

| 索引类别 | 索引名称 | 底层结构与源码入口 | 核心用途 |
| --- | --- | --- | --- |
| 结构与精确索引 | Token Lookup Index | 原生 [`GBPTree`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/index/src/main/java/org/neo4j/index/internal/gbptree/GBPTree.java) 位图映射 | 按节点标签或关系类型快速扫描，默认存在 |
| 结构与精确索引 | Range Index | 原生 `GBPTree`（$O(\log_B N)$） | 等值、区间、`STARTS WITH` 及唯一性约束支撑 |
| 结构与精确索引 | Text Index | 专用子串原生索引 | 加速 `CONTAINS` 与 `ENDS WITH` 精确子串匹配 |
| 结构与精确索引 | Point Index | Hilbert 空间曲线 + `GBPTree` | 二维、三维地理坐标距离与包围盒检索 |
| 语义与近似索引 | Full-Text Index | Lucene `10.4.0` 倒排索引（[`FulltextIndexProvider`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/lucene-index/src/main/java/org/neo4j/kernel/api/impl/schema/fulltext/FulltextIndexProvider.java)） | 跨多标签多属性分词、模糊匹配与 BM25 排序 |
| 语义与近似索引 | Vector Index | Lucene `10.4.0` HNSW（[`VectorIndexProvider`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/lucene-index/src/main/java/org/neo4j/kernel/api/impl/schema/vector/VectorIndexProvider.java)） | 1～4096 维稠密向量 ANN 检索、量化压缩与预过滤 |

[`GBPTree.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/index/src/main/java/org/neo4j/index/internal/gbptree/GBPTree.java) 的全称是 Generation-Aware B+Tree，用以简化 B+Tree 分裂与合并时的崩溃恢复。传统做法要写复杂的物理逻辑混合 WAL，而 `GBPTree` 为每个 Checkpoint 周期递增世代号：已安全落盘的旧世代叫 `stable generation`，当前修改中的新世代叫 `unstable generation`。树内每个逻辑指针占据带世代号和校验和的两个物理槽位 Slot A 与 Slot B。树结构分裂时严禁覆盖旧世代页面与槽位，而是分配新页并把新指针写入 `unstable` 槽位，相当于指针槽位级的写时复制。发生崩溃重启时，只需忽略大于最近一次 Checkpoint 世代号的 `unstable` 槽位，树就原地回到一致快照，再重放 $(t_c, t_d]$ 的逻辑更新即可。

在语义检索侧，Neo4j `2026.06` 将 Lucene `10.4.0` 的倒排索引与 HNSW 向量图直接纳入内核事务生命周期，支持标准 BM25 与余弦相似度打分：

$$
\operatorname{score}_{\mathrm{BM25}}(D,Q)=\sum_{q\in Q}\operatorname{IDF}(q)\frac{f(q,D)(k_1+1)}{f(q,D)+k_1\left(1-b+b\frac{\lvert D\rvert}{\operatorname{avgdl}}\right)},\qquad
\operatorname{cos}(x,y)=\frac{x\cdot y}{\|x\|_2\|y\|_2}.
$$

最新的 `vector-2026.06` provider 支持整型量化与标量属性联合索引，Cypher 25 也以声明式 `SEARCH` 子句替代了旧版 `CALL db.index.vector.queryNodes` 过程。这样在构建上层 GraphRAG 或 Agent 记忆时，不必再额外维护一套外部向量库并处理双写对齐，可在单条查询计划里串联向量找锚点、标量过滤与图多跳扩展。

## 集群复制与生产查询实践

### Raft 日志复制与因果书签

企业版多副本集群通过 Raft 复制事务日志实现高可用与读扩展。

![Neo4j Enterprise cluster operational view](/images/blog/neo4j-graph-database-cypher-storage-engine/neo4j-doc-fig05-enterprise-cluster-operational-view.webp)

![Neo4j Enterprise follower and writer routing](/images/blog/neo4j-graph-database-cypher-storage-engine/neo4j-doc-fig06-enterprise-follower-writer-routing.webp)

Primary 节点间经由 Raft 复制的是由 `StorageCommand` 组成的事务日志流。写事务统一路由到单一 Writer 节点完成加锁与命令生成，日志在多数派落盘即返回提交。Secondary 节点则异步拉取日志流重放，承担大规模只读查询。

为了避免“刚在 Writer 创建节点、下一毫秒在延迟的 Follower 查不到”，Neo4j 引入了因果书签（Causal Chaining Bookmarks）。每次写事务提交后，服务端返回单调递增的事务日志位置 ID。同一会话或显式传递该 Bookmark 的后续读请求在 Bolt `BEGIN` 中附带此 ID。目标 Follower 若本地重放水位尚未追上，会短暂等待对应日志重放完成后再打开读快照，兼顾读扩展性与因果一致性。

### 建模写法与慢查询边界

顺着优化器与存储引擎的行为写 Cypher，有两处常见写事务模式需要特别注意。其一是先建唯一约束，且 `MERGE` 模式里只放唯一主键，可变属性一律放进 `ON CREATE SET` 或 `SET`：

```cypher
-- 1. 建立唯一约束（底层自动创建 GBPTree 唯一索引，提供 O(log N) 的 NodeUniqueIndexSeek 入口）
CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE;
CREATE CONSTRAINT item_id_unique IF NOT EXISTS FOR (i:Item) REQUIRE i.id IS UNIQUE;

-- 2. 正确的幂等写入：MERGE 里只写唯一键，可变属性一律放在 ON CREATE SET / SET 中
MERGE (u:User {id: $userId})
  ON CREATE SET u.createdAt = datetime()
SET u.lastActiveAt = datetime(), u.tier = $tier

MERGE (i:Item {id: $itemId})
SET i.title = $title, i.embedding = $embedding

MERGE (u)-[r:INTERACTED]->(i)
SET r.weight = $weight, r.updatedAt = datetime()
```

如果把可变属性如 `tier` 写进 `MERGE`，一旦用户等级变更，引擎因匹配不到旧节点转而执行 `CREATE`，会立刻撞上唯一约束报错。

其二是跨系统写一致性。既要在 Neo4j 更新额度建订单、又要通知 Kafka 下游时，不要在事务闭包里直接发起外部网络调用，以免拉长锁持有时间或导致两边状态撕裂；更稳妥的做法是在客户端重试闭包之外预先生成幂等 UUID 如 `$orderId` 和 `$eventId`，并在同一数据库事务里原子写入 `:OutboxEvent` 节点由后台中继：

```cypher
MATCH (u:User {id: $userId})
WHERE u.quota >= $amount
SET u.quota = u.quota - $amount
CREATE (o:Order {id: $orderId, amount: $amount, createdAt: datetime()})
CREATE (u)-[:PLACED]->(o)
CREATE (:OutboxEvent {
  id: $eventId,
  topic: 'ORDER_CREATED',
  payloadId: $orderId,
  createdAt: datetime()
})
```

生产中压降慢查询，核心围绕路径边界、关系组命中与内存配置三方面展开。路径上，线上 OLTP 严禁无界可变长匹配 `[:REL*]`，应显式收敛到如 `[:REL*1..4]` 并用 Cypher 25 量化路径模式在每跳内部提前过滤。统计同一实体的多路一对多维度时，每段后用 `WITH` 聚拢为单行或改用 `COUNT { (u)-[:FOLLOWS]->() }` 标量子查询，防止隐式笛卡尔积。

存储与索引侧，经过高频节点必须写明具体关系类型与方向如 `-[:PURCHASED]->`，才能命中密集节点在 `RelationshipGroupStore` 里的分桶子链。因为关系链表不按属性排序，百万条 `[:LOGGED_IN]` 边按日期过滤仍需全扫属性页，此时拆出分桶节点 `(:User)-[:LOGGED_ON]->(:Day {date: '2026-07-20'})-[:AT_DEVICE]->(:Device)` 或细化关系类型可把百万扫描压回常数级。同时需警惕未命中有序 Range Index 的全局 `ORDER BY ... LIMIT`，并把机器内存优先留给堆外 `server.memory.pagecache.size` 以覆盖热图文件，而非全部分给 JVM Heap。

## 源码入口与技术栈定位

顺着前述执行链路查阅 [`neo4j/neo4j`（`2026.06.0`）](https://github.com/neo4j/neo4j/tree/eccd584a64d468af3daeab421478fe78567c518f) 源码，核心模块与入口类对应如下：

| 子系统 | Maven 模块路径 | 关键入口与职责 |
| --- | --- | --- |
| Bolt 网络协议 | `community/bolt` | [`BoltServer.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/bolt/src/main/java/org/neo4j/bolt/BoltServer.java)：Netty 握手、PackStream 编解码与背压状态机 |
| Cypher 前端 | `community/cypher/front-end` | Parser、AST、语义检查 `SemanticCheck` 与规范化重写 |
| 编译与规划器 | `community/cypher/cypher` | [`ExecutionEngine.scala`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/cypher/src/main/scala/org/neo4j/cypher/internal/ExecutionEngine.scala)、[`CypherPlanner.scala`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/cypher/src/main/scala/org/neo4j/cypher/internal/planning/CypherPlanner.scala)、[`QueryCache.scala`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/cypher/cypher/src/main/scala/org/neo4j/cypher/internal/QueryCache.scala) |
| 槽位运行时 | `community/cypher/slotted-runtime` | `SlottedPipeMapper`、`long[] / AnyValue[]` 槽位布局与算子执行 |
| 事务与锁内核 | `community/kernel` | [`GraphDatabaseFacade.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel/src/main/java/org/neo4j/kernel/impl/factory/GraphDatabaseFacade.java)、[`KernelTransactionImplementation.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel/src/main/java/org/neo4j/kernel/impl/api/KernelTransactionImplementation.java) |
| 存储引擎 | `kernel-api`, `record-storage-engine` | [`StorageEngine.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel-api/src/main/java/org/neo4j/storageengine/api/StorageEngine.java)、[`RecordStorageEngine.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/record-storage-engine/src/main/java/org/neo4j/internal/recordstorage/RecordStorageEngine.java) 与定长 Store |
| 页缓存与日志 | `community/io`, `kernel/.../transaction/log` | [`MuninnPageCache.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/io/src/main/java/org/neo4j/io/pagecache/impl/muninn/MuninnPageCache.java)、[`TransactionLogWriter.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/kernel/src/main/java/org/neo4j/kernel/impl/transaction/log/TransactionLogWriter.java) |
| 树与语义索引 | `community/index`, `community/lucene-index` | [`GBPTree.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/index/src/main/java/org/neo4j/index/internal/gbptree/GBPTree.java)、[`FulltextIndexProvider.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/lucene-index/src/main/java/org/neo4j/kernel/api/impl/schema/fulltext/FulltextIndexProvider.java)、[`VectorIndexProvider.java`](https://github.com/neo4j/neo4j/blob/eccd584a64d468af3daeab421478fe78567c518f/community/lucene-index/src/main/java/org/neo4j/kernel/api/impl/schema/vector/VectorIndexProvider.java) |

将 Neo4j 与本系列另外两篇精读——[OpenSPG KAG](/blog/openspg-kag-knowledge-augmented-generation-paper-reading) 和 [Graphiti / Zep](/blog/graphiti-zep-temporal-knowledge-graph-agent-memory-paper-reading)——放在同一架构分层中对比，各自解决的问题如下：

| 层次与系统 | 核心解决的问题 | 数据结构与模型 | 关键工程取舍 |
| --- | --- | --- | --- |
| 存储与查询引擎：Neo4j | 大规模属性图的毫秒级局部遍历与 ACID 事务 | 七元组属性图、定长记录文件、双向关系链、`GBPTree` 与 HNSW | 用定长指针链换 $O(1)$ 邻接跳转，用 `TransactionState` 与 WAL 控制并发指针修改 |
| 动态记忆层：Graphiti / Zep | 流式对话与业务事件的长期记忆与历史冲突闭合 | 三层记忆多图 $\mathcal{G}_e,\mathcal{G}_s,\mathcal{G}_c$ 与四维双时态边 | 写入侧承担 LLM 抽取消歧成本，换取查询侧无 LLM 的百毫秒混合检索 |
| 知识求解层：OpenSPG KAG | 专业领域规程的多跳逻辑、数值与条件问答 | 概念层 $KG_{cs}$、事实层 $KG_{fr}$、原文块 $RC$ 互索引与逻辑形式 | 靠概念对齐和符号规划压低幻觉，用图优先加原文回退平衡精度与覆盖 |

Neo4j 擅长的是局部起点明确、多跳关系密集且要求事务一致性的查询负载，并能顺带承担中小规模向量与全文混合检索；但它并不替代面向全表宽列聚合的分析型数仓，也不负责上游非结构化文本的语义抽取与冲突消解。把存储层、动态记忆层和符号求解层的边界划清，才能避免拿图数据库硬扛离线报表，或拿文本向量库硬凑多跳推理。

## 参考资料

- Nadime Francis et al., [Cypher: An Evolving Query Language for Property Graphs](https://homepages.inf.ed.ac.uk/pguaglia/papers/sigmod18.pdf), SIGMOD 2018, DOI: [10.1145/3183713.3190657](https://doi.org/10.1145/3183713.3190657).
- Alastair Green et al., [Formal Semantics of the Language Cypher](https://arxiv.org/abs/1802.09984), arXiv:1802.09984.
- 官方开源仓库：[neo4j/neo4j](https://github.com/neo4j/neo4j)（[`2026.06.0` Tag](https://github.com/neo4j/neo4j/tree/2026.06.0) / Commit [`eccd584a64d468af3daeab421478fe78567c518f`](https://github.com/neo4j/neo4j/tree/eccd584a64d468af3daeab421478fe78567c518f)）.
- 官方技术文档：[Neo4j Documentation](https://neo4j.com/docs/)、[Cypher Manual (Cypher 25)](https://neo4j.com/docs/cypher-manual/current/)、[Query Lifecycle & Runtimes](https://neo4j.com/docs/cypher-manual/current/planning-and-tuning/runtimes/concepts/)、[Vector Indexes (`vector-2026.06`)](https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/)、[Operations Manual: Store Formats & Transaction Management](https://neo4j.com/docs/operations-manual/current/database-internals/).
