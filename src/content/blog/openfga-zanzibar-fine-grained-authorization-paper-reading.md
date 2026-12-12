---
title: "OpenFGA 精读：Zanzibar 关系授权模型、ReBAC 建模语言与生产级细粒度权限系统"
description: "从 Zanzibar 论文与 OpenFGA 官方实现双线精读关系元组、授权模型、Check/Expand/ListObjects、条件元组、CLI 测试、存储部署与工程落地边界"
pubDate: "2026-07-08T14:53:07+08:00"
updatedDate: "2026-07-08T14:53:07+08:00"
tags:
  - "Deep Reading"
  - "OpenFGA"
  - "Authorization"
  - "Zanzibar"
  - "ReBAC"
  - "Security"
  - "System Design"
  - "Code Reading"
draft: false
---

在多租户 SaaS、协作文档、代码托管平台和企业级 RAG 知识库中，权限模块往往最先腐化。项目初期通常用基于角色的访问控制（RBAC）起步，在用户表加一个角色字段，再在网关里写几条分支判断。随着协作粒度变细，这套做法会撞上三道墙：给百人团队授予顶层文件夹权限时，若将 ACL 冗余展开到十万篇子文档，写放大极易留下脏数据；若靠业务库多表 `JOIN` 实时拼装，规则会散落在各微服务与 SQL 视图中，难以审计；每次调整组织架构或目录层级，都伴随越权或误拒风险。

2019 年，Google 在 USENIX ATC 发表了 [Zanzibar 论文](https://www.usenix.org/conference/atc19/presentation/pang)，公开了支撑 Docs、Drive、Calendar、Cloud 与 YouTube 等产品的全球统一授权系统。CNCF 生态的 [OpenFGA](https://github.com/openfga/openfga) 则将这一关系授权模型落为开源、可自托管的 Go 服务，可直接运行在 PostgreSQL、MySQL 或 SQLite 之上。

两者共同的思路是将权限校验转化为有向图上的可达性查询：底层只存原子关系指针，规则由版本化的声明式模型定义，再辅以快照一致性控制与动态条件求值。下文沿着 Zanzibar 论文机制与 OpenFGA（`v1.18.1`）及 CLI（`v0.7.17`）源码实现两条线，拆解关系元组、Schema 1.1 建模、图查询源码、一致性协议及生产落地细节。

## 权限模型边界与三层解耦

权限设计中常混用五个概念，先厘清各自职责边界。

| 核心概念 | 回答的问题 | 能力边界与适用落点 |
| --- | --- | --- |
| **Authentication** | 你是谁？ | 校验 OIDC、JWT 或 Session，产出可信主体标识（如 `user:anne`） |
| **Authorization** | 主体 $u$ 能否对资源 $o$ 执行操作 $r$？ | 接收可信主体与目标资源，输出布尔放行结果或可访问资源列表 |
| **RBAC** | 主体拥有什么全局或租户头衔？ | 适合粗粒度后台角色；面对百万级实例与树状继承时角色数量会组合爆炸 |
| **ABAC** | 主体、资源与环境满足什么条件？ | 适合校验时间窗、IP 网段等标量属性，不擅长表达多跳图继承关系 |
| **ReBAC** | 主体与资源之间是否存在合法路径？ | 将用户、群组、文件夹与文档统一为图节点，天然支持嵌套继承与跨实体共享 |

为了让规则与业务代码分离，Zanzibar 与 OpenFGA 把授权引擎拆成三层：

```text
┌───────────────────────────────────────────────────────────────────────────┐
│ 1. 授权模型层 (Authorization Model / Namespace Config)                     │
│    静态声明对象类型与关系推导规则：schema 1.1, [user], or, and, but not, from │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │ 结合编译期类型图与运行时规则
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 2. 关系事实层 (Relationship Tuples + CEL Conditions)                       │
│    存储最小原子拓扑指针：document:roadmap#parent@folder:product             │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │ 注入请求期 Contextual Tuples & Context
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ 3. 图查询求值层 (Graph Query Evaluation Engine)                            │
│    在线并发图遍历与反向展开：Check / Expand / ListObjects / ListUsers       │
└───────────────────────────────────────────────────────────────────────────┘
```

这种拆分最直接的收益在于写路径降维。**移动文件夹或增减团队成员时，业务只需修改一条代表拓扑指针的 Tuple，写入复杂度为 $O(1)$**。下属十万篇子文档的访问权变化，全部交由查询引擎沿静态模型动态推导，彻底避开了写时展开。

Google 内部 Zanzibar 与开源 OpenFGA 在抽象上同源，但在底层基础设施上做了不同取舍。

| 对比维度 | Google Zanzibar（ATC 2019） | OpenFGA（CNCF 开源实现） |
| --- | --- | --- |
| 定位 | 全球统一 ACL 与关系授权基础设施 | 开源、可自托管的 Go 细粒度授权引擎 |
| 规则语言 | Protobuf 格式 Namespace Configuration | 声明式 `schema 1.1` DSL + CEL 条件函数 |
| 持久存储 | 深度绑定全球分布式数据库 Spanner | 可插拔存储：PostgreSQL、MySQL、SQLite、In-Memory |
| 深层群组加速 | 独立部署的 Leopard 跳表索引集群 | 并发图扇出（`internal/graph`）、内存缓存与反向模型图裁剪 |
| 一致性控制 | 不透明令牌 `zookie` + Spanner TrueTime | 请求级 `consistency` 参数（`MINIMIZE_LATENCY` / `HIGHER_CONSISTENCY`） |

## 关系元组与 Namespace 重写

### 关系元组与 Userset 指针

Zanzibar 的底层数据模型只有一种结构：关系元组（Relation Tuple）。论文第 2.1 节用如下 BNF 定义了它的语法：

$$
\begin{aligned}
\langle\text{tuple}\rangle &::= \langle\text{object}\rangle\text{`\#`}\langle\text{relation}\rangle\text{`@`}\langle\text{user}\rangle \\
\langle\text{object}\rangle &::= \langle\text{namespace}\rangle\text{`:`}\langle\text{object\_id}\rangle \\
\langle\text{user}\rangle &::= \langle\text{user\_id}\rangle \;\mid\; \langle\text{userset}\rangle \\
\langle\text{userset}\rangle &::= \langle\text{object}\rangle\text{`\#`}\langle\text{relation}\rangle
\end{aligned}
$$

第三行产生式是整个模型的关键。`@` 右侧既可以是具体用户 ID，也可以是另一个形如 `<object>#<relation>` 的用户集合（Userset）。这一递归定义把直接授权、群组嵌套和资源继承统一到了同一种记录里。

![Example relation tuples](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-table01-relation-tuples.webp)

下面四条元组分别对应直接授权、群组归属、集合分享和父子拓扑：

```text
doc:readme#owner@10                     # 直接主体授权：用户 10 是 doc:readme 的所有者
group:eng#member@11                     # 群组成员归属：用户 11 是工程组 group:eng 的成员
doc:readme#viewer@group:eng#member      # 集合间接授权：工程组成员自动成为 doc:readme 的查看者
doc:readme#parent@folder:A              # 资源拓扑指针：folder:A 是 doc:readme 的父文件夹
```

把 `doc:readme` 分享给 5,000 人的工程组时，无需把 5,000 个用户 ID 复制进文档 ACL，只需写入 `doc:readme#viewer@group:eng#member` 一条边。新员工 `12` 加入工程组后，只要写入 `group:eng#member@12`，便能沿着有向边自动获得所有已分享给 `group:eng` 的文档权限。

### Namespace 重写规则与 DSL 映射

仅靠物理元组还无法表达角色包含与跨对象继承。如果每授予一个 `owner` 都要额外写两条 `editor` 和 `viewer` 元组，撤销权限时只要漏删一条就会残留越权。

Zanzibar 通过 Namespace Configuration 中的 Userset Rewrite Rules 在查询期动态展开这类关系。

![Simple namespace configuration](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-fig01-namespace-config.webp)

这套重写机制包含三类原语，并支持用 `union`、`intersection`、`exclusion` 组合。`_this` 查找直接存入数据库的物理元组；`computed_userset` 保持对象不变，把待查关系映射到同一对象上的另一个关系，例如 `editor` 自动包含 `owner`。

跨对象继承则依靠 `tuple_to_userset` 完成两跳展开。先按 `tupleset` 指定的边查出当前对象指向的目标对象，例如由 `doc:readme#parent@folder:A` 找到 `folder:A`；再将目标对象与 `computed_userset` 拼接成 `folder:A#viewer` 继续递归求值。

OpenFGA 的 `schema 1.1` 将这段 Protobuf 配置压缩为声明式 DSL：

```text
model
  schema 1.1

type user

type folder
  relations
    define viewer: [user]

type document
  relations
    define owner: [user]
    define editor: [user] or owner
    define parent_folder: [folder]
    define viewer: [user] or editor or viewer from parent_folder
```

两者在语义上一一对应：方括号 `[user]` 对应 `_this` 并附带写入期类型约束，`or owner` 对应 `union` 加 `computed_userset`，`viewer from parent_folder` 则对应 `tuple_to_userset`。

## Schema 1.1 建模与集合代数

### 核心抽象与类型约束

OpenFGA 引擎围绕七个核心概念组织数据与规则。

| 核心抽象 | 定义与职责 | 示例 |
| --- | --- | --- |
| **Store** | 模型与元组的逻辑隔离空间，通常对应独立环境或顶层隔离区 | `store_id: 01HV8...` |
| **Authorization Model** | 描述全部类型与推导规则的不可变版本化快照 | `model_id: 01HV9...` |
| **Type** | 一类资源或主体的抽象定义 | `user`, `team`, `folder`, `document` |
| **Object** | 带 `type:` 前缀的具体资源实例标识 | `document:roadmap` |
| **Relation** | 定义在某个 Type 上的关系名或动作名 | `owner`, `parent_folder`, `can_view` |
| **User** | 被授权主体，支持单用户、类型通配符或 Userset | `user:anne`, `user:*`, `team:pm#member` |
| **Relationship Tuple** | 持久化的原子关系三元组及可选条件绑定 | `document:roadmap#editor@team:pm#member` |

在线鉴权本质上是对下面状态方程的确定性求值：

$$
\text{Decision} = \mathcal{F}_{\text{Graph}}\Big(\underbrace{M_{\text{model\_id}}}_{\text{静态推导规则}},\; \underbrace{T_{\text{persisted}} \cup T_{\text{contextual}}}_{\text{持久元组 + 请求级瞬态元组}},\; \underbrace{C_{\text{context}}}_{\text{CEL 动态上下文}},\; (u, r, o)\Big)
$$

接入前需要明确一条边界：**OpenFGA 是独立的图推导引擎，不会主动查询业务数据库**。凡是参与权限计算的拓扑变更——创建文件夹、移动文档、调整群成员——都必须由业务服务同步写入 OpenFGA。

下面这份模型涵盖了团队嵌套、多级目录与公开分享四种常见构造块：

```text
model
  schema 1.1

type user

type team
  relations
    define member: [user, team#member]

type folder
  relations
    define parent: [folder]
    define viewer: [user, team#member, folder#viewer] or viewer from parent

type document
  relations
    define parent_folder: [folder]
    define owner: [user]
    define editor: [user, team#member] or owner
    define viewer: [user, user:*, team#member] or editor or viewer from parent_folder
```

方括号声明为写入提供了静态类型守卫。`define editor: [user, team#member]` 只允许写入个人或团队成员集；如果业务误写 `organization:acme#member`，`internal/validation` 会在 `Write` 接口直接报错拒绝。

`user:*` 表达类型绑定的公开访问，仅当某篇文档显式写入 `document:public-spec#viewer@user:*` 时对所有 `user` 生效，不会影响其他私有文档。`or owner` 负责同对象角色向上兼容，而 `folder` 自身的 `define parent: [folder]` 配合 `viewer from parent` 则支持任意层级目录的递归溯源。

### 集合算子与建模权衡

组合多条路径时，OpenFGA 提供三种集合算子，它们在底层并发求值上的开销差异很大。

| 集合算子 | 语法示例 | 集合语义 | 并发求值与短路特征（`internal/check`） |
| --- | --- | --- | --- |
| **Union（`or`）** | `viewer or editor or viewer from parent` | $A \cup B \cup C$ | 正向短路快：任一分支返回 `true` 即通过 `context.Cancel` 取消其余慢分支 |
| **Intersection（`and`）** | `([user] or viewer from parent) and member from org` | $A \cap B$ | 反向短路快：任一分支为 `false` 立即拒绝；放行则需等待全部分支完成 |
| **Exclusion（`but not`）** | `member but not blocked` | $A \setminus B$ | 缓存难度高：左支命中后仍须跑完右支确认未命中黑名单才能放行 |

比如要求“访问者不仅有文档或目录权限，还必须是本公司成员且不在风控名单内”，一行代数式就能表达：

```text
define can_view: (viewer or editor or can_view from parent_folder) and member from organization but not blocked
```

写入下面 6 条元组后：

```text
organization:acme#member@user:anne
folder:product#organization@organization:acme
folder:product#viewer@organization:acme#member
document:roadmap#parent_folder@folder:product
document:roadmap#editor@team:pm#member
team:pm#member@user:ben
```

引擎会自动推导出两条路径。`user:anne` 经 `organization:acme#member` → `folder:product#viewer` → `document:roadmap#viewer` 获得查看权。`user:ben` 经 `team:pm#member` → `document:roadmap#editor` 同时获得编辑与查看权。

建模时应控制反向规则深度。正向允许路径可以多路并集，但 `but not` 应当少而浅；一旦在多层继承中嵌套双重否定，排查 `Expand` 树的心智成本会成倍增加。此外，OpenFGA 只应存储决定拓扑的 ID 指针，绝不存放正文、标题或向量载荷。

## 查询 API、RAG 过滤与动态条件

### 四大查询原语与动作分层

OpenFGA 对外暴露的查询接口分别对应有向图上的不同遍历问题。

| 查询 API | 图算法本质 | 工程用途 | 延迟特征与调用边界 |
| --- | --- | --- | --- |
| **`Check`** | 点对点可达性搜索 | 业务接口实时鉴权，返回布尔值 | 热路径，易命中缓存与短路，通常在数毫秒内完成 |
| **`BatchCheck`** | 批量并发点对点搜索 | 列表页按钮状态、搜索 Top-$K$ 后置过滤 | 热路径，自带请求内去重与子图缓存复用 |
| **`Expand`** | 静态重写树展开 | 排障、安全审计、解释权限来源 | 诊断路径，避免在高频业务接口调用 |
| **`ListObjects`** | 反向图可达性枚举 | 渲染有权项目列表或小基数前置过滤 | 开销随关联对象数与图深度增长，需严格受控 |
| **`ListUsers`** | 正向主体展开枚举 | 文档协作成员面板、合规盘点 | 管理面路径，深层群嵌套下开销较高 |

用 CLI 发起单次 `Check` 的方式如下：

```bash
fga query check \
  --store-id "$FGA_STORE_ID" \
  --model-id "$FGA_MODEL_ID" \
  user:anne can_view document:roadmap
```

生产模型建议采用“**角色关系与动作关系分层**”约定：物理元组只写入 `owner`、`editor`、`viewer` 等角色关系，对外则定义 `can_view`、`can_edit`、`can_delete` 等动作关系，所有微服务统一针对 `can_*` 发起 `Check`。日后若将删除权限放宽给 `editor`，只需发布新版本 `model_id`，无需改动任何业务代码。

### RAG 检索的双模权限过滤

在企业级搜索或 RAG 知识库中，往往需要从千万级文本分片里召回当前用户有权查看的 Top-10 结果。不要试图用 OpenFGA 拉取全量可访问文档 ID，应根据授权基数选择两种协同模式：

```text
【模式 A：Search + BatchCheck 后置过滤（用户有权访问海量公共与部门文档）】
1. 检索引擎（如 Vespa / ES）按关键词与向量召回 Top-50 候选文档 ID：[doc:1, doc:2, ..., doc:50]
2. 业务编排层将这 50 个 ID 组装为一次 OpenFGA BatchCheck 请求并发校验：
   checks: [ (user:anne, can_view, doc:1), ..., (user:anne, can_view, doc:50) ]
3. 剔除 allowed=false 的结果，取前 10 个合法 Chunk 送入 LLM Prompt。

【模式 B：ListObjects + Search Filter 前置过滤（用户仅对几十个私有项目有权限）】
1. 先调用 OpenFGA ListObjects(user:anne, can_view, type="project")，拿到 [project:alpha, project:beta]
2. 将该列表作为硬过滤条件注入检索引擎查询：
   SELECT * FROM chunk WHERE project_id IN ('alpha', 'beta') AND nearestNeighbor(embedding, q)
```

如果单用户可见文档动辄数十万，模式 B 的 `IN` 列表会拖垮检索层；反之若私有库召回极易被后置过滤滤空，按项目或知识库粒度做模式 B 前置过滤更稳妥。

### 瞬态元组与 CEL 条件

遇到“外部审计员仅在工作日 09:00～18:00 且来自公司内网 IP 时才能查看财务报表”这类动态约束，静态拓扑无法单独表达。OpenFGA 提供两种补充机制。

其一是 **Contextual Tuples**，随单次 `Check` 请求传入内存参与本次推导，绝不落盘。适合已经由网关核实的瞬态会话或审批单关联：

```bash
fga query check \
  --store-id "$FGA_STORE_ID" \
  --model-id "$FGA_MODEL_ID" \
  user:anne can_view transaction:A \
  --contextual-tuple "user:anne user ip-address-range:10.0.0.0/16" \
  --contextual-tuple "user:anne user timeslot:18_19"
```

其二是基于 Google CEL 的 **Conditions**。在 `schema 1.1` 末尾定义类型化的布尔函数，并通过 `with` 挂载到指定关系上：

```text
model
  schema 1.1

type user

type document
  relations
    define viewer: [user with non_expired_grant_and_valid_ip]

condition non_expired_grant_and_valid_ip(current_time: timestamp, grant_expires_at: timestamp, client_ip: ipaddress, allowed_cidr: cidr) {
  current_time < grant_expires_at && client_ip.in_cidr(allowed_cidr)
}
```

写入授权元组时，将静态边界参数与元组一同持久化：

```json
{
  "user": "user:auditor",
  "relation": "viewer",
  "object": "document:q2-financial-report",
  "condition": {
    "name": "non_expired_grant_and_valid_ip",
    "context": {
      "grant_expires_at": "2026-12-31T23:59:59Z",
      "allowed_cidr": "10.24.0.0/16"
    }
  }
}
```

在线调用 `Check` 时，网关只需传入当前动态上下文 `{"current_time": "2026-07-08T10:30:00Z", "client_ip": "10.24.1.88"}`。`internal/condition` 引擎在命中该元组时合并参数并执行 CEL 求值。即便后台尚未清理过期元组，超过 `2026-12-31` 后在线鉴权也会立即返回 `false`。

四类授权相关数据的存放边界可以按以下原则划分：

| 数据性质 | 存放机制 | 示例 |
| --- | --- | --- |
| 长期稳定的组织与资源拓扑 | 持久化 Relationship Tuple | 部门成员、文件夹父子关系、文档 Owner |
| 上游网关核实的请求级瞬态关系 | Contextual Tuple（不落盘） | 当前请求携带的审批单关联、OAuth 临时作用域 |
| 带有效期或网络边界的动态约束 | CEL Condition + Request Context | 外包过期时间戳、允许访问的 CIDR 网段 |
| 高频变动的业务载荷与全文内容 | 业务主库或检索引擎 | 账户实时余额、文档 Markdown 正文、向量 Embedding |

## 一致性协议、Leopard 与源码剖析

### 新敌人问题与 Zookie 协议

分布式授权系统不能简单套用异步复制加本地 TTL 缓存，因为这会引发**新敌人问题**（New Enemy Problem）：

```text
时刻 t0 : 共享文档 doc:plan 的 ACL 中包含 Alice 和 Bob（两人最初是同一项目组同事）。
时刻 t1 : Bob 转岗到了竞争业务部门。Alice 立即调用权限服务，从 doc:plan#viewer 中踢出了 Bob。
时刻 t2 : Alice 确认踢人成功后，在 doc:plan 中写入了针对 Bob 所在新部门的核心机密战略。
时刻 t3 : Bob 发起读取 doc:plan 的请求。此时：
          - 文档内容存储服务已经同步到了 t2 时刻的最新机密正文；
          - 但负责鉴权的某台边缘权限节点因为缓存未过期（或读取了滞后的从库副本），
            仍然拿着 t0 时刻的旧 ACL 快照做判断，得出了 allowed = true！
结果    : 被踢出的“新敌人” Bob 成功读到了踢他之后才写入的机密内容！
```

故障根源在于业务内容的可见性进度超前于权限吊销的可见性进度——内容读到了 $t_2$，权限却停留在 $t_0 < t_1$。杜绝这一问题要求授权引擎满足因果快照单调性：

$$
T_{\text{ACL\_eval}} \ge T_{\text{content\_write}} \ge T_{\text{ACL\_revoke}}
$$

Zanzibar 为此引入了不透明一致性令牌 **Zookie**。在 $t_1$ 吊销权限或 $t_2$ 写入敏感内容前，文档服务向 Zanzibar 申请一个编码了 Spanner 全局精确时间戳的 `zookie`（$T_{\text{zookie}} \ge t_1$），并将其与新文档原子绑定。当 $t_3$ 时刻 Bob 请求读文档时，文档服务先把最新 `zookie` 取出，连同 `Check(doc:plan, viewer, Bob, zookie)` 一并提交给 Zanzibar。

Zanzibar 只需比较本地安全快照时间戳 $T_{\text{local}}$ 与 $T_{\text{zookie}}$。绝大多数文档权限长期未变，$T_{\text{local}} \ge T_{\text{zookie}}$ 直接成立，请求走本地缓存快速返回。这类占线上流量超过 98% 的请求称为 `Check Safe`。只有在刚修改完权限的敏感窗口内，$T_{\text{zookie}}$ 较新，系统才触发跨区强一致读 Spanner，即占比不足 2% 的 `Check Recent`。这保证了 Bob 在 $t_3$ 必然看到 $t_1$ 的吊销。

OpenFGA 运行在标准 PostgreSQL/MySQL 之上，不具备 TrueTime 原子钟，因此提供了请求级的 `consistency` 参数与带模型版本的缓存键：

```json
{
  "tuple_key": {
    "user": "user:bob",
    "relation": "can_view",
    "object": "document:plan"
  },
  "authorization_model_id": "01HV9...",
  "consistency": "HIGHER_CONSISTENCY"
}
```

默认档位 `MINIMIZE_LATENCY` 优先命中内存 Check 与迭代器缓存，覆盖常规高吞吐读取；在刚执行完踢人、文档敏感编辑或高危写操作入口，调用方显式传入 `HIGHER_CONSISTENCY`，绕过缓存直连主库求值。

### 分布式架构与 Leopard 索引

Zanzibar 论文给出的全局架构展示了千万级 QPS 授权集群的协同方式。

![Zanzibar architecture](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-fig02-architecture.webp)

除了 Spanner 持久化存储与 Changelog 变更流，这套架构还有两项直接决定性能上限的机制。

首先是 `aclserver` 的一致性哈希与尾延迟抑制。热门全员文档在早高峰被上万员工同时打开时，若随机路由，每台节点都会重复查询父文件夹与群组关系。Zanzibar 按 `(namespace, object_id)` 将同一对象或群组的子查询哈希到固定 `aclserver` 节点，并在节点内合并在途相同请求（Request Deduplication）。10,000 个并发请求只向存储发 1 次真实读取，其余挂在同一块内存 Promise 上复用结果。若某个子查询耗时超过 P95 阈值，节点会自动向备用副本发送对冲请求（Request Hedging），取先回结果压低长尾。

其次是面向深层群组嵌套的 **Leopard** 索引系统。大企业中群组嵌套常超过 10 层，在线逐层递归查库延迟不可控。Leopard 持续消费 Spanner Changelog，在内存中用跳表（Skip-List）维护两张扁平化倒排表。$\text{MEMBER2GROUP}(u)$ 记录用户 $u$ 直接或间接归属的全部群组，$\text{GROUP2GROUP}(g)$ 记录群组 $g$ 直接或间接包含的全部子群组。判断用户 $u$ 是否属于深层群组 $G$ 时，递归图遍历化简为一次有序跳表求交：

$$
\text{MEMBER2GROUP}(u) \;\cap\; \text{GROUP2GROUP}(G) \neq \emptyset
$$

借助跳表跳跃查找，即便集合规模达到数十万，单次求交也能在微秒级完成。

### OpenFGA 源码执行链路

在 `openfga/openfga` 与 `openfga/cli` 仓库中，核心职责与 Go 源码路径对应如下：

| 核心模块 | Go 源码路径 | 实现机制 |
| --- | --- | --- |
| 服务引导与双协议栈 | `cmd/openfga/main.go`, `cmd/run/run.go` | 启动 gRPC（`8081`）与 HTTP（`8080`），装配缓存、限流与 OTel 追踪 |
| 存储引擎与迁移 | `cmd/migrate/migrate.go`, `pkg/storage/postgres/*`, `pkg/storage/mysql/*` | 实现 `RelationshipBackend`，借复合索引加速按对象和按用户双向扫描 |
| 静态模型图编译 | `internal/validation/*`, `internal/modelgraph/*` | 解析 `schema 1.1`，构建正反向 `AuthorizationModelGraph`，静态拦截越界与非法环 |
| `Check` 并发图求值 | `pkg/server/commands/check.go`, `internal/graph/cached_resolver.go`, `internal/check/*` | 责任链式 `CheckResolver`，包含缓存、并发限流、环检测与短路取消 |
| `ListObjects` 反向展开 | `pkg/server/commands/list_objects.go`, `internal/graph/object_providers.go` | 沿 `modelgraph` 反向边从 `user` 向上遍历并剪枝，流式输出合法对象 ID |
| CEL 条件求值器 | `internal/condition/*`, `internal/condition/eval/*` | 将模型 Condition 编译为 `cel.Program` AST，命中元组时合并 Context 求值 |
| CLI 自动化测试引擎 | `cli: cmd/model/test.go`, `internal/storetest/*` | 在进程内启动内存 Store，加载 `.fga.yaml` 夹具并并发运行断言 |

在 `cmd/run/run.go` 中，`CheckResolver` 被串成一条三层责任链。最外层是 `CachedCheckResolver`，缓存键包含 `store_id`、`model_id`、`tuple_key`、瞬态元组与上下文哈希。中间是 `DispatchThrottlingCheckResolver`，限制单请求扇出宽度，默认 `resolveNodeBreadthLimit = 100`。最内层是执行图展开的 `LocalChecker`。为防止目录互设父节点引发死循环，`Check` 维护了线程安全的 `visited` 集合，遇到已访问节点即剪枝返回 `false`。同时引擎强制施加默认 25 层的递归深度上限 `resolveNodeLimit`，超限即抛出 `ErrResolutionDepthExceeded`。

并发求值时的资源回收依靠 Go 的 `context.WithCancel` 完成。评估 `define viewer: a or b or c` 时，`LocalChecker` 在信号量约束下为三个分支派生 Goroutine 并共享同一个可取消上下文；只要 `a` 命中直接元组返回 `true`，主协程立刻调用 `cancel()`，仍在查库的慢分支随即中止并释放数据库连接。

`ListObjects` 则避免了逐条扫描全库对象的做法。`internal/modelgraph` 在模型编译阶段便将授权模型的有向边全部反转。查询 `ListObjects(user:anne, can_view, "document")` 时，引擎先以 `user:anne` 为起点调用存储层的 `ReadStartingWithUser`，找出直接关联的少数团队与文件夹，再顺反向边定位其下的候选文档。如果路径上只有 `or` 算子，反向推导出的候选即为最终结果；仅当路径经过 `and` 或 `but not` 时，才对这批候选补发正向 `Check` 复核。

### 本地部署与 CI 回归测试

本地联调可用 Docker 快速拉起 SQLite 后端实例；生产环境应改用高可用 PostgreSQL 并关闭 Playground：

```bash
# 1. 创建专属网络并使用 SQLite 执行 Schema 迁移（本地测试轻量方式）
docker network create openfga

docker run --rm --network=openfga \
  -v openfga:/home/nonroot -u nonroot \
  openfga/openfga migrate \
  --datastore-engine sqlite \
  --datastore-uri 'file:/home/nonroot/openfga.db'

# 2. 启动 OpenFGA 服务（8080 为 HTTP API，8081 为 gRPC API，3000 为本地 Playground）
docker run -d --name openfga --network=openfga \
  -p 3000:3000 -p 8080:8080 -p 8081:8081 \
  -v openfga:/home/nonroot -u nonroot \
  openfga/openfga run \
  --datastore-engine sqlite \
  --datastore-uri 'file:/home/nonroot/openfga.db'

# （生产环境推荐）连接高可用 PostgreSQL 启动：
# openfga/openfga run --datastore-engine postgres \
#   --datastore-uri 'postgres://user:pass@pg-host:5432/openfga?sslmode=require' \
#   --playground-enabled=false
```

将权限模型纳入代码评审与 CI 回归，关键是把模型定义、测试元组和正反例断言打包在仓库里的 `store.fga.yaml` 中：

```yaml
name: collab-docs-auth-test
model: |
  model
    schema 1.1

  type user

  type team
    relations
      define member: [user]

  type folder
    relations
      define viewer: [user, team#member]

  type document
    relations
      define parent_folder: [folder]
      define owner: [user]
      define blocked: [user]
      define can_view: ([user] or owner or viewer from parent_folder) but not blocked

tuples:
  - user: user:anne
    relation: member
    object: team:engineering
  - user: team:engineering#member
    relation: viewer
    object: folder:architecture
  - user: folder:architecture
    relation: parent_folder
    object: document:rfc-001
  - user: user:bob
    relation: member
    object: team:engineering
  - user: user:bob
    relation: blocked
    object: document:rfc-001

tests:
  - name: "继承父文件夹团队权限且未被封禁的成员应放行，被封禁成员应精准拦截"
    check:
      - user: user:anne
        object: document:rfc-001
        assertions:
          can_view: true
      - user: user:bob
        object: document:rfc-001
        assertions:
          can_view: false
    list_objects:
      - user: user:anne
        type: document
        assertions:
          can_view:
            - document:rfc-001
      - user: user:bob
        type: document
        assertions:
          can_view: []
```

每次提交变更，CI 运行下面两条命令即可在百毫秒内完成语法检查和全量回归：

```bash
fga model validate --file model.fga
fga model test --tests store.fga.yaml
```

## 典型场景建模范式

### 多级文件夹与文档协作

云盘与协作文档的核心需求是群组授权、多级目录继承与单文档独立分享：

```text
model
  schema 1.1

type user

type group
  relations
    define member: [user, group#member]

type folder
  relations
    define parent: [folder]
    define viewer: [user, group#member]
    define editor: [user, group#member]
    define can_view: viewer or editor or can_view from parent
    define can_edit: editor or can_edit from parent

type document
  relations
    define parent: [folder]
    define owner: [user]
    define editor: [user, group#member] or owner
    define viewer: [user, group#member] or editor
    define can_view: viewer or can_view from parent
    define can_edit: editor or can_edit from parent
```

写入下面 4 条元组后，`user:anne` 自动继承 `folder:product` 下子文档的查看权，`user:ben` 作为 `owner` 同时拥有编辑与查看权：

```text
folder:product#viewer@group:pm#member
group:pm#member@user:anne
document:roadmap#parent@folder:product
document:roadmap#owner@user:ben
```

由于 `folder` 上的 `can_view from parent` 是自递归边，如果产品允许创建超过 25 层嵌套目录，查询会触发默认的 `resolveNodeLimit` 报错。业务层应将目录最大深度限制在 10～15 层以内，并开启节点迭代缓存。

### B2B 多租户组织与项目隔离

B2B SaaS 通常围绕 `Organization` → `Project` → `Report` 三层展开，同时需要隔离业务项目读写与财务账单管理：

```text
model
  schema 1.1

type user

type organization
  relations
    define member: [user]
    define admin: [user]
    define billing_admin: [user] or admin

type project
  relations
    define organization: [organization]
    define member: [user] or member from organization
    define admin: [user] or admin from organization
    define can_read: member or admin
    define can_write: admin

type report
  relations
    define project: [project]
    define viewer: [user]
    define can_view: viewer or can_read from project
    define can_edit: can_write from project
```

在这份模型中，组织 `admin` 向下继承项目和报表读写，也兼任 `billing_admin`。而外部会计只需被赋予 `organization:acme#billing_admin@user:cpa`，即可访问账单接口，同时不会因为身处组织而看到业务部门报表。

### 代码仓库授权与账号封禁

开发者平台常需处理组织管理员、团队协作以及针对异常账号的紧急熔断：

```text
model
  schema 1.1

type user

type organization
  relations
    define member: [user]
    define owner: [user]

type team
  relations
    define organization: [organization]
    define member: [user]

type repository
  relations
    define organization: [organization]
    define reader: [user, team#member] or member from organization
    define writer: [user, team#member]
    define admin: [user, team#member] or owner from organization
    define blocked: [user]
    define can_read: reader or writer or admin
    define can_write: (writer or admin) but not blocked
    define can_admin: admin
```

当某个账号凭证泄露且身处多个研发团队时，安全响应只需写入一条 `repository:core#blocked@user:compromised_dev`，借助 `can_write` 上的 `but not blocked` 立即阻断推送权限，无需逐个团队移人。

## 性能特征与生产安全边界

### Zanzibar 监控规律与运维指标

Zanzibar 论文公布了全球生产集群多年的监控数据，先看 `Check Safe` 与 `Check Recent` 的吞吐占比以及 `Check Safe` 响应延迟分布。

![Rate of Check Safe and Check Recent requests](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-fig03-check-safe-recent-rate.webp)

![Latency of Check Safe responses](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-fig04-check-safe-latency.webp)

两组曲线指向两条直接影响 OpenFGA 部署调优的事实。在线请求中超过 98% 属于可命中安全快照缓存的 `Check Safe`，不足 2% 需要强读最新状态，开启 `--check-query-cache-enabled` 与迭代器缓存是拉低中位延迟的首要手段。而 P99 长尾延迟主要来自跨多层 `tuple-to-userset` 与深层群组的图扇出。

再对照不同 RPC 方法的响应延迟与多年可用性数据：

![RPC response latency](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-table02-rpc-latency.webp)

![Zanzibar availability](/images/blog/openfga-zanzibar-fine-grained-authorization/zanzibar-fig05-availability.webp)

点对点 `Check` 的延迟显著低于展开整棵树的 `Expand` 与批量读取 `Read`。运维基于 PostgreSQL/MySQL 的自建 OpenFGA 集群时，应围绕以下 Prometheus `/metrics` 指标建立监控告警：

| 监控指标 | 反映的内部状态 | 排查与调优方向 |
| --- | --- | --- |
| `Check` P50 / P95 / P99 延迟 | 直接叠加在业务接口上的鉴权耗时 | P99 抬升多因缓存命中下降、新增慢分支或连接池排队 |
| `Check` 错误与超时率 | 触发业务端 Fail-Closed 拒访的异常 | 需配最高级告警，重点追踪 `ErrResolutionDepthExceeded` |
| Dispatch Count / Depth | 单次请求的内部子查询扇出数与深度 | 平均扇出长期超过 5～10 说明目录过深或 `but not` 偏多 |
| Datastore 延迟与 QPS | 底层数据库元组扫描耗时 | 排查慢 SQL，使 `--datastore-max-open-conns` 匹配并发 |
| Cache Hit Ratio | Check 与 Iterator 缓存命中率 | 生产常在 80%～95%，偏低时适当增大 `--check-cache-limit` |
| `ListObjects` 延迟 | 反向图枚举耗时 | 与 `Check` 分开监控，防止大基数枚举打满数据库 IOPS |
| Allow / Deny Ratio | 放行与拒绝比例曲线 | 发版或双写异常导致比例骤变时立即触发回滚 |

### 认证分离与接入红线

OpenFGA 只负责授权，绝不承担身份认证。生产接入链路应当严格分层：

```text
客户端请求 (携带 JWT / OIDC Session Cookie)
  │
  ▼
API 网关 / 认证中间件 (验签 Token，提取不可伪造的可信身份 Subject = "user:anne")
  │
  ▼
业务微服务 (绑定不可变 model_id，调用 OpenFGA Check(user:anne, can_view, document:roadmap))
  │
  ├── 若返回 allowed: true  ──> 放行并执行业务逻辑
  └── 若返回 allowed: false 或超时/报错 ──> 强制触发 Fail-Closed 拒绝访问 (HTTP 403)
```

落地时需守住六条安全边界：

- **可信身份源**：`user` 必须取自服务端验签后的认证上下文，不得读前端未验签参数。
- **内网隔离与鉴权**：关闭 `3000` 端口 Playground，启用 `preshared` 或 `oidc` 鉴权，不暴露公网。
- **读写凭据分离**：`Write` 与模型发布凭据须与只读 `Check` 凭据隔离，并保留写入审计。
- **服务端独立拦截**：前端隐藏按钮仅作展示，写接口与敏感读接口必须在后端独立 `Check`。
- **标识符脱敏**：Tuple 中统一用不可逆内部 ID（如 `user:u_9f8a7b`），不写明文邮箱或手机号。
- **异常默认拒绝**：超时、连接池耗尽或超深度上限一律 Fail-Closed 返回 403，严禁捕获放行。

## 存量迁移与技术选型

### 渐进迁移与常见反模式

将运行多年的旧系统从硬编码 RBAC 迁移到 OpenFGA，切忌一次性切流，通常分六个阶段平滑推进：

```text
[阶段 0: 权限盘点] ──> [阶段 1: 离线建模 + CI 单测] ──> [阶段 2: 历史回填 + 增量双写]
                                                               │
[阶段 5: 下线旧代码] <── [阶段 4: 灰度切流 + 一键降级] <── [阶段 3: Shadow 旁路比对归零]
```

| 阶段 | 核心目标 | 准入与推进动作 |
| --- | --- | --- |
| 权限盘点 | 摸清显式规则与隐式特例 | 梳理现有角色表、资源层级、共享逻辑与代码中的白名单 |
| 离线建模 | 产出可验证的 `schema 1.1` 模型 | 编写 `.fga` 与覆盖正反例的 `.fga.yaml`，在 CI 中跑通 `fga model test` |
| 回填与双写 | 让 Tuple 事实追平业务主库 | 跑批导入存量 ACL，在增删改事务后通过 Outbox/消息队列幂等双写 |
| Shadow 比对 | 零风险验证线上决策一致性 | 线上仍以旧鉴权为准，旁路异步调 OpenFGA 并记录新旧结果 Diff |
| 灰度切流 | 逐步移交在线决策权 | Shadow 差异归零后按 1% → 10% → 50% → 100% 切流，保留一键回退开关 |
| 下线旧代码 | 清理技术债与孤儿数据 | 删除旧 SQL 鉴权分支，建立删除资源同步删 Tuple 与定期对账机制 |

Shadow 比对阶段暴露出的 `legacy=true, openfga=false` 或反向差异，多数来自五类常见反模式：

| 常见反模式 | 线上后果 | 纠偏做法 |
| --- | --- | --- |
| 删除资源时漏删 Tuple | 孤儿元组堆积，污染 `ListObjects` 与 `ListUsers` | 在删除/离职事件中同步发送 `delete`，配合每日离线对账 |
| 异步双写无重试或乱序 | 创建文档后立即跳转，因延迟几百毫秒导致首屏 403 | 关键创建路径同步写 Tuple，或跳转读时带 `HIGHER_CONSISTENCY` |
| 未固定 `authorization_model_id` | 修改模型后线上默认拉取最新版，导致权限突变 | 生产 `Check` 必须传入配置中心下发的不可变 `model_id` |
| 照搬旧系统扁平角色名 | 沦为外置角色表，丧失资源图继承能力 | 按真实资源拓扑与 `can_*` 动作关系重新建模 |
| 用 Contextual Tuples 传持久关系 | 依赖调用方手传，无法审计也无法用 `ListObjects` 枚举 | 跨请求归属一律落盘写持久化 Tuple |

### 权限引擎横向对比与落地取舍

将 OpenFGA 放回云原生权限生态中对比，不同引擎面向的问题域边界分明。

| 权限引擎 | 核心机制 | 适用场景 | 主要权衡 |
| --- | --- | --- | --- |
| **OpenFGA** | Zanzibar 风格 ReBAC + CEL 条件 | 多租户 SaaS、目录继承、协作共享、RAG 权限过滤 | 需维护中心化 Tuple 同步生命周期与独立集群 |
| **SpiceDB** | 原生 Zanzibar ReBAC + `ZedToken` | 对严格因果一致性协议有强诉求的大规模关系授权 | 专用性强，动态属性约束需配合 Caveats |
| **OPA** | 无状态策略引擎（Rego 对 JSON 求值） | K8s 准入控制、API 网关路由策略、基础设施合规 | 不自带关系图存储，难以直接装载千万级共享拓扑 |
| **Cedar** | 形式化策略语言（`permit`/`forbid`） | 复杂属性判断、显式拒绝策略、Rust 嵌入式求值 | 不内置分布式图存储，需调用方自行组装实体切片 |
| **Casbin** | 进程内轻量库（`PERM` 元模型） | 单体或中小微服务后台的简单接口权限表 | 缺乏递归图展开、反向对象枚举与分布式缓存去重 |

如果系统的核心复杂度在于校验单次请求的 JSON 属性、K8s 规约或网关路由规则，OPA 与 Cedar 更轻便，无需额外维护中心化关系图。如果业务围绕用户、嵌套团队、多级目录与海量共享资源展开，且需要同时回答“能否访问”与“能访问哪些资源”，OpenFGA 与 SpiceDB 这类 Zanzibar 体系引擎才值得引入。

接入 OpenFGA 换来的并非免费的统一抽象。团队必须同时承担三项长期维护成本：与业务主库保持同步的 Tuple 生命周期治理（含创建、移动与删库对账）、随需求演进的版本化模型回归测试，以及在敏感写路径上显式标定 `HIGHER_CONSISTENCY`。把这三项基础设施做扎实，细粒度关系授权才能稳定承载业务演进。

## 参考资料

- [Zanzibar: Google's Consistent, Global Authorization System (USENIX ATC 2019)](https://www.usenix.org/conference/atc19/presentation/pang) & [Paper PDF](https://www.usenix.org/system/files/atc19-pang.pdf)
- [OpenFGA Official Documentation — Core Concepts](https://openfga.dev/docs/concepts)
- [OpenFGA Configuration Language (Schema 1.1)](https://openfga.dev/docs/configuration-language) & [Conditions Guide](https://openfga.dev/docs/modeling/conditions)
- [OpenFGA Relationship Queries (`Check`, `Expand`, `ListObjects`, `ListUsers`)](https://openfga.dev/docs/interacting/relationship-queries)
- [OpenFGA HTTP & gRPC API Reference](https://openfga.dev/api/service)
- [`openfga/openfga` GitHub Repository (`v1.18.1`)](https://github.com/openfga/openfga) & [`openfga/cli` GitHub Repository (`v0.7.17`)](https://github.com/openfga/cli)
