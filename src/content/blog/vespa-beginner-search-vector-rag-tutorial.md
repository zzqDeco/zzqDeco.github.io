---
title: "Vespa 入门教程：从本地搜索应用到向量检索、混合排序与 RAG 基础"
description: "系统讲解 Vespa 的应用包、Schema、YQL、文档写入、BM25、向量近邻、混合检索、排序配置和本地/云端部署入门流程"
pubDate: "2026-07-02T18:20:51+08:00"
updatedDate: "2026-07-02T18:20:51+08:00"
tags:
  - "Deep Reading"
  - "Vespa"
  - "Search Engine"
  - "Vector Search"
  - "Hybrid Search"
  - "RAG"
  - "Tutorial"
draft: false
---

搭建企业级搜索、检索增强生成（RAG）或实时推荐系统时，常见起步方案是把多个组件拼在一起：用 Elasticsearch 做 BM25 词法检索，用 Milvus 或 Qdrant 跑向量近邻，用 Redis 存实时点击率、库存或租户权限，再由 Python 微服务拉回候选跑重排模型。

这套方案在原型期足够快，但进入高并发生产流量后，延迟和 CPU 开销往往难以压住。假设文本路和向量路各召回 500 篇文档，网关先把 1,000 个文档 ID 拉回内存，再去缓存批量捞取属性并序列化发往重排服务，最终大约 80% 的 P99 延迟和算力都耗在了跨服务搬运与编解码上，真正用于相关性计算的时间只占很小一部分。

开源实时检索引擎 [Vespa](https://vespa.ai/) 的思路是“**计算向数据靠拢**”：把倒排索引、HNSW 向量图、内存列式属性和张量排序模型放在同一个内容节点里，在数据原地完成过滤与多阶段打分，只把最终胜出的少量摘要传回上层。本文从架构分层入手，带你用本地 Docker 从零搭建应用包，跑通 Schema 设计、文档写入、BM25、向量混合检索、多阶段排序与多租户 RAG 配置。

## 核心架构与两层分工

### 何时需要从向量库转向 Vespa

如果只需要存几万条静态向量搭个人知识库，Qdrant、Chroma、Milvus 或关系库向量插件都更轻便。一旦在线检索需要同时处理多路召回、实时业务特征与严格权限过滤，多组件拼接的维护成本会迅速放大。

| 业务需求 | 多系统拼接做法 | Vespa 原生机制 |
| --- | --- | --- |
| 词面精确匹配与语义兼顾 | 分查 ES 与向量库，在业务层手写 RRF 合并 | 单条 YQL 用 `or` 联合召回，进入同一 `rank-profile` 打分 |
| 排序融合实时业务特征 | 召回后反查外部缓存获取时间、点赞或权威度 | 特征以 `attribute` 常驻内存，排序式直接读 `attribute(published_at)` |
| 高频局部字段更新 | 改标签或点击率需重传全文与向量重建索引 | 支持面向 `attribute` 的原地局部更新，毫秒级可见 |
| 企业级 RAG 权限过滤 | 先搜 Top-50 再调权限过滤，容易把结果滤空 | `tenant_id` / `acl` 开 `fast-search`，与向量搜索底层协同过滤 |

放回主流检索组件中对比，各系统的工程重心各有侧重：

| 系统 | 架构定位 | 典型适用场景 |
| --- | --- | --- |
| **Elasticsearch / OpenSearch** | 基于 Lucene 的分布式全文搜索与日志引擎 | 全文检索、日志可观测性、多维分面聚合 |
| **Milvus** | 面向海量高维向量的云原生专用向量库 | 亿级纯向量存储、多类索引高吞吐近似近邻召回 |
| **Qdrant** | Rust 实现的轻量向量检索引擎 | 快速落地的语义检索与 JSON Payload 过滤 |
| **Vespa** | 计算与数据合一的在线检索与排序引擎 | 多路混合召回、多阶段复杂排序、原地模型推理与实时特征更新 |

![Vespa distributed architecture](https://vespa.ai/vespa-content/uploads/2026/06/Vespa-Distributed-Architecture-1.png)

如架构图所示，Vespa 将在线检索拆为 Retrieve、Rank、Infer、Update 与 Serve 五个环节。它处理的不是单一近邻查找，而是完整的在线排序漏斗：

```text
输入：用户搜索词 + 查询向量 + 用户画像张量 + 多租户/时间过滤条件
  -> 1. 在各分片原地完成布尔过滤、倒排词项匹配与 HNSW 图近邻召回
  -> 2. 对分片内所有召回候选执行 First-Phase 粗排（BM25 + 向量 Closeness + 实时新鲜度）
  -> 3. 对分片内 Top-N 候选执行 Second-Phase 精排（特征交叉 / GBDT / ONNX 模型）
  -> 4. 容器层归并各分片结果，按指定 Document Summary 裁剪字段并附带调试特征返回
```

### 容器层与内容层的物理分工

上手 Vespa 只需抓住五个基础概念与两层节点分工。

| 核心概念 | 物理角色与职责 | 工程类比 |
| --- | --- | --- |
| **Application Package** | 包含 `services.xml` 与 `schemas/*.sd` 的声明式配置目录 | 搜索集群的 IaC 配置包 |
| **Schema（`*.sd`）** | 定义文档字段类型、存储布局、返回摘要与排序表达式 | 建表语句 + 索引与排序配置 |
| **Document** | 带有全局唯一 ID 的单条写入记录 | 一篇文档、一件商品或一个 RAG 分片 |
| **Container Cluster** | 无状态接入层：解析 YQL、向内容节点扇出并归并结果 | API 网关 + 查询协调器 |
| **Content Cluster** | 有状态数据与计算层：分片存储、索引构建与原地匹配排序 | 存储分片 + 原地计算节点 |

![Vespa overview](https://docs.vespa.ai/assets/img/vespa-overview.svg)

查询链路与写入链路在两层之间的流向如下：

```text
【查询链路 Query Path：扇出计算，仅归并轻量胜出者】
Client ──(HTTP /search/)──> Container Cluster (解析 YQL，准备查询张量，并发扇出)
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                           ▼
           Content Node (Shard 0)      Content Node (Shard 1)
           1. 倒排 + HNSW + 属性过滤     1. 倒排 + HNSW + 属性过滤
           2. 原地计算 First/Second 排序  2. 原地计算 First/Second 排序
           3. 仅返回本分片 Top-K ID 与分值 3. 仅返回本分片 Top-K ID 与分值
                    └─────────────┬─────────────┘
                                  ▼
                Container Cluster (归并全局 Top-K，按 Summary 拉取必要展示字段，渲染 JSON)

【写入链路 Feed Path：按 ID 路由，内存与索引实时更新】
Client ──(JSONL put/update/remove)──> Container (document-api 校验并按 Document ID 哈希路由)
                                          │
                                          ▼
                                Content Cluster (落盘 Document Store，刷新内存 Attribute，增量更新倒排与 HNSW 图)
```

在 `first-phase` 和 `second-phase` 阶段，成千上万个候选文档始终留在各自的内容节点内存中参与打分。只有最终胜出的 Top-$K$ 文档才会在最后一步填充摘要返回给容器层，这直接压缩了跨节点网络带宽。

## 本地部署与最小应用包

### 启动 Docker 容器与配置 CLI

本地实验采用单节点 Docker 容器运行 Vespa。启动前确认 Docker Desktop 或 Podman 已分配 **至少 4 GB 可用内存**，否则 HNSW 图索引与 JVM 容器层容易触发 OOM 或部署超时。本机同时需安装 `vespa-cli`（macOS 可执行 `brew install vespa-cli`）、`curl` 与 `python3`。

容器暴露两个端口。`8080` 为数据面端口，承载 `/search/` 查询与 `/document/v1/` 文档读写。`19071` 为控制面端口，运行 Config Server，负责接收 `vespa deploy` 提交的应用包并下发集群配置。

拉取镜像并启动容器：

```bash
docker pull vespaengine/vespa

docker run --detach --name vespa --hostname vespa-container \
  --publish 8080:8080 --publish 19071:19071 \
  vespaengine/vespa
```

随后可以用容器内置工具查看格式化日志，并将 CLI 指向本地检查就绪状态：

```bash
# 查看容器内格式化服务日志（可选）
docker exec vespa vespa-logfmt

# 将 CLI 指向本地容器并检查控制面与数据面状态
vespa config set target local
vespa status
```

等待 `vespa status` 输出 `Container (query API)` 与 `Deploy API` 均为 Ready，即可开始部署应用包。

### 编写 services.xml 拓扑

下面创建一个名为 `docs-search` 的技术文档检索应用。最小可运行的应用包仅包含两个声明式文件：

```text
docs-search/
  services.xml
  schemas/
    doc.sd
```

建立目录并进入工作区，后续所有 `vespa deploy` 均在 `docs-search/` 下执行：

```bash
mkdir -p docs-search/schemas
cd docs-search
```

将集群拓扑写入 `docs-search/services.xml`：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<services version="1.0">
  <container id="default" version="1.0">
    <search />
    <document-api />
    <nodes>
      <node hostalias="node1" />
    </nodes>
  </container>

  <content id="docs" version="1.0">
    <redundancy>1</redundancy>
    <documents>
      <document type="doc" mode="index" />
    </documents>
    <nodes>
      <node hostalias="node1" distribution-key="0" />
    </nodes>
  </content>
</services>
```

`<container id="default">` 负责启用查询与文档写入 API。`<content id="docs">` 将单节点副本数设为 `1`，并通过 `<document type="doc" mode="index" />` 关联 `schemas/doc.sd`，开启实时倒排与向量索引模式。

## Schema 存储布局与演进

### 字段的三种物理存储形态

关系型数据库通常只需建列加索引，而在低延迟检索引擎中，访问方式直接决定字段的底层数据结构。Vespa 将字段物理布局拆分为三类指令，并允许按需组合。

**`indexing: index`** 面向词面检索和向量近邻。长文本会被分词、做词干归一化并写入倒排索引；稠密向量则构建 HNSW 多层近邻图。

**`indexing: attribute`** 将字段按内部文档序号存为常驻内存的列式正排数组。排序表达式每毫秒要读上千篇文档的 `published_at` 计算时间衰减，或者按 `tags`、`tenant_id` 做精确过滤与分组统计，都依赖内存正排实现微秒级访问，同时也支持高频局部更新。

**`indexing: summary`** 仅把字段存入压缩文档摘要库，不参与匹配或排序。像 `url` 或长正文 `body` 这类只用于结果展示的内容，留在摘要库中按最终 Top-$K$ 批量回查即可。

基于这三种布局，编写完整的 `docs-search/schemas/doc.sd`：

```text
schema doc {
  document doc {
    field id type string {
      indexing: attribute | summary
      match: word
    }

    field title type string {
      indexing: index | summary
      match: text
      index: enable-bm25
    }

    field body type string {
      indexing: index | summary
      match: text
      index: enable-bm25
    }

    field url type string {
      indexing: attribute | summary
      match: word
    }

    field tags type array<string> {
      indexing: attribute | summary
    }

    field published_at type long {
      indexing: attribute | summary
      attribute: fast-search
    }

    field embedding type tensor<float>(x[384]) {
      indexing: attribute | index
      attribute {
        distance-metric: angular
      }
      index {
        hnsw {
          max-links-per-node: 16
          neighbors-to-explore-at-insert: 100
        }
      }
    }
  }

  fieldset default {
    fields: title, body
  }

  document-summary compact {
    summary id {}
    summary title {}
    summary url {}
    summary tags {}
    summary published_at {}
  }

  rank-profile default {
    first-phase {
      expression: nativeRank(title, body)
    }
  }

  rank-profile bm25 inherits default {
    first-phase {
      expression: bm25(title) + bm25(body)
    }
    match-features {
      bm25(title)
      bm25(body)
    }
  }

  rank-profile semantic {
    inputs {
      query(q) tensor<float>(x[384])
    }
    first-phase {
      expression: closeness(field, embedding)
    }
    match-features {
      closeness(field, embedding)
      distance(field, embedding)
    }
  }

  rank-profile hybrid inherits semantic {
    first-phase {
      expression: bm25(title) + bm25(body) + 0.5 * closeness(field, embedding)
    }
    match-features {
      bm25(title)
      bm25(body)
      closeness(field, embedding)
      distance(field, embedding)
    }
  }
}
```

这份 Schema 里有四处细节直接影响线上性能。第一，文本字段开启 `index` 后还需声明 `index: enable-bm25`，让索引构建期预先写入归一化词频与文档长度，避免在线排序时重算。第二，普通 `attribute` 在范围过滤时需要线性扫描分片数组。给 `published_at` 加上 `attribute: fast-search` 会额外建立 B-Tree 与倒排位图，以内存开销换取对数级过滤速度，因此只应加在高频过滤字段上。

第三，`embedding` 必须同时声明 `attribute | index`——既要留在内存里读取原始向量算精确距离，又要建 HNSW 图做近似召回。第四，自定义 `document-summary compact` 剔除了长文本 `body` 与 384 维浮点数向量，列表页指定 `presentation.summary=compact` 可明显降低摘要填充与网络传输成本。

常见字段配置可归纳如下：

| 字段业务角色 | 推荐物理配置 | 底层结构与作用 |
| --- | --- | --- |
| 全文检索文本（`title`, `body`） | `indexing: index \| summary` + `match: text` + `index: enable-bm25` | 倒排索引 + BM25 预计算表 + 摘要存储 |
| 高频过滤与排序标量（`published_at`） | `indexing: attribute \| summary` + `attribute: fast-search` | 内存列存 + B-Tree 位图索引 |
| 低频标签或展示字段（`tags`, `url`） | `indexing: attribute \| summary` | 内存列存（支持局部更新）+ 摘要存储 |
| 稠密语义向量（`embedding`） | `tensor<float>(x[D])` + `indexing: attribute \| index` + `hnsw` | 内存张量 + HNSW 多层导航图 |

### Schema 演进与向量版本隔离

在存量数千万文档的生产集群上，不同 Schema 变更的影响半径差异很大。

| 变更类型 | 风险等级 | 影响与安全操作方式 |
| --- | --- | --- |
| 新增 `document-summary` 或调整 `rank-profile` | 低 | 仅影响容器裁剪或打分算子，不重写底层数据；建议新增 `hybrid_v2` 灰度对比后再切默认 |
| 新增 `attribute` 或 `index` 字段 | 中 | 存量文档该字段为空，需先部署 Schema 并通过异步局部更新回填，再在查询中启用硬过滤 |
| 修改字段类型或向量维度（如 `384` → `768`） | 高 | 底层内存布局与 HNSW 不兼容，部署校验会直接拦截；应新增 `embedding_v2` 字段或蓝绿双写切换 |
| 更换 Embedding 模型（即使维度不变） | 隐蔽高风险 | 新旧模型向量空间不对齐，混查会导致相关性静默崩塌 |

为避免跨版本向量混查，生产 Schema 建议增加一个带 `fast-search` 的版本标签字段：

```text
field embedding_version type string {
  indexing: attribute | summary
  match: word
  attribute: fast-search
}
```

升级模型期间，离线回填管线写入新版本标签，在线查询在 YQL 中锁定当前网关使用的版本，即可实现零停机切换与快速回滚：

```bash
vespa query \
  'yql=select * from doc where embedding_version contains "e5-small-v2" and ({targetHits:50}nearestNeighbor(embedding, q))' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=semantic'
```

## 文档写入、部署与局部更新

### Document ID 与测试数据

每条写入 Vespa 的文档都必须携带全局唯一 Document ID，格式为：

```text
id:<namespace>:<document-type>::<user-specific-id>
```

例如 `id:docs-search:doc::hybrid-search` 中，`docs-search` 是逻辑命名空间，`doc` 必须严格对应 Schema 中声明的 `document doc` 类型名，双冒号后则是业务主键。

在 `docs-search/` 目录下运行下面脚本生成 4 条测试文档并写入 `documents.jsonl`。脚本用确定性正弦函数构造 384 维测试向量，实际业务中替换为句向量模型输出即可：

```bash
python3 - <<'PY' > documents.jsonl
import json
import math

docs = [
    {
        "id": "vespa-basics",
        "title": "Vespa application package basics",
        "body": "Learn how services.xml, schema, document fields and rank profiles work together in Vespa.",
        "url": "https://docs.vespa.ai/en/basics/",
        "tags": ["vespa", "schema", "beginner"],
        "published_at": 1760000000,
        "seed": 1,
    },
    {
        "id": "hybrid-search",
        "title": "Hybrid search with BM25 and vector retrieval",
        "body": "Hybrid search combines lexical retrieval, vector nearest neighbor search and ranking profiles.",
        "url": "https://docs.vespa.ai/en/learn/tutorials/hybrid-search.html",
        "tags": ["vespa", "hybrid-search", "vector-search"],
        "published_at": 1760000100,
        "seed": 2,
    },
    {
        "id": "rag-backend",
        "title": "Vespa as a retrieval backend for RAG",
        "body": "A RAG backend stores chunks, filters by metadata, retrieves candidates and ranks evidence.",
        "url": "https://docs.vespa.ai/en/rag/",
        "tags": ["rag", "retrieval", "ranking"],
        "published_at": 1760000200,
        "seed": 3,
    },
    {
        "id": "recommendation-serving",
        "title": "Real time recommendation serving",
        "body": "Recommendation systems need candidate generation, filtering, ranking and real time feature updates.",
        "url": "https://vespa.ai/",
        "tags": ["recommendation", "serving", "ranking"],
        "published_at": 1760000300,
        "seed": 4,
    },
]

def embedding(seed, dim=384):
    values = []
    for i in range(dim):
        values.append(round(math.sin(seed * 0.17 + i * 0.013), 6))
    return values

for d in docs:
    fields = {
        "id": d["id"],
        "title": d["title"],
        "body": d["body"],
        "url": d["url"],
        "tags": d["tags"],
        "published_at": d["published_at"],
        "embedding": embedding(d["seed"]),
    }
    print(json.dumps({
        "put": f"id:docs-search:doc::{d['id']}",
        "fields": fields,
    }))
PY
```

### 部署、批量写入与实时更新

确认目录下存在 `services.xml`、`schemas/doc.sd` 和 `documents.jsonl` 后，执行部署与批量导入：

```bash
vespa config set target local
vespa deploy
vespa feed documents.jsonl
```

发一条全量查询验证端到端连通性：

```bash
vespa query 'yql=select * from doc where true limit 3'
```

返回的 JSON 中 `root.fields.totalCount` 为 `4`，`root.children` 列出文档摘要，说明写入已生效：

```json
{
  "root": {
    "id": "toplevel",
    "relevance": 1.0,
    "fields": {
      "totalCount": 4
    },
    "children": [
      {
        "id": "id:docs-search:doc::vespa-basics",
        "relevance": 0.0,
        "source": "docs",
        "fields": {
          "id": "vespa-basics",
          "title": "Vespa application package basics"
        }
      }
    ]
  }
}
```

开启 `<document-api />` 后，还可以随时按 ID 单条读取，或向 `/document/v1/<namespace>/<doc-type>/docid/<id>` 发送局部更新（Partial Update）。下面第二条命令仅向 `tags` 数组追加一个新标签，不触碰正文倒排与 384 维向量索引：

```bash
# 1. 按 Document ID 直接读取单条文档完整内容
vespa document get id:docs-search:doc::hybrid-search

# 2. 局部更新 (Partial Update)：仅向 tags 数组追加一个新标签，不触碰正文与向量索引
curl -X PUT -H "Content-Type: application/json" \
  --data '{"fields": {"tags": {"add": ["production"]}}}' \
  http://localhost:8080/document/v1/docs-search/doc/docid/hybrid-search
```

## YQL 检索与 BM25 打分

### 用 YQL 分离召回与排序

使用 YQL 时需区分两项职责：**`where` 子句只决定哪些文档进入候选池，候选池里的先后次序则交由 `rank-profile` 计算**。除非明确要求按时间等标量做硬排序，否则不要把相关性逻辑塞进 `order by`。

以下六条命令覆盖投影、默认全文检索、单字段匹配、数组过滤、范围排序与联合查询：

```bash
# 1. 字段投影：只拉取 id、title、url 三个字段，省去传输大段 body
vespa query 'yql=select id,title,url from doc where true limit 2'

# 2. 默认全文检索：userQuery() 解析外部 query 参数，并在 default fieldset (title, body) 上匹配
vespa query \
  'yql=select id,title,url from doc where userQuery() limit 5' \
  'query=hybrid search'

# 3. 单字段词项包含：指定只在 title 字段中匹配词项 "Vespa"
vespa query \
  'yql=select id,title,url from doc where title contains "Vespa" limit 5'

# 4. 结构化数组过滤：匹配 tags 属性数组中包含 "vector-search" 的文档
vespa query \
  'yql=select id,title,tags from doc where tags contains "vector-search" limit 5'

# 5. 数值范围过滤 + 属性硬排序：利用 fast-search 属性筛选时间戳并按时间倒序排列
vespa query \
  'yql=select id,title,published_at from doc where published_at > 1760000000 order by published_at desc limit 10'

# 6. 结构化过滤与 BM25 全文检索联合召回
vespa query \
  'yql=select id,title,tags from doc where tags contains "vespa" and userQuery() limit 10' \
  'query=rank profile' \
  'ranking=bm25'
```

### BM25 特征与分面聚合

需要同时渲染搜索列表与侧边栏标签计数（Faceting）时，在 YQL 末尾通过管道符 `|` 接上 Grouping 表达式即可在单次扫描中一并返回：

```bash
vespa query \
  'yql=select id,title from doc where true limit 2 | all(group(tags) each(output(count())))'
```

调优相关性时，在查询中传入 `ranking=bm25` 与 `ranking.listFeatures=true`，Vespa 会随每条结果输出 `match-features` 中声明的子项真实得分：

```bash
vespa query \
  'yql=select id,title,url from doc where userQuery() limit 5' \
  'query=hybrid search tutorial' \
  'ranking=bm25' \
  'ranking.listFeatures=true'
```

检查响应里的 `matchfeatures` 字段，就能核实排序靠前究竟来自标题高权重词项（`bm25(title)`）还是正文词频（`bm25(body)`）。BM25 对专有名词、错误码和标识符匹配准确且计算成本极低，但面对同义改写会出现词汇鸿沟。例如查询 `"semantic retrieval"` 而文档写的是 `"vector nearest neighbor"`，纯词面匹配得分为 0，这时需要引入向量近邻召回。

## 向量近邻与混合检索

### HNSW 参数与距离度量

`doc.sd` 中的 `embedding` 字段声明为 384 维稠密张量 `tensor<float>(x[384])`，并在内存属性之上建立 HNSW 多层近邻图。三个主要配置项的性能与内存权衡如下：

| 配置项 | 底层作用 | 线上权衡 |
| --- | --- | --- |
| `distance-metric: angular` | 余弦/角度距离；若向量写入前已单位归一化，推荐改用 `prenormalized-angular` | 后者化简为纯内积，省去开方归一化开销 |
| `max-links-per-node: 16` | 图节点每层最大邻居边数（$M$） | 调大（如 24～32）提升高维召回率，内存与写入耗时随之线性增加 |
| `neighbors-to-explore-at-insert: 100` | 插入节点时探索候选邻居的队列宽度（$efConstruction$） | 调大（如 200）能构建更优导航图，代价是写入吞吐下降 |

### nearestNeighbor 与张量对齐

先用 Python 生成一条与第 2 篇文档（`seed=2`）同分布的 384 维查询向量，写入 `query-vector.txt`：

```bash
python3 - <<'PY' > query-vector.txt
import math
values = [round(math.sin(2 * 0.17 + i * 0.013), 6) for i in range(384)]
print("[" + ",".join(map(str, values)) + "]")
PY
```

使用 YQL 的 `nearestNeighbor(embedding, q)` 执行向量检索，并指定返回轻量摘要 `compact`：

```bash
vespa query \
  'yql=select * from doc where {targetHits:10}nearestNeighbor(embedding, q)' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=semantic' \
  'presentation.summary=compact' \
  'hits=5'
```

初次编写向量查询时最常见的报错是 `missing query tensor`。**Schema 的 `inputs` 声明、YQL 的 `nearestNeighbor` 参数与 HTTP/CLI 的请求键三处，查询张量名称（此处为 `q`）和维度必须严格一致**：

```text
1. Schema (doc.sd)         : rank-profile semantic { inputs { query(q) tensor<float>(x[384]) } }
                                                                   │
2. YQL (where 子句)         : ... where {targetHits:10}nearestNeighbor(embedding, q)
                                                                                 │
3. HTTP / CLI 请求参数       : input.query(q)=[0.333, 0.345, ...]  <───────────────┘
```

另外需区分两个数量参数：`{targetHits:10}` 是单分片 HNSW 算子向粗排输送的候选预算，`hits=5` 则是跨分片归并排序后最终返回给调用方的条数。

若要在向量检索上叠加结构化过滤，直接在 `where` 中用 `and` 连接。Vespa 会先评估过滤条件的选择率：命中文档极少时直接算精确向量距离，命中较多时在 HNSW 图游走过程中结合位图过滤，避免后置过滤把 Top-$K$ 滤空：

```bash
vespa query \
  'yql=select * from doc where tags contains "rag" and ({targetHits:20}nearestNeighbor(embedding, q))' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=semantic' \
  'hits=5'
```

### 双路混合检索与量纲差异

在 YQL 中用 `or` 并联 `userQuery()` 与 `nearestNeighbor()`，即可将词法与语义两路候选合并送入同一个 `hybrid` 排序配置：

```bash
vespa query \
  'yql=select id,title,url from doc where userQuery() or ({targetHits:20}nearestNeighbor(embedding, q))' \
  'query=hybrid search tutorial' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=hybrid' \
  'ranking.listFeatures=true' \
  'hits=5'
```

查看 `matchfeatures` 会暴露一个典型问题：生产中不宜把原始 `bm25` 与 `closeness` 直接相加。`closeness(field, embedding)` 定义为 $\frac{1}{1 + \text{distance}}$，取值严格落在 $(0, 1]$ 之间；而 `bm25(title) + bm25(body)` 没有上界，命中多个生僻词时容易达到 $15 \sim 30$ 分。如果简单写成 `bm25(title) + bm25(body) + 0.5 * closeness(field, embedding)`，词面分动辄十几分，会彻底盖过上限只有 `0.5` 的语义分。

## 多阶段排序与性能调优

### 三阶段排序与 RRF 归一化

当单分片文档达到千万级、一次混合召回产出 50,000 个候选时，对全量候选运行复杂特征交叉或深度模型会耗掉数秒 CPU。Vespa 将排序拆成三级漏斗。`first-phase` 用低开销算子在几毫秒内粗排全量候选。`second-phase` 仅取每分片前 `rerank-count` 篇执行新鲜度衰减、特征交叉或轻量模型。`global-phase` 则在容器层对跨分片归并后的前 20～50 篇做分数归一化或重型重排。

下面这段 `rank-profile` 结合了自定义函数、发布时间指数衰减，以及在 `global-phase` 用倒数排名融合（RRF）解决双路量纲差异的做法：

```text
rank-profile hybrid-production inherits semantic {
  function age_days() {
    expression: max(0, (now() - attribute(published_at)) / 86400)
  }

  function freshness_score() {
    expression: exp(-age_days / 30.0)
  }

  function lexical_score() {
    expression: bm25(title) * 2.0 + bm25(body)
  }

  first-phase {
    expression: lexical_score + 10.0 * closeness(field, embedding)
  }

  second-phase {
    rerank-count: 100
    expression: firstPhase + 2.0 * freshness_score
  }

  global-phase {
    rerank-count: 20
    expression {
      reciprocal_rank(lexical_score, 60) +
      reciprocal_rank(closeness(field, embedding), 60) +
      0.1 * freshness_score
    }
  }

  match-features {
    bm25(title)
    bm25(body)
    lexical_score
    closeness(field, embedding)
    age_days
    freshness_score
    firstPhase
  }
}
```

在 `global-phase` 中，内置算子 `reciprocal_rank(feature, 60)` 按 Top-20 候选在该特征上的相对名次 $r$ 计算 $\frac{1}{60 + r}$。无论 `lexical_score` 落在 3 分还是 30 分，也不管向量采用余弦还是内积，两路信号都会被映射到同一名次量纲下融合。

### 响应诊断与核心调优参数

排查线上慢查询或相关性波动时，先关注返回 JSON 的四个关键字段：

| JSON 路径 | 诊断含义 |
| --- | --- |
| `root.fields.totalCount` | 满足 YQL `where` 条件的候选总数 |
| `root.coverage` | 覆盖百分比与降级原因；出现 `timeout` 或 `match-phase` 说明分片过载未扫全 |
| `root.children[].relevance` | 经过最高排序阶段后的最终分值 |
| `root.children[].fields.matchfeatures` | 开启 `ranking.listFeatures=true` 后输出的各子特征真值 |

定位延迟瓶颈可在单条调试请求中临时附加 `tracelevel=2`（不要在线上全量开启）：

```bash
vespa query \
  'yql=select * from doc where userQuery() limit 3' \
  'query=vespa schema' \
  'tracelevel=2'
```

返回的 `trace` 树会逐段列出容器解析、扇出网络往返、各分片匹配与排序以及摘要填充的毫秒耗时。上线压测时，建议重点围绕下面八个参数观测 `targetHits` 对 P99 延迟和 NDCG@10 的影响曲线：

| 调优参数 | 作用阶段 | 权衡建议 |
| --- | --- | --- |
| `targetHits` | 向量近邻召回 | 决定单分片送入粗排的候选数，常设 `50 ~ 200`，过大收益递减而耗时陡增 |
| `max-links-per-node` | HNSW 构图与遍历 | 默认 `16`，召回不足时升至 `24 ~ 32`，需同步评估内存增量 |
| `attribute: fast-search` | 结构化过滤 | `where` 中高频出现的高基数字段务必开启，消除全分片线性扫描 |
| `first-phase` 复杂度 | 全量候选粗排 | 仅放 BM25、基础 `closeness` 与简单标量加权，禁放重型矩阵算子 |
| `second-phase rerank-count` | 分片内精排 | 常取 `50 ~ 200`，直接控制内容节点在线 CPU 水位 |
| `global-phase rerank-count` | 容器层全局重排 | 常取 `20 ~ 50`，适合跨分片归一化或交叉编码器重排 |
| `document-summary` 粒度 | 最终摘要填充 | 为列表页、RAG 引用和详情页分别定义精简摘要，避免返回原始向量 |
| `ranking.listFeatures` | 结果序列化 | 离线评估与抽样排障时开启，生产常规流量保持关闭 |

## 生产级 RAG 与推荐后端

### 多租户 RAG Chunk Schema

在企业级知识库问答场景下，单次检索需要在几十毫秒内同时完成租户与语言硬隔离、多字段词法召回、向量语义召回、RRF 融合，并只返回带溯源链接的文本片段供大模型引用。将前面的 `doc.sd` 扩展即可得到可直接复用的 `schemas/chunk.sd`：

```text
schema chunk {
  document chunk {
    field chunk_id type string {
      indexing: attribute | summary
      match: word
    }

    field doc_id type string {
      indexing: attribute | summary
      match: word
      attribute: fast-search
    }

    field source_uri type string {
      indexing: attribute | summary
      match: word
    }

    field title type string {
      indexing: index | summary
      match: text
      index: enable-bm25
    }

    field section type string {
      indexing: index | summary
      match: text
      index: enable-bm25
    }

    field text type string {
      indexing: index | summary
      match: text
      index: enable-bm25
    }

    field tenant_id type string {
      indexing: attribute | summary
      match: word
      attribute: fast-search
    }

    field language type string {
      indexing: attribute | summary
      match: word
      attribute: fast-search
    }

    field updated_at type long {
      indexing: attribute | summary
      attribute: fast-search
    }

    field embedding type tensor<float>(x[384]) {
      indexing: attribute | index
      attribute {
        distance-metric: prenormalized-angular
      }
      index {
        hnsw {
          max-links-per-node: 16
          neighbors-to-explore-at-insert: 100
        }
      }
    }
  }

  fieldset default {
    fields: title, section, text
  }

  document-summary citation {
    summary chunk_id {}
    summary doc_id {}
    summary source_uri {}
    summary title {}
    summary section {}
    summary text {}
    summary updated_at {}
  }

  rank-profile rag-hybrid {
    inputs {
      query(q) tensor<float>(x[384])
    }
    function lexical() {
      expression: 2.0 * bm25(title) + 1.5 * bm25(section) + bm25(text)
    }
    first-phase {
      expression: lexical + 10.0 * closeness(field, embedding)
    }
    global-phase {
      rerank-count: 24
      expression: reciprocal_rank(lexical, 60) + reciprocal_rank(closeness(field, embedding), 60)
    }
    match-features {
      bm25(title)
      bm25(section)
      bm25(text)
      closeness(field, embedding)
    }
  }
}
```

上游 RAG 编排层只需发一条查询，即可按 `citation` 摘要剥离庞大的 `embedding` 字段，在单次网络往返中取回 Top-8 带溯源证据的片段：

```bash
vespa query \
  'yql=select * from chunk where tenant_id contains "acme" and language contains "zh" and (userQuery() or ({targetHits:50}nearestNeighbor(embedding, q)))' \
  'query=Vespa 如何配置多阶段排序' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=rag-hybrid' \
  'presentation.summary=citation' \
  'hits=8'
```

### 推荐系统的在线落点

同一套原地存储与排序机制也能直接承接实时推荐服务：

| 推荐模块 | Vespa 原生实现方式 |
| --- | --- |
| 双塔召回 | 物品向量存入文档 `tensor` 建 HNSW；用户向量随 `input.query(user_emb)` 传入执行 `nearestNeighbor` |
| 实时特征刷新 | 曝光量、点击率与库存定义为内存 `attribute`，由流处理管线通过 Partial Update 原地更新 |
| 粗排与精排推理 | `first-phase` 计算双塔内积与基础交叉特征，`second-phase` 在内容节点本地加载 ONNX 或 GBDT 模型 |
| 类目与作者打散 | 用 YQL Grouping（如 `all(group(category) max(5) each(max(2) each(output(summary()))))`）单次查询限制同类曝光上限 |

## 故障排查与端到端命令回放

### 常见故障与五步排查流程

本地和预发调试中遇到报错或排序异常，可先按现象对照排查：

| 故障现象 | 根因定位 | 修复方式 |
| --- | --- | --- |
| `vespa status` 失败或部署卡死 | Docker 未启动、端口冲突或分配内存低于 4 GB | 检查 `docker ps` 与 `docker logs vespa`，调大内存配额并重建容器 `docker rm -f vespa` |
| `vespa deploy` 找不到应用文件 | 当前工作目录不含 `services.xml` | 切换到 `docs-search/` 根目录后再执行 |
| 报 `document type` 不存在 | `services.xml`、Schema 名与 Document ID 中的类型名不一致 | 对齐 `<document type="doc">`、`schema doc` 与 `id:ns:doc::xxx` |
| 命中文档但 `fields` 缺字段 | 未声明 `summary` 或指定的 `document-summary` 不含该字段 | 补齐 `indexing: ... \| summary` 后重新部署 |
| `bm25(field)` 报错或恒为 0 | 漏配 `indexing: index` 或漏开 `index: enable-bm25` | 补齐文本字段的 `index` 与 `enable-bm25` 声明 |
| 向量写入或查询报维度错误 | JSONL 或查询向量长度不等于 `x[384]` | 校验生成脚本确保向量恰好 384 维 |
| `nearestNeighbor` 报缺 `query(q)` | YQL、请求参数与 `rank-profile inputs` 张量名不一致 | 逐一核对三处名称均为 `q` |
| Hybrid 结果全被 BM25 支配 | 未做量纲对齐，无界 BM25 淹没 $(0,1]$ 区间的 `closeness` | 开 `ranking.listFeatures=true` 检查分值，并在 `global-phase` 引入 `reciprocal_rank` |

遇到“查不到结果”或“排序不符合预期”，应按自底向上的五步顺序定位，不要在底层链路未确认前直接调权重：

```text
Step 1 [查容器状态] : docker ps + vespa status ──> 确认 8080 与 19071 端口绿灯就绪
Step 2 [查部署生效] : vespa deploy ──> 确认 services.xml 与 doc.sd 通过静态语法与类型校验
Step 3 [查全量写入] : vespa feed + select * from doc where true ──> 确认 totalCount > 0 且 summary 字段完整
Step 4 [查单路召回] : 先单独跑通 BM25 (userQuery)，再单独跑通向量近邻 (nearestNeighbor)
Step 5 [查混合特征] : 合并 or 查询 + ranking.listFeatures=true ──> 对照 matchfeatures 核验每一项子特征得分
```

### 本地端到端命令回放

将前文的 `services.xml`、`schemas/doc.sd` 以及生成 `documents.jsonl`、`query-vector.txt` 的脚本准备就绪后，按下面命令顺序即可在几分钟内跑完完整本地闭环：

```bash
# 1. 拉取并启动本地 Vespa 容器
docker pull vespaengine/vespa
docker run --detach --name vespa --hostname vespa-container \
  --publish 8080:8080 --publish 19071:19071 \
  vespaengine/vespa

# 2. 创建工程目录并写入配置文件与测试数据
mkdir -p docs-search/schemas
cd docs-search
# 将前文的 services.xml、schemas/doc.sd 放入目录，并运行前文脚本生成 documents.jsonl 与 query-vector.txt

# 3. 部署应用包并批量写入文档
vespa config set target local
vespa deploy
vespa feed documents.jsonl

# 4. 验证全量连通性与 BM25 词法检索
vespa query 'yql=select * from doc where true limit 3'
vespa query \
  'yql=select id,title,url from doc where userQuery() limit 5' \
  'query=hybrid search tutorial' \
  'ranking=bm25'

# 5. 验证 HNSW 向量近邻检索
vespa query \
  'yql=select id,title,url from doc where {targetHits:10}nearestNeighbor(embedding, q)' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=semantic' \
  'hits=5'

# 6. 验证 Hybrid Search 混合检索与白盒特征输出
vespa query \
  'yql=select id,title,url from doc where userQuery() or ({targetHits:20}nearestNeighbor(embedding, q))' \
  'query=hybrid search tutorial' \
  "input.query(q)=$(cat query-vector.txt)" \
  'ranking=hybrid' \
  'ranking.listFeatures=true' \
  'hits=5'
```

## 部署选型与适用边界

从本地原型走向线上集群时，三种部署形态各有成本结构：

| 部署方式 | 适用阶段 | 主要收益 | 运维与资源成本 |
| --- | --- | --- | --- |
| 本地 Docker 单容器 | 开发联调、Schema 调试、CI 测试 | 启动快、无外部依赖、功能完整 | 单点无冗余，不可承接生产流量 |
| Vespa Cloud（官方托管） | 需快速上线且缺乏专职集群运维的团队 | 自动处理分片、滚动升级、证书与扩缩容 | 按节点资源计费，需适配托管租户体系 |
| Kubernetes / 裸金属自托管 | 有基础设施团队且强调数据驻留与硬件成本控制 | 完全可控，可针对大内存与 NVMe 机型定制 | 需自维 Config Server 高可用、容量规划与版本升级 |

引入 Vespa 的前提，是确认业务确实已经触及多路混合检索、实时特征更新或原地多阶段排序的复杂度。HNSW 图索引、内存 `attribute` 与 `fast-search` 位图都需要常驻内存，加上 Config Server、Container 与 Content 三类角色的集群运维，整体资源门槛不低。如果业务只是十万级以下的纯语义检索或轻量全文搜索，专用轻量向量库或现有数据库的扩展插件通常投入更低。

只有当跨服务搬运候选、维护多套异构索引成为延迟与研发效率的主要瓶颈时，把 Schema、YQL、Rank Profile 和 Summary 统一收口到 Vespa，才能换回足够的架构回报。

## 参考资料

- [Vespa.ai Official Website](https://vespa.ai/) & [Vespa AI Search Platform Architecture](https://vespa.ai/architecture/)
- [Vespa Documentation](https://docs.vespa.ai/) & [Vespa Basics](https://docs.vespa.ai/en/basics/vespa-basics.html)
- [Hybrid Text Search Tutorial](https://docs.vespa.ai/en/learn/tutorials/hybrid-search.html)
- [News Search and Recommendation Tutorial](https://docs.vespa.ai/en/learn/tutorials/news-2-basic-feeding-and-query.html)
- [Vespa CLI Documentation](https://docs.vespa.ai/en/clients/vespa-cli.html)
- [Approximate Nearest Neighbor Search using HNSW](https://docs.vespa.ai/en/querying/approximate-nn-hnsw.html) & [Nearest Neighbor Search Guide](https://docs.vespa.ai/en/querying/nearest-neighbor-search-guide.html)
- [Schemas Reference](https://docs.vespa.ai/en/basics/schemas.html)、[YQL Query Language](https://docs.vespa.ai/en/query-language.html) & [Phased Ranking](https://docs.vespa.ai/en/phased-ranking.html)
