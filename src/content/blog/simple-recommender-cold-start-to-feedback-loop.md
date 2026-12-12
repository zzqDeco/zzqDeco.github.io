---
title: "简单推荐算法实施指南：从冷启动弱监督到真实反馈闭环"
description: "系统梳理推荐系统在缺少样本时如何通过内容先验、规则蒸馏、受控探索、曝光日志和双塔召回逐步建立稳定训练闭环"
pubDate: "2026-06-26T15:20:05+08:00"
updatedDate: "2026-06-26T15:20:05+08:00"
tags:
  - "Deep Reading"
  - "Recommendation System"
  - "Cold Start"
  - "Two-Tower"
  - "ANN"
  - "Machine Learning"
  - "Engineering"
draft: false
---

从零搭建推荐系统时，常见弯路是把冷启动当成单纯的模型选型问题。团队在第一周就照搬大厂的双塔或序列注意力网络，却忽略了线上没有曝光日志、历史流量带着旧规则偏差，以及特征表存在时间穿越。

推荐系统与普通监督学习最大的差别在于观测机制：用户只能对系统展示过的物品产生反馈。在缺少真实偏好样本的启动期，核心任务不是堆复杂网络，而是先跑通一条从受控曝光到行为回流、时间点样本快照、模型训练和向量索引的可追溯数据闭环。

本文以电商商品 SKU 为例，梳理一套可落地的工程实施路径，同样适用于内容流、视频、课程或资产推荐。整套方案用单池双塔召回与声明式策略层分离职责，在零样本期借助内容对比与规则蒸馏初始化向量空间，上线后以小比例受控探索把未观测候选变成可学习样本，最终平滑交由真实用户反馈主导训练。

## 单池双塔架构与五层职责解耦

正如 Schnabel 等人在 *Recommendations as Treatments* 中指出的，推荐日志由既有策略筛选产生，天生带有选择偏差与曝光偏差。启动期最容易让系统跑偏的四个缺口都落在数据与机制层面：

| 常见缺口 | 线上表现 | 工程后果 |
| --- | --- | --- |
| 曝光日志缺失 | 只记接口返回或只记点击，不知用户真实看见了什么 | 无法构造曝光未点击负样本，训练与归因缺少分母 |
| 负样本语义混淆 | 把全库未点击商品统统当成用户不喜欢 | 未观测项被当成负反馈，新品和长尾被系统压死 |
| 策略版本断层 | 样本未记录模型、索引与排序策略版本 | 无法区分指标波动来自用户变化还是策略改动 |
| 探索机制缺位 | 线上只推旧规则认定的高分头部商品 | 新品拿不到曝光，闭环锁死在历史局部分布里 |

架构上推荐从链路最短的**商品单池向量召回**起步：以 SKU 作为唯一召回实体，只维护一个商品向量库。类目、品牌、标签、价格、库存以及文本图像表征都作为特征汇入 Item Tower，不在召回前拆多子库路由。在线请求与离线索引两条链路如下：

```text
在线请求链路：
用户请求 -> 读取画像、近期行为与上下文 -> 组装 UserFeatureV1
  -> UserTower 生成 user_emb -> 商品向量库 ANN TopN
  -> 读取 ItemFeatureV1 -> 硬过滤并合并规则/热门/画像候选
  -> RankPolicyV1 统一排序 -> 返回 TopK -> 落盘 ExposureLogV1

离线索引链路：
商品库 -> ItemFeatureV1 快照与质量校验 -> ItemTower 离线推理
  -> ItemEmbeddingV1 -> 构建 ANN Index -> 生成 ANNIndexManifestV1
```

默认双塔输出 128 维向量，用户 $u$ 与商品 $i$ 的匹配分通过点积计算。两塔输出都做 $L_2$ 归一化后，点积与余弦相似度在排序上完全等价：

$$
\operatorname{score}(u,i)=u_{\text{emb}}^{\top}i_{\text{emb}}, \qquad
\cos(u,i)=\frac{u_{\text{emb}}^{\top}i_{\text{emb}}}{\|u_{\text{emb}}\|_2\|i_{\text{emb}}\|_2}.
$$

单池方案的好处在于演进平稳。第一版甚至可以先用确定性特征投影或内容向量写入向量库打通检索链路，再无缝换成双塔导出的向量；ANN 只作为一路候选来源，初期质量不稳时仍有规则、热门和画像通道托底。

早期系统变乱的另一个常见原因，是把库存过滤、同款去重、曝光疲劳惩罚和运营加权全塞进召回模型里。表征学习与业务规则混在一起，微调一次规则就得重训模型。从第一天起就把系统拆成五个正交层，边界会干净得多：

| 系统层次 | 核心职责 | 严禁越界 |
| --- | --- | --- |
| Candidate Source 候选源层 | 通过 ANN、热门、画像、规则等多路通道产出候选 | 不直接决定最终展示位次 |
| Guardrail 安全护栏层 | 执行下架、删除、零库存、黑名单、举报等硬过滤 | 不用模型分数覆盖硬规则 |
| Rank Policy 排序策略层 | 融合多路分数，施加已曝光、已购与同 SPU 去重惩罚 | 不把动态运营逻辑写死进权重 |
| Logging 日志采集层 | 记录真实曝光、交互行为、策略版本与探索标记 | 不只记 HTTP 响应而丢失展示上下文 |
| Training 离线训练层 | 基于日志和历史快照生成样本、训练并导出 Manifest | 不直接查线上可变库去拼历史样本 |

各层之间通过 `Candidate`、`RankedItem` 和 `Exposure` 三个中间结构交接，完整保留 `request_id`、候选来源、分项得分以及模型、索引、策略三类版本号。第一版最小可行系统只需先站稳几条底线：稳定返回 `100%` 在售合法的 TopK 商品、任意展示和点击能通过 `request_id + item_id` 精确回连、离线能产出无穿越样本，且 ANN 支持 Shadow 接入与一键降级开关。

## 冷启动拆解与监督信号分层

工程落地时，冷启动需要拆成三类独立问题处理。

**系统冷启动**指业务刚上线，既没有曝光日志也没有点击、加购、成交或点踩反馈。此时不存在真实偏好监督，第一优先级是落齐商品特征快照、基线排序、曝光日志、版本化策略和受控探索，让初版模型先做到类目合理、价格带匹配且新品可召回。

**用户冷启动**针对新注册用户和匿名访客。User Tower 不能依赖 `user_id` 记忆表征，而要依赖当前场景、设备、地域时间、新手引导偏好、默认分群，以及会话内的实时点击、停留和隐藏行为，在热门与高质候选保护下实现会话内快速适配。

**商品冷启动**针对缺乏后验 CTR、CVR 和销量的新上架商品。Item Tower 必须摆脱对 `sku_id` 和历史热度的依赖，靠三级类目、品牌、结构化属性、标题文本向量、主图向量、价格与同 SPU 关系生成初始内容向量，再靠线上探索配额拿到第一批真实曝光。

### 信号可信度分层

Hu、Koren 与 Volinsky 在隐式反馈协同过滤研究中指出，隐式行为应拆成偏好方向与置信度权重。按来源可信度，推荐系统可用的数据可排成 L0 到 L7 八层：

| 层级 | 信号来源 | 可信度 | 主要工程用途 |
| --- | --- | --- | --- |
| L0 | 上下架、删除、库存、价格、类目、品牌、结构化属性 | 高 | Guardrail 硬过滤、Item Tower 基础特征 |
| L1 | 带曝光上下文的 `purchase`、`cart`、`like`、`favorite`、`hide`、`dislike`、`report` | 高 | 核心正负标签、实时负向过滤与重罚 |
| L2 | 带曝光上下文的 `click`、`long_dwell`、`detail_view` | 中高 | 主力训练正样本、时长加权目标 |
| L3 | 归因窗口结束后确认的曝光未点击、曝光无动作 | 中低 | 低权重弱负样本 `exposed_no_action` |
| L4 | 历史热度、销量、统计 CTR/CVR、运营加权 | 中低 | 排序策略先验项、异常降级备选 |
| L5 | 同 SPU、同系列、高属性重合、文本图像近邻 | 中 | Item Tower 内容对比预训练 |
| L6 | 由商品属性逆向合成的伪用户画像 | 低 | 零样本期双塔向量空间对齐 |
| L7 | 既有规则系统的排序列表与规则分 | 低至中 | 规则蒸馏预热、多规则压缩 |

使用这张表有三条硬边界：L0 是客观事实，不代表用户喜欢，只用于过滤和内容编码；L1 到 L3 必须绑定曝光上下文，脱离展示位次和策略版本的孤立交互会污染归因；L6 与 L7 只是零样本期的临时脚手架，不能长期替代真实反馈。

### 负样本边界与权重设置

样本工程里破坏性最大的误区，是把“未点击”直接当成“不喜欢”。正确判定必须以是否真实曝光作为分界线：

```text
用户是否真实看到过 item_x？
  ├── 否 -> Unknown（未观测项，仅可作低权采样分母，不是真实负反馈）
  └── 是 -> 归因等待窗口内是否产生交互？
        ├── 正向交互（click / like / cart / purchase） -> Positive
        ├── 显式负向（hide / dislike / report）        -> Explicit Negative
        └── 窗口结束仍无动作                            -> Weak Negative
```

训练中常用的三类负样本分工不同。全库随机负例与批内负例用作对比学习分母，防止向量坍缩并拉开沙发与灯具这类粗粒度距离；由于其中绝大多数是未观测项，必须压低权重，且剔除同 SPU、用户交互过或高重合的潜在正例。同类目难负例用来细化材质、风格等局部边界，但同类替代品存在假阴性风险，权重只能给到低至中等。

最贴近线上分布的负样本是 `exposed_no_action`，但只有在满足五项前提时才成立：进入真实可见视口、记录完整曝光上下文、归因等待窗口已结束、窗口内无正负向动作，且做过去重排除高频刷屏噪声。因为用户没点可能只是位次靠后或临时分心，它的权重必须明显低于正向点击和显式点踩：

| 行为或负样本类型 | 参考权重 | 语义定位 |
| --- | ---: | --- |
| `purchase` | `5.0` | 高置信度成交正反馈 |
| `cart` | `4.0` | 强购买意图正反馈 |
| `like / favorite` | `3.0` | 明确偏好正反馈 |
| `long_dwell` | `1.5` | 深度浏览正反馈 |
| `click` | `1.0` | 基础正向注意力 |
| `exposed_no_action` | `0.1 ~ 0.3` | 完整窗口确认的弱负反馈 |
| `hide / dislike / report` | `4.0 ~ 5.0` | 显式强负反馈或合规信号 |

随着样本积累，负样本主力也会从零样本期的商品对比与互斥属性难负例，逐步过渡到曝光未点击、显式点踩以及上一版召回未点击候选。

## 双塔特征设计与冷启动弱监督

### 商品塔与内容对比预训练

冷启动阶段商品侧元数据最齐全，适合先搭稳 Item Tower。标准商品特征契约 `ItemFeatureV1` 定义如下：

```json
{
  "schema_version": "item_feature_v1",
  "item_id": "sku:123",
  "sku_id": 123,
  "spu_id": 1001,
  "category_l1": "furniture",
  "category_l2": "sofa",
  "category_l3": "single_sofa",
  "brand_id": "brand_88",
  "shop_id": "shop_1024",
  "tag_ids": ["nordic", "living_room", "fabric"],
  "attr_value_ids": ["style=nordic", "room=living_room", "material=fabric", "color=white"],
  "price": 599,
  "discount_rate": 0.82,
  "stock_status": "in_stock",
  "publish_age_hours": 72,
  "title_embedding": [0.01, -0.02],
  "image_embedding": [0.03, 0.04],
  "ctr_7d": 0.0,
  "ctr_7d_missing": true,
  "sales_7d": 0,
  "sales_7d_missing": true
}
```

这里有两处直接决定商品冷启动效果的设计。一是把跨品类差异极大的结构化属性统一拍平为 `key=value` 词元，例如 `style=nordic`、`material=fabric`，让全库共享一套 `EmbeddingBag` 编码器，避免稀疏宽表膨胀。二是**把后验统计值与布尔缺失指示器成对输入**。新品因零曝光呈现的 `ctr_7d = 0.0, ctr_7d_missing = true`，与老品曝光上万次无人点击的 `ctr_7d = 0.0, ctr_7d_missing = false` 语义截然相反，拆分两个通道才能防止网络把新品错当差品。

零用户反馈阶段，可以用 L5 商品语义近邻对 Item Tower 做对比预训练。正样本对取自同一 SKU 随机掩码部分标签、属性或文本图像特征生成的两个视图，以及同 SPU 或高重合同类目商品；负样本取自不同一级类目或互斥风格的商品。预训练能先撑开内容向量空间，并增强模型对缺失字段的抗干扰能力。

训练和导出向量前，上游商品快照必须先过质量门禁。核心检查项包括主键唯一性、禁止 `offline / deleted` 商品混入训练正样本、类目树与多模态向量覆盖率、价格异常值拦截，以及新品的 `ctr_7d_missing` 标记。每次导出 `ItemEmbeddingV1` 后，再自动抽一批种子商品和冷启动新品打印 TopK 近邻；若沙发近邻混进灯具，直接在离线阶段拦截。

### 用户塔与实时兴趣池化

用户侧冷热分布极不均匀，首版 User Tower 应弱化 `user_id` 独立向量，把重点放在上下文、长期偏好和短期正负行为序列上：

```json
{
  "schema_version": "user_feature_v1",
  "user_id": "u_456",
  "segment_id": "new_user_default",
  "context": { "scene": "home_feed", "device": "ios", "hour_bucket": 21, "weekday": 5, "city_id": "330100" },
  "long_term": { "category_ids": ["sofa", "chair"], "tag_ids": ["nordic", "living_room"], "price_bucket": "500_800" },
  "short_term": {
    "positive_items": [{ "item_id": "sku:123", "action": "click", "dwell_seconds": 20, "delta_hours": 1.5 }],
    "negative_items": [{ "item_id": "sku:789", "action": "hide", "delta_hours": 2.0 }]
  },
  "dense_stats": { "active_days_30d": 3, "avg_click_price_30d": 580, "user_ctr_7d": 0.08 }
}
```

短期序列在第一版用**时间衰减加权池化**即可平衡表达力与延迟。每个交互词元的权重由行为类型权重 $a_{\text{type}(i)}$ 与距当前的时间间隔 $\Delta t_i$ 决定，再分别对近期正向集合 $\mathcal{P}_u$ 与显式负向集合 $\mathcal{N}_u$ 聚合：

$$
w_i=a_{\text{type}(i)}\exp(-\Delta t_i/\tau),
\qquad
p_u=\frac{\sum_{i \in \mathcal{P}_u} w_i e_i}{\sum_{i \in \mathcal{P}_u} w_i+\epsilon},
\quad
n_u=\frac{\sum_{i \in \mathcal{N}_u} w_i e_i}{\sum_{i \in \mathcal{N}_u} w_i+\epsilon}.
$$

融合正负兴趣时不要手工相减，而是把 $p_u$、$n_u$ 与长期画像和上下文拼接后送入 MLP 学习非线性交互。首版双塔结构保持简洁：

```text
ItemTower:
  item_id_emb (feature dropout) + category/brand/price_bucket_emb
  + tag_embedding_bag + attr_embedding_bag + dense_item_mlp
  + title_text_proj + image_proj -> concat -> fusion_mlp -> L2Norm -> R128

UserTower:
  user_id_emb (cold user default) + segment_emb + context_emb
  + long_term_profile_bag + pos/neg_behavior_pooling + dense_user_mlp
  -> concat -> fusion_mlp -> L2Norm -> R128
```

参考 DropoutNet 的做法，训练时对 `item_id_emb` 和 `user_id_emb` 施加高比例 Feature Dropout，并为冷启动实体预留默认表征。所有连续特征如 `price`、`sales_7d`、`publish_age_hours` 统一做 `log1p` 压缩、极值截断和缺失解耦。针对高频活跃用户，可在特征存储中增量维护 `user_pos_interest_vec` 和 `user_neg_interest_vec`，新行为到来时按指数衰减原地刷新，省去在线回放长序列的开销：

$$
p_u^{\text{new}}=\lambda p_u^{\text{old}}+a_{\text{type}} i_{\text{emb}},
\qquad
n_u^{\text{new}}=\lambda n_u^{\text{old}}+b_{\text{type}} i_{\text{emb}}.
$$

### 伪用户对齐与规则蒸馏

只预训练 Item Tower 时，User Tower 仍是随机参数，两塔向量并不在同一坐标系下。零样本期可联合使用两类弱监督完成跨塔对齐。

第一种是**伪用户属性匹配**。从商品的结构化属性（如 `sofa`、`nordic`、`living_room`、`fabric`、`500_800`）逆向拼出对应的虚拟 `UserFeatureV1`，以“伪用户画像 → 匹配 SKU”构造配对样本，教会双塔把相同属性描述的用户向量和商品向量拉近。这类样本只反映字面字段兼容，不代表真实点击偏好，必须标明来源并压低权重（如 `confidence_weight = 0.2`），防止推荐退化成硬属性过滤。

第二种是**规则系统蒸馏**。如果业务已有融合热门、类目、标签、价格和去重惩罚的存量规则排序器，可将其作为 Teacher。设 Teacher 与 Student 对候选 $i$ 的分数分别为 $s_i^{\text{teacher}}$ 和 $s_i^{\text{student}}$，在温度 $T$ 下最小化列表级 KL 散度：

$$
p_i^{\text{teacher}}=\frac{\exp(s_i^{\text{teacher}}/T)}{\sum_j \exp(s_j^{\text{teacher}}/T)},
\quad
p_i^{\text{student}}=\frac{\exp(s_i^{\text{student}}/T)}{\sum_j \exp(s_j^{\text{student}}/T)},
\quad
\mathcal{L}_{\text{distill}}=\mathrm{KL}(p^{\text{teacher}}\|p^{\text{student}}).
$$

规则系统本身偏爱头部爆款、覆盖面窄，蒸馏时要调大温度 $T$ 让中腰部差异也能回传梯度，且绝不能只采 Teacher TopK，而应按六个分桶构造蒸馏候选集：

| 蒸馏候选分桶 | 采样作用 |
| --- | --- |
| `top bucket` | 吸收 Teacher 明确判定的头部高相关候选 |
| `middle bucket` | 学习中腰部排序的相对梯度 |
| `near-boundary bucket` | 强化入选边界附近的区分力 |
| `low bucket` | 推开明显不匹配的候选 |
| `new item bucket` | 强制纳入新品，避免蒸馏期新品失声 |
| `long-tail bucket` | 纳入长尾商品，防止复刻成纯热门榜 |

一旦曝光回连稳定、各主场景积累足够真实正负样本、`ann_score` 分桶与真实转化呈单调正相关，且线上 A/B 不劣于规则基线又未拉高负反馈，就必须按计划削减直至撤掉规则蒸馏权重。

## 曝光日志与防穿越样本管线

训练闭环的根基是版本化的曝光日志与交互日志。上线第一天就要同时落盘 `ExposureLogV1` 与 `InteractionEventV1`，并通过 `request_id + user_id + item_id` 关联：

```json
{
  "schema_version": "exposure_log_v1",
  "request_id": "req_001",
  "user_id": "u_456",
  "item_id": "sku:123",
  "scene": "home_feed",
  "rank": 7,
  "position": "feed_slot_7",
  "candidate_sources": ["ann_two_tower", "hot_recall"],
  "scores": { "ann_score": 0.73, "profile_tag_score": 0.41, "hot_score": 0.63, "final_score": 0.58 },
  "model_version": "two_tower_v1",
  "ann_index_version": "ann_index_20260626_001",
  "rank_policy_version": "rank_policy_v1",
  "is_exploration": false,
  "exposed_at_ms": 1760000000000
}
```

```json
{
  "schema_version": "interaction_event_v1",
  "event_id": "evt_001",
  "request_id": "req_001",
  "user_id": "u_456",
  "item_id": "sku:123",
  "event_type": "click",
  "event_at_ms": 1760000002000,
  "dwell_ms": 18000
}
```

离线拼装训练样本时，绝不能直接读用户当前的最新画像表——那会把曝光之后才发生的点击偏好泄漏回输入特征，造出虚假的离线高分。特征必须严格回滚至曝光时刻 $t$ 之前，并按不同行为的延迟特性设定归因窗口：

```text
归因成熟窗口约定：
  click: 30 分钟 ~ 小时级   | long_dwell: 分钟级
  favorite / cart: 24 小时  | purchase: 7 天
  exposed_no_action: 至少 12 ~ 24 小时后才允许判为弱负样本

Point-in-Time 样本拼装逻辑：
for each exposure e at time t:
  user_snapshot = 仅聚合时间严格小于 t 的用户历史行为与画像快照
  item_snapshot = 时刻 t 生效的 ItemFeatureSnapshot 版本
  events        = 按 (request_id, user_id, item_id) 关联窗口内交互
  if events 含正向行为 -> 产出 Positive，记录细粒度 source（real_click / real_cart / real_purchase）
  elif events 含 hide/dislike/report -> 产出 Explicit Negative
  elif 当前时间 >= t + no_action_window -> 产出 Weak Negative (exposed_no_action, weight=0.1~0.3)
```

拼装出的 `TrainingExampleV1` 需要完整保留来源与上下文。样本中应包含 `source` 细粒度来源标记、`user_snapshot_at_t`、`positive_item` 与 `item_feature_snapshot_id`、`negative_items` 以及 `exposure_context`，切忌把弱监督与真实反馈压扁成无区别的二元标签。

为了让每次训练和线上索引都能复现并倒查事故，特征快照、训练数据集和向量索引三类工件都要生成独立的版本化 Manifest：

| Manifest 契约 | 关键追溯字段 | 解决的工程问题 |
| --- | --- | --- |
| `ItemFeatureSnapshotManifestV1` | `snapshot_id`、`row_count`、`path`、`created_at_ms` | 锁定某一时刻的商品静态特征与质量报告 |
| `TrainingDatasetManifestV1` | `dataset_id`、关联的 user/item `snapshot_id`、正负例数、时间起止 | 锁定训练窗口与延迟标签成熟范围 |
| `ANNIndexManifestV1` | `index_id`、`model_version`、`item_feature_snapshot_id`、`vector_dim`、`metric`、`item_count` | 核验索引条目数与双塔空间版本一致 |

## 在线检索、策略融合与受控探索

向量检索引擎在第一版优先选部署直接、支持元数据过滤的方案：

| 向量库方案 | 首版适配度 | 选型考量 |
| --- | --- | --- |
| Qdrant | 高 | 部署和 API 直接，Payload 属性过滤顺手，适合快速跑通线上 ANN |
| Milvus | 中 | 适合超大规模分布式检索，冷启动首版运维偏重 |
| FAISS / HNSWLib | 中 | 适合离线评测或进程内嵌，作独立在线服务需自建热更新与过滤 |
| pgvector | 中 | 适合商品量不大且深度绑定 PostgreSQL 的团队 |
| OpenSearch / ES Vector | 中 | 可复用现有搜索集群，需单独压测高并发向量检索延迟 |

### 策略层融合与渐进放量

多路候选汇入策略层后，由可热更新的声明式配置 `RankPolicyV1` 统一执行硬过滤、线性融合与去重惩罚：

```json
{
  "schema_version": "rank_policy_v1",
  "policy_id": "default_rank_policy_v1",
  "weights": { "ann_score": 0.20, "profile_tag_score": 0.35, "hot_score": 0.25, "business_score": 0.10, "rule_score": 0.10 },
  "penalties": { "seen": -0.35, "purchased": -0.50, "same_spu_duplicate": -0.20, "recent_hide": -1.00 },
  "hard_filters": { "filter_deleted": true, "filter_offline": true, "filter_unsellable": true, "filter_blocked": true, "filter_reported": true },
  "limits": { "ann_top_n": 500, "response_top_k": 20, "max_same_spu": 1 }
}
```

合法候选的最终排序得分按线性组合减去惩罚项 $p$ 计算：

$$
s_{\text{final}}
=
\alpha s_{\text{ann}}
+\beta s_{\text{profile}}
+\gamma s_{\text{hot}}
+\delta s_{\text{business}}
+\eta s_{\text{rule}}
-p.
$$

新模型上线坚持三步渐进放量：

- **Shadow 模式**：实时跑 ANN TopN 并落影子日志，核验合法率、延迟和与规则候选的重合度，不改前端展示。
- **低权重接入**：将 $\alpha$ 设为 `0.10 ~ 0.20`，仍由规则、画像与热门主导排序，并配齐超时自动降级。
- **受控提权**：待分桶数据确认 `ann_score` 与真实转化单调正相关且负反馈未抬升，再逐步将 $\alpha$ 提到 `0.35 ~ 0.50` 以上，全程保留一键熔断开关。

### 受控引导探索

如果线上始终只按当前高分排序，新上架商品和边界候选永远拿不到曝光。服务层应在 `90% ~ 95%` 坑位做常规利用的同时，固定划出 `5% ~ 10%` 预算做**受控引导探索**。

探索候选必须先通过全部 `hard_filters`，从四类池子里抽取：内容相关但低曝光的新品、ANN Rank `100 ~ 300` 的中腰部边界商品、同类目跨风格商品，以及双塔高分但旧规则低分的分歧候选。展示位上保住 Top 3 核心位稳健，只在 Rank `4 ~ 20` 穿插探索。同时在曝光日志里记下 `is_exploration`、`exploration_policy_id`、`logging_policy_id`，以及探索前后的位次变化 `rank_before_exploration` 和 `rank_after_exploration`，方便后续评估与纠偏。

## 混合损失与四阶段演进路线

双塔核心训练目标采用批内对比学习。设批次大小为 $B$，用户向量矩阵 $U = [u_1, \dots, u_B]^\top$，正样本商品向量矩阵 $V = [v_1, \dots, v_B]^\top$，经温度 $\tau$ 缩放后的批内交叉熵损失为：

$$
\mathcal{L}_{\text{inbatch}}
=
-\frac{1}{B}
\sum_{b=1}^{B}
\log
\frac{\exp(u_b^\top v_b/\tau)}
{\sum_{j=1}^{B}\exp(u_b^\top v_j/\tau)}.
$$

为平稳跨越冷启动，总损失由真实正反馈、曝光未动及难负例、伪用户对齐、规则蒸馏与商品内容对比五项动态加权组成：

$$
\mathcal{L}
=
w_{\text{real}}\mathcal{L}_{\text{real}}
+w_{\text{noact}}\mathcal{L}_{\text{exposed\_no\_action}}
+w_{\text{syn}}\mathcal{L}_{\text{synthetic}}
+w_{\text{distill}}\mathcal{L}_{\text{distill}}
+w_{\text{item}}\mathcal{L}_{\text{item}}.
$$

五项权重与在线 ANN 策略按数据成熟度分四个阶段退火切换：

| 演进阶段 | `w_real` | `w_noact (+hard)` | `w_syn` | `w_distill` | `w_item` | 在线策略与阶段目标 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 零样本启动期 | `0.00` | `0.00` | `0.35` | `0.35` | `0.30` | Shadow 或 $\alpha \le 0.10$，跑通日志与空间初始化（无规则时取 `0.60 syn + 0.40 item`） |
| 少量样本破冰期 | `0.20` | `0.10` | `0.25` | `0.25` | `0.20` | 低权召回 `0.10~0.20` + `5%` 探索，引入真实反馈与弱负例 |
| 规模化可训练期 | `0.50` | `0.30` | `0.05` | `0.05` | `0.10` | 提权至 `0.25~0.40` + `5%~10%` 探索，真实反馈与难负例主导（`0.20 noact + 0.10 hard`） |
| 稳定自演进闭环 | `0.70+` | `0.15~0.25` | `0.00~0.05` | `0.00~0.05` | `0.05~0.10` | 主力个性化召回，弱监督退出主训练，进入常态重训与 A/B |

### 零样本启动与日志就位

前三周把全部精力放在基线、日志和离线工件上。第一周先落地接口契约、基线排序、`RankPolicyV1` 以及 `ExposureLogV1 / InteractionEventV1` 埋点，确认任意点击能回连曝光且不可售商品零泄漏。第二周落齐 `ItemFeatureV1` 快照管线与自动化质量门禁。第三周先用确定性内容向量或零样本弱监督双塔导出 `ItemEmbeddingV1`、构建 `ANNIndexManifestV1` 并开启 ANN Shadow，验证检索延迟、`100%` 候选合法率以及人工近邻语义。

### 样本破冰与规模化闭环

第四到第五周进入破冰期：先上线防穿越的 `TrainingExampleV1` 样本管线并审计归因窗口，再用阶段 1 混合权重训出首版带真实反馈的双塔，以 `ann_score = 0.10 ~ 0.20` 与 `5%` 探索小流量灰度。准出条件是曝光与交互回连率达标、显式点踩能实时触发重罚或过滤，且灰度期负反馈率没有抬升。

第六周起，主场景的正负反馈达到稳定规模，引入同类目和跨通道难负例，把真实正负反馈总权重提到 `0.80`，线上逐步上调 `ann_score` 权重至 `0.25 ~ 0.40`。确认 `ann_score` 分桶与真实转化严格单调正相关、A/B 转化不劣于基线、新品与长尾覆盖提升后，便可撤掉弱监督主权重进入常态闭环。

每次发版前只抓核心硬门禁：训练数据与特征快照 Manifest 齐全且无时间穿越、导出向量覆盖率与 ANN 索引条目数完全一致、下架不可售泄漏率为 `0`、人工近邻与 Shadow 指标无异常，且上一版模型、索引与策略热备可秒级回滚。

## 持续训练、成对发布与线上排障

闭环跑通后，系统更新不再是单点发版，而是五个不同频率的层次协同运转：

| 更新层次 | 更新对象 | 常见频率 | 主要风险 |
| --- | --- | --- | --- |
| 特征快照更新 | `ItemFeatureV1`、统计特征、用户画像 | 小时级到天级 | 快照时间戳与训练样本窗口错位 |
| ANN Index 更新 | `ItemEmbeddingV1`、向量索引、过滤字段 | 天级或更高 | 在线 User Tower 与索引向量空间失配 |
| 全量重训 | 双塔召回与排序模型 | 天级、周级 | 历史曝光偏置累积、窗口漂移 |
| 热启动续训 | 基于上一版检查点继续微调 | 小时级到天级 | 继承旧偏置、遗忘长尾分布 |
| 近线更新 | 用户短期兴趣状态向量、局部热点 | 秒级到小时级 | 反馈回路放大，风控复杂度上升 |

### 重训策略与原子成对发布

全量重训可按时间、新增样本量或分桶单调性下滑触发。如果日常采用热启动续训来省算力并保持向量方位平滑，绝不能只喂最近一天的新样本，否则模型会顺着旧偏置越走越窄。稳妥的做法是把近期数据、历史回放和固定锚点按比例混排，并绑定包含新用户、新品、长尾和分歧样本的固定离线评估集：

```text
热启动续训样本配比参考：
  0.55 * recent_real_feedback    （最近 1~7 天真实正反馈）
  0.25 * replay_real_feedback    （过去 30~90 天历史回放，防止遗忘）
  0.10 * recent_exposed_no_action（近期窗口确认的弱负例）
  0.05 * item_contrastive_reg    （内容对比正则，稳住新品表征）
  0.05 * anchor_set              （固定审计回归集，锚定向量坐标系）
```

**双塔发布最容易出线上事故的地方在于空间失配**。在线 User Tower 算出的用户向量，必须和 ANN 索引里预存的商品向量来自完全相同的几何空间，单独升任何一方都会导致内积分数失效。线上必须通过统一清单 `CandidateModelReleaseV1` 把双塔权重、特征快照、导出向量、ANN 索引与允许搭配的策略版本捆成原子发布单元：

```json
{
  "schema_version": "candidate_model_release_v1",
  "release_id": "candidate_model_2026_06_26_001",
  "model_version": "two_tower_v17",
  "embedding_space_version": "emb_space_v17",
  "user_tower_artifact": "s3://model/two_tower_v17/user_tower",
  "item_tower_artifact": "s3://model/two_tower_v17/item_tower",
  "item_feature_snapshot_id": "item_feature_snapshot_2026_06_26",
  "training_dataset_id": "trainset_2026_06_01_2026_06_25",
  "item_embedding_export_id": "item_emb_2026_06_26_v17",
  "ann_index_version": "qdrant_index_2026_06_26_v17",
  "rank_policy_versions_allowed": ["rank_policy_v11", "rank_policy_v12"],
  "status": "shadow"
}
```

每次发布严格按原子顺序推进：训练双塔 → 导出全量商品向量 → 构建离线新索引 → 加载新 User Tower 指向新索引跑 Shadow 校验 → 按 `release_id` 灰度并跑 A/B → 全量放开，同时热备上一版全套实例以便秒级回滚。

为防止闭环自我强化、越推越窄，持续训练需常驻防污染约束。日常需保留 `5% ~ 10%` 引导探索，监控各 `logging_policy_id` 样本占比，并对头部爆款与超高频用户降采样限幅；同时保留内容对比正则保护长尾表征，用多维分桶与多样性护栏替代单一离线回放分。

借鉴 Google TFX、Pinterest 向量召回和 Netflix RecSysOps 的实践次序，绝大多数团队按 `批式重训 -> 热启动加回放 -> 近线短期兴趣刷新 -> 原子成对发布 -> 灰度与秒级回滚` 的节奏推进即可。等数据与风控成熟后，再评估是否需要像 ByteDance Monolith 或 Meta QuickUpdate 那样引入实时流式训练与高频增量参数更新。

### 监控边界与异常排查

生产环境的日常看护收敛到四类核心监控指标：

| 监控层次 | 核心指标 | 关注目的 |
| --- | --- | --- |
| 数据闭环 | `exposure_log_write_success_rate`、`exposure_interaction_join_rate`、`request_id_missing_rate`、`model_version_coverage` | 守住训练样本与归因底线 |
| 召回质量 | `ann_candidate_valid_rate`、`offline_leakage_rate`、`new_item_coverage@K`、`long_tail_coverage@K`、`duplicate_spu_rate` | 核查合法性、新品覆盖与刷屏率 |
| 用户反馈 | `CTR`、`long_dwell_rate`、`cart / purchase_rate`、`hide / dislike / report_rate`、`bounce_rate` | 协同观测正向转化与负向护栏 |
| 迁移校准 | `real_feedback_sample_count`、`per_scene_sample_coverage`、`ann_score_bucket_ctr`、`teacher_student_agreement` | 决定何时提权与退出弱监督 |

离线指标都有明确的解释边界：近邻抽检只看内容语义是否合理，Teacher Agreement 只看拟合旧规则有多像，Replay Hit Rate 测不出未曾曝光的新品是否更好，分数分桶也不能自动消除旧策略的选择偏差。指标之外，应定期抽取四类样本做人工 Case Review——ANN 高分但规则低分、规则高分但 ANN 低分、ANN 召回的新上架商品、以及触发用户点踩举报的曝光——连同画像、分项分数和策略版本一起复盘。

线上出现异常时，按“先查过滤与日志、再查版本与策略、最后查模型”的顺序定位：

| 线上异常症状 | 优先排查模块 | 高频根因 |
| --- | --- | --- |
| 推荐结果大量为空 | `hard_filters`、候选池规模、ANN 超时率 | 过滤过严、向量库异常、多路通道未配降级 |
| 下架商品出现在前端 | Guardrail、商品特征快照时效 | 快照延迟、过滤字段缺失、返回前未二次校验状态 |
| 满屏都是热门商品 | `RankPolicyV1`、蒸馏采样、ID 特征 | `hot_score` 权重过高、只蒸馏了 TopK、过度记忆 ID |
| 新商品完全无曝光 | Item Tower 特征、缺失指示器、探索策略 | 新品缺标签或文本向量、漏加 `ctr_7d_missing`、无探索配额 |
| `hide / dislike` 率上升 | ANN 高分 Case、实时负反馈链路 | 字面相关但意图错配、点踩未及时进入过滤与重罚 |
| `ann_score` 分桶不单调 | 模型与索引版本、样本与 Loss 权重 | User Tower 与索引版本错配、弱监督过重、假阴性过多 |
| A/B 指标剧烈波动 | 样本量、场景分桶、探索位配置 | 流量不足、多场景混算、探索候选挤进了 Top 3 |
| 离线指标好但线上溃败 | 样本时间戳边界、离线负采样 | `user_snapshot_at_t` 混入曝光后行为，出现数据穿越 |

只要出现曝光日志写入失败、回连率骤降、`request_id` 大面积缺失、索引条目与导出向量不符、下架商品泄漏或负反馈激增且定位不到来源，就应立刻熔断放量并暂停模型迭代，修好数据闭环再恢复实验。

冷启动推荐系统的推进顺序，是先立因果与契约，再谈模型复杂度。单池双塔与声明式策略把表征和规则拆清，防穿越快照与成对发布把训练和线上锁齐，弱监督与受控探索则负责把系统从零样本平稳渡到真实反馈闭环。

## 参考资料

- [Yifan Hu, Yehuda Koren, Chris Volinsky. Collaborative Filtering for Implicit Feedback Datasets. ICDM 2008.](https://yifanhu.net/PUB/cf.pdf) —— 提出将隐式行为拆解为偏好方向与置信度权重。
- [Steffen Rendle et al. BPR: Bayesian Personalized Ranking from Implicit Feedback. UAI 2009.](https://arxiv.org/abs/1205.2618) —— 隐式反馈相对排序优化的经典基线。
- [Tobias Schnabel et al. Recommendations as Treatments: Debiasing Learning and Evaluation. ICML 2016.](https://proceedings.mlr.press/v48/schnabel16.html) —— 从因果推断视角剖析推荐日志的选择偏差。
- [Paul Covington, Jay Adams, Emre Sargin. Deep Neural Networks for YouTube Recommendations. RecSys 2016.](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/) —— 双阶段候选生成与精排漏斗的代表性论文。
- [Denis Baylor et al. Continuous Training for Production ML in the TensorFlow Extended TFX Platform. USENIX OpML 2019.](https://www.usenix.org/conference/opml19/presentation/baylor) —— 生产级持续训练、数据校验与发布门禁体系。
- [Google Cloud. MLOps: Continuous delivery and automation pipelines in machine learning.](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) —— 机器学习流水线自动化与灰度回滚实践。
- [Martin Zinkevich. Rules of Machine Learning: Best Practices for ML Engineering.](https://developers.google.com/machine-learning/guides/rules-of-ml) —— 强调先建可观测基线与数据管线再提升模型复杂度。
- [Pinterest Engineering. Establishing a Large-Scale Learned Retrieval System at Pinterest.](https://medium.com/pinterest-engineering/establishing-a-large-scale-learned-retrieval-system-at-pinterest-eb0eaf7b92c5) —— 双塔向量召回、自动重训与索引成对同步的工业落地。
- [Jian Zhu et al. Monolith: Real Time Recommendation System With Collisionless Embedding Table. arXiv 2022.](https://arxiv.org/abs/2209.07663) —— 大规模实时流式推荐训练系统参考。
- [Dan Matam et al. QuickUpdate: Fast and Efficient Model Updates for Online Recommender Systems. NSDI 2024.](https://www.usenix.org/conference/nsdi24/presentation/matam) —— 完整发布周期之间高频增量更新关键参数子集。
- [Mohammad Saberian, Justin Basilico. RecSysOps: Best Practices for Operating a Large-Scale Recommender System. RecSys 2021.](https://doi.org/10.1145/3460231.3474620) —— Netflix 推荐系统监控、巡检与故障修复运维闭环。
- [Eugene Yan. A Practical Guide to Maintaining Machine Learning Systems in Production.](https://eugeneyan.com/writing/practical-guide-to-maintaining-machine-learning/) —— 讨论反馈回路强化、数据漂移与系统排障。
- [Maksims Volkovs, Guangwei Yu, Tomi Poutanen. DropoutNet: Addressing Cold Start in Recommender Systems. NeurIPS 2017.](https://papers.nips.cc/paper/7081-dropoutnet-addressing-cold-start-in-recommender-systems) —— 训练期对 ID 施加 Dropout 强化冷启动内容泛化。
- [Lihong Li et al. A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW 2010.](https://arxiv.org/abs/1003.0146) —— 上下文赌博机探索与利用的经典工作。
- [Yuta Saito et al. Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation. 2020.](https://arxiv.org/abs/2008.07146) —— 带策略日志反馈与离策略评估的数据规范。
- [Negative Sampling in Recommendation: A Survey and Future Directions.](https://arxiv.org/html/2409.07237v1) —— 负采样策略与假阴性风险控制综述。
