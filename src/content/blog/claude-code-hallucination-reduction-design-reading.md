---
title: "Claude Code 精读：工具证据、上下文工程与减少模型幻觉的设计"
description: "深入拆解 Claude Code 如何通过工具取证、编辑前置检查、五级上下文压缩、多 Agent 隔离与 Hooks 确定性门禁降低编程 Agent 的幻觉与虚假完成风险"
pubDate: "2026-10-27T11:28:02+08:00"
updatedDate: "2026-10-27T11:28:02+08:00"
tags:
  - "Deep Reading"
  - "Claude Code"
  - "AI Agents"
  - "Context Engineering"
  - "LLM Reliability"
  - "Code Reading"
draft: false
---

使用编程 Agent 修改代码时，语法错误反而是最好处理的，跑一遍编译器或 Linter 就会暴露。真正麻烦的是脱离外部事实的“幻觉式交付”：凭预训练记忆调用当前版本里并不存在的 API，没读过目标文件就直接重写、顺手覆盖掉开发者刚保存的改动，长会话压缩后忘了集成测试还没重跑就汇报修复完成，或者测试筛选正则写错导致实际运行了 0 个用例，看到退出码为 `0` 就宣布测试全绿。

从生成机制来看，语言模型本质上在做条件概率续写。输出一句“已运行测试，42 个用例全部通过”，与真正发起工具调用运行 `npm test` 再读取输出，在模型眼里都是高概率 Token 序列。只要上下文缺少最新证据，或宿主系统允许它跳过检查直接落盘、直接结束任务，模型就会顺着阻力最小的路径把猜测写成既定事实。

结合社区架构分析仓库 [how-claude-code-works](https://github.com/Windy3f3f3f3f/how-claude-code-works) 与 Anthropic 官方文档，Claude Code 的核心思路是**把可靠性从提示词约束转移到宿主运行时**。具体而言，系统用代码强制执行先读后改与时间戳冲突检查，在多级上下文压缩中保留原始证据指针，隔离多 Agent 上下文，并用可编程 Hooks 守住最终交付门禁。

## 错误分类与五层防线

把所有失误笼统归为“幻觉”，在工程上很难下手。软件开发流程中的失真大致落在两类问题上：一类是脱离代码仓事实的虚构，另一类是忽略时间有效性与作用范围的状态失真。

| 错误大类 | 典型细分形态 | 现场表现举例 | 对应的宿主防线位置 |
| --- | --- | --- | --- |
| 外部事实虚构 | 对象或符号虚构 | 调用仓库里不存在的工具名、文件路径或函数名 | 工具注册表拦截、`Glob`/`Grep` 先搜后写、LSP 诊断 |
| 外部事实虚构 | 跨版本 API 错配 | 按旧版或新版记忆传入已废弃的参数签名 | 锁文件与本地 `.d.ts` 类型声明核对 |
| 行动与状态失真 | 未读盲改与过期覆盖 | 没读文件直接写，或基于旧缓存覆盖用户刚在 IDE 保存的修改 | `readFileState` 校验、`isPartialView` 拦截、`mtime` 时间戳比对 |
| 行动与状态失真 | 结果误报与零测试空跑 | 命令编译成功但断言失败，或过滤条件未命中任何测试却报通过 | 原始 `stdout`/`stderr` 与退出码回传、非零测试计数校验 |
| 行动与状态失真 | 压缩失忆与无依据完成 | 自动摘要漏掉报错条件，模型把“代码已改”当成“验证已过” | 抗压缩失败日志指针、Task 验证提醒、`Stop` Hook |

这说明真正需要模型提升推理能力的只占一小部分。多数严重故障源于自然语言声明脱离了前提条件——“测试通过了”背后隐含着四个可验证要素：跑了哪个测试集、针对哪一份代码快照、实际执行了多少条用例、退出状态码是多少。宿主把这四个要素卡死，模型就很难凭空报喜。

![证据、上下文、操作前置检查、执行验证与权限边界](/images/blog/claude-code-hallucination-reduction-design/claude-code-analysis01-reliability-layers.webp)

围绕一次完整任务，Claude Code 在模型外围串起了五道防线：取证层用低成本只读工具替代命名猜想，上下文层在拼装提示词与压缩历史时保留文件指针、时间戳和未解决的错误线索。在真正写入落盘前，操作前置检查层会核对 Schema、已读记录、锚点唯一性与修改时间。代码改完后，效果验证层自动衔接 LSP 诊断、测试运行器与后置 Hooks；最外层的权限与沙箱边界则负责锁死单次误操作的破坏半径。

## 主循环、取证漏斗与工具校验

### 双层异步生成器主循环

![QueryEngine 与 query 的双层生成器架构](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo01-agent-loop.webp)

参考 [Agent Loop 专题](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/02-agent-loop.md)，Claude Code 没有用一个平铺的 `while` 循环直接调 API，而是拆成了 `QueryEngine` 与 `query()` 两层异步生成器（`AsyncGenerator`），将跨轮次的会话状态与单次推理-工具递归循环解耦。

外层 `QueryEngine` 持有持久化状态，包括完整消息历史、文件读取状态缓存 `readFileState`、权限审批记录、后台进程句柄与 Token 计费统计。内层 `query()` 驱动单次任务推进：先把持久状态投射为模型可见窗口 $C_t = P(S_t)$，再流式接收文本与 `tool_use` 请求。工具执行器在真实环境 $S_t$ 中运行后返回观测 $o_t$，系统按 $S_{t+1} = U(S_t, a_t, o_t)$ 将 `tool_result` 写回消息流并继续迭代，直到模型停止调用工具或触发终止条件。

采用异步生成器的工程收益在于 `yield` 边界可控。无论是终端流式渲染、用户按 `Esc` 或 `Ctrl+C` 触发 `AbortController` 立即中止当前命令，还是在下一轮请求前插入自动上下文压缩，都能在事件边界上干净切入，不破坏外层会话状态。

### 三级只读探索漏斗

如果只给 Agent 配一个通用 `Bash` 工具去跑 `find`、`grep`、`cat`，风险很高：一次忘了排除 `node_modules` 或构建目录的搜索就能把几万行垃圾塞满窗口，一次 Shell 转义失误返回空输出又容易让模型误判符号不存在。

Claude Code 把高频只读动作收编为三级专用漏斗。先用 `Glob` 按通配符拉出目录与锁文件布局。再用内置 `ripgrep` 的 `Grep` 搜索符号定义和调用点，自动遵循 `.gitignore` 并跳过二进制文件，拿到精确路径与行号。最后用带 `offset` 与 `limit` 的 `Read` 只把真正相关的百来行装进上下文。

这一链路有一条关键约束：**工具执行报错绝不能静默降级为空结果**。如果 `Grep` 因为正则表达式括号未闭合而失败，必须明确返回 Error 提示修正；一旦返回 `No matches found`，模型就会把它当作符号不存在的证据，转头写出重复实现。

### 工具执行流水线与按需加载

![从工具名称查找到工具结果返回的生命周期](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo04-tool-lifecycle.webp)

模型发出 `tool_use` 后，[工具系统](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/04-tool-system.md) 按流水线依次过筛。第一步查工具注册表，拦截凭空编造的工具名并提示合法名称。第二步由 Zod 做参数 Schema 校验，若字段缺失或类型不符，直接把字段级报错组装为 `tool_result (is_error: true)` 回传，让模型在下一轮定向修正。第三步检查权限规则与 `PreToolUse` Hook，决定免审放行、弹窗审批还是直接阻断。最后才执行工具并将返回体裁剪在安全长度预算内。

当开发者接入多个 MCP Server 时，外部工具可能达到上百个。把全量 JSON Schema 塞进首轮请求会消耗数万 Token，也更容易选错工具。为此，系统配合 [Tool Search 按需加载](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) 将低频扩展工具标为 `defer_loading: true`。初始窗口只保留核心内置工具与 `ToolSearch`，直到模型判断需要某类外部能力并主动搜索时，再把匹配工具的完整 Schema 动态展开到上下文。

## 代码编辑的三道硬关卡

让模型直接输出整份文件覆盖原文件既慢又贵，而且面对长文件时模型常常写出 `// ... rest of the code remains the same`，一落盘就删掉大段既有代码。[代码编辑策略](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/05-code-editing-strategy.md) 在 `Edit`、`Write` 与 `NotebookEdit` 入口处设下了三道硬校验。

### 未读禁写与局部视图拦截

第一道关卡由会话内的 `readFileState` 映射表把关，记录所有经 `Read` 读取过的文件路径、读取时间戳与覆盖范围。模型试图修改已有文件时，工具先查这张表：从未读过则直接报错拒绝，迫使模型先看清磁盘原文。

系统还区分完整读取与局部残缺视图。通过启动摘要或截断片段进入上下文的记录会被标上 `isPartialView`；模型若只见过残缺视图就试图全量覆写文件，同样会被拦下，避免误删未见过的注释、导出项或配置字段。

### 内容锚点替代行号替换

Transformer 不擅长精确计数行号，按起止行号替换只要偏一行就会切碎大括号或函数签名。`Edit` 工具因此放弃行号定位，改用基于原文内容的锚点契约：

```json
{
  "file_path": "/workspace/src/date.ts",
  "old_string": "export function formatDate(value: Date) {\n  return format(value, defaultLocale);\n}",
  "new_string": "export function formatDate(value: Date, requestedLocale = defaultLocale) {\n  return format(value, requestedLocale);\n}",
  "replace_all": false
}
```

这种契约**把定位修改处和检验模型是否看清原文合二为一**。`old_string` 匹配 0 次，说明模型脑中的代码与磁盘不一致，直接拒绝。如果匹配 $\ge 2$ 次且 `replace_all: false`（比如多处配置都写了 `retryCount: 1`），工具不会擅自改第一处，而是报错迫使模型补上外层上下文（如 `interactiveRequest: {\n    retryCount: 1`）消除歧义。若 `old_string` 与 `new_string` 完全一致，则直接拦截空转修改。

### mtime 乐观锁与编辑后诊断

![读取、外部修改、拒绝过时编辑与重新验证的时序](/images/blog/claude-code-hallucination-reduction-design/claude-code-analysis02-read-edit-freshness.webp)

结对开发时，Agent 读完文件思考方案的几十秒内，开发者可能已在 IDE 里保存了新改动，后台格式化器也可能改写了文件。`Edit` 与 `Write` 落盘前会用 `fs.stat` 比对磁盘最新 `mtime` 与 `readFileState` 中的记录：若磁盘更新，说明读取快照已过期，工具按乐观并发控制逻辑中止写入，要求重新 `Read` 后基于最新代码构造编辑请求。

![编辑、写入与 Notebook 工具的整合](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo05-edit-tool-integration.webp)

合法编辑成功落盘后，工具会自动刷新 `readFileState` 时间戳，避免模型连续修改同一文件时重复读取，并立刻将变更推送给集成的 LSP 服务，第一时间拿回静态类型检查和未定义符号告警。

## 上下文组装与五级压缩

### 面向前缀缓存的分层组装

![系统提示词、用户上下文和工具相关内容的组装](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo02-context-construction.webp)

每轮请求前，[上下文工程模块](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/03-context-engineering.md) 按变化频率从低到高分层拼装消息序列。最外层是整场会话保持字节级不变的静态 System Prompt 与核心工具定义，用于最大化命中 API 前缀缓存，压低首字延迟与输入成本。中间层放入工作目录、操作系统、Git 状态以及逐级加载的 `CLAUDE.md` 与 `AGENTS.md` 项目规范。最内层才是随对话动态增长的用户指令、工具调用与观测结果。

### 五级渐进式压缩流水线

![工具结果预算、历史裁剪、微压缩、上下文折叠与自动压缩](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo03-compaction-pipeline.webp)

持续几十轮的排障与构建日志很快会填满 200K 上下文。如果等到溢出再按滑窗截断前半段，最初的任务目标与关键线索会一并丢失。Claude Code 用一条从无损外置到全局摘要的五级流水线逐步释放空间：

| 压缩级别 | 触发位置与对象 | 核心处理机制 | 保真策略 |
| --- | --- | --- | --- |
| 工具结果预算 | 单次工具返回超长文本时 | 完整输出写入磁盘临时文件，上下文仅保留头部预览与路径 | 指针替代原文，避免截断尾部报错栈，随时可按路径回查 |
| 历史裁剪 | 早期过渡性冗余交互 | 剪除对后续决策已无价值的过期对话片段 | 降低无效历史对当前注意力的稀释 |
| 微压缩 | 多轮之前的陈旧工具大输出 | 将已消费的旧工具返回体替换为简短占位说明 | 保留调用轨迹，仅释放大块载荷 |
| 上下文折叠 | 请求视图投射阶段 | 底层原始消息保持不变，仅在构造当轮请求时收起次要段落 | 视图按需折叠，原始记录无损留存 |
| 自动摘要压缩 | 总 Token 逼近安全阈值时 | 用摘要模型生成结构化交接文档，并重挂载近期活跃文件与计划 | 摘要后自动回注刚改过的核心文件、Plan 与已激活 Skills |

### 自动摘要诱发的二次幻觉

![失败证据在摘要中丢失，以及回到原始证据的恢复路径](/images/blog/claude-code-hallucination-reduction-design/claude-code-analysis03-evidence-loss-and-recovery.webp)

即使有前四级缓冲，自动摘要压缩仍是长任务中最隐蔽的失真来源。摘要模型倾向于把过程概括成正面进展，却容易抹平“边界条件还没测”或“配置改完后尚未重跑”这类否定信息。

如上图所示，集成测试因缺少认证配置失败后，模型修改了配置文件，此时恰好触发自动压缩。摘要写下“已定位认证问题并完成配置修复，准备收尾”，却漏掉了“改完后还未重跑测试”；压缩后的模型看到这段正面交接，误以为测试已通过，直接向用户宣布修复完成。

切断这条链路需要两条硬约定。交接摘要模板必须**单列待验证项、失败检查项及对应的原始日志文件路径**。压缩恢复后的模型在宣布完成前，还必须核对是否存在晚于最后一次代码修改时间的实测通过记录，不能拿摘要里的自然语言叙述代替测试报告。

## 记忆、技能与规划模式

### 跨会话记忆的准入边界

![哪些信息应保存，以及四种记忆类型的决策流程](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo08-memory-decision.webp)

除仓库内的 `CLAUDE.md` 外，[Memory 系统](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/08-memory-system.md) 将允许跨会话持久化的信息严格收束为四类：

- **`user`**：开发者的技术背景与协作偏好。
- **`feedback`**：用户明确纠正过的行为准则，并附带原因与适用场景。
- **`project`**：代码之外的隐性项目约束，且把“下周四”这类相对时间换算为绝对日期（如 `2026-11-05`）落盘。
- **`reference`**：外部看板、文档库或监控大盘的定位入口。

比记什么更关键的是**绝不写进记忆的范围**：凡是能通过读当前代码树、查 `git log` 或跑测试直接获知的事实，以及调试中尚未证实的根因猜测，一律不得入库。一旦把错误猜测存成长期记忆，此后每次新会话读到它都会当作先验前提，演变成跨会话的持续误判。

### 技能懒加载与规划模式

![技能发现、执行模式选择与加载流程](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo09-skill-execution.webp)

如果把图片管线、数据库迁移、发布检查等几十页团队手册全塞进 `CLAUDE.md`，改一行样式也要背着冗余上下文。[Skills 系统](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/09-skills-system.md) 用两级索引解决这一矛盾：每个 Skill 是一个含 `SKILL.md` 与配套脚本的目录，启动时常驻上下文只放一行简短 `description`，只有任务命中领域或用户显式输入 `/skill-name` 时，宿主才把完整操作规程注入当前会话或拉起独立子 Agent 执行。

![进入规划、探索、用户审批和返回执行的时序](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo10-plan-sequence.webp)

面对需求含糊或跨模块重构时，最大的成本在于顺着错误假设改了一堆文件。[Plan Mode（规划模式）](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/10-plan-mode.md) 从权限底层把任务切为两段。规划阶段锁死所有写入工具，只放行只读探索：凡是看代码就能查清的事实必须自己查明，只把涉及产品或架构权衡的选择题留给用户。待方案获批并执行 `ExitPlanMode` 后，宿主再解开写入锁，按既定蓝图实施改动。

## 多 Agent 隔离与任务追踪

### 子 Agent 上下文克隆与共享

![父子 ToolUseContext 中克隆、替换与共享的状态](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo07-subagent-context.webp)

做大范围仓库调研或并行推进子任务时，把全部探索过程堆在主会话里会迅速挤占窗口。[Sub-agent 机制](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/07-multi-agent.md) 派生出独立上下文的子 Agent，并在 `ToolUseContext` 上划清了三类状态边界：

- **独立克隆**：消息历史与 `readFileState` 生成独立副本，子 Agent 读上百个文件不会污染父级缓存或引发竞态。
- **级联包装**：`AbortController` 绑定父子级联，主界面中断会一并终止全部后台子 Agent，而单个子 Agent 超时不会拖垮主流程。
- **受控共享**：顶层 `AppState`、权限回调与任务面板保持同步，保证子 Agent 无法绕过主会话的权限策略。

### 规避审查同源偏差与资源冲突

多 Agent 自检里最常见的失效是同源偏差。如果主 Agent 改完代码后把一段正面总结交给同源模型的子 Agent 复核，共享相同先验又被正面叙述带偏的子 Agent 往往会直接盖章通过。有效的验证需要给子 Agent 提供原始 `git diff`、源码文件和测试命令，并明确指派寻找反例与边界漏洞的角色，不喂主观总结。

并行开发还需分清三层隔离：独立上下文隔离不了工作树，给各子 Agent 分配独立 Git `worktree` 也隔离不了本机共享的 `5432` 数据库端口或 `3000` 服务端口。此外，各分支在各自 `worktree` 中单测通过，合并回主干后仍可能因接口签名变更出现集成失败，最终集成验证必须留在合并之后重跑。

### 任务状态机与验证提醒

管理十几步的复杂任务时，[Task 系统](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/15-task-system.md) 维护显式的 `pending` → `in_progress` → `completed` 状态机与依赖关系。模型很容易把最后一项标成 `completed` 就直接收尾，为此任务系统加入了启发式验证提醒（Verification Nudge）：当一个拆出 3 个及以上子任务的流程全部标为完成、列表里却没有任何测试或核验步骤时，系统在收尾前自动触发提醒或拉起验证子 Agent，补上实测环节。

## Hooks 门禁、假通过与安全边界

### 生命周期 Hooks 确定性门禁

![Hook 执行引擎与输入输出路径](/images/blog/claude-code-hallucination-reduction-design/claude-code-repo06-hook-engine.webp)

内置护栏覆盖通用安全线，[Hooks 引擎](https://github.com/Windy3f3f3f3f/how-claude-code-works/blob/f4d6505ed9162a0ee6be089190f74c419ecacb19/docs/06-hooks-extensibility.md)（详见 [官方 Hooks 文档](https://code.claude.com/docs/en/hooks)）则允许团队把项目自有红线写成确定性程序。在 `.claude/settings.json` 中，可以针对 `PreToolUse`、`PostToolUse`、`UserPromptSubmit`、`Stop`、`SubagentStop` 与 `TaskCompleted` 等节点挂载脚本或 HTTP 服务：

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Edit|Write",
        "hooks": [
          {
            "type": "command",
            "command": "node",
            "args": ["${CLAUDE_PROJECT_DIR}/.claude/hooks/protect-generated-files.js"],
            "timeout": 10,
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}
```

借助这套切面，团队规则不再依赖提示词自觉。`PreToolUse` 收到工具名与参数 JSON 后，可直接拦截对自动生成文件或迁移历史文件的误改并回注原因。`PostToolUse` 在改完 `.ts` 或 `.astro` 文件后自动触发格式化与增量类型检查，把报错立刻送回模型。`Stop` 在模型准备结束回答时核查工作区是否留有未通过测试或冲突标记，不达标则阻断结束并要求续修，同时通过连续拦截上限防止死循环。

### 识破四类假通过陷阱

![从工作树快照到最终完成声明的证据链](/images/blog/claude-code-hallucination-reduction-design/claude-code-analysis04-completion-evidence.webp)

即便模型真的运行了测试命令，交付前仍常遇到四类假通过情况：

| 假通过陷阱 | 发生原因 | 确定性门禁核验方式 |
| --- | --- | --- |
| 零用例空跑 | 过滤条件未命中任何用例（如 `npm test -- -t "non_existent_name"`），测试框架以退出码 `0` 退出 | 除退出码为 `0` 外，解析测试报告确认 `executed_test_count > 0` |
| 旧报告背书新代码 | 第 5 轮跑通测试后，第 7 轮又改了代码，第 8 轮直接引用旧报告交差 | 比对报告时间戳与工作树文件最新修改时间或哈希，过期一律记为 `not_run` |
| 测错目标进程 | 端到端测试连上了另一终端此前启动的旧服务端口，未命中当前代码 | 核对目标进程的启动目录、PID 与构建产物指纹 |
| 删断言凑绿灯 | 业务缺陷未修好，模型直接删掉或放宽 `*.test.*` 中的断言让用例变绿 | 对测试文件的 diff 单独审计，拦截无依据削弱断言的改动 |

锁死“工作树快照 → 实测命令 → 非零用例与状态核验 → 最终声明”的证据链后，交付结论才经得起机器复核。对于因本地缺少线上数据库或密钥而确实无法运行的检查，在结尾如实区分已验证项与未执行项，比笼统保证全部通过可靠得多。

### 权限分级与沙箱隔离

在 [安全与权限体系](https://code.claude.com/docs/en/security) 上，防幻觉与防提示注入本质相通。排障时读取的外部文档、第三方源码、Issue 或报错日志里可能混入恶意指令，一旦模型把外部数据误当作高优先级用户指令，就会引发越权操作。

最外层防线因此叠加了三道硬隔离。只读工具默认放行以保证取证流畅，而 `Edit`、`Write` 与 `Bash` 需经过权限规则或人工确认。开启沙箱模式时，借助 macOS Seatbelt 或容器命名空间等操作系统机制，把子进程可写目录锁定在当前工作区与临时目录，并限制外网域名。同时，宿主会对工具返回的不可信文本做结构化包裹与风险扫描，隔离数据与指令通道。

把护栏从提示词搬进宿主代码并非没有代价。每次先读后改校验、时间戳冲突重读、Hooks 脚本与沙箱审批都会增加额外往返耗时，规则过严时还会拖慢正常迭代。Claude Code 的取舍在于**把硬门禁精准安放在不可逆状态变更与任务交付边界上，同时让只读探索保持低摩擦**。让概率模型负责在开放代码空间里探索与编写，让确定性程序守住文件状态、测试证据与系统权限的底线。

## 参考资料

- Windy3f3f3f3f, [how-claude-code-works](https://github.com/Windy3f3f3f3f/how-claude-code-works)（涵盖 Agent Loop、Context Engineering、Tool System、Code Editing Strategy、Hooks、Multi-Agent、Memory、Skills、Plan Mode、Task System 等架构专题分析）
- Anthropic 官方文档：[How Claude Code Works](https://code.claude.com/docs/en/how-claude-code-works)、[Best Practices](https://code.claude.com/docs/en/best-practices)、[Memory](https://code.claude.com/docs/en/memory)、[Sub-agents](https://code.claude.com/docs/en/sub-agents)、[Hooks Reference](https://code.claude.com/docs/en/hooks)、[Security](https://code.claude.com/docs/en/security)
- Anthropic Engineering & Platform 指南：[Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)、[Tool Search Tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)、[Reduce Hallucinations](https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-hallucinations)
