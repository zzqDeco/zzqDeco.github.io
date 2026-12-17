# Blog Editor Hardening

Status: Active

## Problem

对 `tools/blog-editor/` 的实测（2026-12-18）：

- 全部 36 篇文章「载入 → 不修改 → 导出」后有 33 篇与原文不同：402/402 张图片 alt 被改成 `1.00`（Crepe ImageBlock 把宽高比存进 alt）、紧凑列表变松散、表格补空格、引用链接被展开、`_` 被转义、`AUC@0.5m` 被写成 `<AUC@0.5m>`。打开任何文章都误报 unsaved changes。
- 本地服务不校验 Host / Origin / Content-Type：任意网页可用 `text/plain` 简单请求创建文章、上传文件，DNS rebinding 可调用全部接口。
- 保存不检查外部修改，会覆盖 agent 或 git 刚写入的内容；写文件非原子。
- 工具栏插入占位文字而不是作用于选区；标签自由输入，规范化冲突要到 `npm run build` 才暴露；编辑区仍是站点改版前的冷蓝色板，中文标题用等宽字体。
- 顺带发现线上内容错误：imaginarium 一文的 `AUC@0.5m` 被 GFM 自动链接渲染成 `mailto:`。

## Decisions

- 五个阶段全部实施；加入 Source 模式；**每次保存都弹出 diff 预览**（用户选择）。
- 不改 content schema，不改站点构建；编辑器仍是独立 package。
- 选区工具栏用换行而不是「更多」菜单解决溢出：所有按钮始终可见，实现更简单。

## Implementation

- P0：`client/preserve.js`（切块、LCS 对齐、按块原样合并、行级 diff）+ `test/preserve.test.mjs`；`scripts/roundtrip-check.mjs`（CDP 驱动 headless Chrome 的全量回归）；关闭 ImageBlock、改用 upload 插件、stringify 选项与紧凑列表 join 规则、表格不补齐；`POST /api/preview` + 每次保存的 diff 弹窗；`AUC@0.5m` 改为行内代码。
- P1：Host / Origin 校验、JSON 与图片 Content-Type 校验、sha256 `version` + `baseVersion` 乐观锁（409 冲突对话框：重新载入 / 仍然覆盖）、窗口聚焦时检查外部修改、原子写入、图片管线错误可读。
- P2：工具栏调用 Milkdown 命令；全局快捷键在捕获阶段处理（避免 CodeMirror `Mod-/` 注释），编辑区快捷键跳过 Milkdown 已处理的按键；本地草稿（localStorage，1s 防抖）与恢复横幅；Source 模式；站点预览；字数与阅读时间。
- P3：`public/blog-rules.js`（与站点对等测试）；标题 / 摘要 textarea 与 60 字计数；标签 token 输入、补全、冲突与栏目型标签提示；更新时间「现在」与同日提示；分享图字段与已上传图片建议；服务端 tag slug 冲突校验。
- P4：`/site/tokens.css`、`/site/prose.css` 白名单路由；编辑器样式改用站点 token、跟随系统暗色；编辑区 `article-body`；文件列表标题优先 + 搜索 + ↑↓；frontmatter 可折叠。

细节见 [doc/blog-editor.md](../doc/blog-editor.md) 与 [tools/blog-editor/README.md](../tools/blog-editor/README.md)。

## Verification

- `npm --prefix tools/blog-editor test`：13 项通过。
- `npm --prefix tools/blog-editor run check:roundtrip`：未修改保存字节一致 36/36、图片 alt 保留 402/402、只改一段 36/36 篇只动 1 行、改列表后保持紧凑 34/34、打开不误报未保存。
- curl：`Host: evil.com` 403、跨站 `Origin` 403、`text/plain` POST 415、上传 `text/plain` 415、过期 `baseVersion` 409、tag slug 冲突 400、`/site/../src/...` 404。
- UI 冒烟（CDP）：B / Mod+B / H2 / Link 作用于选区；Source 模式与 `Mod+/` 切换且不插入注释；保存弹出 diff（+1 −1 行）；外部修改后保存弹出冲突对话框；聚焦时显示外部修改横幅；刷新后出现草稿恢复横幅。亮色 / 暗色截图检查。
- `npm run build`：通过，`dist/` 中不再出现 `mailto:`。
