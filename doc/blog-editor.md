# Blog Editor

## Purpose

本地 Blog Editor 是一个面向 `src/content/blog/*.md` 的 Markdown 写作工具。它让 frontmatter、正文编辑和文章图片上传集中在同一个本地页面中，但不会改变线上站点的构建方式。

启动命令（首次使用前需先安装编辑器自己的依赖，见下）：

```bash
npm --prefix tools/blog-editor install  # 首次使用
npm run editor
```

编辑器是 `tools/blog-editor/` 下的独立 npm package（独立 lockfile），根目录安装不会带入它的依赖。服务器基于自身文件位置推导仓库根，从任意 cwd 启动均可。

默认地址：

```text
http://127.0.0.1:4322
```

## Static Image Rendering

文章中的图片使用 Astro 站点路径：

```md
![alt](/images/blog/<slug>/<file>.webp)
```

编辑器服务需要和 Astro 一样能读取这些路径。`tools/blog-editor/server.mjs` 对 `/images/*` 做了受限静态文件服务：

- 只映射到仓库的 `public/images/*`。
- 不开放整个仓库根目录。
- 保留 API、vendor、编辑器自身 `app.js` 和 `style.css` 的路由优先级。
- 对图片响应使用 `Cache-Control: no-store`，上传或替换后可以立即刷新。
- 对 path traversal 请求返回 `403` 或 `404`。

## Image Insert And Upload

`Image URL` 支持三类路径：

- `https://...`
- `http://...`
- `/images/...`

上传光栅图片（`png` / `jpg` / `webp`）会将原图母版写入 `assets/img-src/blog/<slug>/`，并自动调用 `tools/image-pipeline/convert_images.py` 将多档 WebP 产物写入：

```text
public/images/blog/<slug>/
```

同时增量更新 `src/lib/image-manifest.json`（`svg` / `gif` 直接写入 `public/images/blog/<slug>/`）。插入正文时仍保存为标准 Markdown：

```md
![alt](/images/blog/<slug>/<stem>.webp)
```

## Save Pipeline（按块原样保存）

WYSIWYG 编辑器（Milkdown Crepe）会把 Markdown 解析成文档树、保存时再重新生成，天生不保留原文格式。实测在没有防护时，全部 36 篇里有 33 篇「打开即保存」就会被改写：402 张图片的 alt 全部变成 `1.00`、紧凑列表变松散、表格被补空格、引用链接被展开等。

现在的保存链路：

1. **载入**：`original`（磁盘正文）载入编辑器后立即导出得到 `baseline`，二者交给 `client/preserve.js` 的 `createPreserver`。
2. **保存**：编辑器当前导出 `current` 与 `baseline` 按顶层块做 LCS 对齐；对齐上的块输出 `original` 中对应的原文块，改写的块输出新文本，但沿用原文块间隔与引用定义位置。
3. **降级**：原文与 baseline 块数或类型对不上时整篇使用编辑器输出，编辑器顶部给出提示，建议切换到 Source 模式。
4. **预览**：每次保存先调用 `POST /api/preview` 取得磁盘现有文件与即将写入的完整文件（含 frontmatter），在弹窗里显示行级 diff，确认后才写盘。

编辑过的块仍由 Milkdown 序列化，相关配置在 `client/milkdown-entry.js`：

- 关闭 `Crepe.Feature.ImageBlock`：它把图片宽高比写进 alt，图片回到 commonmark `image` 节点后 alt 原样保留；粘贴 / 拖拽上传改走 upload 插件。
- `remarkStringifyOptionsCtx`：`bullet: '-'`、`listItemIndent: 'one'`、`emphasis: '*'`、`strong: '*'`，并追加紧凑列表 join 规则。
- remark-gfm `tablePipeAlign: false`：表格不补空格对齐。

**Source 模式**（`Mod+/`）用 CodeMirror 直接编辑整篇 Markdown，改动逐字节写回；切回可视化模式时以源码文本为新的原文重建 preserver。

## Local Server Contract

- 只接受 `Host` 为 `127.0.0.1:<port>` / `localhost:<port>` 的请求（防 DNS rebinding）；带 `Origin` 时必须同源（防跨站请求），否则 403。
- JSON 接口要求 `Content-Type: application/json`（跨站「简单请求」无法发送，且本服务从不应答 CORS 预检），否则 415；上传要求 `image/*`。
- `GET /api/posts/:slug` 返回文件内容的 sha256 `version`；`PUT` 需带 `baseVersion`，与磁盘不一致时返回 409（`force: true` 显式覆盖）。编辑器窗口重新获得焦点时也会检查外部修改。
- 写文件先写 `*.tmp` 再 `rename`。
- 保存时按站点规则校验 tag：两个标签规范化后撞成同一 slug 会让 `npm run build` 失败，这里提前返回 400。校验规则在 `public/blog-rules.js`，`test/blog-rules.test.mjs` 保证与 `src/lib/blog-core.ts` 一致。
- `/site/tokens.css`、`/site/prose.css` 是仅有的两个对 `src/` 的白名单映射，编辑区直接复用站点设计 token 与 `.article-body` 正文样式。

## Editor Styling Contract

编辑器不再维护独立色板：色板、字体、暗色模式来自站点 `tokens.css`（按 `prefers-color-scheme` 设置 `data-theme`），编辑区 ProseMirror 根节点带 `article-body` 类，套用站点 `prose.css`。Crepe 的 reset 以 `.milkdown .ProseMirror` 选择器重置了字号与外边距，`public/style.css` 用更高特异度把标题、段落、引用、行内代码、图片等恢复为站点数值。

图片样式目标不变：宽图不超过编辑区宽度，高图受 `max-height` 约束并用 `object-fit: contain` 保持比例。

## Verification

```bash
npm --prefix tools/blog-editor test               # preserve / blog-rules 单测（含与站点规则的对等测试）
npm run editor                                    # 另开终端启动编辑器后：
npm --prefix tools/blog-editor run check:roundtrip # 全部文章 round-trip 回归
```

`check:roundtrip` 通过 CDP 驱动本机 headless Chrome（`CHROME_PATH` 可覆盖），检查：未修改保存与原文字节一致、图片 alt 全部保留、只改一段时 diff 只动一行、改列表后保持紧凑、打开文章不误报未保存。升级 Milkdown 相关依赖后必须先跑这一项。

请求级检查：

```bash
curl -I http://127.0.0.1:4322/images/blog/git-branching-workflows/github-flow.png
curl --path-as-is -I 'http://127.0.0.1:4322/images/%2e%2e/style.css'      # 403
curl -s -o /dev/null -w '%{http_code}' -H 'Host: evil.com:4322' http://127.0.0.1:4322/api/posts   # 403
curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: text/plain' -d '{}' http://127.0.0.1:4322/api/posts  # 415
```

站点回归检查：

```bash
npm run build
```
