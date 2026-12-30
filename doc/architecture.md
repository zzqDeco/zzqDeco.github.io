# Blog Architecture

## Overview

这个仓库是一个 Astro 静态博客。线上站点只由 Astro 构建产物提供服务，本地 Blog Editor 是仓库内的写作工具，不部署到 GitHub Pages。

## Content Model

博客文章位于 `src/content/blog/*.md`，由 `src/content.config.ts` 定义 collection schema：

| Field | Type | Notes |
| --- | --- | --- |
| `title` | string | 页面标题和列表标题 |
| `description` | string | SEO 描述和文章摘要 |
| `pubDate` | date | 列表排序字段 |
| `updatedDate` | optional date | 可选更新时间 |
| `tags` | string array | 文章标签 |
| `draft` | boolean | 生产构建中隐藏 `true` |

生产环境的首页和文章归档会过滤 `draft: true`；本地开发环境会展示草稿，方便预览。

## Runtime Pages

| Path | Role |
| --- | --- |
| `src/pages/index.astro` | 首页和 recent posts |
| `src/pages/blog/index.astro` | 文章归档第一页 |
| `src/pages/blog/page/[page].astro` | 文章归档后续分页 |
| `src/pages/blog/tag/[tag]/[...page].astro` | tag 筛选归档和分页 |
| `src/pages/blog/[...slug].astro` | 单篇文章页面 |
| `src/pages/rss.xml.js` | RSS 输出（全量已发布文章，不截断） |
| `src/pages/stats.json.ts` | 站点统计 JSON（如已发布文章总数 `postCount`） |

共享布局和全局样式分别位于 `src/layouts/BaseLayout.astro` 和 `src/styles/global.css`。`global.css` 是按 cascade 顺序 `@import` 的清单，规则实体按内容域拆分在同目录的 `tokens.css`、`base.css`、`layout.css`、`home.css`、`post-list.css`、`archive.css`、`article.css`、`prose.css`、`profile.css` 中；import 顺序即级联顺序，勿随意重排。响应式断点覆盖就近放在各内容域文件中——每个 `@media` 块紧跟其覆盖的基础规则（平铺写法，未用 CSS 嵌套，避免抬高浏览器基线）；`prefers-reduced-motion` 全局覆盖留在 `base.css`。三处 sticky 顶距（`.inspector-panel`、`.archive-month-label`、TOC 的 `--toc-sticky-top`）统一由 `tokens.css` 的 `--header-offset` 推导，该变量约等于 `.site-header` 的实际高度（含少量余量）。header 在所有宽度下都保持单行（720px 以下隐藏窗口圆点、`~/path` 与 RSS / GitHub 图标，这两个入口移到底部状态栏），因此只有一个值 3.7rem，header 变高时必须同步修改。面板卡片样式（边框 + 圆角 + 面板底色 + 面板阴影）收口为 `layout.css` 末尾的 `.panel` 工具类，组件以 `class="... panel"` 复用；暖调石墨迭代后仅 `article-body` / `comments-panel` / `toc-panel` 保留白 panel，`post-entry`、`hero-console`、`archive-hero`、`article-head` 已去框，改为 `padding + border-bottom` 的 hairline 分隔行；交互元素过渡统一用 `tokens.css` 的 `--transition-interactive`，仅适用于颜色/边框/背景/transform 各 160ms 的原声明，时长或属性集不同的（`.header-nav a`、`.post-entry`、tag chip）保持各自原声明。


### 视觉约定

- **文章页不渲染个人侧栏**（`showProfile={false}`）：网格为正文列 `--w-reading` + TOC 列并整体居中，标题区只占正文列。正文列宽按中文每行约 40 字校准。1180px 以下单列，TOC 移到正文上方并默认折叠（外层 `aside` 负责 sticky 与滚动，内层 `details` 负责折叠，inline 脚本按断点同步 `open`）。720px 以下正文去掉卡片底。文末有相邻文章导航（newer / older）。
- **中文排版**：不用 `ch` 作宽度单位（1 个汉字约 2ch），改用 `em` / `rem`；标题统一 `word-break: keep-all` + `text-wrap: balance`，中文只在空格与标点处换行；正文行高 1.8，并启用 `text-autospace` 渐进增强。
- **字体分工**：`--font-mono` 只用于纯 ASCII 内容（日期、计数、路径、代码、英文微标），中文 UI 文本（TOC 条目、归档摘要、月份标签、表头、文章元信息）用 `--font-ui`。等宽字体栈没有 CJK 字形，混排时回退不可控。
- **标签两种样式**：带边框的 chip 是筛选控件（归档 tag rail）和文章元信息；列表条目里的标签是无边框纯文本 `#tag`。列表通过 `getDisplayTags` 隐藏 `LIST_HIDDEN_TAGS`（Deep Reading / Paper Reading / Code Reading 这类栏目型标签），最多显示 3 个；文章页、tag rail 和 tag 页面不受影响。
- **日期只精确到日**：首页与文章页用 `formatBlogDate`（`2026-12-13`），已按年月分组的归档列表用 `formatBlogMonthDay`（`12-13`）；更新日期与发布日期是同一天时不显示「更新于」。`<time datetime>` 仍输出完整 ISO 时间。
- **窄屏**：720px 以下站点外框贴边，列表日期移到标题上方，分页收成单行；980px 以下个人卡片压缩为「头像 + 名字 | 内联统计」一行。

文章归档默认每页展示 10 篇。`/blog/` 是第一页，后续页使用 `/blog/page/2/`、`/blog/page/3/` 形式。tag 页面使用静态 URL，例如 `/blog/tag/paper-reading/` 和 `/blog/tag/paper-reading/2/`。

tag slug 由 `src/lib/blog.ts` 统一生成：trim、lowercase、NFKC normalization，非 Unicode letter/number 字符折叠为 `-`。`page` 和 `tag` 是 `/blog/` 下的保留路径段，不应用作文章 id 的首段。

## Static Assets

Astro 按原样发布 `public/`。文章原图母版应放在 `assets/img-src/blog/<slug>/`，经 `tools/image-pipeline/convert_images.py` 转换为多档 WebP 产物并输出到：

```text
public/images/blog/<slug>/
```

Markdown 中使用线上和本地 Astro 都可识别的 root-relative 路径：

```md
![alt](/images/blog/<slug>/<file>.webp)
```

不要在文章中引用本机绝对路径，也不要将未压缩的光栅原图直接放回 `public/`。

## Local Editor Boundary

`tools/blog-editor/` 是本地辅助工具。它负责：

- 读取、创建、保存和软删除 `src/content/blog/*.md`（拦截 `page` / `tag` 保留路由名）。
- 上传光栅图片时保存原图至 `assets/img-src/blog/<slug>/`，并自动调用 `convert_images.py` 生成多档 WebP 到 `public/images/blog/<slug>/` 及更新 `src/lib/image-manifest.json`（矢量 `.svg` 与动图 `.gif` 直接写入 `public/images/blog/<slug>/`）。
- 在编辑器服务内暴露 `/images/*`，使文章里的图片路径能直接渲染。

它不负责：

- 线上认证。
- 数据库或 CMS。
- 改变 Astro content schema。
- 参与 GitHub Pages 构建。

## Deployment

`.github/workflows/deploy.yml` 在 `main` 分支 push 后运行 Astro 构建并部署到 GitHub Pages；部署完成后，`notify-profile` job 使用仓库 secret `PROFILE_DISPATCH_TOKEN`（仅授予 `zzqDeco/zzqDeco` 仓库 `Contents: Read and write` 权限的 fine-grained PAT）向 `zzqDeco/zzqDeco` 发送 `repository_dispatch`（`event_type: blog-updated`）以刷新个人主页最新文章（未配置该 secret 时输出 warning 并跳过）。部署前本地至少运行：

```bash
npm run build
```
