# Visual Polish

Status: Delivered

## Problem

基线截图（2026-12-14）暴露的问题集中在两类：读起来累、手机上挤。

- 390px 下文章正文首段约在 1310px 处才出现：header 折成 3 行，个人卡片约 240px，TOC 完全展开。
- 文章页三栏（个人侧栏 + 正文 + TOC），正文被挤窄，置顶仓库在阅读时只是干扰。
- `max-width: Nch` 按拉丁字母计宽，`24ch` 只能放约 12 个汉字，文章标题断成「传输协 / 议」。
- 36 篇里 34 篇带 Deep Reading、24 篇带 Paper Reading，列表里没有区分度；日期精确到分钟，归档页还重复显示两次。
- 等宽字体栈没有 CJK 字形，TOC、表头里的中文回退不可控。

## Principles

- 保留暖调石墨、陶土点睛色和 IDE 隐喻，只做减法和重新分配；`--terra` 的使用范围不扩大。
- 装饰按页面任务分配：首页保留"人格"元素，文章页只留正文和目录，窄屏让位给内容。
- 每行都相同的信息不再展示；控件（chip）与元数据（纯文本）用不同样式区分。
- 中文排版按中文校准：`em` / `rem` 计宽，标题 `keep-all`，正文行高 1.8。

## Implementation

- 文章页：`showProfile={false}`；网格为 `--w-reading` + TOC 并居中；TOC 窄屏折叠为 `<details>`；720px 以下正文去掉卡片底；文末增加 newer / older 导航。
- 移动端：header 所有宽度都保持单行，`--header-offset` 合并为一个值；720px 以下外框贴边，RSS / GitHub 移到状态栏；980px 以下个人卡片压缩成一行；hero 按钮横排。
- 列表：`getDisplayTags` 隐藏栏目型标签，最多显示 3 个；列表标签改为纯文本 `#tag`；日期改为 `formatBlogDate` / `formatBlogMonthDay`；窄屏日期移到标题上方；归档月份标签改为「12 月 · N 篇」并与首篇标题对齐；窄屏分页单行。
- 全局：标题 `keep-all` + `balance`；中文 UI 文本改用 `--font-ui`；主题切换只保留图标。

稳定行为已写入 [architecture.md](../doc/architecture.md#视觉约定)。

## Verification

- `npm test`：新增 `date.test.ts` 与 `getDisplayTags` 用例。
- `npm run build`。
- headless Chrome 截图对比：1440 / 1024 / 390（iframe 真实视口）× 亮色 / 暗色，覆盖首页、归档、带目录文章、about。
- 390px 下文章正文首段的 y 坐标从约 1310px 降到约 585px；首页 Latest 标题从约 880px 降到约 580px。离方案目标（≤520 / ≤560）还差一点，剩下的主要是文章元信息里换成 3 行的 8 个标签 chip。

## Follow-up

- 首页 feature 的 `image` 封面：目前没有文章带 `image`，等有素材再做。
- 阅读进度条、h2 编号与 TOC 呼应：可选增强，暂不做。
