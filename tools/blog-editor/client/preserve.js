// 按块原样保存（block-preserving save）。
//
// WYSIWYG 编辑器会把 Markdown 解析成文档树、保存时再重新生成，天生不保留原文格式
// （列表符号、表格对齐、引用式链接、转义……）。这里的策略是：保存时只对用户真正改过的
// 顶层块使用重新生成的文本，没动过的块原文照搬。
//
//   original ──载入时编辑器 round-trip──▶ baseline
//   保存时 current 与 baseline 按顶层块做 LCS 对齐：对齐上的块输出 original 中对应的原文块，
//   对不上的块（新增 / 修改）输出 current 中的新文本。
//
// 纯函数，不依赖 DOM，可在 Node 里单测（test/preserve.test.mjs）。
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';

// 与站点 astro.config.mjs 的 remark 插件保持一致（gfm + math），确保切块边界与线上解析相同
const processor = unified().use(remarkParse).use(remarkGfm).use(remarkMath);

/**
 * 把 Markdown 切成顶层块。
 * @returns {{ blocks: Array<{ type: string, text: string, gapBefore: string }>, trailing: string }}
 */
export function splitBlocks(markdown) {
  const md = String(markdown ?? '');
  const tree = processor.parse(md);
  const blocks = [];
  let cursor = 0;

  for (const node of tree.children) {
    const start = node.position?.start?.offset;
    const end = node.position?.end?.offset;
    if (start == null || end == null) continue;
    blocks.push({ type: node.type, text: md.slice(start, end), gapBefore: md.slice(cursor, start) });
    cursor = end;
  }

  return { blocks, trailing: md.slice(cursor) };
}

/** 最长公共子序列对齐，返回 [aIndex, bIndex] 对（按顺序）。 */
export function alignSequences(a, b) {
  const n = a.length;
  const m = b.length;
  // dp[i][j] = a[i:] 与 b[j:] 的 LCS 长度；按行存储
  const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const pairs = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      pairs.push([i, j]);
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i += 1;
    } else {
      j += 1;
    }
  }
  return pairs;
}

const DEFAULT_GAP = '\n\n';

/**
 * 行级 diff（保存前预览用），返回带上下文的 hunk 列表。
 * @returns {{ added: number, removed: number, hunks: Array<{ lines: Array<{ type: ' ' | '+' | '-', text: string, oldNo?: number, newNo?: number }> }> }}
 */
export function lineDiff(before, after, context = 3) {
  const a = String(before ?? '').split('\n');
  const b = String(after ?? '').split('\n');
  const pairs = alignSequences(a, b);
  const ops = [];
  let i = 0;
  let j = 0;
  for (const [pi, pj] of [...pairs, [a.length, b.length]]) {
    while (i < pi) ops.push({ type: '-', text: a[i], oldNo: (i += 1) });
    while (j < pj) ops.push({ type: '+', text: b[j], newNo: (j += 1) });
    if (pi < a.length && pj < b.length) {
      ops.push({ type: ' ', text: a[pi], oldNo: pi + 1, newNo: pj + 1 });
      i = pi + 1;
      j = pj + 1;
    }
  }

  const changedIdx = ops.flatMap((op, index) => (op.type === ' ' ? [] : [index]));
  const hunks = [];
  let current = null;
  for (const index of changedIdx) {
    const start = Math.max(0, index - context);
    const end = Math.min(ops.length - 1, index + context);
    if (current && start <= current.end + 1) {
      current.end = end;
    } else {
      current = { start, end };
      hunks.push(current);
    }
  }

  return {
    added: ops.filter((op) => op.type === '+').length,
    removed: ops.filter((op) => op.type === '-').length,
    hunks: hunks.map(({ start, end }) => ({ lines: ops.slice(start, end + 1) })),
  };
}

/**
 * 载入文章时创建 preserver。
 * @param {string} original 磁盘上的原文正文（不含 frontmatter）
 * @param {string} baseline 原文经编辑器载入后立即导出的 Markdown
 */
export function createPreserver(original, baseline) {
  const source = splitBlocks(original);
  const base = splitBlocks(baseline);

  // 引用式链接定义在编辑器里会被展开成行内链接，baseline 中没有对应块，单独挂到前一个内容块上
  const content = [];
  const definitionsBefore = [];
  for (const block of source.blocks) {
    if (block.type === 'definition') {
      if (content.length === 0) definitionsBefore.push(block);
      else content.at(-1).definitionsAfter.push(block);
    } else {
      content.push({ ...block, definitionsAfter: [] });
    }
  }

  // 原文与 baseline 的块必须一一对应（数量与类型都相同），否则无法安全映射，整篇降级
  const enabled =
    content.length === base.blocks.length &&
    content.every((block, index) => block.type === base.blocks[index].type);

  const baseTexts = base.blocks.map((block) => block.text);

  /**
   * 保存时调用：返回应写入磁盘的正文，以及改动统计。
   * @param {string} current 编辑器当前导出的 Markdown
   */
  const merge = (current) => {
    const currentMarkdown = String(current ?? '');
    if (!enabled) {
      return { markdown: currentMarkdown, preserved: 0, changed: null };
    }

    const next = splitBlocks(currentMarkdown);
    const pairs = alignSequences(baseTexts, next.blocks.map((block) => block.text));

    // 每个新块对应的原文块：对齐上的是「保留」；两个对齐点之间新旧块数相同时按位置视为「替换」
    // （即用户改写了那几个块），替换块虽然输出新文本，但沿用原文的块间隔与引用定义位置
    const correspond = new Array(next.blocks.length).fill(null);
    const anchors = [[-1, -1], ...pairs, [content.length, next.blocks.length]];
    for (let index = 1; index < anchors.length; index += 1) {
      const [prevSource, prevNext] = anchors[index - 1];
      const [sourceIndex, nextIndex] = anchors[index];
      if (nextIndex < next.blocks.length) correspond[nextIndex] = { source: sourceIndex, preserved: true };
      const gapNext = nextIndex - prevNext - 1;
      const gapSource = sourceIndex - prevSource - 1;
      if (gapNext > 0 && gapNext === gapSource) {
        for (let offset = 1; offset <= gapNext; offset += 1) {
          correspond[prevNext + offset] = { source: prevSource + offset, preserved: false };
        }
      }
    }
    const coveredSource = new Set(correspond.filter(Boolean).map((item) => item.source));

    let out = '';
    definitionsBefore.forEach((definition) => {
      out += definition.gapBefore + definition.text;
    });

    let previous = null;
    next.blocks.forEach((block, nextIndex) => {
      const match = correspond[nextIndex];
      const sourceBlock = match ? content[match.source] : null;
      const text = match?.preserved ? sourceBlock.text : block.text;
      const isFirst = out.length === 0;

      // 原文间隔只在「与原文相邻关系一致、且块类型未变」时沿用：
      // 例如原文「段落\n- 列表」用单换行分隔，改写列表后仍是单换行；
      // 但若列表被改成段落，单换行会让两段合并，此时改用默认空行
      const sameNeighbours =
        match &&
        sourceBlock.type === block.type &&
        (isFirst
          ? match.source === 0
          : previous?.match && previous.match.source === match.source - 1 && previous.typeUnchanged);
      const gap = sameNeighbours ? sourceBlock.gapBefore : isFirst ? '' : DEFAULT_GAP;
      out += gap + text;

      if (sourceBlock) {
        sourceBlock.definitionsAfter.forEach((definition) => {
          out += definition.gapBefore + definition.text;
        });
      }
      previous = { match, typeUnchanged: Boolean(match) && sourceBlock.type === block.type };
    });

    // 被删除的块后面挂着的引用定义追加到文末（多余的定义不影响渲染）
    const orphanDefinitions = content
      .filter((_, index) => !coveredSource.has(index))
      .flatMap((block) => block.definitionsAfter);
    orphanDefinitions.forEach((definition) => {
      out += (out.length === 0 ? '' : DEFAULT_GAP) + definition.text;
    });

    const endsWithLastSource = previous?.match?.source === content.length - 1;
    out += endsWithLastSource && orphanDefinitions.length === 0 ? source.trailing : next.trailing || '\n';

    return {
      markdown: out,
      preserved: pairs.length,
      changed: next.blocks.length - pairs.length + (content.length - pairs.length),
    };
  };

  return { enabled, merge, baseline };
}
