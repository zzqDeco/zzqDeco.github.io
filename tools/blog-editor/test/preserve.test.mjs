import assert from 'node:assert/strict';
import { test } from 'node:test';

import { alignSequences, createPreserver, lineDiff, splitBlocks } from '../client/preserve.js';

// 模拟编辑器 round-trip 的格式化差异：列表符号、表格补齐、引用链接展开、图片 alt 被改写
const original = `开头段落，带引用链接 [Gori][gori]。

- 紧凑列表 A
- 紧凑列表 B

| a | b |
| --- | --- |
| 1 | 2 |

![图片说明](/images/blog/x/a.webp)

平移精度 AUC@0.5m 达 84%。

$$
x^2
$$

[gori]: https://example.com/gori
`;

const baseline = `开头段落，带引用链接 [Gori](https://example.com/gori)。

* 紧凑列表 A

* 紧凑列表 B

| a   | b   |
| --- | --- |
| 1   | 2   |

![1.00](/images/blog/x/a.webp)

平移精度 <AUC@0.5m> 达 84%。

$$
x^2
$$
`;

test('splitBlocks：按顶层节点切块并保留块前间隔', () => {
  const { blocks, trailing } = splitBlocks('# T\n\npara\n\n\n- a\n');
  assert.deepEqual(
    blocks.map((block) => [block.type, block.text, block.gapBefore]),
    [
      ['heading', '# T', ''],
      ['paragraph', 'para', '\n\n'],
      ['list', '- a', '\n\n\n'],
    ]
  );
  assert.equal(trailing, '\n');
});

test('alignSequences：LCS 对齐，重复元素按顺序匹配', () => {
  assert.deepEqual(alignSequences(['a', 'b', 'c', 'b'], ['a', 'c', 'b', 'x']), [
    [0, 0],
    [2, 1],
    [3, 2],
  ]);
});

test('未修改时保存结果与原文字节一致（含引用定义与末尾换行）', () => {
  const preserver = createPreserver(original, baseline);
  assert.equal(preserver.enabled, true);
  const result = preserver.merge(baseline);
  assert.equal(result.markdown, original);
  assert.equal(result.changed, 0);
});

test('只改一段：其余块保持原文，改动块使用新文本', () => {
  const preserver = createPreserver(original, baseline);
  const edited = baseline.replace('平移精度 <AUC@0.5m> 达 84%。', '平移精度达 85%。');
  const { markdown, changed } = preserver.merge(edited);

  assert.equal(changed, 2); // 删除旧块 + 新增新块
  assert.ok(markdown.includes('- 紧凑列表 A\n- 紧凑列表 B'));
  assert.ok(markdown.includes('| a | b |'));
  assert.ok(markdown.includes('![图片说明](/images/blog/x/a.webp)'));
  assert.ok(markdown.includes('平移精度达 85%。'));
  assert.ok(markdown.includes('[gori]: https://example.com/gori'));
  assert.ok(!markdown.includes('1.00'));
});

test('新增与删除块：新增块用默认空行分隔，删除块消失', () => {
  const preserver = createPreserver(original, baseline);
  const withInsert = baseline.split('$$\nx^2\n$$\n').join('$$\nx^2\n$$\n\n新增的结尾段落。\n');
  const inserted = preserver.merge(withInsert).markdown;
  // 引用定义跟随它在原文中的前一个块（$$ 公式块），新增段落排在其后
  assert.ok(inserted.endsWith('$$\nx^2\n$$\n\n[gori]: https://example.com/gori\n\n新增的结尾段落。\n'));

  const withDelete = baseline.replace('![1.00](/images/blog/x/a.webp)\n\n', '');
  const deleted = preserver.merge(withDelete).markdown;
  assert.ok(!deleted.includes('a.webp'));
  assert.ok(deleted.includes('| a | b |\n| --- | --- |\n| 1 | 2 |\n\n平移精度 AUC@0.5m'));
});

test('修改的块后面挂着的引用定义追加到文末', () => {
  const preserver = createPreserver(original, baseline);
  const edited = baseline.split('$$\nx^2\n$$').join('$$\ny^2\n$$');
  const { markdown } = preserver.merge(edited);
  assert.ok(markdown.includes('y^2'));
  assert.ok(markdown.trimEnd().endsWith('[gori]: https://example.com/gori'));
});

test('改写的块沿用原文间隔；块类型改变时退回默认空行', () => {
  const source = '说明：\n- a\n- b\n\n结尾。\n';
  const base = '说明：\n\n- a\n- b\n\n结尾。\n';
  const preserver = createPreserver(source, base);

  assert.equal(preserver.merge(base.replace('- a', '- a 改')).markdown, '说明：\n- a 改\n- b\n\n结尾。\n');
  // 列表被改成段落：若仍用单换行会与上一段合并，必须改用空行
  assert.equal(preserver.merge('说明：\n\n改成段落\n\n结尾。\n').markdown, '说明：\n\n改成段落\n\n结尾。\n');
});

test('块数或类型对不上时降级为直接使用编辑器输出', () => {
  const preserver = createPreserver('a\n\nb\n', 'a b\n');
  assert.equal(preserver.enabled, false);
  assert.deepEqual(preserver.merge('a b\n'), { markdown: 'a b\n', preserved: 0, changed: null });
});

test('lineDiff：统计增删行并按上下文合并 hunk', () => {
  const diff = lineDiff('a\nb\nc\nd\ne\nf\ng\nh\ni\nj', 'a\nB\nc\nd\ne\nf\ng\nh\ni\nJ', 1);
  assert.equal(diff.added, 2);
  assert.equal(diff.removed, 2);
  assert.equal(diff.hunks.length, 2);
  assert.deepEqual(
    diff.hunks[0].lines.map((line) => line.type + line.text),
    [' a', '-b', '+B', ' c']
  );
  assert.equal(lineDiff('same', 'same').hunks.length, 0);
});
