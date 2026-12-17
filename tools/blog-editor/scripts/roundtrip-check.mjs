#!/usr/bin/env node
// Round-trip 回归检查：在真实编辑器页面里对每篇文章执行「载入 → 不修改 → 计算保存输出」，
// 断言与原文字节一致；再模拟「只改一段」，断言 diff 只涉及那一段。
//
// 前置：编辑器服务已启动（npm run editor）。零依赖：用 Node 22 内置 WebSocket 通过 CDP
// 驱动本机 headless Chrome。
//   BLOG_EDITOR_URL  默认 http://127.0.0.1:4322
//   CHROME_PATH      默认按平台查找 Chrome / Chromium
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

const editorUrl = process.env.BLOG_EDITOR_URL ?? 'http://127.0.0.1:4322';
const chromeCandidates = [
  process.env.CHROME_PATH,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
].filter(Boolean);
const chromePath = chromeCandidates.find((candidate) => existsSync(candidate));
if (!chromePath) {
  console.error('找不到 Chrome，请通过 CHROME_PATH 指定。');
  process.exit(2);
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const port = 9300 + Math.floor(Math.random() * 500);
const profile = mkdtempSync(path.join(tmpdir(), 'blog-editor-roundtrip-'));
const chrome = spawn(
  chromePath,
  ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--no-first-run', 'about:blank'],
  { stdio: 'ignore' }
);

const cleanup = async () => {
  chrome.kill();
  await new Promise((resolve) => {
    if (chrome.exitCode !== null) resolve();
    else chrome.once('exit', resolve);
  });
  try {
    rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  } catch {
    // 临时目录清理失败不影响检查结果
  }
};

try {
  let target;
  for (let attempt = 0; attempt < 50 && !target; attempt += 1) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      target = list.find((item) => item.type === 'page');
    } catch {
      // Chrome 尚未就绪
    }
    if (!target) await sleep(200);
  }
  if (!target) throw new Error('Chrome DevTools 未就绪');

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener('open', resolve);
    ws.addEventListener('error', reject);
  });
  let id = 0;
  const pending = new Map();
  ws.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      pending.get(message.id)(message);
      pending.delete(message.id);
    }
  });
  const send = (method, params = {}) =>
    new Promise((resolve) => {
      id += 1;
      pending.set(id, resolve);
      ws.send(JSON.stringify({ id, method, params }));
    });
  const evaluate = async (expression) => {
    const response = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (response.result?.exceptionDetails) {
      throw new Error(response.result.exceptionDetails.exception?.description ?? 'evaluate failed');
    }
    return response.result.result.value;
  };

  await send('Page.enable');
  await send('Page.navigate', { url: editorUrl });
  for (let attempt = 0; attempt < 50; attempt += 1) {
    await sleep(200);
    const ready = await evaluate(`Boolean(window.BlogMilkdown && window.BlogPreserve)`).catch(() => false);
    if (ready) break;
  }
  // 等应用完成首篇载入，检查「打开即误报未保存」
  await sleep(2500);
  const falseDirty = await evaluate(`document.querySelector('#editor-shell').classList.contains('is-dirty')`);

  const report = await evaluate(`(async () => {
    const host = document.createElement('div');
    host.style.cssText = 'position:absolute;left:-10000px;top:0;width:800px';
    document.body.append(host);
    const editor = await window.BlogMilkdown.createEditor({ root: host, onUpload: async () => '' });
    const { createPreserver, lineDiff } = window.BlogPreserve;
    const { posts } = await (await fetch('/api/posts')).json();
    const results = [];

    for (const { slug } of posts) {
      const post = await (await fetch('/api/posts/' + slug)).json();
      const original = post.content;
      editor.setMarkdown(original);
      const baseline = editor.getMarkdown();
      const preserver = createPreserver(original, baseline);
      const current = editor.getMarkdown();
      const saved = current === baseline ? original : preserver.merge(current).markdown;
      const mergedNoEdit = preserver.merge(baseline).markdown;

      // 模拟只改一段：在第一个顶层段落末尾追加文字
      const view = editor.view();
      let paragraphEnd = null;
      view.state.doc.forEach((node, offset) => {
        if (paragraphEnd === null && node.type.name === 'paragraph' && node.textContent.length > 0) {
          paragraphEnd = offset + node.nodeSize - 1;
        }
      });
      let editDiff = null;
      if (paragraphEnd !== null) {
        view.dispatch(view.state.tr.insertText('【改】', paragraphEnd));
        const edited = preserver.merge(editor.getMarkdown()).markdown;
        const diff = lineDiff(original, edited, 0);
        editDiff = { added: diff.added, removed: diff.removed };
      }

      // 模拟改列表：在第一个列表的第一项末尾追加文字，紧凑列表不应被插入空行
      editor.setMarkdown(original);
      const listPreserver = createPreserver(original, editor.getMarkdown());
      const listView = editor.view();
      let listItemEnd = null;
      listView.state.doc.descendants((node, pos) => {
        if (listItemEnd !== null) return false;
        if (node.type.name === 'list_item') {
          const first = node.firstChild;
          if (first && first.type.name === 'paragraph') listItemEnd = pos + 1 + first.nodeSize - 1;
          return false;
        }
        return true;
      });
      let listDiff = null;
      if (listItemEnd !== null) {
        listView.dispatch(listView.state.tr.insertText('【改】', listItemEnd));
        const diff = lineDiff(original, listPreserver.merge(editor.getMarkdown()).markdown, 0);
        listDiff = { added: diff.added, removed: diff.removed, sample: diff.hunks.slice(0, 2).map((hunk) => hunk.lines.map((line) => line.type + line.text).join('\\n')) };
      }

      results.push({
        listDiff,
        slug,
        enabled: preserver.enabled,
        identical: saved === original,
        mergedIdentical: mergedNoEdit === original,
        editDiff,
        altCount: (original.match(/!\\[[^\\]]+\\]\\(/g) ?? []).length,
        altKept: (mergedNoEdit.match(/!\\[[^\\]]+\\]\\(/g) ?? []).length,
      });
    }
    return results;
  })()`);

  ws.close();

  const failures = [];
  for (const row of report) {
    const problems = [];
    if (!row.enabled) problems.push('原样保存降级（块数或类型对不上）');
    if (!row.mergedIdentical) problems.push('未修改时合并结果与原文不一致');
    if (row.editDiff && (row.editDiff.added > 1 || row.editDiff.removed > 1)) {
      problems.push(`只改一段却改动了 +${row.editDiff.added}/-${row.editDiff.removed} 行`);
    }
    if (row.listDiff && row.listDiff.added !== row.listDiff.removed) {
      problems.push(`改列表后行数变化 +${row.listDiff.added}/-${row.listDiff.removed}（紧凑列表被改成松散列表？）`);
    }
    if (problems.length) failures.push({ slug: row.slug, problems });
    if (process.env.DEBUG_SLUG === row.slug) console.log(JSON.stringify(row, null, 2));
  }

  const total = report.length;
  const identical = report.filter((row) => row.mergedIdentical).length;
  const alts = report.reduce((sum, row) => sum + row.altCount, 0);
  const altsKept = report.reduce((sum, row) => sum + row.altKept, 0);
  console.log(`文章总数            ${total}`);
  console.log(`未修改保存字节一致  ${identical}/${total}`);
  console.log(`图片 alt 保留       ${altsKept}/${alts}`);
  console.log(`只改一段的 diff     ${report.filter((row) => row.editDiff && row.editDiff.added <= 1 && row.editDiff.removed <= 1).length}/${report.filter((row) => row.editDiff).length} 篇只动 1 行`);
  const listRows = report.filter((row) => row.listDiff);
  console.log(`改列表后保持紧凑    ${listRows.filter((row) => row.listDiff.added === row.listDiff.removed).length}/${listRows.length} 篇`);
  console.log(`打开即误报未保存    ${falseDirty ? '是' : '否'}`);

  if (failures.length || falseDirty) {
    for (const failure of failures) console.log(`✖ ${failure.slug}: ${failure.problems.join('；')}`);
    process.exitCode = 1;
  } else {
    console.log('✔ round-trip 检查通过');
  }
} catch (error) {
  console.error(error);
  process.exitCode = 2;
} finally {
  await cleanup();
}
