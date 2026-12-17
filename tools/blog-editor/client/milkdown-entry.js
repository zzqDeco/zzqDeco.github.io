import { Crepe } from '@milkdown/crepe';
import { commandsCtx, editorViewCtx, remarkStringifyOptionsCtx } from '@milkdown/kit/core';
import { redo, undo } from '@milkdown/kit/prose/history';
import { uploadConfig } from '@milkdown/kit/plugin/upload';
import {
  createCodeBlockCommand,
  toggleEmphasisCommand,
  toggleInlineCodeCommand,
  toggleStrongCommand,
  wrapInBlockquoteCommand,
  wrapInBulletListCommand,
  wrapInHeadingCommand,
  wrapInOrderedListCommand,
} from '@milkdown/kit/preset/commonmark';
import { insertTableCommand, remarkGFMPlugin } from '@milkdown/kit/preset/gfm';
import { insert, replaceAll } from '@milkdown/kit/utils';
import { EditorView, basicSetup } from 'codemirror';
import { markdown as markdownLanguage } from '@codemirror/lang-markdown';
import '@milkdown/crepe/theme/common/style.css';
import 'katex/dist/katex.min.css';
import { createPreserver, lineDiff, splitBlocks } from './preserve.js';

// 列表项只有一个段落（或段落 + 嵌套列表）时按紧凑列表输出，避免每项之间被插入空行。
// mdast-util-to-markdown 从后往前尝试 join 规则，追加的规则优先于默认规则。
const isTightItem = (item) =>
  item.children.length <= 1 || (item.children.length === 2 && item.children[1].type === 'list');

const tightListJoin = (_left, _right, parent) => {
  if (parent.type === 'list' && parent.children.every(isTightItem)) return 0;
  if (parent.type === 'listItem' && isTightItem(parent)) return 0;
  return undefined;
};

const commandKeys = {
  bold: () => [toggleStrongCommand.key],
  italic: () => [toggleEmphasisCommand.key],
  'inline-code': () => [toggleInlineCodeCommand.key],
  h1: () => [wrapInHeadingCommand.key, 1],
  h2: () => [wrapInHeadingCommand.key, 2],
  h3: () => [wrapInHeadingCommand.key, 3],
  bullet: () => [wrapInBulletListCommand.key],
  ordered: () => [wrapInOrderedListCommand.key],
  quote: () => [wrapInBlockquoteCommand.key],
  code: () => [createCodeBlockCommand.key, ''],
  table: () => [insertTableCommand.key, { row: 3, col: 2 }],
};

const createEditor = async ({ root, defaultValue = '', onChange, onUpload }) => {
  let suppressChange = false;

  const crepe = new Crepe({
    root,
    defaultValue,
    features: {
      [Crepe.Feature.TopBar]: false,
      // ImageBlock 会把图片宽高比写进 alt（![1.00](...)），导致保存后所有图片说明丢失；
      // 关闭后图片回到 commonmark image 节点，alt 原样保留
      [Crepe.Feature.ImageBlock]: false,
    },
  });

  crepe.editor.config((ctx) => {
    ctx.update(remarkStringifyOptionsCtx, (prev) => ({
      ...prev,
      bullet: '-',
      listItemIndent: 'one',
      rule: '-',
      emphasis: '*',
      strong: '*',
      fences: true,
      join: [...(prev.join ?? []), tightListJoin],
    }));
    // 表格不补空格对齐，与仓库现有写法一致
    ctx.set(remarkGFMPlugin.options.key, { tablePipeAlign: false });
    // 粘贴 / 拖拽图片：走 /api/assets 上传，插入带 alt 的普通 image 节点
    ctx.update(uploadConfig.key, (prev) => ({
      ...prev,
      uploader: async (files, schema) => {
        const images = Array.from(files).filter((file) => file.type.includes('image'));
        return Promise.all(
          images.map(async (file) => {
            const src = await onUpload(file);
            const alt = file.name.replace(/\.[^.]+$/, '') || 'image';
            return schema.nodes.image.createAndFill({ src, alt });
          })
        );
      },
    }));
  });

  crepe.on((listener) => {
    listener.markdownUpdated((_ctx, markdown, previousMarkdown) => {
      if (!suppressChange) onChange?.(markdown, previousMarkdown);
    });
  });

  await crepe.create();

  const view = () => crepe.editor.ctx.get(editorViewCtx);
  // 编辑区直接套用站点正文样式（/site/prose.css 的 .article-body）
  view().dom.classList.add('article-body');

  const focus = () => view().focus();

  const setMarkdown = (markdown) => {
    suppressChange = true;
    crepe.editor.action(replaceAll(markdown ?? '', true));
    // listener 的 markdownUpdated 有防抖，延后解除抑制，避免载入本身被当成修改
    setTimeout(() => {
      suppressChange = false;
    }, 300);
  };

  const insertMarkdown = (markdown, inline = false) => {
    crepe.editor.action(insert(markdown, inline));
    focus();
  };

  const run = (name) => {
    const resolve = commandKeys[name];
    if (!resolve) return false;
    const [key, payload] = resolve();
    const done = crepe.editor.ctx.get(commandsCtx).call(key, payload);
    focus();
    return done;
  };

  const getSelectionText = () => {
    const { state } = view();
    return state.doc.textBetween(state.selection.from, state.selection.to, ' ');
  };

  const runHistory = (direction) => {
    const editorView = view();
    const command = direction === 'redo' ? redo : undo;
    command(editorView.state, editorView.dispatch);
    editorView.focus();
  };

  return {
    crepe,
    view,
    focus,
    getMarkdown: () => crepe.getMarkdown(),
    setMarkdown,
    insertMarkdown,
    run,
    getSelectionText,
    undo: () => runHistory('undo'),
    redo: () => runHistory('redo'),
    destroy: () => crepe.destroy(),
  };
};

// 源码模式：整篇 Markdown 的 CodeMirror 编辑，改动逐字节写回
const createSourceEditor = ({ root, onChange }) => {
  let suppressChange = false;
  const editorView = new EditorView({
    parent: root,
    extensions: [
      basicSetup,
      markdownLanguage(),
      EditorView.lineWrapping,
      EditorView.updateListener.of((update) => {
        if (update.docChanged && !suppressChange) onChange?.(update.state.doc.toString());
      }),
    ],
  });

  return {
    getValue: () => editorView.state.doc.toString(),
    setValue: (value) => {
      suppressChange = true;
      editorView.dispatch({
        changes: { from: 0, to: editorView.state.doc.length, insert: value ?? '' },
      });
      suppressChange = false;
    },
    focus: () => editorView.focus(),
  };
};

window.BlogMilkdown = { createEditor, createSourceEditor };
window.BlogPreserve = { createPreserver, lineDiff, splitBlocks };
