import {
  countWords,
  describeTagConflict,
  DESCRIPTION_SOFT_LIMIT,
  findTagConflicts,
  isValidPostSlug,
  LIST_HIDDEN_TAGS,
  RESERVED_SLUGS,
} from './blog-rules.js';

const { createPreserver, lineDiff } = window.BlogPreserve ?? {};

const state = {
  posts: [],
  tags: [],
  siteUrl: 'http://localhost:4321',
  currentSlug: '',
  isNew: false,
  version: null,
  // 磁盘上的正文与元信息快照（最近一次载入或保存）
  disk: { content: '', meta: '' },
  // 按块原样保存的「原文」：通常等于磁盘正文；恢复草稿或从源码模式切回时是那份文本
  working: '',
  preserver: null,
  mode: 'wysiwyg',
  editor: null,
  source: null,
  isDirty: false,
  isZen: false,
  dialogMode: '',
  tagValues: [],
  tagHighlight: -1,
  externalChange: false,
  pendingDraft: null,
  query: '',
};

const $ = (selector) => document.querySelector(selector);

const elements = {
  shell: $('#editor-shell'),
  status: $('#status'),
  stats: $('#stats'),
  banners: $('#banners'),
  postList: $('#post-list'),
  postSearch: $('#post-search'),
  newPost: $('#new-post'),
  savePost: $('#save-post'),
  deletePost: $('#delete-post'),
  previewSite: $('#preview-site'),
  form: $('#post-form'),
  metadataToggle: $('#metadata-toggle'),
  metadataSummary: $('#metadata-summary'),
  slug: $('#slug'),
  slugHint: $('#slug-hint'),
  title: $('#title'),
  description: $('#description'),
  descriptionCount: $('#description-count'),
  pubDate: $('#pubDate'),
  updatedDate: $('#updatedDate'),
  updatedNow: $('#updated-now'),
  updatedHint: $('#updated-hint'),
  draft: $('#draft'),
  tagField: $('#tag-field'),
  tagChips: $('#tag-chips'),
  tagInput: $('#tag-input'),
  tagSuggestions: $('#tag-suggestions'),
  tagHint: $('#tag-hint'),
  image: $('#image'),
  imageOptions: $('#image-options'),
  content: $('#content'),
  source: $('#source'),
  currentTitle: $('#current-title'),
  currentPath: $('#current-path'),
  slugLabel: $('#slug-label'),
  assetInput: $('#asset-input'),
  dialog: $('#insert-dialog'),
  dialogForm: $('#insert-form'),
  dialogKicker: $('#dialog-kicker'),
  dialogTitle: $('#dialog-title'),
  dialogTextLabel: $('#dialog-text-label'),
  dialogUrlLabel: $('#dialog-url-label'),
  dialogText: $('#dialog-text'),
  dialogUrl: $('#dialog-url'),
  dialogCancel: $('#dialog-cancel'),
  diffDialog: $('#diff-dialog'),
  diffTitle: $('#diff-title'),
  diffSummary: $('#diff-summary'),
  diffBody: $('#diff-body'),
  diffCancel: $('#diff-cancel'),
  diffConfirm: $('#diff-confirm'),
  conflictDialog: $('#conflict-dialog'),
};

// ---------------------------------------------------------------------------
// 快捷键
// ---------------------------------------------------------------------------

const isMac = /Mac|iPhone|iPad|iPod/.test(navigator.platform);
const platformModLabel = isMac ? '⌘' : 'Ctrl';
const platformAltLabel = isMac ? '⌥' : 'Alt';

const shortcuts = [
  { command: 'save', label: 'Save', keys: ['Mod+S'], scope: 'global' },
  { command: 'diff', label: 'Review changes', keys: ['Mod+Shift+D'], scope: 'global' },
  { command: 'source', label: 'Toggle source mode', keys: ['Mod+/'], scope: 'global' },
  { command: 'zen', label: 'Focus', keys: ['Mod+Shift+Enter'], scope: 'global' },
  { command: 'exit-zen', label: 'Exit Focus', keys: ['Esc'], scope: 'global' },
  { command: 'h1', label: 'Heading 1', keys: ['Alt+1'], scope: 'editor' },
  { command: 'h2', label: 'Heading 2', keys: ['Alt+2'], scope: 'editor' },
  { command: 'h3', label: 'Heading 3', keys: ['Alt+3'], scope: 'editor' },
  { command: 'bold', label: 'Bold', keys: ['Mod+B'], scope: 'editor' },
  { command: 'italic', label: 'Italic', keys: ['Mod+I'], scope: 'editor' },
  { command: 'inline-code', label: 'Inline code', keys: ['Mod+E'], scope: 'editor' },
  { command: 'link', label: 'Link', keys: ['Mod+K'], scope: 'editor' },
  { command: 'image-url', label: 'Image URL', keys: ['Mod+Alt+I'], scope: 'editor' },
  { command: 'upload-image', label: 'Upload image', keys: ['Mod+Alt+U'], scope: 'editor' },
  { command: 'bullet', label: 'Bullet list', keys: ['Mod+Shift+8'], scope: 'editor' },
  { command: 'ordered', label: 'Ordered list', keys: ['Mod+Shift+7'], scope: 'editor' },
  { command: 'task', label: 'Task list', keys: ['Mod+Alt+X'], scope: 'editor' },
  { command: 'quote', label: 'Quote', keys: ['Mod+Alt+Q'], scope: 'editor' },
  { command: 'code', label: 'Code block', keys: ['Mod+Alt+C'], scope: 'editor' },
  { command: 'table', label: 'Table', keys: ['Mod+Alt+L'], scope: 'editor' },
  { command: 'math', label: 'Math block', keys: ['Mod+Alt+M'], scope: 'editor' },
  { command: 'undo', label: 'Undo', keys: ['Mod+Z'], scope: 'editor' },
  { command: 'redo', label: 'Redo', keys: ['Mod+Shift+Z', 'Ctrl+Y'], scope: 'editor' },
];

const shortcutByCommand = new Map(shortcuts.map((shortcut) => [shortcut.command, shortcut]));

const displayShortcut = (shortcut) =>
  shortcut
    .split('+')
    .map((part) => {
      if (part === 'Mod') return platformModLabel;
      if (part === 'Alt') return platformAltLabel;
      if (part === 'Shift') return isMac ? '⇧' : 'Shift';
      return part;
    })
    .join(isMac && !shortcut.includes('Ctrl') ? '' : '+');

const ariaShortcut = (shortcut) => {
  const parts = shortcut.split('+');
  const variants = parts.includes('Mod')
    ? [
        parts.map((part) => (part === 'Mod' ? 'Meta' : part)).join('+'),
        parts.map((part) => (part === 'Mod' ? 'Control' : part)).join('+'),
      ]
    : [parts.join('+')];
  return variants.join(' ');
};

const shortcutMatches = (event, shortcut) => {
  const parts = shortcut.split('+');
  const key = parts.at(-1);
  const wantsMod = parts.includes('Mod');
  const wantsCtrl = parts.includes('Ctrl') || (wantsMod && !isMac);
  const wantsMeta = wantsMod && isMac;
  const wantsAlt = parts.includes('Alt');
  const wantsShift = parts.includes('Shift');
  const keyValue = event.key.length === 1 ? event.key.toUpperCase() : event.key;
  const keyMatches =
    keyValue === key ||
    (key === 'Esc' && event.key === 'Escape') ||
    (key === '/' && event.code === 'Slash') ||
    (key.length === 1 && event.code === `Key${key}`) ||
    (/^\d$/.test(key) && event.code === `Digit${key}`);

  return (
    keyMatches &&
    event.altKey === wantsAlt &&
    event.shiftKey === wantsShift &&
    event.ctrlKey === wantsCtrl &&
    event.metaKey === wantsMeta
  );
};

const findShortcut = (event) =>
  shortcuts.find((shortcut) => shortcut.keys.some((key) => shortcutMatches(event, key)));

const enhanceToolbarShortcuts = () => {
  for (const button of document.querySelectorAll('[data-command]')) {
    const shortcut = shortcutByCommand.get(button.dataset.command);
    if (!shortcut) continue;
    const display = shortcut.keys.map(displayShortcut).join(' / ');
    button.title = `${shortcut.label} (${display})`;
    button.setAttribute('aria-keyshortcuts', shortcut.keys.map(ariaShortcut).join(' '));
  }
};

// ---------------------------------------------------------------------------
// 工具函数
// ---------------------------------------------------------------------------

const debounce = (fn, wait) => {
  let timer;
  const debounced = (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
  debounced.flush = () => {
    clearTimeout(timer);
    fn();
  };
  return debounced;
};

const escapeHtml = (value) =>
  String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#039;');

const setStatus = (message, tone = 'info') => {
  elements.status.textContent = message;
  elements.status.dataset.tone = tone;
};

const request = async (url, options = {}) => {
  const response = await fetch(url, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers ?? {}) },
  });

  const raw = await response.text();
  let payload = {};
  if (raw.trim()) {
    try {
      payload = JSON.parse(raw);
    } catch {
      payload = { error: raw };
    }
  }

  if (!response.ok) {
    const error = new Error(payload.error || payload.errors?.join('；') || 'Request failed');
    error.status = response.status;
    error.payload = payload;
    throw error;
  }

  return payload;
};

const shanghaiOffset = '+08:00';
const dateOnlyPattern = /^\d{4}-\d{2}-\d{2}$/;
const localDateTimePattern = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?$/;
const zonedDateTimePattern = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})$/;
const shanghaiDateTimeFormatter = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
});

const getShanghaiDateTimeParts = (date) =>
  Object.fromEntries(shanghaiDateTimeFormatter.formatToParts(date).map((part) => [part.type, part.value]));

const toDateTimeLocalInput = (value) => {
  if (!value) return '';
  const raw = String(value).trim();
  if (dateOnlyPattern.test(raw)) return `${raw}T00:00:00`;
  if (localDateTimePattern.test(raw)) return raw.length === 16 ? `${raw}:00` : raw;

  const parsed = new Date(raw);
  if (Number.isNaN(parsed.valueOf())) return raw;

  const parts = getShanghaiDateTimeParts(parsed);
  return `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}:${parts.second}`;
};

const fromDateTimeLocalInput = (value) => {
  if (!value) return '';
  const raw = String(value).trim();
  if (dateOnlyPattern.test(raw)) return `${raw}T00:00:00${shanghaiOffset}`;
  if (localDateTimePattern.test(raw)) {
    return `${raw.length === 16 ? `${raw}:00` : raw}${shanghaiOffset}`;
  }
  return raw;
};

const nowDateTimeLocal = () => toDateTimeLocalInput(new Date().toISOString());
const displayDate = (value) => (value ? toDateTimeLocalInput(value).slice(0, 10) : 'no date');

const isHttpUrl = (value) => {
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:';
  } catch {
    return false;
  }
};

const isLocalImageUrl = (value) => {
  if (!value.startsWith('/images/') || value.includes('\\')) return false;
  const pathOnly = value.split(/[?#]/)[0];
  return !pathOnly.split('/').some((segment) => segment === '..');
};

const isImageUrl = (value) => isHttpUrl(value) || isLocalImageUrl(value);

const imageTypeByExt = {
  png: 'image/png',
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  webp: 'image/webp',
  gif: 'image/gif',
  svg: 'image/svg+xml',
};

// ---------------------------------------------------------------------------
// 正文：按块原样保存与是否已修改
// ---------------------------------------------------------------------------

/** 把一段 Markdown 载入可视化编辑器，并以它为「原文」重建 preserver */
const loadContentIntoEditor = (text) => {
  state.working = text ?? '';
  state.editor.setMarkdown(state.working);
  state.preserver = createPreserver(state.working, state.editor.getMarkdown());
};

/** 当前应写入磁盘的正文 */
const contentToSave = () => {
  if (state.mode === 'source') return state.source.getValue();
  const current = state.editor.getMarkdown();
  if (current === state.preserver.baseline) return state.working;
  return state.preserver.merge(current).markdown;
};

const contentChanged = () => {
  if (state.mode === 'source') return state.source.getValue() !== state.disk.content;
  return state.editor.getMarkdown() !== state.preserver?.baseline || state.working !== state.disk.content;
};

const formData = () => ({
  title: elements.title.value.trim(),
  description: elements.description.value.trim(),
  pubDate: fromDateTimeLocalInput(elements.pubDate.value),
  updatedDate: fromDateTimeLocalInput(elements.updatedDate.value),
  tags: [...state.tagValues],
  draft: elements.draft.checked,
  image: elements.image.value.trim(),
});

const metaSnapshot = () => JSON.stringify({ slug: elements.slug.value.trim(), ...formData() });

const setDirty = (value) => {
  state.isDirty = value;
  elements.shell.classList.toggle('is-dirty', value);
};

const updateStats = () => {
  const text = state.mode === 'source' ? state.source.getValue() : state.editor?.getMarkdown() ?? '';
  const { cjk, words, minutes } = countWords(text);
  const parts = [];
  if (cjk) parts.push(`${cjk.toLocaleString()} 字`);
  if (words) parts.push(`${words.toLocaleString()} 词`);
  parts.push(`约 ${minutes} 分钟`);
  elements.stats.textContent = parts.join(' · ');
};

const draftKey = () => `blog-editor:draft:${state.isNew ? '__new__' : state.currentSlug}`;

const saveDraftNow = () => {
  if (!state.isDirty || (!state.isNew && !state.currentSlug)) return;
  try {
    localStorage.setItem(
      draftKey(),
      JSON.stringify({
        savedAt: Date.now(),
        version: state.version,
        slug: elements.slug.value.trim(),
        data: formData(),
        content: contentToSave(),
      })
    );
  } catch {
    // 存储不可用时静默跳过：草稿只是兜底
  }
};

const scheduleDraftSave = debounce(saveDraftNow, 1000);

const clearDraft = (key = draftKey()) => {
  try {
    localStorage.removeItem(key);
  } catch {
    // ignore
  }
};

const readDraft = () => {
  try {
    return JSON.parse(localStorage.getItem(draftKey()) ?? 'null');
  } catch {
    return null;
  }
};

const recomputeDirty = debounce(() => {
  if (!state.editor) return;
  const dirty = contentChanged() || metaSnapshot() !== state.disk.meta;
  setDirty(dirty);
  if (dirty) {
    setStatus('unsaved changes', 'loading');
    scheduleDraftSave();
  }
  updateStats();
  renderMetadataSummary();
}, 150);

// ---------------------------------------------------------------------------
// 横幅提示（原样保存降级 / 外部修改 / 本地草稿）
// ---------------------------------------------------------------------------

const banner = ({ tone, text, actions = [] }) => {
  const node = document.createElement('div');
  node.className = `banner banner-${tone}`;
  node.innerHTML = `<p>${text}</p>`;
  const group = document.createElement('div');
  group.className = 'banner-actions';
  for (const action of actions) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = action.primary ? 'primary-action compact' : 'ghost compact';
    button.textContent = action.label;
    button.addEventListener('click', action.run);
    group.append(button);
  }
  node.append(group);
  return node;
};

const renderBanners = () => {
  elements.banners.replaceChildren();

  if (state.pendingDraft) {
    const minutes = Math.max(1, Math.round((Date.now() - state.pendingDraft.savedAt) / 60000));
    elements.banners.append(
      banner({
        tone: 'info',
        text: `发现 ${minutes} 分钟前未保存的本地草稿。`,
        actions: [
          { label: '丢弃', run: discardDraft },
          { label: '恢复草稿', run: restoreDraft, primary: true },
        ],
      })
    );
  }

  if (state.externalChange) {
    elements.banners.append(
      banner({
        tone: 'warning',
        text: '磁盘上的文件已被外部修改（agent、git 或其他编辑器）。',
        actions: [
          {
            label: '忽略',
            run: () => {
              state.externalChange = false;
              renderBanners();
            },
          },
          { label: '重新载入', run: reloadFromDisk, primary: true },
        ],
      })
    );
  }

  if (state.mode === 'wysiwyg' && state.preserver && !state.preserver.enabled) {
    elements.banners.append(
      banner({
        tone: 'warning',
        text: '这篇文章的结构无法与编辑器逐块对应，保存时整篇会使用编辑器重新生成的 Markdown。需要逐字保留格式时，请切换到 Source 模式编辑。',
      })
    );
  }
};

const restoreDraft = () => {
  const draft = state.pendingDraft;
  if (!draft) return;
  state.pendingDraft = null;
  fillForm({ slug: state.isNew ? draft.slug : state.currentSlug, data: draft.data });
  setMode('wysiwyg', { sync: false });
  loadContentIntoEditor(draft.content);
  renderBanners();
  recomputeDirty.flush();
  setStatus('已恢复本地草稿', 'success');
};

const discardDraft = () => {
  state.pendingDraft = null;
  clearDraft();
  renderBanners();
  setStatus('已丢弃本地草稿', 'info');
};

const offerDraftRestore = () => {
  const draft = readDraft();
  if (!draft) return;
  const sameContent = draft.content === state.disk.content;
  const sameMeta = JSON.stringify({ slug: draft.slug, ...draft.data }) === state.disk.meta;
  if (sameContent && sameMeta) {
    clearDraft();
    return;
  }
  state.pendingDraft = draft;
  renderBanners();
};

// ---------------------------------------------------------------------------
// 表单
// ---------------------------------------------------------------------------

const autoGrow = (textarea) => {
  textarea.style.height = 'auto';
  textarea.style.height = `${textarea.scrollHeight}px`;
};

const otherPostsTags = () => state.tags;

const renderTags = () => {
  const conflicts = findTagConflicts(state.tagValues, otherPostsTags());
  const conflicted = new Set(conflicts.map((conflict) => conflict.tag));

  elements.tagChips.replaceChildren(
    ...state.tagValues.map((tag, index) => {
      const chip = document.createElement('span');
      chip.className = 'tag-chip-edit';
      if (conflicted.has(tag)) chip.classList.add('is-conflict');
      if (LIST_HIDDEN_TAGS.includes(tag)) chip.classList.add('is-category');
      chip.textContent = tag;
      const remove = document.createElement('button');
      remove.type = 'button';
      remove.className = 'tag-remove';
      remove.setAttribute('aria-label', `移除标签 ${tag}`);
      remove.textContent = '×';
      remove.addEventListener('click', () => {
        state.tagValues.splice(index, 1);
        renderTags();
        recomputeDirty();
        elements.tagInput.focus();
      });
      chip.append(remove);
      return chip;
    })
  );

  const hints = conflicts.map(describeTagConflict);
  const categories = state.tagValues.filter((tag) => LIST_HIDDEN_TAGS.includes(tag));
  if (categories.length > 0) {
    hints.push(`${categories.join('、')} 是栏目型标签，首页和归档列表中不显示`);
  }
  elements.tagHint.textContent = hints.join('；');
  elements.tagHint.classList.toggle('is-error', conflicts.length > 0);
};

const addTag = (raw) => {
  const tag = String(raw ?? '').trim();
  if (!tag) return;
  if (!state.tagValues.includes(tag)) state.tagValues.push(tag);
  elements.tagInput.value = '';
  hideTagSuggestions();
  renderTags();
  recomputeDirty();
};

const tagSuggestions = () => {
  const query = elements.tagInput.value.trim().toLowerCase();
  if (!query) return [];
  return state.tags
    .filter((tag) => !state.tagValues.includes(tag.name) && tag.name.toLowerCase().includes(query))
    .slice(0, 8);
};

const hideTagSuggestions = () => {
  elements.tagSuggestions.hidden = true;
  elements.tagInput.setAttribute('aria-expanded', 'false');
  state.tagHighlight = -1;
};

const renderTagSuggestions = () => {
  const items = tagSuggestions();
  if (items.length === 0) {
    hideTagSuggestions();
    return;
  }
  elements.tagSuggestions.replaceChildren(
    ...items.map((tag, index) => {
      const item = document.createElement('li');
      item.role = 'option';
      item.className = index === state.tagHighlight ? 'is-active' : '';
      item.innerHTML = `<span>${escapeHtml(tag.name)}</span><small>${tag.count}</small>`;
      item.addEventListener('mousedown', (event) => {
        event.preventDefault();
        addTag(tag.name);
      });
      return item;
    })
  );
  elements.tagSuggestions.hidden = false;
  elements.tagInput.setAttribute('aria-expanded', 'true');
};

const renderDescriptionCount = () => {
  const length = [...elements.description.value.trim()].length;
  elements.descriptionCount.textContent = `${length} / ${DESCRIPTION_SOFT_LIMIT}`;
  elements.descriptionCount.classList.toggle('is-over', length > DESCRIPTION_SOFT_LIMIT);
};

const renderUpdatedHint = () => {
  const pub = elements.pubDate.value.slice(0, 10);
  const updated = elements.updatedDate.value.slice(0, 10);
  elements.updatedHint.textContent =
    updated && updated === pub ? '与发布日期是同一天，线上不显示「更新于」' : '';
};

const renderSlugHint = () => {
  if (!state.isNew) {
    elements.slugHint.textContent = '';
    return;
  }
  const slug = elements.slug.value.trim();
  let message = '';
  if (!slug) message = '';
  else if (RESERVED_SLUGS.includes(slug)) message = `「${slug}」是保留路由，不能使用`;
  else if (!isValidPostSlug(slug)) message = '只能使用小写字母、数字和连字符';
  else if (state.posts.some((post) => post.slug === slug)) message = '已存在同名文章';
  elements.slugHint.textContent = message;
  elements.slugHint.classList.toggle('is-error', Boolean(message));
};

const renderMetadataSummary = () => {
  const data = formData();
  const parts = [data.title || '未命名', displayDate(data.pubDate)];
  if (data.tags.length) parts.push(data.tags.slice(0, 4).join(', ') + (data.tags.length > 4 ? ' …' : ''));
  if (data.draft) parts.push('draft');
  elements.metadataSummary.textContent = parts.join(' · ');
};

const setMetadataCollapsed = (collapsed, { remember = true } = {}) => {
  elements.form.classList.toggle('is-collapsed', collapsed);
  elements.metadataToggle.setAttribute('aria-expanded', String(!collapsed));
  if (remember) {
    try {
      localStorage.setItem('blog-editor:metadata-collapsed', collapsed ? '1' : '0');
    } catch {
      // ignore
    }
  }
};

const preferredMetadataCollapsed = () => {
  try {
    return localStorage.getItem('blog-editor:metadata-collapsed') !== '0';
  } catch {
    return true;
  }
};

const updateChrome = () => {
  const slug = state.currentSlug || elements.slug.value.trim();
  const title = elements.title.value.trim() || (state.isNew ? 'New draft' : 'Select a post');
  elements.currentTitle.textContent = title;
  elements.currentPath.textContent = slug ? `src/content/blog/${slug}.md` : 'src/content/blog';
  elements.slugLabel.textContent = slug ? `${slug}.md` : 'unsaved.md';
  elements.deletePost.disabled = state.isNew || !state.currentSlug;
  elements.previewSite.disabled = state.isNew || !state.currentSlug;
};

const fillForm = ({ slug, data }) => {
  elements.slug.value = slug ?? '';
  elements.slug.disabled = !state.isNew;
  elements.title.value = data.title ?? '';
  elements.description.value = data.description ?? '';
  elements.pubDate.value = toDateTimeLocalInput(data.pubDate) || nowDateTimeLocal();
  elements.updatedDate.value = toDateTimeLocalInput(data.updatedDate);
  elements.draft.checked = Boolean(data.draft);
  elements.image.value = data.image ?? '';
  state.tagValues = [...(data.tags ?? [])];
  renderTags();
  renderDescriptionCount();
  renderUpdatedHint();
  renderSlugHint();
  renderMetadataSummary();
  updateChrome();
  requestAnimationFrame(() => {
    autoGrow(elements.title);
    autoGrow(elements.description);
  });
};

const loadAssetOptions = async () => {
  elements.imageOptions.replaceChildren();
  if (state.isNew || !state.currentSlug) return;
  try {
    const { images } = await request(`/api/assets?slug=${encodeURIComponent(state.currentSlug)}`);
    elements.imageOptions.replaceChildren(
      ...images.map((url) => Object.assign(document.createElement('option'), { value: url }))
    );
  } catch {
    // 列表只是辅助，失败不影响编辑
  }
};

// ---------------------------------------------------------------------------
// 文件列表
// ---------------------------------------------------------------------------

const filteredPosts = () => {
  const query = state.query.trim().toLowerCase();
  if (!query) return state.posts;
  return state.posts.filter((post) =>
    [post.title, post.slug, ...(post.tags ?? [])].some((value) => String(value).toLowerCase().includes(query))
  );
};

const renderList = () => {
  const posts = filteredPosts();
  elements.postList.replaceChildren();

  if (posts.length === 0) {
    elements.postList.innerHTML = `<p class="empty-state">${state.posts.length ? '没有匹配的文章' : 'No markdown files yet.'}</p>`;
    return;
  }

  for (const post of posts) {
    const button = document.createElement('button');
    button.type = 'button';
    button.role = 'listitem';
    button.dataset.slug = post.slug;
    button.className = `file-row${post.slug === state.currentSlug && !state.isNew ? ' is-active' : ''}`;
    button.innerHTML = `
      <span class="file-title">${escapeHtml(post.title || 'Untitled')}</span>
      <span class="file-meta">
        <time>${escapeHtml(displayDate(post.pubDate))}</time>
        ${post.draft ? '<b>draft</b>' : ''}
        <span class="file-slug">${escapeHtml(post.slug)}</span>
      </span>
    `;
    button.addEventListener('click', () => loadPost(post.slug));
    elements.postList.append(button);
  }
};

const refreshPosts = async () => {
  const payload = await request('/api/posts');
  state.posts = payload.posts ?? [];
  renderList();
};

const refreshTags = async () => {
  try {
    const payload = await request('/api/tags');
    state.tags = payload.tags ?? [];
    renderTags();
  } catch {
    // 标签补全只是辅助
  }
};

// ---------------------------------------------------------------------------
// 载入 / 新建 / 保存 / 删除
// ---------------------------------------------------------------------------

const confirmDiscard = () => {
  if (!state.isDirty) return true;
  return confirm('当前修改尚未保存（已存为本地草稿，之后可以恢复）。确定离开？');
};

const applyPost = (post) => {
  state.currentSlug = post.slug;
  state.version = post.version;
  state.externalChange = false;
  state.pendingDraft = null;
  fillForm(post);
  setMode('wysiwyg', { sync: false });
  loadContentIntoEditor(post.content);
  state.disk = { content: post.content, meta: metaSnapshot() };
  setDirty(false);
  updateStats();
  renderBanners();
};

const loadPost = async (slug, { force = false } = {}) => {
  if (!force && !confirmDiscard()) return;
  if (state.isDirty) saveDraftNow();
  setStatus(`loading ${slug}.md…`, 'loading');

  try {
    const post = await request(`/api/posts/${slug}`);
    state.isNew = false;
    applyPost(post);
    setMetadataCollapsed(preferredMetadataCollapsed(), { remember: false });
    renderList();
    offerDraftRestore();
    loadAssetOptions();
    setStatus(`loaded ${slug}.md`, 'success');
  } catch (error) {
    setStatus(error.message, 'error');
  }
};

const reloadFromDisk = async () => {
  if (state.isDirty) saveDraftNow();
  await loadPost(state.currentSlug, { force: true });
  setStatus('已载入磁盘上的最新版本；之前的修改保存在本地草稿中', 'info');
};

const newPost = () => {
  if (!confirmDiscard()) return;
  if (state.isDirty) saveDraftNow();
  state.isNew = true;
  state.currentSlug = '';
  state.version = null;
  state.externalChange = false;
  state.pendingDraft = null;
  const template = 'Start writing here.\n';
  fillForm({
    slug: '',
    data: { title: '', description: '', pubDate: nowDateTimeLocal(), updatedDate: '', tags: [], draft: true, image: '' },
  });
  setMode('wysiwyg', { sync: false });
  loadContentIntoEditor(template);
  state.disk = { content: template, meta: metaSnapshot() };
  setDirty(false);
  setMetadataCollapsed(false, { remember: false });
  renderList();
  renderBanners();
  offerDraftRestore();
  elements.imageOptions.replaceChildren();
  setStatus('new draft', 'info');
  elements.slug.focus();
};

const buildPayload = () => ({
  slug: state.isNew ? elements.slug.value.trim() : state.currentSlug,
  isNew: state.isNew,
  data: formData(),
  content: contentToSave(),
});

const validateClient = (payload) => {
  const errors = [];
  if (RESERVED_SLUGS.includes(payload.slug)) {
    errors.push(`slug "${payload.slug}" is a reserved blog route`);
  } else if (!isValidPostSlug(payload.slug)) {
    errors.push('slug must use lowercase letters, numbers, and hyphens only');
  } else if (state.isNew && state.posts.some((post) => post.slug === payload.slug)) {
    errors.push(`${payload.slug}.md already exists`);
  }
  if (!payload.data.title) errors.push('title is required');
  if (!payload.data.description) errors.push('description is required');
  if (!payload.data.pubDate) errors.push('pubDate is required');
  errors.push(...findTagConflicts(payload.data.tags, otherPostsTags()).map(describeTagConflict));
  return errors;
};

const renderDiff = (before, after) => {
  const diff = lineDiff(before, after);
  const fragment = document.createDocumentFragment();

  if (diff.hunks.length === 0) {
    fragment.append(Object.assign(document.createElement('p'), { className: 'empty-state', textContent: '没有改动' }));
  }

  for (const hunk of diff.hunks) {
    const block = document.createElement('div');
    block.className = 'diff-hunk';
    for (const line of hunk.lines) {
      const row = document.createElement('div');
      row.className = `diff-line diff-${line.type === '+' ? 'add' : line.type === '-' ? 'del' : 'ctx'}`;
      row.innerHTML = `<span class="diff-no">${line.oldNo ?? ''}</span><span class="diff-no">${line.newNo ?? ''}</span><span class="diff-sign">${line.type}</span><span class="diff-text">${escapeHtml(line.text) || ' '}</span>`;
      block.append(row);
    }
    fragment.append(block);
  }

  elements.diffBody.replaceChildren(fragment);
  return diff;
};

/** 打开保存前预览；用户确认返回 true */
const showDiffDialog = ({ before, after }) =>
  new Promise((resolve) => {
    const diff = renderDiff(before, after);
    const preserveNote =
      state.mode === 'source'
        ? 'Source 模式：逐字写回'
        : state.preserver?.enabled
          ? '未改动的段落按原文保留'
          : '整篇使用编辑器输出';
    elements.diffTitle.textContent = state.isNew ? `新建 ${elements.slug.value.trim()}.md` : `保存 ${state.currentSlug}.md`;
    elements.diffSummary.innerHTML = `<span class="diff-add-count">+${diff.added}</span> <span class="diff-del-count">−${diff.removed}</span> 行 · ${preserveNote}`;

    const finish = (value) => {
      elements.diffDialog.close();
      elements.diffConfirm.removeEventListener('click', onConfirm);
      elements.diffCancel.removeEventListener('click', onCancel);
      elements.diffDialog.removeEventListener('cancel', onCancel);
      elements.diffDialog.removeEventListener('keydown', onKey);
      resolve(value);
    };
    const onConfirm = () => finish(true);
    const onCancel = (event) => {
      event?.preventDefault?.();
      finish(false);
    };
    const onKey = (event) => {
      if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        finish(true);
      }
    };

    elements.diffConfirm.addEventListener('click', onConfirm);
    elements.diffCancel.addEventListener('click', onCancel);
    elements.diffDialog.addEventListener('cancel', onCancel);
    elements.diffDialog.addEventListener('keydown', onKey);
    elements.diffDialog.showModal();
    elements.diffConfirm.focus();
  });

const showConflictDialog = () =>
  new Promise((resolve) => {
    const onClick = (event) => {
      const choice = event.target.closest('[data-choice]')?.dataset.choice;
      if (!choice) return;
      elements.conflictDialog.removeEventListener('click', onClick);
      elements.conflictDialog.close();
      resolve(choice);
    };
    elements.conflictDialog.addEventListener('click', onClick);
    elements.conflictDialog.addEventListener('cancel', () => resolve('cancel'), { once: true });
    elements.conflictDialog.showModal();
  });

const commitSave = async (payload, { force = false } = {}) => {
  const url = payload.isNew ? '/api/posts' : `/api/posts/${payload.slug}`;
  const method = payload.isNew ? 'POST' : 'PUT';
  const draftKeyBeforeSave = draftKey();
  setStatus('saving…', 'loading');

  let saved;
  try {
    saved = await request(url, {
      method,
      body: JSON.stringify({ ...payload, baseVersion: state.version, force }),
    });
  } catch (error) {
    if (error.status === 409 && error.payload?.conflict) {
      setStatus('文件已被外部修改', 'error');
      const choice = await showConflictDialog();
      if (choice === 'overwrite') return commitSave(payload, { force: true });
      if (choice === 'reload') await reloadFromDisk();
      return;
    }
    setStatus(error.message, 'error');
    return;
  }

  // 保存后不重载编辑器（保留光标与滚动位置），只把基准切到刚写入的磁盘内容
  const wasNew = state.isNew;
  state.isNew = false;
  state.currentSlug = saved.slug;
  state.version = saved.version;
  state.externalChange = false;
  if (state.mode === 'wysiwyg') {
    state.working = saved.content;
    state.preserver = createPreserver(saved.content, state.editor.getMarkdown());
  }
  fillForm(saved);
  state.disk = { content: saved.content, meta: metaSnapshot() };
  setDirty(false);
  clearDraft(draftKeyBeforeSave);
  renderBanners();
  await refreshPosts();
  refreshTags();
  if (wasNew) loadAssetOptions();
  setStatus(`saved ${new Date().toLocaleTimeString()}`, 'success');
};

const savePost = async () => {
  if (!state.editor) return;
  const payload = buildPayload();
  const errors = validateClient(payload);
  if (errors.length > 0) {
    setStatus(errors.join('；'), 'error');
    if (elements.form.classList.contains('is-collapsed')) setMetadataCollapsed(false, { remember: false });
    return;
  }

  setStatus('preparing preview…', 'loading');
  let preview;
  try {
    preview = await request('/api/preview', { method: 'POST', body: JSON.stringify(payload) });
  } catch (error) {
    setStatus(error.message, 'error');
    return;
  }
  if (preview.errors?.length) {
    setStatus(preview.errors.join('；'), 'error');
    return;
  }
  if (!state.isNew && preview.before === preview.after) {
    setStatus('没有需要保存的改动', 'info');
    return;
  }

  // 每次保存都先确认改动
  const confirmed = await showDiffDialog(preview);
  if (!confirmed) {
    setStatus('已取消保存', 'info');
    return;
  }
  await commitSave(payload);
};

const deletePost = async () => {
  if (state.isNew || !state.currentSlug) {
    setStatus('nothing to delete', 'info');
    return;
  }
  if (!confirmDiscard()) return;

  const confirmed = confirm(`Move ${state.currentSlug}.md to .trash/blog/?`);
  if (!confirmed) return;

  setStatus(`moving ${state.currentSlug}.md…`, 'loading');
  try {
    const payload = await request(`/api/posts/${state.currentSlug}`, { method: 'DELETE' });
    clearDraft();
    state.currentSlug = '';
    setDirty(false);
    await refreshPosts();
    refreshTags();

    if (state.posts[0]) await loadPost(state.posts[0].slug, { force: true });
    else newPost();

    setStatus(`moved to ${payload.trashPath}`, 'success');
  } catch (error) {
    setStatus(error.message, 'error');
  }
};

const checkExternalChange = async () => {
  if (state.isNew || !state.currentSlug || state.externalChange) return;
  try {
    const post = await request(`/api/posts/${state.currentSlug}`);
    if (post.version !== state.version) {
      state.externalChange = true;
      renderBanners();
    }
  } catch {
    // 文件被删除等情况在保存时会给出明确错误
  }
};

const openSitePreview = () => {
  if (state.isNew || !state.currentSlug) return;
  window.open(`${state.siteUrl}/blog/${state.currentSlug}/`, '_blank', 'noopener');
};

// ---------------------------------------------------------------------------
// 图片与插入
// ---------------------------------------------------------------------------

const uploadAsset = async (file) => {
  const slug = state.currentSlug || elements.slug.value.trim();
  if (!isValidPostSlug(slug)) {
    throw new Error('set a valid slug before uploading image');
  }

  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  const response = await fetch(
    `/api/assets?slug=${encodeURIComponent(slug)}&filename=${encodeURIComponent(file.name)}`,
    {
      method: 'POST',
      headers: { 'Content-Type': file.type || imageTypeByExt[ext] || 'application/octet-stream' },
      body: file,
    }
  );

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || 'image upload failed');
  }

  loadAssetOptions();
  return payload;
};

const insertMarkdown = (markdown, inline = false) => {
  state.editor?.insertMarkdown(markdown, inline);
};

const openInsertDialog = (mode) => {
  state.dialogMode = mode;
  const isImage = mode === 'image-url';
  elements.dialogKicker.textContent = isImage ? 'insert image' : 'insert link';
  elements.dialogTitle.textContent = isImage ? 'Image' : 'Link';
  elements.dialogTextLabel.textContent = isImage ? 'Alt text（图片说明）' : 'Link text';
  elements.dialogUrlLabel.textContent = isImage ? 'Image URL' : 'URL';
  elements.dialogText.value = isImage ? '' : state.editor?.getSelectionText() ?? '';
  elements.dialogUrl.value = '';
  elements.dialogUrl.placeholder = isImage ? '/images/blog/post/image.webp' : 'https://example.com';
  elements.dialog.showModal();
  (elements.dialogText.value ? elements.dialogUrl : elements.dialogText).focus();
};

const closeInsertDialog = () => {
  elements.dialog.close();
  state.dialogMode = '';
  state.editor?.focus();
};

const submitInsertDialog = () => {
  const text = elements.dialogText.value.trim();
  const url = elements.dialogUrl.value.trim();
  if (!url) {
    setStatus('URL is required', 'error');
    return;
  }

  if (state.dialogMode === 'image-url') {
    if (!isImageUrl(url)) {
      setStatus('image URL must start with http://, https://, or /images/', 'error');
      return;
    }
    insertMarkdown(`![${text || 'image'}](${url})\n`);
    setStatus('image inserted', 'success');
  } else {
    if (!isHttpUrl(url)) {
      setStatus('link URL must start with http:// or https://', 'error');
      return;
    }
    insertMarkdown(`[${text || url}](${url})`, true);
    setStatus('link inserted', 'success');
  }
  closeInsertDialog();
};

const uploadSelectedAsset = async (file) => {
  if (!file) return;
  setStatus(`uploading ${file.name}…`, 'loading');
  try {
    const payload = await uploadAsset(file);
    const alt = file.name.replace(/\.[^.]+$/, '') || 'image';
    insertMarkdown(`![${alt}](${payload.url})\n`);
    setStatus(`uploaded ${payload.url}`, 'success');
  } catch (error) {
    setStatus(error.message, 'error');
  } finally {
    elements.assetInput.value = '';
  }
};

// ---------------------------------------------------------------------------
// 模式与命令
// ---------------------------------------------------------------------------

const ensureSourceEditor = () => {
  if (!state.source) {
    state.source = window.BlogMilkdown.createSourceEditor({
      root: elements.source,
      onChange: () => recomputeDirty(),
    });
  }
  return state.source;
};

/**
 * 切换可视化 / 源码模式。
 * sync=false 用于载入文章时只切换界面、不搬运内容。
 */
const setMode = (mode, { sync = true } = {}) => {
  if (mode === state.mode && sync) return;

  if (mode === 'source') {
    const text = sync ? contentToSave() : state.working;
    ensureSourceEditor().setValue(text);
    state.mode = 'source';
  } else {
    if (state.mode === 'source' && sync) {
      loadContentIntoEditor(state.source.getValue());
    }
    state.mode = 'wysiwyg';
  }

  const isSource = state.mode === 'source';
  elements.content.hidden = isSource;
  elements.source.hidden = !isSource;
  elements.shell.classList.toggle('is-source', isSource);
  document.querySelector('[data-command="source"]')?.setAttribute('aria-pressed', String(isSource));
  for (const group of document.querySelectorAll('[data-requires="wysiwyg"] button')) {
    group.disabled = isSource;
  }
  renderBanners();
  if (sync) {
    recomputeDirty();
    (isSource ? state.source : state.editor)?.focus();
    setStatus(isSource ? 'source mode：逐字编辑 Markdown' : 'visual mode', 'info');
  }
};

const toggleZen = (force) => {
  state.isZen = typeof force === 'boolean' ? force : !state.isZen;
  elements.shell.classList.toggle('is-zen', state.isZen);
  setStatus(state.isZen ? 'focus mode' : 'focus mode exited', 'info');
  (state.mode === 'source' ? state.source : state.editor)?.focus();
};

const editorCommands = new Set(['bold', 'italic', 'inline-code', 'h1', 'h2', 'h3', 'bullet', 'ordered', 'quote', 'code', 'table']);

const snippets = {
  task: '- [ ] 待办事项\n',
  math: '$$\nE = mc^2\n$$\n',
};

const runCommand = (command) => {
  switch (command) {
    case 'save':
      savePost();
      return;
    case 'diff':
      savePost();
      return;
    case 'source':
      setMode(state.mode === 'source' ? 'wysiwyg' : 'source');
      return;
    case 'zen':
      toggleZen(true);
      return;
    case 'exit-zen':
      toggleZen(false);
      return;
    default:
      break;
  }

  if (state.mode === 'source') {
    setStatus('Source 模式下请直接编辑 Markdown', 'info');
    return;
  }

  if (editorCommands.has(command)) state.editor?.run(command);
  else if (command === 'link') openInsertDialog('link');
  else if (command === 'image-url') openInsertDialog('image-url');
  else if (command === 'upload-image') elements.assetInput.click();
  else if (command === 'undo') state.editor?.undo();
  else if (command === 'redo') state.editor?.redo();
  else if (snippets[command]) insertMarkdown(snippets[command]);
};

const isDialogOpen = () =>
  elements.dialog.open || elements.diffDialog.open || elements.conflictDialog.open;

const isMetadataTarget = (target) => Boolean(target.closest?.('#post-form') || target.closest?.('.app-dialog'));
const isEditorTarget = (target) => Boolean(target.closest?.('.milkdown-host'));

// 全局快捷键在捕获阶段处理并阻止继续传播，避免 CodeMirror（Mod-/ 注释）或 Milkdown 再处理一次
const handleGlobalShortcut = (event) => {
  if (event.isComposing) return;

  if (elements.dialog.open) {
    if (event.key === 'Escape') {
      event.preventDefault();
      closeInsertDialog();
    }
    return;
  }
  if (isDialogOpen()) return;

  const shortcut = findShortcut(event);
  if (!shortcut || shortcut.scope !== 'global') return;
  if (shortcut.command === 'exit-zen' && !state.isZen) return;

  event.preventDefault();
  event.stopPropagation();
  if (shortcut.command === 'zen' && state.isZen) return;
  runCommand(shortcut.command);
};

// 编辑区快捷键在冒泡阶段处理：Milkdown 自带键位（Mod-B、Mod-Z 等）已处理过的按键直接跳过，避免执行两次
const handleEditorShortcut = (event) => {
  if (event.isComposing || event.defaultPrevented || isDialogOpen()) return;
  const shortcut = findShortcut(event);
  if (!shortcut || shortcut.scope !== 'editor') return;
  if (!isEditorTarget(event.target) || isMetadataTarget(event.target)) return;

  event.preventDefault();
  runCommand(shortcut.command);
};

// ---------------------------------------------------------------------------
// 启动
// ---------------------------------------------------------------------------

const initEditor = async () => {
  const factory = window.BlogMilkdown?.createEditor;
  if (!factory || !createPreserver) {
    setStatus('Milkdown failed to load', 'error');
    return false;
  }

  state.editor = await factory({
    root: elements.content,
    defaultValue: '',
    onChange: () => recomputeDirty(),
    onUpload: async (file) => {
      const payload = await uploadAsset(file);
      setStatus(`uploaded ${payload.url}`, 'success');
      return payload.url;
    },
  });
  return true;
};

const bindEvents = () => {
  elements.newPost.addEventListener('click', newPost);
  elements.deletePost.addEventListener('click', deletePost);
  elements.previewSite.addEventListener('click', openSitePreview);
  elements.form.addEventListener('submit', (event) => {
    event.preventDefault();
    savePost();
  });
  elements.metadataToggle.addEventListener('click', () =>
    setMetadataCollapsed(!elements.form.classList.contains('is-collapsed'))
  );

  elements.postSearch.addEventListener('input', () => {
    state.query = elements.postSearch.value;
    renderList();
  });
  elements.postList.addEventListener('keydown', (event) => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
    const rows = [...elements.postList.querySelectorAll('.file-row')];
    const index = rows.indexOf(document.activeElement);
    const next = rows[index + (event.key === 'ArrowDown' ? 1 : -1)];
    if (next) {
      event.preventDefault();
      next.focus();
    }
  });

  elements.title.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') event.preventDefault();
  });
  for (const textarea of [elements.title, elements.description]) {
    textarea.addEventListener('input', () => autoGrow(textarea));
  }
  elements.title.addEventListener('input', updateChrome);
  elements.slug.addEventListener('input', () => {
    updateChrome();
    renderSlugHint();
  });
  elements.description.addEventListener('input', renderDescriptionCount);
  elements.pubDate.addEventListener('input', renderUpdatedHint);
  elements.updatedDate.addEventListener('input', renderUpdatedHint);
  elements.updatedNow.addEventListener('click', () => {
    elements.updatedDate.value = nowDateTimeLocal();
    renderUpdatedHint();
    recomputeDirty();
  });
  for (const input of [
    elements.slug,
    elements.title,
    elements.description,
    elements.pubDate,
    elements.updatedDate,
    elements.image,
  ]) {
    input.addEventListener('input', () => recomputeDirty());
  }
  elements.draft.addEventListener('change', () => recomputeDirty());

  elements.tagField.addEventListener('click', (event) => {
    if (event.target === elements.tagField || event.target === elements.tagChips) elements.tagInput.focus();
  });
  elements.tagInput.addEventListener('input', () => {
    const value = elements.tagInput.value;
    if (/[,，]/.test(value)) {
      value.split(/[,，]/).slice(0, -1).forEach(addTag);
      elements.tagInput.value = value.split(/[,，]/).at(-1);
    }
    state.tagHighlight = -1;
    renderTagSuggestions();
  });
  elements.tagInput.addEventListener('keydown', (event) => {
    if (event.isComposing) return;
    const items = tagSuggestions();
    if (event.key === 'ArrowDown' && items.length) {
      event.preventDefault();
      state.tagHighlight = (state.tagHighlight + 1) % items.length;
      renderTagSuggestions();
    } else if (event.key === 'ArrowUp' && items.length) {
      event.preventDefault();
      state.tagHighlight = (state.tagHighlight - 1 + items.length) % items.length;
      renderTagSuggestions();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      addTag(state.tagHighlight >= 0 ? items[state.tagHighlight]?.name : elements.tagInput.value);
    } else if (event.key === 'Backspace' && !elements.tagInput.value && state.tagValues.length) {
      state.tagValues.pop();
      renderTags();
      recomputeDirty();
    } else if (event.key === 'Escape') {
      hideTagSuggestions();
    }
  });
  elements.tagInput.addEventListener('blur', () => {
    if (elements.tagInput.value.trim()) addTag(elements.tagInput.value);
    hideTagSuggestions();
  });

  elements.assetInput.addEventListener('change', () => uploadSelectedAsset(elements.assetInput.files?.[0]));
  elements.dialogCancel.addEventListener('click', closeInsertDialog);
  elements.dialogForm.addEventListener('submit', (event) => {
    event.preventDefault();
    submitInsertDialog();
  });

  document.addEventListener('click', (event) => {
    const button = event.target.closest('[data-command]');
    if (!button || button.disabled) return;
    runCommand(button.dataset.command);
  });
  window.addEventListener('keydown', handleGlobalShortcut, true);
  document.addEventListener('keydown', handleEditorShortcut);
  window.addEventListener('focus', checkExternalChange);
  window.addEventListener('beforeunload', (event) => {
    if (!state.isDirty) return;
    saveDraftNow();
    event.preventDefault();
    event.returnValue = '';
  });
};

const boot = async () => {
  const ready = await initEditor();
  if (!ready) return;

  setStatus('loading posts…', 'loading');
  try {
    const config = await request('/api/config').catch(() => ({}));
    if (config.siteUrl) state.siteUrl = config.siteUrl;
    await Promise.all([refreshPosts(), refreshTags()]);
    if (state.posts[0]) await loadPost(state.posts[0].slug, { force: true });
    else newPost();
  } catch (error) {
    setStatus(error.message, 'error');
  }
};

bindEvents();
enhanceToolbarShortcuts();
await boot();
