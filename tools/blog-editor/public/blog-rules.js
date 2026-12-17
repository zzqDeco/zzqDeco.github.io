// 与站点构建规则对齐的纯函数，server.mjs 与浏览器端 app.js 共用。
// 站点侧的权威实现在 src/lib/blog-core.ts / src/lib/site.ts；test/blog-rules.test.mjs 校验两边一致。

export const RESERVED_SLUGS = ['page', 'tag'];

/** 列表中不展示的栏目型标签（同 src/lib/blog-core.ts 的 LIST_HIDDEN_TAGS） */
export const LIST_HIDDEN_TAGS = ['Deep Reading', 'Paper Reading', 'Code Reading'];

export const SLUG_PATTERN = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export const DESCRIPTION_SOFT_LIMIT = 60;

export function isValidPostSlug(slug) {
  return SLUG_PATTERN.test(slug) && !RESERVED_SLUGS.includes(slug);
}

/** 同 src/lib/blog-core.ts 的 slugifyBlogTag；无法生成 slug 时返回空串而不是抛错 */
export function slugifyBlogTag(tag) {
  return String(tag)
    .trim()
    .toLowerCase()
    .normalize('NFKC')
    .replace(/[^\p{Letter}\p{Number}]+/gu, '-')
    .replace(/-+/g, '-')
    .replace(/^-+|-+$/g, '');
}

/**
 * 找出与已有标签规范化后撞成同一 slug、但写法不同的标签（站点构建会因此失败）。
 * @param {string[]} tags 本篇文章的标签
 * @param {Array<{ name: string, slug: string }>} existing 其他文章的标签
 */
export function findTagConflicts(tags, existing) {
  const bySlug = new Map(existing.map((tag) => [tag.slug, tag.name]));
  const conflicts = [];
  const seen = new Map();

  for (const tag of tags) {
    const slug = slugifyBlogTag(tag);
    if (!slug) {
      conflicts.push({ tag, reason: 'empty-slug' });
      continue;
    }
    const known = bySlug.get(slug);
    if (known && known !== tag) conflicts.push({ tag, existing: known, reason: 'slug-collision' });
    const sibling = seen.get(slug);
    if (sibling && sibling !== tag) conflicts.push({ tag, existing: sibling, reason: 'duplicate' });
    seen.set(slug, tag);
  }

  return conflicts;
}

export function describeTagConflict(conflict) {
  if (conflict.reason === 'empty-slug') return `标签「${conflict.tag}」无法生成 URL`;
  if (conflict.reason === 'duplicate') {
    return `标签「${conflict.tag}」与本篇的「${conflict.existing}」规范化后相同`;
  }
  return `标签「${conflict.tag}」与已有标签「${conflict.existing}」规范化后相同，请统一写法`;
}

/** 中文字数 + 英文词数，以及按 400 字 / 200 词每分钟估算的阅读时间 */
export function countWords(markdown) {
  const text = String(markdown ?? '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\]\([^)]*\)/g, ']')
    .replace(/<[^>]+>/g, ' ');
  const cjk = (text.match(/[\u3400-\u9fff\uf900-\ufaff]/g) ?? []).length;
  const words = (text.replace(/[\u3400-\u9fff\uf900-\ufaff]/g, ' ').match(/[A-Za-z0-9][\w'-]*/g) ?? []).length;
  const minutes = Math.max(1, Math.round(cjk / 400 + words / 200));
  return { cjk, words, minutes };
}
