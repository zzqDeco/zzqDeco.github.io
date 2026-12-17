import assert from 'node:assert/strict';
import { test } from 'node:test';

import * as site from '../../../src/lib/blog-core.ts';
import { RESERVED_BLOG_SEGMENTS } from '../../../src/lib/site.ts';
import {
  countWords,
  findTagConflicts,
  isValidPostSlug,
  LIST_HIDDEN_TAGS,
  RESERVED_SLUGS,
  slugifyBlogTag,
} from '../public/blog-rules.js';

test('blog-rules 与站点实现保持一致：slugify / 栏目标签 / 保留路由', () => {
  for (const tag of ['  3D Generation ', 'Paper_Reading / AI', 'ＡＩ-Agent', '强化学习 RL', 'C++', 'Deep Reading']) {
    assert.equal(slugifyBlogTag(tag), site.slugifyBlogTag(tag), tag);
  }
  assert.deepEqual([...LIST_HIDDEN_TAGS].sort(), [...site.LIST_HIDDEN_TAGS].sort());
  assert.deepEqual([...RESERVED_SLUGS].sort(), [...RESERVED_BLOG_SEGMENTS].sort());
});

test('isValidPostSlug：格式 + 保留路由', () => {
  assert.equal(isValidPostSlug('my-post-2'), true);
  assert.equal(isValidPostSlug('My-Post'), false);
  assert.equal(isValidPostSlug('page'), false);
});

test('findTagConflicts：识别与已有标签撞 slug、本篇内重复与无法生成 slug', () => {
  const existing = [{ name: 'Deep Reading', slug: 'deep-reading' }];
  assert.deepEqual(findTagConflicts(['Deep Reading', 'TCP'], existing), []);
  assert.deepEqual(findTagConflicts(['deep reading'], existing), [
    { tag: 'deep reading', existing: 'Deep Reading', reason: 'slug-collision' },
  ]);
  assert.deepEqual(findTagConflicts(['AI', 'ai'], []), [{ tag: 'ai', existing: 'AI', reason: 'duplicate' }]);
  assert.deepEqual(findTagConflicts(['!!!'], []), [{ tag: '!!!', reason: 'empty-slug' }]);
});

test('countWords：中文按字、英文按词，忽略代码块与链接地址', () => {
  const result = countWords('中文一共六个字 hello world\n\n```js\nconst ignored = 1;\n```\n\n[链接](https://example.com)');
  assert.equal(result.cjk, 9);
  assert.equal(result.words, 2);
  assert.equal(result.minutes, 1);
});
