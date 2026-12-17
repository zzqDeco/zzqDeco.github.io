import assert from 'node:assert/strict';
import { test } from 'node:test';

import { formatBlogDate, formatBlogMonthDay, isSameBlogDay } from './date.ts';

test('formatBlogDate：按 Asia/Shanghai 输出 YYYY-MM-DD', () => {
  assert.equal(formatBlogDate(new Date('2026-12-13T10:30:00Z')), '2026-12-13');
  // UTC 当天 16:00 起已是上海次日
  assert.equal(formatBlogDate(new Date('2026-12-13T16:30:00Z')), '2026-12-14');
  assert.equal(formatBlogDate(new Date('2025-12-31T16:00:00Z')), '2026-01-01');
});

test('formatBlogMonthDay：输出补零的 MM-DD', () => {
  assert.equal(formatBlogMonthDay(new Date('2026-07-01T00:00:00+08:00')), '07-01');
  assert.equal(formatBlogMonthDay(new Date('2026-12-13T16:30:00Z')), '12-14');
});

test('isSameBlogDay：以上海时区的自然日判断', () => {
  assert.equal(
    isSameBlogDay(new Date('2026-12-13T01:00:00+08:00'), new Date('2026-12-13T23:59:00+08:00')),
    true
  );
  assert.equal(
    isSameBlogDay(new Date('2026-12-13T15:59:00Z'), new Date('2026-12-13T16:00:00Z')),
    false
  );
});
