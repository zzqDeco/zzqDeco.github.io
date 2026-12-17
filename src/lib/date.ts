const blogDateFormatter = new Intl.DateTimeFormat('zh-CN', {
  timeZone: 'Asia/Shanghai',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
});

type BlogDateParts = {
  year: string;
  month: string;
  day: string;
  hour: string;
  minute: string;
  second: string;
};

export function getBlogDateParts(date: Date): BlogDateParts {
  const parts = Object.fromEntries(
    blogDateFormatter.formatToParts(date).map((part) => [part.type, part.value])
  );

  return {
    year: parts.year,
    month: parts.month,
    day: parts.day,
    hour: parts.hour,
    minute: parts.minute,
    second: parts.second,
  };
}

export function formatBlogDateTime(date: Date): string {
  const { year, month, day, hour, minute } = getBlogDateParts(date);
  return `${year}/${month}/${day} ${hour}:${minute}`;
}

/** 展示用日期（Asia/Shanghai）：`2026-12-13`。列表与文章元信息只精确到日。 */
export function formatBlogDate(date: Date): string {
  const { year, month, day } = getBlogDateParts(date);
  return `${year}-${month}-${day}`;
}

/** 已按年月分组的归档列表内使用：`12-13`。 */
export function formatBlogMonthDay(date: Date): string {
  const { month, day } = getBlogDateParts(date);
  return `${month}-${day}`;
}

/** 两个时间在 Asia/Shanghai 下是否同一天。 */
export function isSameBlogDay(a: Date, b: Date): boolean {
  return formatBlogDate(a) === formatBlogDate(b);
}
