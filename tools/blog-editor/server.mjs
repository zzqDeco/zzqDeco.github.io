import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { mkdir, readFile, readdir, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { createReadStream } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import matter from 'gray-matter';
import { build } from 'esbuild';
import {
  describeTagConflict,
  findTagConflicts,
  RESERVED_SLUGS,
  SLUG_PATTERN,
  slugifyBlogTag,
} from './public/blog-rules.js';

const execFileAsync = promisify(execFile);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
// 仓库根固定为 server.mjs 所在目录（tools/blog-editor/）的上两级，
// 不依赖 process.cwd()，从根目录或子目录启动路径都正确。
const repoRoot = fileURLToPath(new URL('../..', import.meta.url));
const blogDir = path.join(repoRoot, 'src/content/blog');
const trashDir = path.join(repoRoot, '.trash/blog');
const assetDir = path.join(repoRoot, 'public/images/blog');
const assetSrcDir = path.join(repoRoot, 'assets/img-src/blog');
const convertScriptPath = path.join(repoRoot, 'tools/image-pipeline/convert_images.py');
const imageManifestPath = path.join(repoRoot, 'src/lib/image-manifest.json');
const sitePublicDir = path.join(repoRoot, 'public');
const siteImagesDir = path.join(sitePublicDir, 'images');
const publicDir = path.join(__dirname, 'public');
const bundleDir = path.join(repoRoot, 'node_modules/.cache/blog-editor');
const editorBundlePath = path.join(bundleDir, 'milkdown-editor.js');
const editorEntryPath = path.join(__dirname, 'client/milkdown-entry.js');
const host = '127.0.0.1';
const port = Number(process.env.BLOG_EDITOR_PORT ?? 4322);
const siteUrl = (process.env.BLOG_SITE_URL ?? 'http://localhost:4321').replace(/\/+$/, '');
const maxAssetBytes = 5 * 1024 * 1024;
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
const assetTypes = new Map([
  ['.png', 'image/png'],
  ['.jpg', 'image/jpeg'],
  ['.jpeg', 'image/jpeg'],
  ['.webp', 'image/webp'],
  ['.gif', 'image/gif'],
  ['.svg', 'image/svg+xml'],
]);

// 只允许本机地址访问：Host 校验防 DNS rebinding，Origin 校验防跨站请求
const allowedHosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
const allowedOrigins = new Set([...allowedHosts].map((value) => `http://${value}`));

// 编辑器复用站点样式：只开放这两个文件（白名单，不开放 src/ 目录）
const siteStyleFiles = new Map([
  ['/site/tokens.css', path.join(repoRoot, 'src/styles/tokens.css')],
  ['/site/prose.css', path.join(repoRoot, 'src/styles/prose.css')],
]);

class HttpError extends Error {
  constructor(status, message, extra = {}) {
    super(message);
    this.status = status;
    this.extra = extra;
  }
}

const json = (response, statusCode, payload) => {
  response.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  response.end(JSON.stringify(payload));
};

const text = (response, statusCode, payload) => {
  response.writeHead(statusCode, {
    'Content-Type': 'text/plain; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  response.end(payload);
};

const safeSlug = (slug) => {
  if (!SLUG_PATTERN.test(slug)) {
    throw new HttpError(400, 'Slug must use lowercase letters, numbers, and hyphens only.');
  }
  if (RESERVED_SLUGS.includes(slug)) {
    throw new HttpError(400, `Slug "${slug}" is a reserved blog route and cannot be used.`);
  }
  return slug;
};

const postPath = (slug) => path.join(blogDir, `${safeSlug(slug)}.md`);

const versionOf = (raw) => createHash('sha256').update(raw).digest('hex');

// 先写临时文件再 rename，进程中断时不会留下半截文章
const writeFileAtomic = async (target, data) => {
  const temp = `${target}.${process.pid}.${Date.now()}.tmp`;
  try {
    await writeFile(temp, data);
    await rename(temp, target);
  } catch (error) {
    await unlink(temp).catch(() => {});
    throw error;
  }
};

const getShanghaiDateTimeParts = (date) =>
  Object.fromEntries(shanghaiDateTimeFormatter.formatToParts(date).map((part) => [part.type, part.value]));

const formatShanghaiTimestamp = (date) => {
  const parts = getShanghaiDateTimeParts(date);
  return `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}:${parts.second}${shanghaiOffset}`;
};

const normalizeTimestamp = (value) => {
  if (!value) return '';
  if (value instanceof Date) return formatShanghaiTimestamp(value);

  const raw = String(value).trim();
  if (dateOnlyPattern.test(raw)) return `${raw}T00:00:00${shanghaiOffset}`;
  if (localDateTimePattern.test(raw)) {
    return `${raw.length === 16 ? `${raw}:00` : raw}${shanghaiOffset}`;
  }
  if (zonedDateTimePattern.test(raw)) return formatShanghaiTimestamp(new Date(raw));

  return raw;
};

const normalizeData = (data = {}) => ({
  title: String(data.title ?? ''),
  description: String(data.description ?? ''),
  pubDate: normalizeTimestamp(data.pubDate),
  updatedDate: normalizeTimestamp(data.updatedDate),
  tags: Array.isArray(data.tags) ? data.tags.map(String) : [],
  draft: Boolean(data.draft),
  image: typeof data.image === 'string' ? data.image.trim() : '',
});

const readRawPost = async (slug) => readFile(postPath(slug), 'utf8');

const parsePost = (slug, raw) => {
  const parsed = matter(raw);
  return {
    slug,
    data: normalizeData(parsed.data),
    content: parsed.content.replace(/^\n+/, ''),
    version: versionOf(raw),
  };
};

const readPost = async (slug) => parsePost(slug, await readRawPost(slug));

const listPosts = async () => {
  const files = await readdir(blogDir);
  const posts = await Promise.all(
    files
      .filter((file) => file.endsWith('.md'))
      .sort()
      .map(async (file) => {
        const slug = file.slice(0, -3);
        const post = await readPost(slug);
        return {
          slug,
          title: post.data.title,
          description: post.data.description,
          pubDate: post.data.pubDate,
          draft: post.data.draft,
          tags: post.data.tags,
        };
      }),
  );
  return posts.sort((a, b) => String(b.pubDate).localeCompare(String(a.pubDate)));
};

const listTags = async ({ excludeSlug } = {}) => {
  const posts = await listPosts();
  const bySlug = new Map();
  for (const post of posts) {
    if (post.slug === excludeSlug) continue;
    for (const name of new Set(post.tags)) {
      const slug = slugifyBlogTag(name);
      const existing = bySlug.get(slug);
      bySlug.set(slug, { name: existing?.name ?? name, slug, count: (existing?.count ?? 0) + 1 });
    }
  }
  return [...bySlug.values()].sort((a, b) => b.count - a.count || a.name.localeCompare(b.name, 'zh-CN'));
};

const quoteYaml = (value) => JSON.stringify(String(value ?? ''));

const serializePost = ({ data, content }) => {
  const clean = normalizeData(data);
  const tags = clean.tags.map((tag) => `  - ${quoteYaml(tag)}`).join('\n');
  const lines = [
    '---',
    `title: ${quoteYaml(clean.title)}`,
    `description: ${quoteYaml(clean.description)}`,
    `pubDate: ${quoteYaml(clean.pubDate)}`,
  ];

  if (clean.updatedDate) {
    lines.push(`updatedDate: ${quoteYaml(clean.updatedDate)}`);
  }

  lines.push('tags:');
  lines.push(tags || '  []');
  lines.push(`draft: ${clean.draft ? 'true' : 'false'}`);
  if (clean.image) {
    lines.push(`image: ${quoteYaml(clean.image)}`);
  }
  lines.push('---', '');
  lines.push(String(content ?? '').replace(/\s+$/, ''));
  lines.push('');

  return lines.join('\n');
};

const validatePayload = async ({ data, content }, { slug } = {}) => {
  const clean = normalizeData(data);
  const errors = [];

  if (!clean.title.trim()) errors.push('title is required');
  if (!clean.description.trim()) errors.push('description is required');
  if (!zonedDateTimePattern.test(clean.pubDate)) {
    errors.push('pubDate must be an ISO timestamp with timezone');
  }
  if (clean.updatedDate && !zonedDateTimePattern.test(clean.updatedDate)) {
    errors.push('updatedDate must be an ISO timestamp with timezone');
  }
  if (typeof content !== 'string') errors.push('content must be a string');

  // 与站点构建规则对齐：两个标签规范化后撞成同一 slug 会让 npm run build 失败，这里提前拦截
  const conflicts = findTagConflicts(clean.tags, await listTags({ excludeSlug: slug }));
  errors.push(...conflicts.map(describeTagConflict));

  return errors;
};

const requireJson = (request) => {
  const type = String(request.headers['content-type'] ?? '');
  // 跨站「简单请求」只能用 text/plain 等类型；强制 application/json 会触发预检，而本服务从不应答预检
  if (!type.toLowerCase().startsWith('application/json')) {
    throw new HttpError(415, 'Content-Type must be application/json.');
  }
};

const readJsonBody = async (request) => {
  requireJson(request);
  let raw = '';
  for await (const chunk of request) raw += chunk;
  if (!raw.trim()) return {};
  try {
    return JSON.parse(raw);
  } catch {
    throw new HttpError(400, 'Request body is not valid JSON.');
  }
};

const readBinaryBody = async (request) => {
  const chunks = [];
  let size = 0;

  for await (const chunk of request) {
    const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    size += buffer.length;
    if (size > maxAssetBytes) {
      throw new HttpError(413, 'Image must be 5MB or smaller.');
    }
    chunks.push(buffer);
  }

  return Buffer.concat(chunks);
};

const fileExists = async (target) => {
  try {
    await stat(target);
    return true;
  } catch {
    return false;
  }
};

/** 保存前把表单里缺省的 image 字段补成磁盘上的现值，避免静默丢失 */
const withExistingImage = async (payload, slug) => {
  if (!payload.data || payload.data.image !== undefined) return payload;
  try {
    const existing = await readPost(slug);
    return { ...payload, data: { ...payload.data, image: existing.data.image } };
  } catch {
    return payload;
  }
};

const createPost = async (request, response) => {
  const payload = await readJsonBody(request);
  const slug = safeSlug(String(payload.slug ?? ''));
  const target = postPath(slug);

  if (await fileExists(target)) {
    throw new HttpError(409, 'Post already exists.');
  }

  const errors = await validatePayload(payload, { slug });
  if (errors.length > 0) {
    json(response, 400, { errors });
    return;
  }

  await writeFileAtomic(target, serializePost(payload));
  json(response, 201, await readPost(slug));
};

const updatePost = async (request, response, slug) => {
  const payload = await withExistingImage(await readJsonBody(request), slug);
  const currentRaw = await readRawPost(slug).catch(() => {
    throw new HttpError(404, 'Post not found.');
  });
  const currentVersion = versionOf(currentRaw);

  // 乐观锁：文件在编辑期间被外部（agent、git、其他编辑器）修改过时拒绝覆盖，除非显式 force
  if (!payload.force && payload.baseVersion !== currentVersion) {
    throw new HttpError(409, 'File was modified outside the editor.', {
      conflict: true,
      version: currentVersion,
    });
  }

  const errors = await validatePayload(payload, { slug });
  if (errors.length > 0) {
    json(response, 400, { errors });
    return;
  }

  await writeFileAtomic(postPath(slug), serializePost(payload));
  json(response, 200, await readPost(slug));
};

/** 保存前预览：返回磁盘现有文件与即将写入的完整文件，供前端做 diff */
const previewPost = async (request, response) => {
  const payload = await readJsonBody(request);
  const slug = safeSlug(String(payload.slug ?? ''));
  const isNew = Boolean(payload.isNew);
  const before = isNew ? '' : await readRawPost(slug).catch(() => '');
  const prepared = isNew ? payload : await withExistingImage(payload, slug);
  const errors = await validatePayload(prepared, { slug });
  json(response, 200, {
    before,
    after: serializePost(prepared),
    version: before ? versionOf(before) : null,
    errors,
  });
};

const deletePost = async (response, slug) => {
  await mkdir(trashDir, { recursive: true });
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const trashPath = path.join(trashDir, `${safeSlug(slug)}-${stamp}.md`);
  await rename(postPath(slug), trashPath);
  json(response, 200, { deleted: true, trashPath: path.relative(repoRoot, trashPath) });
};

const rasterExts = new Set(['.png', '.jpg', '.jpeg', '.webp']);

const safeAssetName = (filename) => {
  const base = path.basename(String(filename || 'image'));
  const rawExt = path.extname(base).toLowerCase();
  const ext = rawExt === '.jpeg' ? '.jpg' : rawExt;

  if (!assetTypes.has(rawExt) && !assetTypes.has(ext)) {
    throw new HttpError(400, 'Image must be png, jpg, webp, gif, or svg.');
  }

  const stem = path
    .basename(base, rawExt)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 60) || 'image';

  const fileStem = `${Date.now()}-${stem}`;
  return {
    stem: fileStem,
    ext,
    filename: `${fileStem}${ext}`,
    contentType: assetTypes.get(ext) ?? assetTypes.get(rawExt),
  };
};

const describePipelineError = (error) => {
  if (error.code === 'ENOENT') return '未找到 python3，无法运行图片管线（tools/image-pipeline/convert_images.py）。';
  const stderr = String(error.stderr ?? '');
  if (/No module named ['"]?PIL/.test(stderr)) return '图片管线缺少 Pillow：请先运行 pip3 install pillow。';
  return `图片管线失败：${stderr.trim().split('\n').at(-1) || error.message}`;
};

const uploadAsset = async (request, response, url) => {
  const slug = safeSlug(String(url.searchParams.get('slug') ?? ''));
  const { stem, ext, filename, contentType } = safeAssetName(url.searchParams.get('filename'));
  const requestType = String(request.headers['content-type'] ?? '').toLowerCase();
  if (!requestType.startsWith('image/')) {
    throw new HttpError(415, 'Content-Type must be an image type.');
  }
  const body = await readBinaryBody(request);

  if (body.length === 0) {
    throw new HttpError(400, 'Image body is empty.');
  }

  const targetDir = path.join(assetDir, slug);
  await mkdir(targetDir, { recursive: true });

  // 光栅图（png/jpg/webp）：原图存入 assets/img-src/blog/<slug>/，调用管线生成多档 WebP 并更新 manifest
  if (rasterExts.has(ext)) {
    const srcDir = path.join(assetSrcDir, slug);
    const srcPath = path.join(srcDir, filename);
    await mkdir(srcDir, { recursive: true });
    await writeFile(srcPath, body);

    try {
      await execFileAsync('python3', [
        convertScriptPath,
        '--src',
        srcDir,
        '--only',
        filename,
        '--out-webp',
        targetDir,
        '--out-png',
        '-',
        '--url-prefix',
        `/images/blog/${slug}`,
        '--manifest',
        imageManifestPath,
        '--widths',
        '768,1280,1920',
        '--quality',
        '80',
      ]);
    } catch (error) {
      throw new HttpError(500, describePipelineError(error));
    }

    const webpFilename = `${stem}.webp`;
    const webpStat = await stat(path.join(targetDir, webpFilename));
    json(response, 201, {
      url: `/images/blog/${slug}/${webpFilename}`,
      filename: webpFilename,
      contentType: 'image/webp',
      size: webpStat.size,
    });
    return;
  }

  // 矢量或动图（svg/gif）：直接写入 public/images/blog/<slug>/
  const target = path.join(targetDir, filename);
  await writeFile(target, body);

  json(response, 201, {
    url: `/images/blog/${slug}/${filename}`,
    filename,
    contentType,
    size: body.length,
  });
};

/** 列出某篇文章已上传的图片（排除管线生成的 -768w / -1280w / -1920w 多档产物） */
const listAssets = async (response, url) => {
  const slug = safeSlug(String(url.searchParams.get('slug') ?? ''));
  const files = await readdir(path.join(assetDir, slug)).catch(() => []);
  const images = files
    .filter((file) => assetTypes.has(path.extname(file).toLowerCase()))
    .filter((file) => !/-\d+w\.webp$/.test(file))
    .sort()
    .map((file) => `/images/blog/${slug}/${file}`);
  json(response, 200, { images });
};

const ensureEditorBundle = async () => {
  await mkdir(bundleDir, { recursive: true });
  await build({
    entryPoints: [editorEntryPath],
    bundle: true,
    outfile: editorBundlePath,
    format: 'iife',
    platform: 'browser',
    target: 'es2020',
    define: {
      __VUE_OPTIONS_API__: 'false',
      __VUE_PROD_DEVTOOLS__: 'false',
      __VUE_PROD_HYDRATION_MISMATCH_DETAILS__: 'false',
    },
    assetNames: 'assets/[name]-[hash]',
    loader: {
      '.woff': 'file',
      '.woff2': 'file',
      '.ttf': 'file',
      '.otf': 'file',
    },
    logLevel: 'silent',
  });
};

const contentTypes = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.otf': 'font/otf',
};

const streamFile = (response, target) => {
  response.writeHead(200, {
    'Content-Type': contentTypes[path.extname(target)] ?? 'application/octet-stream',
    'Cache-Control': 'no-store',
  });
  const stream = createReadStream(target);
  stream.on('error', () => {
    if (!response.headersSent) {
      text(response, 404, 'Not found');
      return;
    }
    response.end();
  });
  stream.pipe(response);
};

const serveStatic = async (request, response, pathname) => {
  if (pathname === '/favicon.ico') {
    response.writeHead(204, { 'Cache-Control': 'no-store' });
    response.end();
    return;
  }

  if (siteStyleFiles.has(pathname)) {
    streamFile(response, siteStyleFiles.get(pathname));
    return;
  }

  const isEditorVendor = pathname.startsWith('/vendor/blog-editor/');
  const isSiteImage = pathname.startsWith('/images/');
  const relative = isEditorVendor
    ? pathname.replace('/vendor/blog-editor/', '')
    : isSiteImage
      ? pathname.replace('/images/', '')
      : pathname === '/'
        ? 'index.html'
        : pathname.slice(1);
  const root = isEditorVendor ? bundleDir : isSiteImage ? siteImagesDir : publicDir;
  const target = path.normalize(path.join(root, relative));
  const publicRoot = `${root}${path.sep}`;

  if (target !== root && !target.startsWith(publicRoot)) {
    text(response, 403, 'Forbidden');
    return;
  }

  try {
    const fileStat = await stat(target);
    if (!fileStat.isFile()) {
      text(response, 404, 'Not found');
      return;
    }
    streamFile(response, target);
  } catch {
    text(response, 404, 'Not found');
  }
};

const isAllowedRequest = (request) => {
  if (!allowedHosts.has(String(request.headers.host ?? ''))) return false;
  const origin = request.headers.origin;
  return origin === undefined || allowedOrigins.has(origin);
};

const routeApi = async (request, response, pathname, url) => {
  const segments = pathname.split('/').filter(Boolean);
  const method = request.method;

  if (pathname === '/api/posts' && method === 'GET') return json(response, 200, { posts: await listPosts() });
  if (pathname === '/api/posts' && method === 'POST') return createPost(request, response);
  if (pathname === '/api/preview' && method === 'POST') return previewPost(request, response);
  if (pathname === '/api/tags' && method === 'GET') return json(response, 200, { tags: await listTags() });
  if (pathname === '/api/config' && method === 'GET') return json(response, 200, { siteUrl });
  if (pathname === '/api/assets' && method === 'GET') return listAssets(response, url);
  if (pathname === '/api/assets' && method === 'POST') return uploadAsset(request, response, url);

  if (segments[1] === 'posts' && segments[2] && segments.length === 3) {
    const slug = safeSlug(segments[2]);
    if (method === 'GET') {
      try {
        return json(response, 200, await readPost(slug));
      } catch {
        throw new HttpError(404, 'Post not found.');
      }
    }
    if (method === 'PUT') return updatePost(request, response, slug);
    if (method === 'DELETE') return deletePost(response, slug);
  }

  throw new HttpError(404, 'Not found.');
};

const server = createServer(async (request, response) => {
  if (!isAllowedRequest(request)) {
    text(response, 403, 'Forbidden: the blog editor only accepts same-origin requests from localhost.');
    return;
  }

  const rawPathname = String(request.url ?? '/').split(/[?#]/)[0];
  let decodedRawPathname = rawPathname;
  try {
    decodedRawPathname = decodeURIComponent(rawPathname);
  } catch {
    // Let URL parsing below return the normal error response for malformed paths.
  }

  if (
    decodedRawPathname.startsWith('/images/') &&
    decodedRawPathname.split('/').some((segment) => segment === '..')
  ) {
    text(response, 403, 'Forbidden');
    return;
  }

  try {
    const url = new URL(request.url ?? '/', `http://${host}:${port}`);
    const pathname = decodeURIComponent(url.pathname);

    if (pathname === '/api' || pathname.startsWith('/api/')) {
      await routeApi(request, response, pathname, url);
      return;
    }

    await serveStatic(request, response, pathname);
  } catch (error) {
    if (response.headersSent) {
      response.end();
      return;
    }
    if (error instanceof HttpError) {
      json(response, error.status, { error: error.message, ...error.extra });
      return;
    }
    json(response, 500, { error: error.message });
  }
});

await ensureEditorBundle();

server.listen(port, host, () => {
  console.log(`Blog editor running at http://${host}:${port}`);
});
