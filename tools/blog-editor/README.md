# Local Blog Editor

A local-only Typora-like Markdown editor for `src/content/blog/*.md`.

It is intentionally not part of the Astro site build and is not deployed to GitHub Pages. It exists to make writing posts safer and faster than editing frontmatter by hand.

## Start

The editor is a standalone npm package with its own lockfile. Install its dependencies once (they are not installed by the root `npm install`):

```bash
npm --prefix tools/blog-editor install
```

Then start from the repo root:

```bash
npm run editor
```

`cd tools/blog-editor && npm run dev` works too; the server resolves repo paths from its own location, so the working directory does not matter.

Open:

```text
http://127.0.0.1:4322
```

The server binds to `127.0.0.1` only. Set `BLOG_EDITOR_PORT` if port `4322` is already in use.

```bash
BLOG_EDITOR_PORT=4323 npm run editor
```

## Writing experience

The editor uses Milkdown Crepe as a Markdown-first WYSIWYG editor. It does not show a separate preview pane: the writing surface itself renders headings, lists, blockquotes, tables, code blocks, images, and math while still saving standard Markdown.

Markdown input rules are supported in the editor:

- `# Heading`, `## Heading`, `### Heading`
- `- item`, `1. item`, `- [ ] task`
- `> quote`
- fenced code blocks
- GFM tables
- `**bold**`, `*italic*`, inline code, links, and images
- `$inline math$` and `$$block math$$`

Toolbar actions apply to the current selection (Milkdown commands), not placeholder snippets:

- `Focus` / `Source`: page-level focus mode; whole-document Markdown source mode (CodeMirror, byte-exact)
- `H1` `H2` `H3`, `B`, `I`, inline code, `Link` (prefilled with the selected text)
- `List`, `1.`, `Task`, `Quote`, `Code`, `Table`, `Math`
- `Image` (URL), `Upload` (local image through the image pipeline)
- `Undo`, `Redo`
- `Diff`: review the full-file diff against disk (same dialog as Save)

Keyboard shortcuts use `Mod` for `Cmd` on macOS and `Ctrl` on Windows/Linux:

| Action | Shortcut |
| --- | --- |
| Save (always shows a diff preview first) | `Mod+S` |
| Review changes | `Mod+Shift+D` |
| Toggle source mode | `Mod+/` |
| Enter Focus mode | `Mod+Shift+Enter` |
| Exit Focus mode | `Esc` |
| H1 / H2 / H3 | `Alt+1`, `Alt+2`, `Alt+3` |
| Bold / Italic / Inline code | `Mod+B`, `Mod+I`, `Mod+E` |
| Link | `Mod+K` |
| Image URL | `Mod+Alt+I` |
| Upload Image | `Mod+Alt+U` |
| Bullet list | `Mod+Shift+8` |
| Ordered list | `Mod+Shift+7` |
| Task list | `Mod+Alt+X` |
| Quote | `Mod+Alt+Q` |
| Code block | `Mod+Alt+C` |
| Table | `Mod+Alt+L` |
| Math block | `Mod+Alt+M` |
| Undo | `Mod+Z` |
| Redo | `Mod+Shift+Z`, or `Ctrl+Y` on Windows/Linux |

Shortcut scope:

- Save, Review, Source, and Focus shortcuts are global and are captured before CodeMirror / Milkdown see them.
- Formatting shortcuts only run inside the visual editor surface; keys Milkdown already handles natively (`Mod+B`, `Mod+Z`, ...) are not executed twice.
- When a frontmatter field or a dialog is focused, formatting shortcuts are ignored.

## Saving safely

- **Block-preserving save**: untouched top-level blocks are written back byte-for-byte; only blocks you edited are re-serialized. See `doc/blog-editor.md` for the design.
- **Diff before every save**: Save opens a full-file diff (frontmatter included) and writes only after you confirm (`Mod+Enter`).
- **External change protection**: if the file changed on disk (agent, git, another editor) the save is rejected with a conflict dialog — reload (your edits are kept as a local draft) or overwrite. Focusing the window also checks for external changes.
- **Local draft recovery**: unsaved edits are stored in `localStorage` (1s debounce). Reopening the post offers to restore or discard them. Drafts never touch the repo.

## Supported frontmatter

The editor follows the current Astro content collection schema:

```yaml
title: "Post title"
description: "Short summary"
pubDate: "2026-04-15T15:27:56+08:00"
updatedDate: "2026-04-15T15:27:56+08:00"
tags:
  - Astro
draft: false
```

Fields:

- `title`: required string
- `description`: required string
- `pubDate`: required ISO timestamp with timezone, displayed in `Asia/Shanghai`
- `updatedDate`: optional ISO timestamp with timezone, displayed in `Asia/Shanghai`
- `tags`: token input with autocomplete from existing tags; warns when a tag would collide with an existing tag after slug normalization (which breaks `npm run build`) and marks category tags (`Deep Reading` / `Paper Reading` / `Code Reading`) that lists hide
- `draft`: boolean; production pages hide `draft: true`
- `image`: optional share image (`og:image`), with suggestions from images already uploaded for the post
- `description` shows a character counter (soft limit 60, because lists show a single line)

## Images

Image URL inserts a normal Markdown image reference.

Upload Image saves raster source masters (`png`, `jpg/jpeg`, `webp`) under `assets/img-src/blog/<slug>/` and automatically runs `tools/image-pipeline/convert_images.py` to output multi-tier WebP variants into:

```text
public/images/blog/<slug>/
```

while incrementally updating `src/lib/image-manifest.json` (`svg` and `gif` are written directly to `public/images/blog/<slug>/`).

The inserted Markdown path uses the public Astro URL:

```md
![alt](/images/blog/<slug>/<stem>.webp)
```

Rules:

- Existing posts use the current post slug.
- New posts must have a valid slug before uploading images.
- Supported types: `png`, `jpg/jpeg`, `webp`, `gif`, `svg`.
- Maximum file size: 5MB.
- Uploaded image files are repo files. Commit them together with the article.

## Math

The editor supports inline and block math syntax:

```md
Inline math: $E = mc^2$

$$
\int_0^1 x^2 dx = \frac{1}{3}
$$
```

The Astro site is configured with `remark-math` and `rehype-katex`, so the same Markdown renders as KaTeX in published posts.

## Behavior

- New posts are saved to `src/content/blog/<slug>.md`.
- Slugs must use lowercase letters, numbers, and hyphens.
- Existing post slugs are locked in the UI to avoid accidental path changes.
- Save rewrites frontmatter in a stable field order.
- Delete is a soft delete: files move to `.trash/blog/<slug>-<timestamp>.md`.
- Focus mode hides the file explorer and frontmatter panel, but keeps the toolbar and status available.
- `Preview` opens the post on the Astro dev server (`BLOG_SITE_URL`, default `http://localhost:4321`).
- The editing surface reuses the site's `tokens.css` and `prose.css`, so it looks like the published article page in light and dark mode.

## API

The editor uses these local endpoints:

- `GET /api/posts`
- `GET /api/posts/:slug` (includes `version`, the sha256 of the file)
- `POST /api/posts`
- `PUT /api/posts/:slug` (requires `baseVersion`; `409` with `conflict: true` when the file changed on disk, `force: true` overrides)
- `DELETE /api/posts/:slug`
- `POST /api/preview` (returns `before` / `after` full file text and validation `errors`)
- `GET /api/tags`
- `GET /api/assets?slug=<slug>`
- `POST /api/assets?slug=<slug>&filename=<filename>` (`Content-Type: image/*`)
- `GET /api/config`

Requests must come from `127.0.0.1:<port>` or `localhost:<port>` (Host and Origin are checked) and JSON endpoints require `Content-Type: application/json`.

All API errors return JSON with either `{ "error": "..." }` or `{ "errors": ["..."] }`.

## Tests

```bash
npm --prefix tools/blog-editor test                  # unit tests (preserve, blog rules parity with the site)
npm --prefix tools/blog-editor run check:roundtrip   # needs the editor running; drives headless Chrome over CDP
```

Run `check:roundtrip` after upgrading any Milkdown dependency.

## Scope

This tool does not add a database, authentication, CMS, MDX support, or new frontmatter fields. If the blog schema changes, update both `src/content.config.ts` and this editor together.
