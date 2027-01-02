# zzqDeco.github.io

[![Deploy to GitHub Pages](https://img.shields.io/github/actions/workflow/status/zzqDeco/zzqDeco.github.io/deploy.yml?branch=main&style=flat-square&label=deploy)](https://github.com/zzqDeco/zzqDeco.github.io/actions/workflows/deploy.yml)
[![Website](https://img.shields.io/badge/site-zzqdeco.github.io-9a3412?style=flat-square)](https://zzqdeco.github.io)
[![Astro](https://img.shields.io/badge/Astro-6-1c1917?style=flat-square&logo=astro&logoColor=white)](https://astro.build)
[![Node.js](https://img.shields.io/badge/Node.js-22.x-427b58?style=flat-square&logo=nodedotjs&logoColor=white)](.nvmrc)

Source repository for **[zzqdeco.github.io](https://zzqdeco.github.io)** — a static technical blog built with Astro 6 and published to GitHub Pages.

## Architectural Principles

- **Markdown as the Single Source of Truth**: Articles are authored and versioned as standard Markdown files under `src/content/blog/`, validated at build time through Astro's Content Layer (`src/content.config.ts`) with deterministic tag-slug normalization, collision detection, and reserved-route enforcement.
- **Zero Client-Framework Runtime**: Pages compile to static HTML and modular CSS with a custom dual-theme Shiki syntax palette (*Warm Graphite*), selective hover prefetching, AST-gated on-demand KaTeX stylesheet loading (`src/lib/math.ts`), and theme-synchronized Giscus discussions.
- **Reproducible Responsive Image Pipeline**: Raster source masters are archived outside the deployment tree (`assets/img-src/`) and compiled into multi-tier WebP derivatives (`768w`, `1280w`, `1920w`) with automatic lossless fallback. A build-time Rehype plugin (`src/lib/rehype-image-attrs.mjs`) injects dimensions, `srcset`, and priority hints while failing the build on missing local assets.
- **Strict Production / Tooling Isolation**: A loopback-only authoring workspace (`tools/blog-editor/`) provides WYSIWYG and byte-exact Markdown editing with block-preserving saves, mandatory pre-save diffs, and automated image pipeline execution. It maintains an independent `package.json` and lockfile and is excluded from production builds and deployments.

## Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `src/content/blog/` | Markdown article sources with YAML frontmatter |
| `src/content.config.ts` | Content collection loader and Zod frontmatter schema |
| `src/pages/` | Static page routes and machine-readable endpoints (`/rss.xml`, `/stats.json`) |
| `src/components/` | Reusable Astro UI components (navigation, post entries, archive views, Giscus) |
| `src/layouts/` | Base HTML document shell, Open Graph metadata, and theme initialization |
| `src/lib/` | Domain logic, AST utilities, Rehype plugins, image manifest, and unit tests |
| `src/styles/` | Cascade-ordered modular stylesheets (`tokens.css` through `profile.css`) |
| `public/` | Deployed static assets, favicons, Open Graph defaults, and WebP derivatives |
| `assets/img-src/` | Non-deployed raster source masters retained for reproducible image builds |
| `tools/blog-editor/` | Standalone local Markdown authoring server and client (isolated lockfile) |
| `tools/image-pipeline/` | Python/Pillow multi-tier WebP conversion script and visual QA checklist |
| `doc/` | Living architecture specifications and operational contracts |
| `plan/` | Engineering implementation plans and delivery records |

## Getting Started

### Prerequisites

- **Node.js**: `>=22.12.0 <23` (pinned in [`.nvmrc`](.nvmrc) and [`package.json`](package.json))
- **Python 3 + Pillow**: Required only when running the offline image conversion pipeline or uploading raster images via the local editor

### Site Development & Verification

```bash
npm install          # Install site dependencies
npm run dev          # Start local Astro dev server at http://localhost:4321 (drafts visible)
npm test             # Run Node.js unit tests (src/lib/*.test.ts)
npm run build        # Execute prebuild unit tests and build static output into dist/
npm run preview      # Serve the production build locally
```

### Local Authoring Workspace

The local editor is an isolated package and is not installed by the root `npm install`:

```bash
npm --prefix tools/blog-editor install   # Install editor dependencies (first-time setup)
npm run editor                           # Start local editor at http://127.0.0.1:4322
npm --prefix tools/blog-editor test      # Run editor unit and site-parity tests
```

## Content & Asset Conventions

### Frontmatter Schema

Each post in `src/content/blog/**/*.md` conforms to the schema defined in [`src/content.config.ts`](src/content.config.ts):

```yaml
---
title: "Article Title"
description: "Concise summary used for meta tags and post listings."
pubDate: "2026-05-16T10:00:00+08:00"
updatedDate: "2026-05-18T14:30:00+08:00" # Optional
tags:
  - Distributed Systems
  - Paper Reading
draft: false                              # Filtered out in production builds when true
image: "/images/blog/example/cover.webp"  # Optional custom Open Graph image
---
```

Build-time invariants enforced by [`src/lib/blog.ts`](src/lib/blog.ts):

- Leading article ID segments `page` and `tag` are reserved for pagination and tag routes and will fail the build if used.
- Distinct tag names that normalize (trim, lowercase, Unicode NFKC) to the same URL slug are rejected at build time to prevent route collisions.

### Image Workflow

Markdown articles reference root-relative optimized WebP paths:

```markdown
![Diagram caption](/images/blog/<slug>/<figure>.webp)
```

- **Via Local Editor**: Uploading a raster asset (`png`, `jpg`, `webp`) archives the original file under `assets/img-src/blog/<slug>/`, runs `tools/image-pipeline/convert_images.py` to emit responsive WebP tiers into `public/images/blog/<slug>/`, updates `src/lib/image-manifest.json`, and inserts the `.webp` URL automatically.
- **Via CLI**: Place raster masters in `assets/img-src/blog/<slug>/` and execute `tools/image-pipeline/convert_images.py` directly (see [`tools/image-pipeline/README.md`](tools/image-pipeline/README.md) for CLI options). Do not commit unoptimized raster masters directly under `public/`.

## Continuous Deployment

Pushes to `main` (and manual `workflow_dispatch` triggers) run [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml):

1. **Build & Test**: Performs a sparse checkout (skipping `assets/img-src/` masters), executes the unit test suite via `prebuild`, and builds the static site on Node.js 22.
2. **Pages Publish**: Deploys `dist/`—including the un-truncated RSS feed (`/rss.xml`), publication statistics (`/stats.json`), and sitemap—to GitHub Pages.
3. **Profile Synchronization**: Once Pages deployment succeeds, the `notify-profile` job sends a `blog-updated` `repository_dispatch` event to [`zzqDeco/zzqDeco`](https://github.com/zzqDeco/zzqDeco) so the GitHub profile README reflects new publications immediately.

## Documentation

- [Documentation Index](doc/README.md)
- [System Architecture & Visual Conventions](doc/architecture.md)
- [Local Blog Editor Architecture](doc/blog-editor.md) · [Editor Usage Guide](tools/blog-editor/README.md)
- [Image Optimization Pipeline](tools/image-pipeline/README.md)
- [Implementation Plan Index](plan/README.md)
