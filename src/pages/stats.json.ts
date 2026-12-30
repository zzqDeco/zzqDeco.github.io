import type { APIRoute } from 'astro';
import { getVisibleBlogPosts } from '../lib/blog';

export const GET: APIRoute = async () => {
  const posts = await getVisibleBlogPosts({ excludeDrafts: true });

  return Response.json({
    postCount: posts.length,
  });
};
