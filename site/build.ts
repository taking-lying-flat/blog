import { copyFile, mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { buildKeepDigging } from '../keep-digging/build.ts';
import catalog from './posts.ts';
import { openArticle, renderArticle, type Post, type PostSummary } from './src/article.ts';
import { copySiteAssets, createAssetVersioner } from './src/assets.ts';
import { listingRoute, orderCategories, validateCategoryStyles, type CategoryGroup } from './src/catalog.ts';
import { codeStylesheet } from './src/code.ts';
import { siteUrl } from './src/html.ts';
import { publishedAsset } from './src/lake.ts';
import { createMathRenderer } from './src/math.ts';
import { renderListing, renderPost } from './src/pages.ts';

const root = path.resolve(import.meta.dirname, '../../..');

async function writePost(output: string, post: Post, html: string) {
  const { info } = post;
  const directory = path.join(output, info.route);
  await mkdir(directory, { recursive: true });
  await writeFile(path.join(directory, 'index.html'), html);
  for (const file of post.assets) {
    const target = path.join(directory, publishedAsset(file));
    await mkdir(path.dirname(target), { recursive: true });
    await copyFile(path.join(root, '../assets/articles', file.slice('assets/'.length)), target);
  }
}

async function build(output: string) {
  validateCategoryStyles(await readFile(path.join(root, 'css/reader.css'), 'utf8'));
  const mathDir = path.join(output, 'assets/math');
  await mkdir(mathDir, { recursive: true });
  const math = createMathRenderer(mathDir);
  const entries = catalog.toSorted((a, b) => b.date.localeCompare(a.date));
  const categories: CategoryGroup<PostSummary>[] = [];
  const pageGroups: Post[][] = [];
  for (const { id, title, posts: group } of orderCategories(entries)) {
    const posts = await Promise.all(group.map(entry => openArticle(root, entry)));
    const summaries: PostSummary[] = [];
    const rendered: Post[] = [];
    for (const [i, source] of posts.entries()) {
      const post = await renderArticle(source, math.render);
      rendered[i] = post;
      summaries.push(post.info);
    }
    pageGroups.push(rendered);
    categories.push({ id, title, posts: summaries });
  }
  await copySiteAssets(root, output);
  await writeFile(path.join(output, 'assets/code-theme.css'), codeStylesheet());
  await writeFile(path.join(output, 'assets/math.css'), math.stylesheet());
  const version = createAssetVersioner(output);
  for (const group of pageGroups) {
    for (const [i, post] of group.entries()) await writePost(output, post, renderPost(post, group, i, version));
  }
  const listings = Map.groupBy(categories, group => listingRoute(group.id));
  for (const [route, groups] of listings) {
    const directory = path.join(output, route);
    await mkdir(directory, { recursive: true });
    await writeFile(path.join(directory, 'index.html'), renderListing(route, groups, version));
  }
  await buildKeepDigging(path.join(root, '../keep-digging'), output, version);
  await writeFile(path.join(output, '.nojekyll'), '');
  await writeFile(path.join(output, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${[...listings.keys(), 'keep-digging/', ...entries.map((post) => `posts/${post.slug}/`)].map((route) => `<url><loc>${siteUrl}${route}</loc></url>`).join('')}</urlset>\n`);
  return entries.length;
}

const staging = await mkdtemp(path.join(root, '.cache/pages-'));
try {
  const count = await build(staging);
  const destination = path.join(root, 'dist');
  await rm(destination, { recursive: true, force: true });
  await rename(staging, destination);
  console.log(`Built ${count} Lake articles, Papers, Infra, Rollouts, Diffusers, Upstream, and Keep Digging.`);
} finally {
  await rm(staging, { recursive: true, force: true });
}
