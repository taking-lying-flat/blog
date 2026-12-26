import { mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { buildDigging } from '../digging/build.ts';
import catalog from './posts.ts';
import { renderArticle, type Post } from './src/article.ts';
import { copySiteAssets, createAssetVersioner } from './src/assets.ts';
import { categoryTitles, listingRoute, orderCategories, validateCategoryStyles, type CategoryGroup } from './src/catalog.ts';
import { codeStylesheet } from './src/code.ts';
import { siteUrl } from './src/html.ts';
import { createMathRenderer } from './src/math.ts';
import { renderListing, renderPost } from './src/pages.ts';

const root = path.resolve(import.meta.dirname, '../../..');

async function writePage(output: string, route: string, html: string) {
  const directory = path.join(output, route);
  await mkdir(directory, { recursive: true });
  await writeFile(path.join(directory, 'index.html'), html);
}

async function build(output: string) {
  validateCategoryStyles(await readFile(path.join(root, 'css/reader.css'), 'utf8'));
  const mathDir = path.join(output, 'assets/math');
  await mkdir(mathDir, { recursive: true });
  const math = createMathRenderer(mathDir);
  const entries = catalog.toSorted((a, b) => b.date.localeCompare(a.date));
  const categories: CategoryGroup<Post>[] = [];
  for (const { id, posts: group } of orderCategories(entries)) {
    const posts: Post[] = [];
    for (const entry of group) posts.push(await renderArticle(root, entry, math.render));
    categories.push({ id, posts });
  }
  await copySiteAssets(root, output);
  await writeFile(path.join(output, 'assets/code-theme.css'), codeStylesheet());
  await writeFile(path.join(output, 'assets/math.css'), math.stylesheet());
  const version = createAssetVersioner(output);
  for (const category of categories) {
    const { id, posts } = category;
    await writePage(output, listingRoute(id), renderListing(category, version));
    for (const [index, post] of posts.entries()) {
      await writePage(output, post.route, renderPost(posts, index, version));
    }
  }
  await buildDigging(path.join(root, '../digging'), output, version);
  await writeFile(path.join(output, '.nojekyll'), '');
  const routes = [...categories.map(({ id }) => listingRoute(id)), 'digging/', ...entries.map(post => `posts/${post.slug}/`)];
  await writeFile(path.join(output, 'sitemap.xml'), `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">${routes.map(route => `<url><loc>${siteUrl}${route}</loc></url>`).join('')}</urlset>\n`);
  return entries.length;
}

const staging = await mkdtemp(path.join(root, '.cache/pages-'));
try {
  const count = await build(staging);
  const destination = path.join(root, 'dist');
  await rm(destination, { recursive: true, force: true });
  await rename(staging, destination);
  console.log(`Built ${count} Lake articles, ${Object.values(categoryTitles).join(', ')}, and Digging.`);
} finally {
  await rm(staging, { recursive: true, force: true });
}
