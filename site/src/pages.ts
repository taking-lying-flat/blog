import { escape, listingNames, renderPage, siteRoot, type ListingRoute } from './html.ts';
import { publishedAsset } from './lake.ts';
import type { AssetVersion } from './assets.ts';
import { listingRoute, type CategoryGroup } from './catalog.ts';
import type { Post, PostInfo, PostSummary } from './article.ts';

const dates = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'long', timeZone: 'UTC' });
const metadata = (post: PostSummary) => `<time datetime="${post.date}">${dates.format(new Date(post.date))}</time><span>约 ${post.readingMinutes} 分钟</span>`;

function renderTitle({ title, titleIcon }: PostInfo, directory: string) {
  if (!titleIcon) return escape(title);
  const { src, alt, source } = titleIcon;
  return `<img class="title-icon" src="${escape(directory + publishedAsset(src))}" alt="${escape(alt)}" aria-hidden="true" data-source="${escape(source)}">${escape(title)}`;
}

// Keep ambient movement in the gutters, clear of the reading column.
const ambientGutters = (kind: 'day' | 'night') => ['left', 'right'].map((side, sideIndex) => {
  const points: [number, number][] = kind === 'day'
    ? [[21, 35], [66, 51], [42, 71], [79, 83], [28, 92]]
    : [[19, 16], [65, 27], [34, 39], [83, 48], [21, 61], [62, 75], [42, 87]];
  const particles = points.map(([x, y], index) =>
    `<i style="--x:${sideIndex ? 100 - x : x}%;--y:${(y + sideIndex * 9) % 94}%;--duration:${(kind === 'day' ? 12 : 5) + index * 1.3}s;--delay:-${index * 2.7 + sideIndex * 3.4}s"></i>`).join('');
  return `<span class="home-sky-gutter home-sky-${side}">${particles}${kind === 'night' ? '<b class="home-meteor"></b>' : ''}</span>`;
}).join('');

const listingDescriptions: Record<ListingRoute, string> = {
  '': '关于模型、论文与源码的技术笔记。',
  'infra/': 'GPU 算子、分布式并行与确定性推理的论文笔记。',
  'rollouts/': '强化学习、策略优化、偏好学习与在线策略蒸馏的论文笔记。',
  'diffusers/': '扩散模型、流匹配与生成模型训练的论文笔记。',
  'upstream/': '开源项目的问题分析与修复记录。',
};

export function renderListing(route: ListingRoute, categories: CategoryGroup<PostSummary>[], version: AssetVersion) {
  const root = siteRoot(route);
  const name = listingNames[route];
  const filters = categories.length > 1 ? `<nav class="category-nav" aria-label="${name} 分类">
      <button type="button" data-category="all" aria-pressed="true">全部</button>
      ${categories.map(({ id, title }) =>
      `<button type="button" data-category="${id}" aria-pressed="false">${escape(title)}</button>`).join('')}</nav>` : '';
  return renderPage({
    title: `${name} · Blog`, route, version,
    description: listingDescriptions[route],
    body: `<div class="home-garden" aria-hidden="true">
    <img class="home-background-day" src="${root}assets/garden-background.png?v=${version('assets/garden-background.png')}" width="1536" height="1024" alt="" decoding="async" fetchpriority="high" draggable="false">
    <img class="home-background-night" src="${root}assets/starry-background.png?v=${version('assets/starry-background.png')}" width="1536" height="1024" alt="" decoding="async" draggable="false">
    <div class="home-atmosphere home-atmosphere-day">${ambientGutters('day')}</div>
    <div class="home-atmosphere home-atmosphere-night">${ambientGutters('night')}</div>
  </div>
  <section class="garden-articles" aria-label="${name} 目录">
    ${filters}
    ${categories.map(({ id, title, posts: categoryPosts }) => {
      return `<section class="post-group" data-category="${id}" aria-labelledby="category-${id}">
      <div class="post-group-heading"><h2 id="category-${id}">${escape(title)}</h2><span>${categoryPosts.length} 篇</span></div>
      <div class="post-list">${categoryPosts.map((post) => `<article class="post-entry" data-slug="${escape(post.slug)}">
      <h3><a href="${root}${post.route}">${renderTitle(post, root + post.route)}</a></h3>
      <footer class="entry-footer">
        <div class="entry-details">
          <div class="post-meta">${metadata(post)}</div>
          <ul class="entry-topics" aria-label="文章主题">${post.tags.map((tag) => `<li${tag.startsWith('#') ? ' class="reference"' : ''}>${escape(tag)}</li>`).join('')}</ul>
        </div>
        <svg class="entry-arrow" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6"/></svg>
      </footer>
    </article>`).join('\n')}</div></section>`;
    }).join('\n')}
  </section>`,
  });
}

export function renderPost({ info: post, content, toc }: Post, group: readonly { info: PostInfo }[], index: number, version: AssetVersion) {
  const listing = listingRoute(post.category);
  const previous = group.at(index - 1)!.info;
  const next = group[(index + 1) % group.length]!.info;
  const previousRoute = `../${previous.slug}/`;
  const nextRoute = `../${next.slug}/`;
  return renderPage({
    title: `${post.title} · Blog`, description: post.description, route: post.route, listing, version,
    body: `<article class="post-single" data-post="${escape(post.slug)}">
      <header class="post-header">
        <h1>${renderTitle(post, '')}</h1>
        <div class="post-meta">${metadata(post)}<span>taking-lying-flat</span></div>
      </header>
      <div class="lake-document">${content}</div>
      <footer class="post-footer">
        <div class="post-topics" aria-label="文章主题">${post.tags.map((tag) => `<span>${escape(tag)}</span>`).join('')}</div>
        <div class="post-actions"><a href="#top">返回顶部 ↑</a></div>
        ${group.length > 1 ? `<nav class="post-pagination" aria-label="同类文章翻页">
          <a href="${previousRoute}"><span>← 上一篇</span>${renderTitle(previous, previousRoute)}</a>
          <a class="post-next" href="${nextRoute}"><span>下一篇 →</span>${renderTitle(next, nextRoute)}</a>
        </nav>` : ''}
        <a class="back-link" href="${siteRoot(post.route)}${listing}">← ${listingNames[listing]}</a>
      </footer>
    </article>${toc}`,
  });
}
