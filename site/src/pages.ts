import { escape, renderPage, siteRoot } from './html.ts';
import type { AssetVersion } from './assets.ts';
import { categoryTitles, listingRoute, type CategoryGroup } from './catalog.ts';
import type { Post } from './article.ts';

const dates = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'long', timeZone: 'UTC' });
const metadata = (post: Post) => `<time datetime="${post.date}">${dates.format(new Date(post.date))}</time><span>约 ${post.readingMinutes} 分钟</span>`;

// Keep ambient movement in the gutters, clear of the reading column.
const ambientGutters = (kind: 'day' | 'night') => ['left', 'right'].map((side, sideIndex) => {
  const points: [number, number][] = kind === 'day'
    ? [[21, 35], [66, 51], [42, 71], [79, 83], [28, 92]]
    : [[19, 16], [65, 27], [34, 39], [83, 48], [21, 61], [62, 75], [42, 87]];
  const particles = points.map(([x, y], index) =>
    `<i style="--x:${sideIndex ? 100 - x : x}%;--y:${(y + sideIndex * 9) % 94}%;--duration:${(kind === 'day' ? 12 : 5) + index * 1.3}s;--delay:-${index * 2.7 + sideIndex * 3.4}s"></i>`).join('');
  return `<span class="home-sky-gutter home-sky-${side}">${particles}${kind === 'night' ? '<b class="home-meteor"></b>' : ''}</span>`;
}).join('');

export function renderListing({ id, posts }: CategoryGroup<Post>, version: AssetVersion) {
  const route = listingRoute(id);
  const root = siteRoot(route);
  const name = categoryTitles[id];
  return renderPage({
    title: `${name} · Blog`, route, version,
    body: `<div class="home-garden" aria-hidden="true">
    <img class="home-background-day" src="${root}${version('assets/site/garden-background.png')}" width="1536" height="1024" alt="" decoding="async" fetchpriority="high" draggable="false">
    <img class="home-background-night" src="${root}${version('assets/site/starry-background.png')}" width="1536" height="1024" alt="" decoding="async" draggable="false">
    <div class="home-atmosphere home-atmosphere-day">${ambientGutters('day')}</div>
    <div class="home-atmosphere home-atmosphere-night">${ambientGutters('night')}</div>
  </div>
  <section class="post-list" data-category="${id}" aria-label="${name} 目录">
    ${posts.map(post => `<article class="post-entry" data-slug="${escape(post.slug)}">
      <h3><a href="${root}${post.route}">${escape(post.title)}</a></h3>
      <footer class="entry-footer">
        <div class="entry-details">
          <div class="post-meta">${metadata(post)}</div>
          <ul class="entry-topics" aria-label="文章主题">${post.tags.map((tag) => `<li${tag.startsWith('#') ? ' class="reference"' : ''}>${escape(tag)}</li>`).join('')}</ul>
        </div>
        <svg class="entry-arrow" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6"/></svg>
      </footer>
    </article>`).join('\n')}
  </section>`,
  });
}

export function renderPost(group: readonly Post[], index: number, version: AssetVersion) {
  const post = group[index]!;
  const listing = listingRoute(post.category);
  const root = siteRoot(post.route);
  const previous = group.at(index - 1)!;
  const next = group[(index + 1) % group.length]!;
  return renderPage({
    title: `${post.title} · Blog`, route: post.route, listing, version,
    body: `<article class="post-single" data-post="${escape(post.slug)}">
      <header class="post-header">
        <h1>${escape(post.title)}</h1>
        <div class="post-meta">${metadata(post)}<span>taking-lying-flat</span></div>
      </header>
      <div class="lake-document">${post.content}</div>
      <footer class="post-footer">
        <div class="post-topics" aria-label="文章主题">${post.tags.map((tag) => `<span>${escape(tag)}</span>`).join('')}</div>
        <div class="post-actions"><a href="#top">返回顶部 ↑</a></div>
        ${group.length > 1 ? `<nav class="post-pagination" aria-label="同类文章翻页">
          <a href="../${previous.slug}/"><span>← 上一篇</span>${escape(previous.title)}</a>
          <a class="post-next" href="../${next.slug}/"><span>下一篇 →</span>${escape(next.title)}</a>
        </nav>` : ''}
        <a class="back-link" href="${root}${listing}">← ${categoryTitles[post.category]}</a>
      </footer>
    </article>${post.toc}`,
  });
}
