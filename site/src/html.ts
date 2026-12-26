import type { AssetVersion } from './assets.ts';

export type ArticleRoute = `posts/${string}/`;
export const listingNames = {
  '': 'Papers',
  'infra/': 'Infra',
  'rollouts/': 'Rollouts',
  'diffusers/': 'Diffusers',
  'upstream/': 'Upstream',
} as const;
export type ListingRoute = keyof typeof listingNames;
const navigation = { ...listingNames, 'keep-digging/': 'Keep Digging' };
type PageOptions = { title: string; description: string; body: string; version: AssetVersion } & (
  | { route: keyof typeof navigation }
  | { route: ArticleRoute; listing: ListingRoute }
);

export const siteUrl = 'https://taking-lying-flat.github.io/blog/';
const htmlEntities: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
export const escape = (value: string) => value.replace(/[&<>"]/g, character => htmlEntities[character] ?? character);

export function siteRoot(route: PageOptions['route']) {
  return '../'.repeat(route.split('/').filter(Boolean).length) || './';
}

export function renderPage(options: PageOptions) {
  const { title, description, route, body, version } = options;
  const article = 'listing' in options;
  const pageClass = article ? 'post-page' : route === 'keep-digging/' ? 'contributions-page' : 'home-page';
  const root = siteRoot(route);
  const active = article ? options.listing : route;
  const menu = Object.entries(navigation).map(([path, name]) => {
    const current = path === active ? ` aria-current="${article ? 'location' : 'page'}"` : '';
    return `<li><a href="${root}${path}"${current}>${name}</a></li>`;
  }).join('\n        ');
  const styles = (article ? ['math.css', 'code-theme.css', 'reader.css', 'lake.css', 'toc.css'] : ['reader.css'])
    .map(file => 'assets/' + file);
  if (route === 'keep-digging/') styles.push('keep-digging/style.css');
  const asset = (file: string) => `${root}${file}?v=${version(file)}`;
  const links = styles.map(file => `<link rel="stylesheet" href="${asset(file)}">`).join('\n  ');
  return `<!doctype html>
<html lang="zh-CN" data-color-mode="auto" data-light-theme="light_tritanopia" data-dark-theme="dark_tritanopia">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#ffffff">
  <meta name="description" content="${escape(description)}">
  <meta property="og:type" content="${article ? 'article' : 'website'}">
  <meta property="og:title" content="${escape(title)}">
  <meta property="og:description" content="${escape(description)}">
  <meta property="og:url" content="${siteUrl}${route}">
  <meta name="twitter:card" content="summary">
  <title>${escape(title)}</title>
  <link rel="canonical" href="${siteUrl}${route}">
  <link rel="icon" href="${asset('assets/github-avatar.jpg')}" type="image/jpeg" sizes="160x160">
  <link rel="stylesheet" href="${asset('assets/fonts/index.css')}">
  <link rel="stylesheet" href="${asset('assets/fonts/noto-sans-sc.css')}">
  <link rel="stylesheet" href="${asset('assets/fonts/noto-serif-sc.css')}">
  <link rel="stylesheet" href="${asset('assets/github-light-tritanopia.css')}">
  <link rel="stylesheet" href="${asset('assets/github-dark-tritanopia.css')}">
  ${links}
  <script type="module" blocking="render" src="${asset('assets/reader.js')}"></script>
</head>
<body id="top" class="${pageClass}-shell">
  <a class="skip-link" href="#main">跳转到正文</a>
  <header class="site-header">
    <nav class="nav" aria-label="主导航">
      <div class="logo">
        <a href="${root}">Blog</a>
        <button class="theme-toggle" type="button" aria-label="切换配色" title="切换配色" hidden>
          <svg class="moon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M20.8 13.1A9 9 0 0 1 10.9 3.2a9 9 0 1 0 9.9 9.9Z"/></svg>
          <svg class="sun" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
        </button>
      </div>
      <ul class="menu">
        ${menu}
      </ul>
    </nav>
  </header>
  <main class="main ${pageClass}" id="main">${body}</main>
  <footer class="site-footer">
    ${article ? '' : `<img class="footer-art" src="${asset('assets/anime-readers.png')}" width="2172" height="724" alt="" aria-hidden="true" loading="lazy" decoding="async">`}
    <span>© 2026 <a href="${root}">Blog</a></span>
    <span>托管于 <a href="https://github.com/taking-lying-flat/blog">GitHub Pages</a></span>
  </footer>
</body>
</html>\n`;
}
