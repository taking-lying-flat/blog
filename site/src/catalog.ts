export const categoryTitles = {
  modeling: 'Modeling',
  infra: 'Infra',
  rollouts: 'Rollouts',
  diffusers: 'Diffusers',
  upstream: 'Upstream',
  staging: 'Staging',
} as const;
type Category = keyof typeof categoryTitles;
export const categoryIds = Object.keys(categoryTitles) as Category[];
type ArticleSource = {
  [K in Category]: { category: K; file: `../${K}/${string}.lake` }
}[Category];
export type ArticleEntry = ArticleSource & {
  slug: string;
  categoryOrder?: number;
  date: `${number}-${number}-${number}`;
  description: string;
  tags: string[];
};

export function listingRoute(category: Category) {
  return category === 'staging' ? '' : `${category}/` as const;
}

export type ListingRoute = ReturnType<typeof listingRoute>;
export interface CategoryGroup<T> { id: Category; posts: T[] }

export function validateCategoryStyles(css: string) {
  const rules = new Map<string, string>();
  for (const [, selectors, declarations] of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (selectors === undefined || declarations === undefined) continue;
    for (const selector of selectors.split(',')) rules.set(selector.trim().replace(/\s+/g, ' '), declarations);
  }
  for (const id of categoryIds) {
    for (const selector of [
      `.home-page [data-category="${id}"]`,
      `[data-color-mode="dark"] .home-page [data-category="${id}"]`,
    ]) {
      const declarations = rules.get(selector);
      for (const name of ['ink', 'border', 'bg']) {
        if (!declarations || !new RegExp(`(?:^|;)\\s*--category-${name}\\s*:\\s*[^;\\s]`).test(declarations)) {
          throw new Error(`Missing category color --category-${name}: ${selector}`);
        }
      }
    }
  }
}

export function orderCategories<T extends ArticleEntry>(posts: T[]) {
  const groups = new Map<Category, CategoryGroup<T>>(
    categoryIds.map(id => [id, { id, posts: [] }]),
  );
  for (const post of posts) {
    const group = groups.get(post.category);
    if (!group) throw new Error(`Invalid article category: ${post.slug}`);
    if (post.categoryOrder !== undefined && (!Number.isInteger(post.categoryOrder) || post.categoryOrder < 1)) {
      throw new Error(`Invalid category reading order: ${post.slug}`);
    }
    group.posts.push(post);
  }
  for (const group of groups.values()) {
    group.posts.sort((a, b) => (a.categoryOrder ?? Number.MAX_SAFE_INTEGER) - (b.categoryOrder ?? Number.MAX_SAFE_INTEGER));
  }
  return groups.values();
}
