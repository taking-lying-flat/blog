const categories = [
  { id: 'reports', title: 'Technical Reports' },
  { id: 'token-mixer', title: 'Token Mixer' },
  { id: 'distributed-parallelism', title: 'Distributed Parallelism' },
  { id: 'speculative-decoding', title: 'Speculative Decoding' },
  { id: 'infra', title: 'AI Infra' },
  { id: 'model-efficiency', title: 'Model Efficiency' },
  { id: 'rollouts', title: 'Rollouts', standalone: true },
  { id: 'diffusers', title: 'Diffusers', standalone: true },
  { id: 'ai-systems', title: 'AI SYSTEMS' },
  { id: 'upstream', title: 'Upstream', standalone: true },
] as const;
export const standaloneCategories = categories.filter(category => 'standalone' in category);
type Category = typeof categories[number]['id'];
type Standalone = typeof standaloneCategories[number]['id'];
type StandaloneSource = {
  [K in Standalone]: { category: K; file: `../${K}/${string}.lake` }
}[Standalone];
export type ArticleEntry = {
  slug: string;
  categoryOrder?: number;
  date: `${number}-${number}-${number}`;
  description: string;
  tags: string[];
} & (
  | StandaloneSource
  | { category: Exclude<Category, Standalone>; file: `../papers/${string}/${string}.lake` }
);

export function listingRoute(category: Category) {
  const section = standaloneCategories.find(({ id }) => id === category);
  return section ? `${section.id}/` as const : '';
}

export interface CategoryGroup<T> { id: Category; title: string; posts: T[] }

export function validateCategoryStyles(css: string) {
  const rules = new Map<string, string>();
  for (const [, selectors, declarations] of css.replace(/\/\*[\s\S]*?\*\//g, '').matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    if (selectors === undefined || declarations === undefined) continue;
    for (const selector of selectors.split(',')) rules.set(selector.trim().replace(/\s+/g, ' '), declarations);
  }
  for (const { id } of categories) {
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
    categories.map(category => [category.id, { ...category, posts: [] }]),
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
