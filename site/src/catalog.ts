const categories = [
  { id: 'reports', title: 'Technical Reports' },
  { id: 'token-mixer', title: 'Token Mixer' },
  { id: 'distributed-parallelism', title: 'Distributed Parallelism' },
  { id: 'speculative-decoding', title: 'Speculative Decoding' },
  { id: 'infra', title: 'AI Infra' },
  { id: 'model-efficiency', title: 'Model Efficiency' },
  { id: 'policy', title: 'Policy Optimization' },
  { id: 'generative', title: 'Generative Models' },
  { id: 'issues', title: 'GitHub Issue' },
  { id: 'ai-systems', title: 'AI SYSTEMS' },
] as const;
type Category = typeof categories[number]['id'];
export type ArticleEntry = {
  file: `../lakes/${string}/${string}.lake`;
  slug: string;
  category: Category;
  categoryOrder?: number;
  date: `${number}-${number}-${number}`;
  description: string;
  tags: string[];
};

export interface CategoryGroup<T> { id: Category; title: string; posts: T[] }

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
