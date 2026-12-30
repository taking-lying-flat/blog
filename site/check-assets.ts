import { createHash } from 'node:crypto';
import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import catalog from './posts.ts';
import { categoryIds } from './src/catalog.ts';
import { localAsset, readLake } from './src/lake.ts';

const root = path.resolve(import.meta.dirname, '../../../..');
const directory = path.join(root, 'assets');

const problems: string[] = [];
const registered = new Set(catalog.map(entry => path.resolve(root, 'site', entry.file)));
const sources = await Promise.all(categoryIds.map(async id => {
  const folder = path.join(root, id);
  return (await readdir(folder)).map(file => path.join(folder, file));
}));
const images = (await readdir(directory, { withFileTypes: true, recursive: true }))
  .filter(entry => entry.isFile())
  .map(entry => path.relative(root, path.join(entry.parentPath, entry.name)))
  .filter(file => !file.startsWith('assets/site/') && !file.startsWith('assets/digging/'));
const used = new Set<string>();
if (registered.size !== catalog.length) problems.push('Duplicate Lake entries in site/posts.ts');
if (new Set(catalog.map(entry => entry.slug)).size !== catalog.length) problems.push('Duplicate post slug in site/posts.ts');
for (const file of sources.flat()) {
  if (!file.endsWith('.lake')) problems.push('Unexpected article file: ' + path.relative(root, file));
  else if (!registered.has(file)) problems.push('Unregistered Lake: ' + path.relative(root, file));
}
for (const file of registered) {
  try {
    const { assets } = await readLake(file);
    for (const asset of assets) used.add(asset);
  } catch (error) {
    problems.push(path.relative(root, file) + ': ' + String(error));
  }
}
const hashes = new Map<string, string>();
for (const file of images) {
  try {
    localAsset(file);
  } catch (error) {
    problems.push(String(error));
  }
  if (!used.has(file)) problems.push('Unused image: ' + file);
  const hash = createHash('sha256').update(await readFile(path.join(root, file))).digest('hex');
  if (path.parse(file).name !== hash.slice(0, 32)) problems.push('Invalid image filename: ' + file);
  const duplicate = hashes.get(hash);
  if (duplicate) problems.push('Duplicate images: ' + duplicate + ', ' + file);
  else hashes.set(hash, file);
}
if (problems.length) {
  console.error(problems.join('\n'));
  process.exitCode = 1;
} else {
  console.log('Checked ' + registered.size + ' Lake articles and ' + images.length +
    ' shared article images: no missing, unused, or duplicate images.');
}
