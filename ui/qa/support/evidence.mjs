import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, lstatSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { sourcePaths } from './git-inputs.mjs';

function append(hash, name, content) {
  hash.update(name);
  hash.update('\0');
  hash.update(String(content.length));
  hash.update('\0');
  hash.update(content);
}

export function fingerprint(root) {
  const hash = createHash('sha256');
  for (const path of sourcePaths(root)) {
    const absolute = join(root, path);
    if (!existsSync(absolute)) { append(hash, path, Buffer.from('MISSING')); continue; }
    const stat = lstatSync(absolute);
    if (!stat.isFile()) throw new Error(`QA source inputs must be ordinary files: ${path}`);
    append(hash, `${path}:${stat.mode & 0o111}`, readFileSync(absolute));
  }
  return hash.digest('hex');
}

// Baselines are local artifacts, bound separately only for visual evidence.
export function baselineFingerprint(root) {
  const hash = createHash('sha256');
  const base = join(root, 'qa/__screenshots__');
  function visit(directory, prefix = '') {
    for (const entry of readdirSync(directory, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const path = join(directory, entry.name);
      const name = `${prefix}${entry.name}`;
      if (entry.isSymbolicLink()) throw new Error(`Unexpected baseline symlink: ${name}`);
      if (entry.isDirectory()) visit(path, `${name}/`);
      else if (entry.isFile()) append(hash, name, readFileSync(path));
    }
  }
  if (existsSync(base)) visit(base);
  return hash.digest('hex');
}
