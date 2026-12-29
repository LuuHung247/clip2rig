import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';

export function sourcePaths(root) {
  let top;
  try {
    top = execFileSync('git', ['-C', root, 'rev-parse', '--show-toplevel'], { encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] }).trim();
  } catch { throw new Error('QA evidence requires a Git repository root. Run git init in the project first.'); }
  if (resolve(top) !== resolve(root)) throw new Error('QA evidence must run from the intended Git repository root.');
  const output = execFileSync('git', ['-C', root, 'ls-files', '--cached', '--others', '--exclude-standard', '-z']);
  const paths = [...new Set(output.toString('utf8').split('\0').filter(Boolean))].sort();
  if (paths.length === 0) return [];
  let ignored;
  try {
    ignored = execFileSync('git', ['-C', root, 'check-ignore', '--no-index', '-z', '--stdin'], { input: paths.join('\0') + '\0', stdio: ['pipe', 'pipe', 'pipe'] });
  } catch (error) {
    if (error.status !== 1) throw error;
    ignored = error.stdout;
  }
  const excluded = new Set(ignored.toString('utf8').split('\0').filter(Boolean));
  return paths.filter(path => !excluded.has(path));
}
