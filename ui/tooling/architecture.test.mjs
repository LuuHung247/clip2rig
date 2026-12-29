import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { tmpdir } from 'node:os';
import { ESLint } from 'eslint';
import importPlugin from 'eslint-plugin-import-x';
import { architectureZones } from './architecture.mjs';

async function inspect(file, source) {
  const root = mkdtempSync(join(tmpdir(), 'ui-template-boundaries-'));
  try {
    for (const name of ['src/features/alpha/value.js', 'src/features/beta/value.js', 'src/components/value.js', 'src/app/value.js']) {
      const path = join(root, name);
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, 'export const value = 1;');
    }
    const lint = new ESLint({ cwd: root, overrideConfigFile: true, overrideConfig: [{
      plugins: { 'import-x': importPlugin },
      rules: { 'import-x/no-restricted-paths': ['error', { basePath: root, zones: architectureZones(root) }] },
    }] });
    const [result] = await lint.lintText(source, { filePath: join(root, file) });
    return result.messages.filter(message => message.ruleId === 'import-x/no-restricted-paths');
  } finally { rmSync(root, { recursive: true, force: true }); }
}

test('app can compose a feature', async () => {
  assert.equal((await inspect('src/app/example.js', "import { value } from '../features/alpha/value.js';")).length, 0);
});
test('feature cannot import another feature', async () => {
  assert.equal((await inspect('src/features/alpha/example.js', "import { value } from '../beta/value.js';")).length, 1);
});
test('feature cannot depend on app composition', async () => {
  assert.equal((await inspect('src/features/alpha/example.js', "import { value } from '../../app/value.js';")).length, 1);
});
test('shared UI cannot depend on domain features', async () => {
  assert.equal((await inspect('src/components/example.js', "import { value } from '../features/alpha/value.js';")).length, 1);
});
test('a feature can use its own modules and shared UI', async () => {
  assert.equal((await inspect('src/features/alpha/example.js', "import { value } from './value.js'; import { value as shared } from '../../components/value.js';")).length, 0);
});
