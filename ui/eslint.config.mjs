import { fileURLToPath } from 'node:url';
import js from '@eslint/js';
import globals from 'globals';
import tseslint from 'typescript-eslint';
import reactHooks from 'eslint-plugin-react-hooks';
import reactRefresh from 'eslint-plugin-react-refresh';
import importPlugin from 'eslint-plugin-import-x';
import { architectureZones } from './tooling/architecture.mjs';

const root = fileURLToPath(new URL('.', import.meta.url));
export default tseslint.config(
  { ignores: ['dist/**', 'node_modules/**', 'references/**', 'qa/**'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ['src/**/*.{ts,tsx}'],
    languageOptions: { globals: globals.browser },
    plugins: { 'react-hooks': reactHooks, 'react-refresh': reactRefresh, 'import-x': importPlugin },
    settings: { 'import-x/resolver': { typescript: { project: './tsconfig.app.json' } } },
    rules: {
      ...reactHooks.configs.recommended.rules,
      'react-refresh/only-export-components': ['error', { allowConstantExport: true }],
      'import-x/no-restricted-paths': ['error', { basePath: root, zones: architectureZones(root) }],
    },
  },
);
