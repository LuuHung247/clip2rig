import { readdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';

// Bulletproof-style dependency direction: app composes features and shared code.
export function architectureZones(root) {
  const features = join(root, 'src/features');
  const names = existsSync(features) ? readdirSync(features, { withFileTypes: true })
    .filter(entry => entry.isDirectory()).map(entry => entry.name) : [];
  return [
    { target: './src/features', from: './src/app', message: 'Compose features in the app layer.' },
    { target: ['./src/components', './src/lib', './src/hooks', './src/utils', './src/types', './src/config'], from: ['./src/features', './src/app'], message: 'Shared code must not depend on app or features.' },
    ...names.map(name => ({
      target: `./src/features/${name}`, from: './src/features', except: [`./${name}`],
      message: 'Keep features independent; compose them in the app layer.',
    })),
  ];
}
