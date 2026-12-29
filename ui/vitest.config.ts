import { defineConfig, mergeConfig } from 'vitest/config';
import viteConfig from './vite.config.ts';

export default mergeConfig(viteConfig, defineConfig({
  test: {
    environment: 'jsdom',
    setupFiles: ['./src/testing/setup.ts'],
    include: ['src/**/*.test.{ts,tsx}'],
    // Above the wait limit of src/testing/setup.ts, so that a failed wait says what it waited for.
    testTimeout: 15_000,
    clearMocks: true,
    restoreMocks: true,
  },
}));
