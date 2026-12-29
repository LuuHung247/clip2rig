import '@testing-library/jest-dom/vitest';
import { cleanup, configure } from '@testing-library/react';
import { afterEach, vi } from 'vitest';

// A busy machine can take more than the default second to paint. This is a limit,
// not a sleep: a wait ends as soon as it holds. It stays under the 5 s polls of
// the app, so that no wait can be answered by a poll instead of the action.
const WAIT_MS = 4000;
configure({ asyncUtilTimeout: WAIT_MS });
const waitFor = vi.waitFor;
vi.waitFor = ((callback, options) => waitFor(callback,
  typeof options === 'number' ? options : { timeout: WAIT_MS, ...options })) as typeof vi.waitFor;

afterEach(cleanup);
