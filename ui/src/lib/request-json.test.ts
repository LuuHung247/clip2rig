import { afterEach, expect, it, vi } from 'vitest';
import { ApiError, requestJson } from './request-json';

afterEach(() => vi.unstubAllGlobals());

function parseName(value: unknown): string {
  if (!value || typeof value !== 'object' || !('name' in value) || typeof value.name !== 'string') {
    throw new Error('Invalid API data');
  }
  return value.name;
}

it('validates unknown response data through the caller parser', async () => {
  const fetch = vi.fn().mockResolvedValue(Response.json({ name: 'Example' }));
  vi.stubGlobal('fetch', fetch);
  await expect(requestJson('/api/example', parseName)).resolves.toBe('Example');
});

it('keeps the HTTP status when a request fails', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 403 })));
  await expect(requestJson('/api/example', parseName)).rejects.toMatchObject({ name: 'ApiError', status: 403 });
  expect(new ApiError(403)).toBeInstanceOf(Error);
});

it('rejects malformed external data instead of silently casting it', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(Response.json({ name: 42 })));
  await expect(requestJson('/api/example', parseName)).rejects.toThrow('Invalid API data');
});
