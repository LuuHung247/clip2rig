export class ApiError extends Error {
  constructor(public readonly status: number) {
    super(`The request failed (HTTP ${status}).`);
    this.name = 'ApiError';
  }
}

// Each feature supplies a parser that validates unknown external data.
export async function requestJson<T>(
  input: string,
  parse: (value: unknown) => T,
  init?: RequestInit,
): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!headers.has('Accept')) headers.set('Accept', 'application/json');
  const response = await fetch(input, { ...init, headers });
  if (!response.ok) throw new ApiError(response.status);
  const value: unknown = await response.json();
  return parse(value);
}
