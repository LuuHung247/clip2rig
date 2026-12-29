/** A server that is away is asked again by itself. Every other failure stays an
 * error, with a button to try again. */
export class Away extends Error {}

export async function reach(url: string, init: RequestInit | undefined, message: string): Promise<Response> {
  const response = await fetch(url, init).catch((reason: unknown) => {
    throw reason instanceof TypeError ? new Away(message) : reason
  })
  // What a gateway says for a server behind it that does not answer.
  if (response.status >= 502 && response.status <= 504) throw new Away(message)
  return response
}

/** 3 s, then twice as long each time, to a minute. */
export const retryDelay = (tries: number) => Math.min(3000 * 2 ** tries, 60_000)
