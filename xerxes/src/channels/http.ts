// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ChannelFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>

export interface JsonRequestOptions {
  readonly body?: unknown
  readonly fetchImplementation?: ChannelFetch
  readonly headers?: Readonly<Record<string, string>>
  readonly signal?: AbortSignal
}

export interface FormRequestOptions {
  readonly body: Readonly<Record<string, string | number | boolean | undefined>>
  readonly fetchImplementation?: ChannelFetch
  readonly headers?: Readonly<Record<string, string>>
  readonly signal?: AbortSignal
}

export class ChannelHttpError extends Error {
  readonly status: number
  constructor(status: number, message = `channel HTTP request failed (${status})`) {
    super(message); this.name = new.target.name; this.status = status
  }
}

export const postJson = <T = unknown>(url: string, options: JsonRequestOptions = {}): Promise<T | undefined> =>
  send<T>(url, 'POST', 'application/json', options.body === undefined ? undefined : JSON.stringify(options.body), options)

export const putJson = <T = unknown>(url: string, options: JsonRequestOptions = {}): Promise<T | undefined> =>
  send<T>(url, 'PUT', 'application/json', options.body === undefined ? undefined : JSON.stringify(options.body), options)

export async function postForm<T = unknown>(url: string, options: FormRequestOptions): Promise<T | undefined> {
  const body = new URLSearchParams()
  for (const [k, v] of Object.entries(options.body)) if (v !== undefined) body.set(k, String(v))
  return send<T>(url, 'POST', 'application/x-www-form-urlencoded;charset=UTF-8', body, options)
}

export function providerUrl(baseUrl: string, path: string): string {
  validateHttpUrl(baseUrl)
  return new URL(`./${path.replace(/^\/+/, '')}`, baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`).toString()
}

async function send<T>(
  url: string,
  method: 'POST' | 'PUT',
  contentType: string,
  body: BodyInit | undefined,
  options: { readonly fetchImplementation?: ChannelFetch; readonly headers?: Readonly<Record<string, string>>; readonly signal?: AbortSignal },
): Promise<T | undefined> {
  validateHttpUrl(url)
  const response = await (options.fetchImplementation ?? fetch)(url, {
    method,
    headers: { Accept: 'application/json', 'Content-Type': contentType, ...options.headers },
    ...(body === undefined ? {} : { body }),
    ...(options.signal ? { signal: options.signal } : {}),
  })
  if (!response.ok) throw new ChannelHttpError(response.status)
  const text = await response.text()
  if (!text) return undefined
  try { return JSON.parse(text) as T } catch { return undefined }
}

function validateHttpUrl(url: string): void {
  let parsed: URL
  try { parsed = new URL(url) } catch (error) { throw new TypeError('channel URL must be absolute', { cause: error }) }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') throw new TypeError('channel URL must use HTTP or HTTPS')
}
