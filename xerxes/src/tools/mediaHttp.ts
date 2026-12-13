// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ProviderError, ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import type { JsonObject, JsonValue } from '../types/toolCalls.js'

export type MediaFetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
export const MAX_BINARY_RESPONSE_BYTES = 64 * 1_024 * 1_024
export const MAX_JSON_RESPONSE_BYTES = 8 * 1_024 * 1_024

export interface HttpMediaClientOptions {
  readonly allowUnauthenticated?: boolean; readonly apiKey?: string; readonly authHeader?: string; readonly authScheme?: string
  readonly baseUrl: string; readonly fetchImplementation?: MediaFetch; readonly headers?: Readonly<Record<string, string>>
  readonly maxBinaryResponseBytes?: number; readonly maxJsonResponseBytes?: number; readonly providerName?: string
}

export class HttpMediaClient {
  private readonly apiKey: string; private readonly authHeader: string; private readonly authScheme: string
  private readonly baseUrl: URL; private readonly fetchImplementation: MediaFetch; private readonly headers: Readonly<Record<string, string>>
  private readonly maxBinaryResponseBytes: number; private readonly maxJsonResponseBytes: number
  readonly providerName: string

  constructor(options: HttpMediaClientOptions) {
    this.baseUrl = normalizedBaseUrl(options.baseUrl)
    this.apiKey = options.apiKey?.trim() ?? ''
    this.authHeader = nonEmptySetting(options.authHeader ?? 'Authorization', 'authHeader')
    this.authScheme = options.authScheme ?? 'Bearer'
    this.headers = Object.freeze({ ...(options.headers ?? {}) })
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.maxBinaryResponseBytes = positiveByteLimit(options.maxBinaryResponseBytes ?? MAX_BINARY_RESPONSE_BYTES, 'maxBinaryResponseBytes')
    this.maxJsonResponseBytes = positiveByteLimit(options.maxJsonResponseBytes ?? MAX_JSON_RESPONSE_BYTES, 'maxJsonResponseBytes')
    this.providerName = options.providerName?.trim() || 'media'
    if (!this.apiKey && !options.allowUnauthenticated) {
      throw new ConfigurationError('media.apiKey', `${this.providerName} media requests require an explicit API key; pass allowUnauthenticated=true only for an intentionally unauthenticated local gateway.`)
    }
  }

  async postBinary(path: string, payload: JsonValue, signal?: AbortSignal): Promise<Uint8Array> {
    const res = await this.request(path, { body: JSON.stringify(payload), headers: { Accept: '*/*', 'Content-Type': 'application/json' }, ...(signal === undefined ? {} : { signal }) })
    return readBoundedBody(res, this.maxBinaryResponseBytes, this.providerName, 'binary')
  }

  async postForm(path: string, form: FormData, signal?: AbortSignal): Promise<JsonValue> {
    return parseJsonResponse(await this.request(path, { body: form, ...(signal === undefined ? {} : { signal }) }), this.providerName, this.maxJsonResponseBytes)
  }

  async postJson(path: string, payload: JsonValue, signal?: AbortSignal): Promise<JsonValue> {
    const res = await this.request(path, { body: JSON.stringify(payload), headers: { 'Content-Type': 'application/json' }, ...(signal === undefined ? {} : { signal }) })
    return parseJsonResponse(res, this.providerName, this.maxJsonResponseBytes)
  }

  private async request(path: string, opts: { readonly body?: BodyInit; readonly headers?: Readonly<Record<string, string>>; readonly signal?: AbortSignal }): Promise<Response> {
    const headers: Record<string, string> = { Accept: 'application/json', ...this.headers, ...opts.headers }
    if (this.apiKey) headers[this.authHeader] = this.authScheme ? `${this.authScheme} ${this.apiKey}` : this.apiKey
    const target = this.url(path)
    let response: Response
    try {
      response = await this.fetchImplementation(target, { method: 'POST', headers, ...(opts.body === undefined ? {} : { body: opts.body }), ...(opts.signal === undefined ? {} : { signal: opts.signal }) })
    } catch (error) { throw new ProviderError(this.providerName, 'media request could not reach the configured provider', error) }
    if (!response.ok) throw new ProviderError(this.providerName, `media request failed with HTTP ${response.status}`, undefined, { status: response.status })
    return response
  }

  private url(path: string): URL {
    const normalized = path.replace(/^\/+/, '')
    if (!normalized) throw new ValidationError('media.path', 'must be a non-empty provider-relative path', path)
    if (normalized.split('/').includes('..')) throw new ValidationError('media.path', 'must not contain parent-directory (..) segments', path)
    return new URL(normalized, this.baseUrl)
  }
}

export class MediaPortRegistry<T> {
  private readonly providers = new Map<string, T>()
  constructor(private readonly field = 'provider') {}
  register(name: string, port: T): void { this.providers.set(requiredMediaText(name, this.field).toLowerCase(), port) }
  names(): string[] { return [...this.providers.keys()].sort((a, b) => a.localeCompare(b)) }
  protected resolve(name: string): T {
    const port = this.providers.get(requiredMediaText(name, this.field).toLowerCase())
    if (!port) throw new ValidationError(this.field, `is not registered; available: ${this.names().join(', ') || '(none)'}`, name)
    return port
  }
}

export function requiredMediaText(value: string, field: string): string {
  const normalized = value.trim()
  if (!normalized) throw new ValidationError(field, 'must be a non-empty string', value)
  return normalized
}

export function decodeMediaBase64(value: string, field: string): Uint8Array {
  const normalized = value.replace(/\s/g, '')
  if (!normalized || !/^[A-Za-z0-9+/]*={0,2}$/.test(normalized) || normalized.length % 4 === 1) throw new ValidationError(field, 'must be valid non-empty base64 data', value)
  return new Uint8Array(Buffer.from(normalized, 'base64'))
}

export const encodeMediaBase64 = (value: Uint8Array): string => Buffer.from(value).toString('base64')

const MEDIA_TYPE_PARAMETER = /^[a-z0-9_.-]+=(?:[a-z0-9_.+-]+(?:,[a-z0-9_.+-]+)*|"[a-z0-9_.+, -]*")$/

export function requiredMediaType(value: string, prefix: 'audio/' | 'image/', field: string): string {
  const [head = '', ...params] = value.split(';')
  const normalized = head.trim().toLowerCase()
  if (!normalized.startsWith(prefix) || !/^[a-z0-9.+-]+\/[a-z0-9.+-]+$/.test(normalized)) throw new ValidationError(field, `must be a valid ${prefix} media type`, value)
  if (params.length > 4) throw new ValidationError(field, 'has too many media type parameters', value)
  for (const p of params) if (!MEDIA_TYPE_PARAMETER.test(p.trim().toLowerCase())) throw new ValidationError(field, 'has an invalid media type parameter; expected name=value', value)
  return normalized
}

export function jsonArray(value: JsonValue, field: string): readonly JsonValue[] {
  if (!Array.isArray(value)) throw new ProviderError('media', `provider response field ${field} must be an array`)
  return value
}

export function jsonObject(value: JsonValue, field: string): JsonObject {
  if (!isRecord(value)) throw new ProviderError('media', `provider response field ${field} must be an object`)
  return value as JsonObject
}

export const jsonString = (value: JsonValue | undefined): string | undefined => (typeof value === 'string' ? value : undefined)

function nonEmptySetting(value: string, field: string): string {
  const n = value.trim()
  if (!n) throw new ConfigurationError(`media.${field}`, 'must not be empty')
  return n
}

function positiveByteLimit(value: number, field: string): number {
  if (!Number.isInteger(value) || value < 1) throw new ConfigurationError(`media.${field}`, 'must be a positive integer byte limit')
  return value
}

function normalizedBaseUrl(value: string): URL {
  let url: URL
  try { url = new URL(value) } catch (error) { throw new ConfigurationError('media.baseUrl', 'must be an absolute HTTP(S) URL', { cause: error }) }
  if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new ConfigurationError('media.baseUrl', 'must use HTTP or HTTPS')
  if (!url.pathname.endsWith('/')) url.pathname += '/'
  return url
}

async function parseJsonResponse(response: Response, providerName: string, maxBytes: number): Promise<JsonValue> {
  const body = new TextDecoder().decode(await readBoundedBody(response, maxBytes, providerName, 'JSON'))
  if (!body) throw new ProviderError(providerName, 'media provider returned an empty JSON response')
  try { return JSON.parse(body) as JsonValue } catch (error) { throw new ProviderError(providerName, 'media provider returned invalid JSON', error) }
}

async function readBoundedBody(response: Response, maxBytes: number, providerName: string, kind: string): Promise<Uint8Array> {
  const over = () => new ProviderError(providerName, `media provider ${kind} response exceeded the ${maxBytes}-byte limit`)
  const declared = Number(response.headers.get('content-length'))
  if (Number.isFinite(declared) && declared > maxBytes) throw over()
  if (response.body === null) return new Uint8Array(0)
  const reader = response.body.getReader(), chunks: Uint8Array[] = []
  let total = 0, overflow = false
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value?.byteLength ?? 0
      if (total > maxBytes) { overflow = true; break }
      if (value) chunks.push(value)
    }
  } finally { if (overflow) await reader.cancel().catch(() => undefined); reader.releaseLock() }
  if (overflow) throw over()
  if (chunks.length === 1) return chunks[0]!
  const body = new Uint8Array(total)
  for (let offset = 0, i = 0; i < chunks.length; i++) { body.set(chunks[i]!, offset); offset += chunks[i]!.byteLength }
  return body
}
