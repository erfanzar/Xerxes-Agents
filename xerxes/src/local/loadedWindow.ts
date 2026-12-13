// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, isRecord } from '../core/parse.js'
import { isLoopbackBaseUrl } from '../llms/providerRegistry.js'
import { posInt } from './shared.js'

export const LOADED_WINDOW_TIMEOUT_MS = 3000
const MAX_RESPONSE_BYTES = 1_048_576
const tooLarge = (path: string) => new Error(`response from ${path} is larger than ${MAX_RESPONSE_BYTES} bytes`)

export type LocalEngineName = 'lmstudio' | 'llama-server'
export type WindowFetch = (url: string, init: { readonly signal: AbortSignal; readonly headers: Readonly<Record<string, string>> }) => Promise<Response>
export type LoadedWindows =
  | { readonly ok: true; readonly engine: 'lmstudio'; readonly windows: ReadonlyMap<string, number> }
  | { readonly ok: true; readonly engine: 'llama-server'; readonly window: number }
  | { readonly ok: false; readonly reason: string }
export interface ProbeLoadedWindowsInput { readonly baseUrl: string; readonly apiKey?: string; readonly signal?: AbortSignal; readonly timeoutMs?: number }
export interface LmStudioModelEntry {
  readonly id: string; readonly state: string; readonly type?: string
  readonly loadedContextLength?: number; readonly maxContextLength?: number
}

export function loopbackOrigin(baseUrl: string): string | undefined {
  if (!isLoopbackBaseUrl(baseUrl)) return undefined
  try { const url = new URL(baseUrl.trim()); return url.protocol === 'http:' || url.protocol === 'https:' ? url.origin : undefined }
  catch { return undefined }
}

export function parseLmStudioModels(value: unknown): LmStudioModelEntry[] | undefined {
  if (!isRecord(value) || !Array.isArray(value.data)) return undefined
  const entries: LmStudioModelEntry[] = []
  for (const item of value.data) {
    if (!isRecord(item) || typeof item.id !== 'string' || item.id.trim() === '' || typeof item.state !== 'string') return undefined
    const loaded = posInt(item.loaded_context_length), max = posInt(item.max_context_length)
    entries.push({
      id: item.id, state: item.state,
      ...(typeof item.type === 'string' ? { type: item.type } : {}),
      ...(loaded === undefined ? {} : { loadedContextLength: loaded }),
      ...(max === undefined ? {} : { maxContextLength: max }),
    })
  }
  return entries
}

export function lmStudioLoadedWindows(entries: readonly LmStudioModelEntry[]): Map<string, number> {
  const windows = new Map<string, number>()
  for (const e of entries) if (e.state === 'loaded' && e.loadedContextLength !== undefined) windows.set(e.id, e.loadedContextLength)
  return windows
}

export const llamaServerWindow = (value: unknown): number | undefined =>
  !isRecord(value) ? undefined : (isRecord(value.default_generation_settings) ? posInt(value.default_generation_settings.n_ctx) : undefined) ?? posInt(value.n_ctx)

export const windowFor = (result: LoadedWindows, model: string): number | undefined =>
  !result.ok ? undefined : result.engine === 'llama-server' ? result.window : result.windows.get(model.trim())

type Fetched = { readonly kind: 'json'; readonly value: unknown } | { readonly kind: 'status'; readonly status: number }

async function readBoundedText(response: Response, path: string, signal: AbortSignal): Promise<string> {
  if (!response.body) return ''
  const reader = response.body.getReader(), decoder = new TextDecoder('utf-8')
  let bytes = 0, text = ''
  const onAbort = (): void => { void reader.cancel(signal.reason).catch(() => undefined) }
  signal.addEventListener('abort', onAbort, { once: true })
  try {
    for (;;) {
      signal.throwIfAborted()
      const chunk = await reader.read()
      signal.throwIfAborted()
      if (chunk.done) return text + decoder.decode()
      bytes += chunk.value.byteLength
      if (bytes > MAX_RESPONSE_BYTES) { await reader.cancel().catch(() => undefined); throw tooLarge(path) }
      text += decoder.decode(chunk.value, { stream: true })
    }
  } finally { signal.removeEventListener('abort', onAbort); reader.releaseLock() }
}

async function getJson(fetchFn: WindowFetch, url: string, headers: Readonly<Record<string, string>>, signal: AbortSignal): Promise<Fetched> {
  const response = await fetchFn(url, { signal, headers }), path = new URL(url).pathname
  if (!response.ok) { await response.body?.cancel().catch(() => undefined); return { kind: 'status', status: response.status } }
  const declared = Number(response.headers.get('content-length'))
  if (Number.isFinite(declared) && declared > MAX_RESPONSE_BYTES) { await response.body?.cancel().catch(() => undefined); throw tooLarge(path) }
  const text = await readBoundedText(response, path, signal)
  if (text.length > MAX_RESPONSE_BYTES) throw tooLarge(path)
  try { return { kind: 'json', value: JSON.parse(text) as unknown } } catch { throw new Error(`${path} returned invalid JSON`) }
}

export async function probeLoadedWindows(input: ProbeLoadedWindowsInput, fetchFn: WindowFetch): Promise<LoadedWindows> {
  const origin = loopbackOrigin(input.baseUrl)
  if (origin === undefined) return { ok: false, reason: 'not an http(s) loopback endpoint' }
  const timeoutMs = input.timeoutMs ?? LOADED_WINDOW_TIMEOUT_MS, controller = new AbortController()
  const timer = setTimeout(() => controller.abort(new Error(`no answer from ${origin} within ${timeoutMs}ms`)), timeoutMs)
  timer.unref?.()
  const onAbort = () => controller.abort(input.signal?.reason)
  input.signal?.addEventListener('abort', onAbort, { once: true })
  if (input.signal?.aborted) controller.abort(input.signal.reason)
  const apiKey = input.apiKey?.trim()
  const headers: Record<string, string> = { Accept: 'application/json', ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) }
  try {
    const lm = await getJson(fetchFn, `${origin}/api/v0/models`, headers, controller.signal)
    if (lm.kind === 'json') {
      const entries = parseLmStudioModels(lm.value)
      if (entries !== undefined) return { ok: true, engine: 'lmstudio', windows: lmStudioLoadedWindows(entries) }
    } else if (lm.status === 401 || lm.status === 403) return { ok: false, reason: `${origin}/api/v0/models refused the request (HTTP ${lm.status})` }
    const props = await getJson(fetchFn, `${origin}/props`, headers, controller.signal)
    if (props.kind === 'json') {
      const window = llamaServerWindow(props.value)
      return window !== undefined ? { ok: true, engine: 'llama-server', window } : { ok: false, reason: `${origin}/props has no n_ctx` }
    }
    return { ok: false, reason: `${origin} exposes neither LM Studio's /api/v0/models nor llama-server's /props (HTTP ${props.status})` }
  } catch (error) {
    return { ok: false, reason: controller.signal.aborted ? (controller.signal.reason instanceof Error ? controller.signal.reason.message : 'probe cancelled') : errorMessage(error) }
  } finally { clearTimeout(timer); input.signal?.removeEventListener('abort', onAbort) }
}

export const systemWindowFetch: WindowFetch = (url, init) => fetch(url, { signal: init.signal, headers: { ...init.headers }, redirect: 'error' })
