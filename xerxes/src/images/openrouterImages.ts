// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, errorMessage, finiteNumber } from '../core/parse.js'
import { imagesError } from './types.js'
import type { AssistantImages, ImagesApiProvider, ImagesContent, ImagesContext, ImagesModel, ImagesOptions, ImagesUsage } from './types.js'

export const OPENROUTER_IMAGES_API = 'openrouter-images'
const MIME_TYPE_PATTERN = /^[a-z0-9!#$&^_.+-]+\/[a-z0-9!#$&^_.+-]+$/
const BASE64_BODY_PATTERN = /^[A-Za-z0-9+/_-]+=*$/

export async function generateImagesViaOpenRouter(model: ImagesModel, context: ImagesContext, options: ImagesOptions = {}): Promise<AssistantImages> {
  const startedAt = Date.now()
  try {
    if (!options.apiKey) throw new Error(`no API key for provider: ${model.provider}`)
    const response = await postWithRetry(model, JSON.stringify(buildParams(model, context)), options.apiKey, options)
    if (!response.ok) throw new Error(`openrouter-images request failed (${response.status}): ${(await response.text()).slice(0, 4_096)}`)
    const payload = asRecord(await response.json())
    if (!payload) throw new Error('openrouter-images returned a non-object response body')
    const parts: ImagesContent[] = []
    const responseId = typeof payload.id === 'string' && payload.id ? payload.id : undefined
    const usage = parseUsage(asRecord(payload.usage), model)
    const msg = asRecord(asRecord(Array.isArray(payload.choices) ? payload.choices[0] : undefined)?.message)
    if (msg) {
      if (typeof msg.content === 'string' && msg.content.length > 0) parts.push({ type: 'text', text: msg.content })
      for (const img of Array.isArray(msg.images) ? msg.images : []) { const p = parseImagePart(img); if (p) parts.push(p) }
    }
    return {
      api: model.api, model: model.id, output: parts, provider: model.provider, stopReason: 'stop', timestamp: startedAt,
      ...(responseId === undefined ? {} : { responseId }), ...(usage === undefined ? {} : { usage }),
    }
  } catch (error) { return imagesError(model, errorMessage(error), options, startedAt) }
}

export const openrouterImagesApiProvider = (): ImagesApiProvider => ({ api: OPENROUTER_IMAGES_API, generateImages: generateImagesViaOpenRouter })

export function buildParams(model: ImagesModel, context: ImagesContext): Record<string, unknown> {
  return {
    model: model.id, stream: false,
    modalities: model.output.includes('text') ? ['image', 'text'] : ['image'],
    messages: [{
      role: 'user',
      content: context.input.map((p): Record<string, unknown> =>
        p.type === 'text' ? { type: 'text', text: sanitizeSurrogates(p.text) } : { type: 'image_url', image_url: { url: `data:${p.mimeType};base64,${p.data}` } }),
    }],
  }
}

export function parseUsage(rawUsage: Record<string, unknown> | undefined, model: ImagesModel): ImagesUsage | undefined {
  if (!rawUsage) return undefined
  const prompt = finiteNumber(rawUsage.prompt_tokens) ?? 0
  const details = asRecord(rawUsage.prompt_tokens_details)
  const reportedCached = finiteNumber(details?.cached_tokens) ?? 0
  const cacheWrite = finiteNumber(details?.cache_write_tokens) ?? 0
  const cacheRead = cacheWrite > 0 ? Math.max(0, reportedCached - cacheWrite) : reportedCached
  const input = Math.max(0, prompt - cacheRead - cacheWrite)
  const output = finiteNumber(rawUsage.completion_tokens) ?? 0
  const ic = (model.cost.input / 1e6) * input, oc = (model.cost.output / 1e6) * output
  const crc = (model.cost.cacheRead / 1e6) * cacheRead, cwc = (model.cost.cacheWrite / 1e6) * cacheWrite
  return { cacheRead, cacheWrite, cost: { cacheRead: crc, cacheWrite: cwc, input: ic, output: oc, total: ic + oc + crc + cwc }, input, output, totalTokens: input + output + cacheRead + cacheWrite }
}

function parseImagePart(value: unknown): ImagesContent | undefined {
  const imageUrl = asRecord(value)?.image_url
  const url = typeof imageUrl === 'string' ? imageUrl : typeof asRecord(imageUrl)?.url === 'string' ? asRecord(imageUrl)!.url as string : undefined
  if (!url || url.length < 13 || url.slice(0, 5).toLowerCase() !== 'data:') return undefined
  const comma = url.indexOf(',', 5)
  if (comma <= 5) return undefined
  const params = url.slice(5, comma).split(';').map(p => p.trim())
  if (params.length < 2 || params.at(-1)?.toLowerCase() !== 'base64') return undefined
  const mimeType = params[0]?.toLowerCase() ?? ''
  if (!MIME_TYPE_PATTERN.test(mimeType)) return undefined
  const data = url.slice(comma + 1).replace(/[\t\r\n ]+/g, '')
  return data && BASE64_BODY_PATTERN.test(data) ? { type: 'image', data, mimeType } : undefined
}

async function postWithRetry(model: ImagesModel, body: string, apiKey: string, options: ImagesOptions): Promise<Response> {
  const req = options.fetch ?? fetch, maxRetries = options.maxRetries ?? 0, maxDelay = options.maxRetryDelayMs ?? 60_000
  const base = model.baseUrl.endsWith('/') ? model.baseUrl : `${model.baseUrl}/`
  const deadline = createDeadline(options.timeoutMs, options.signal)
  try {
    for (let attempt = 0; ; attempt++) {
      const res = await req(new URL('chat/completions', base), {
        method: 'POST', body, signal: deadline.signal,
        headers: { Accept: 'application/json', Authorization: `Bearer ${apiKey}`, 'Content-Type': 'application/json', ...model.headers, ...options.headers },
      })
      if (res.ok || attempt >= maxRetries || !isRetryable(res)) return res
      const delayMs = retryDelayMs(res, attempt, maxDelay)
      await res.body?.cancel().catch(() => undefined)
      await sleepWithSignal(delayMs, options, deadline.signal)
    }
  } finally { deadline.dispose() }
}

function isRetryable(res: Response): boolean {
  const hdr = res.headers.get('x-should-retry')
  if (hdr === 'true') return true
  if (hdr === 'false') return false
  return res.status === 408 || res.status === 409 || res.status === 429 || res.status >= 500
}

function retryDelayMs(res: Response, attempt: number, maxDelay: number): number {
  const cap = (ms: number): number => {
    if (maxDelay > 0 && ms > maxDelay) throw new Error(`server requested ${Math.ceil(ms / 1000)}s retry delay (max: ${Math.ceil(maxDelay / 1000)}s)`)
    return ms
  }
  const msHdr = res.headers.get('retry-after-ms')
  if (msHdr) { const v = Number.parseFloat(msHdr); if (!Number.isNaN(v)) return cap(v) }
  const after = res.headers.get('retry-after')
  if (after) {
    const sec = Number.parseFloat(after), ms = Number.isNaN(sec) ? Date.parse(after) - Date.now() : sec * 1_000
    if (Number.isFinite(ms)) return cap(ms)
  }
  return Math.min(0.5 * 2 ** attempt, 8) * 1_000 * (1 - Math.random() * 0.25)
}

async function sleepWithSignal(ms: number, options: ImagesOptions, signal: AbortSignal): Promise<void> {
  const abortErr = () => (signal.reason instanceof Error ? signal.reason : new Error('request aborted'))
  if (signal.aborted) throw abortErr()
  const delay = Math.max(0, ms)
  if (options.sleep) {
    let onAbort: (() => void) | undefined
    try {
      await Promise.race([options.sleep(delay), new Promise<never>((_, rej) => { onAbort = () => rej(abortErr()); signal.addEventListener('abort', onAbort, { once: true }); if (signal.aborted) onAbort() })])
    } finally { if (onAbort) signal.removeEventListener('abort', onAbort) }
    return
  }
  await new Promise<void>((resolve, reject) => {
    const onAbort = () => { clearTimeout(timer); reject(abortErr()) }
    const timer = setTimeout(() => { signal.removeEventListener('abort', onAbort); resolve() }, delay)
    timer.unref?.(); signal.addEventListener('abort', onAbort, { once: true }); if (signal.aborted) onAbort()
  })
}

function createDeadline(timeoutMs: number | undefined, signal: AbortSignal | undefined): { readonly signal: AbortSignal; dispose(): void } {
  const controller = new AbortController()
  const timer = timeoutMs === undefined ? undefined : setTimeout(() => controller.abort(new Error(`request timed out after ${timeoutMs}ms`)), timeoutMs)
  timer?.unref?.()
  const abort = () => controller.abort(signal?.reason)
  if (signal?.aborted) abort()
  else signal?.addEventListener('abort', abort, { once: true })
  return { signal: controller.signal, dispose: () => { if (timer !== undefined) clearTimeout(timer); signal?.removeEventListener('abort', abort) } }
}

export const sanitizeSurrogates = (text: string): string =>
  text.replace(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g, '')
