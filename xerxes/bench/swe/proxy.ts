// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Metering proxy. Harnesses talk to `http://127.0.0.1:<port>/r/<runId>/...`; the proxy strips the
 * `/r/<runId>` prefix, forwards to the upstream, and records tokens and cost per run from the
 * provider's own usage fields (Anthropic Messages, OpenAI Chat Completions, OpenAI Responses;
 * JSON or SSE). Caps are enforced BEFORE forwarding and answered with a non-retryable HTTP 400
 * in the provider's error shape. Never 429: harnesses retry 429s, which would burn the budget.
 */

import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { costUsd, type PriceLookup } from './pricing.js'
import {
  ARTIFACT_MAX_BYTES,
  SAFE_ID,
  capText,
  ZERO_USAGE,
  addUsage,
  defaultFetch,
  errorMessage,
  isRecord,
  totalTokens,
  type FetchLike,
  type TokenUsage,
} from './types.js'

export type WireApi = 'anthropic-messages' | 'openai-chat' | 'openai-responses' | 'other'

export function wireApiForPath(path: string): WireApi {
  if (/\/messages\/?$/.test(path)) return 'anthropic-messages'
  if (/\/chat\/completions\/?$/.test(path)) return 'openai-chat'
  if (/\/responses\/?$/.test(path)) return 'openai-responses'
  return 'other'
}

export interface RunCaps {
  /** Hard cap on metered model calls for one run (default 40). */
  readonly maxCalls: number
  /** Optional cap on prompt+output tokens for one run. */
  readonly maxTokens?: number
}

export interface CallRecord {
  readonly runId: string
  readonly model: string
  readonly api: WireApi
  readonly status: number
  readonly usage: TokenUsage
  readonly costUsd: number
  readonly wallMs: number
  /** True when the upstream reported no usage and tokens were estimated from byte counts (chars/4). */
  readonly estimated: boolean
}

export interface RunLedger {
  readonly runId: string
  readonly caps: RunCaps
  readonly calls: number
  readonly rejected: number
  readonly upstreamErrors: number
  readonly estimatedCalls: number
  readonly usage: TokenUsage
  readonly costUsd: number
  readonly lastRejectReason?: string
}

interface MutableRun {
  callLogDir: string | undefined
  logSeq: number
  runId: string
  caps: RunCaps
  calls: number
  rejected: number
  upstreamErrors: number
  estimatedCalls: number
  usage: TokenUsage
  costUsd: number
  lastRejectReason: string | undefined
}

export interface MeteringProxyOptions {
  /** Upstream origin plus optional path prefix, e.g. `https://api.deepseek.com` or `http://127.0.0.1:8080`. */
  readonly upstream: string
  /** Real upstream key. Replaces whatever (dummy) key the harness sent. Never logged. */
  readonly upstreamApiKey?: string
  readonly prices: PriceLookup
  /** Hard total spend for the whole sweep. Use Infinity for $0 tiers. */
  readonly maxUsd: number
  readonly defaultRunCaps: RunCaps
  /** Refuse calls when the model has no price (fail closed). Default: true when maxUsd is finite. */
  readonly requirePrice?: boolean
  /** Refuse runs that were not registered with `registerRun`. Default true. */
  readonly requireRegisteredRuns?: boolean
  /** Add `stream_options.include_usage` to streaming Chat Completions requests (default true). */
  readonly injectStreamUsage?: boolean
  readonly fetch?: FetchLike
  readonly onCall?: (record: CallRecord) => void
  readonly now?: () => number
}

export interface MeteringProxyCore {
  handle(request: Request): Promise<Response>
  /** `log.callLogDir` turns on the per-run call log (opt-in): one redacted NNN.json per model call. */
  registerRun(runId: string, caps?: RunCaps, log?: { readonly callLogDir: string }): void
  ledger(runId: string): RunLedger | undefined
  ledgers(): readonly RunLedger[]
  /** Total spend across all runs. */
  spentUsd(): number
  /** Set once the sweep cap is hit; every later metered call is refused. */
  stoppedReason(): string | undefined
  /** Wait for in-flight responses to finish metering. */
  drain(): Promise<void>
}

export interface MeteringProxy extends MeteringProxyCore {
  readonly url: string
  baseUrlFor(runId: string): string
  stop(): Promise<void>
}

export function capErrorResponse(api: WireApi, message: string): Response {
  const body = api === 'anthropic-messages'
    ? { type: 'error', error: { type: 'invalid_request_error', message } }
    : { error: { message, type: 'invalid_request_error', param: null, code: 'bench_budget_exceeded' } }
  return new Response(JSON.stringify(body), {
    status: 400,
    headers: { 'content-type': 'application/json', 'x-should-retry': 'false', 'x-bench-cap': '1' },
  })
}

const num = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : undefined

interface PartialUsage { input?: number; output?: number; cacheRead?: number; cacheWrite?: number }

function mergeUsage(into: PartialUsage, from: PartialUsage | undefined): void {
  if (from === undefined) return
  if (from.input !== undefined) into.input = from.input
  if (from.output !== undefined) into.output = from.output
  if (from.cacheRead !== undefined) into.cacheRead = from.cacheRead
  if (from.cacheWrite !== undefined) into.cacheWrite = from.cacheWrite
}

function anthropicUsage(value: unknown): PartialUsage | undefined {
  if (!isRecord(value)) return undefined
  const usage = isRecord(value.usage) ? value.usage : isRecord(value.message) && isRecord(value.message.usage) ? value.message.usage : undefined
  if (usage === undefined) return undefined
  const out: PartialUsage = {}
  const input = num(usage.input_tokens), output = num(usage.output_tokens)
  const cacheRead = num(usage.cache_read_input_tokens), cacheWrite = num(usage.cache_creation_input_tokens)
  if (input !== undefined) out.input = input
  if (output !== undefined) out.output = output
  if (cacheRead !== undefined) out.cacheRead = cacheRead
  if (cacheWrite !== undefined) out.cacheWrite = cacheWrite
  return out
}

function openAiUsage(value: unknown): PartialUsage | undefined {
  if (!isRecord(value)) return undefined
  const usage = isRecord(value.usage) ? value.usage : isRecord(value.response) && isRecord(value.response.usage) ? value.response.usage : undefined
  if (usage === undefined) return undefined
  // Chat: prompt_tokens/completion_tokens/prompt_tokens_details.cached_tokens.
  // Responses: input_tokens/output_tokens/input_tokens_details.cached_tokens.
  const prompt = num(usage.prompt_tokens) ?? num(usage.input_tokens)
  const output = num(usage.completion_tokens) ?? num(usage.output_tokens)
  const details = isRecord(usage.prompt_tokens_details) ? usage.prompt_tokens_details : isRecord(usage.input_tokens_details) ? usage.input_tokens_details : undefined
  const cached = details === undefined ? undefined : num(details.cached_tokens)
  const out: PartialUsage = {}
  if (prompt !== undefined) out.input = Math.max(0, prompt - (cached ?? 0))
  if (output !== undefined) out.output = output
  if (cached !== undefined) out.cacheRead = cached
  return out
}

/** Extract provider-reported usage from a JSON body or an SSE stream. Undefined when none was reported. */
export function extractUsage(api: WireApi, bodyText: string): TokenUsage | undefined {
  const pick = api === 'anthropic-messages' ? anthropicUsage : openAiUsage
  const merged: PartialUsage = {}
  let found = false
  const take = (value: unknown): void => {
    const usage = pick(value)
    if (usage !== undefined && Object.keys(usage).length > 0) { found = true; mergeUsage(merged, usage) }
  }
  const trimmed = bodyText.trimStart()
  if (trimmed.startsWith('{')) {
    try { take(JSON.parse(trimmed)) } catch { /* not JSON: fall through to SSE parsing */ }
  }
  if (!found) {
    for (const line of bodyText.split('\n')) {
      const data = line.startsWith('data:') ? line.slice(5).trim() : ''
      if (!data || data === '[DONE]') continue
      try { take(JSON.parse(data)) } catch { /* ignore keep-alives and partial lines */ }
    }
  }
  if (!found) return undefined
  return { inputTokens: merged.input ?? 0, outputTokens: merged.output ?? 0, cacheReadTokens: merged.cacheRead ?? 0, cacheWriteTokens: merged.cacheWrite ?? 0 }
}

const HOP_HEADERS = ['host', 'content-length', 'connection', 'accept-encoding', 'transfer-encoding', 'keep-alive', 'upgrade']

function forwardHeaders(source: Headers, api: WireApi, upstreamApiKey: string | undefined): Headers {
  const headers = new Headers(source)
  for (const name of HOP_HEADERS) headers.delete(name)
  if (upstreamApiKey !== undefined) {
    const anthropicStyle = api === 'anthropic-messages' || source.has('x-api-key')
    headers.delete('authorization')
    headers.delete('x-api-key')
    if (anthropicStyle) headers.set('x-api-key', upstreamApiKey)
    else headers.set('authorization', `Bearer ${upstreamApiKey}`)
  }
  return headers
}

function responseHeaders(source: Headers): Headers {
  const headers = new Headers(source)
  for (const name of ['content-encoding', 'content-length', 'transfer-encoding', 'connection']) headers.delete(name)
  return headers
}

interface CallMeta {
  readonly method: string
  readonly path: string
  readonly requestHeaders: Readonly<Record<string, string>>
}

interface CallLogInput extends CallMeta {
  readonly api: WireApi
  readonly model: string
  readonly status: number
  readonly wallMs: number
  readonly requestBody: string
  readonly responseBody: string
}

const SENSITIVE_HEADER = /authorization|api[-_]?key|cookie|token|secret|password/i

/** The harness's request headers with every credential-bearing header replaced. */
export function redactedHeaders(headers: Headers): Record<string, string> {
  const out: Record<string, string> = {}
  for (const [name, value] of headers) out[name] = SENSITIVE_HEADER.test(name) ? '[redacted]' : value
  return out
}

const snapshot = (run: MutableRun): RunLedger => ({
  runId: run.runId, caps: run.caps, calls: run.calls, rejected: run.rejected, upstreamErrors: run.upstreamErrors,
  estimatedCalls: run.estimatedCalls, usage: run.usage, costUsd: run.costUsd,
  ...(run.lastRejectReason === undefined ? {} : { lastRejectReason: run.lastRejectReason }),
})

/** The request handler and ledger, without a socket (so tests and embedders can drive it directly). */
export function createMeteringCore(options: MeteringProxyOptions): MeteringProxyCore {
  const upstream = options.upstream.replace(/\/+$/, '')
  if (!/^https?:\/\//.test(upstream)) throw new Error(`upstream must be an http(s) URL: ${options.upstream}`)
  const fetchImpl = options.fetch ?? defaultFetch
  const now = options.now ?? (() => performance.now())
  const requirePrice = options.requirePrice ?? Number.isFinite(options.maxUsd)
  const requireRegistered = options.requireRegisteredRuns ?? true
  const injectStreamUsage = options.injectStreamUsage ?? true
  const runs = new Map<string, MutableRun>()
  const pending = new Set<Promise<void>>()
  let spent = 0
  let stopReason: string | undefined

  const newRun = (runId: string, caps: RunCaps, callLogDir?: string): MutableRun => ({
    callLogDir, logSeq: 0, runId, caps, calls: 0, rejected: 0, upstreamErrors: 0, estimatedCalls: 0, usage: ZERO_USAGE, costUsd: 0, lastRejectReason: undefined,
  })

  const checkCaps = (run: MutableRun, model: string): string | undefined => {
    if (stopReason !== undefined) return stopReason
    if (requirePrice && options.prices(model) === undefined) {
      return `bench proxy: no price configured for model "${model}", so the dollar cap cannot be enforced. Pass --price. This is a permanent error; do not retry.`
    }
    if (run.calls >= run.caps.maxCalls) {
      return `bench cap: run ${run.runId} used its ${run.caps.maxCalls} model calls. This is a permanent error; do not retry. Stop now.`
    }
    if (run.caps.maxTokens !== undefined && totalTokens(run.usage) >= run.caps.maxTokens) {
      return `bench cap: run ${run.runId} used its ${run.caps.maxTokens} token budget. This is a permanent error; do not retry. Stop now.`
    }
    if (spent >= options.maxUsd) {
      stopReason = `bench cap: sweep spend $${spent.toFixed(4)} reached --max-usd ${options.maxUsd}; the sweep is stopped. This is a permanent error; do not retry.`
      return stopReason
    }
    return undefined
  }

  const secret = options.upstreamApiKey !== undefined && options.upstreamApiKey.length > 0 ? options.upstreamApiKey : undefined
  const logCall = (run: MutableRun, entry: CallLogInput): void => {
    const dir = run.callLogDir
    if (dir === undefined) return
    run.logSeq += 1
    const seq = run.logSeq
    const half = Math.floor(ARTIFACT_MAX_BYTES / 2) - 4096
    let text = JSON.stringify({
      seq, runId: run.runId, method: entry.method, path: entry.path, api: entry.api, model: entry.model, status: entry.status,
      wallMs: entry.wallMs, requestHeaders: entry.requestHeaders,
      requestBody: capText(entry.requestBody, half), responseBody: capText(entry.responseBody, half),
    }, null, 2)
    if (secret !== undefined) text = text.replaceAll(secret, '[redacted]')
    const write = mkdir(dir, { recursive: true })
      .then(() => writeFile(join(dir, `${String(seq).padStart(3, '0')}.json`), `${text}\n`, 'utf8'))
      .catch(error => { process.stderr.write(`bench proxy: call log write failed for ${run.runId}: ${errorMessage(error)}\n`) })
    pending.add(write)
    void write.finally(() => pending.delete(write))
  }

  const record = (run: MutableRun, api: WireApi, model: string, requestBody: string, responseText: string, status: number, startedAt: number, meta: CallMeta): void => {
    logCall(run, { ...meta, api, model, status, wallMs: Math.round(now() - startedAt), requestBody, responseBody: responseText })
    const reported = extractUsage(api, responseText)
    const usage: TokenUsage = reported ?? (status >= 200 && status < 300
      ? { inputTokens: Math.ceil(requestBody.length / 4), outputTokens: Math.ceil(responseText.length / 4), cacheReadTokens: 0, cacheWriteTokens: 0 }
      : ZERO_USAGE)
    const estimated = reported === undefined && status >= 200 && status < 300
    const price = options.prices(model)
    const cost = price === undefined ? 0 : costUsd(usage, price)
    run.usage = addUsage(run.usage, usage)
    run.costUsd += cost
    if (estimated) run.estimatedCalls += 1
    spent += cost
    if (spent >= options.maxUsd && stopReason === undefined) {
      stopReason = `bench cap: sweep spend $${spent.toFixed(4)} reached --max-usd ${options.maxUsd}; the sweep is stopped. This is a permanent error; do not retry.`
    }
    options.onCall?.({ runId: run.runId, model, api, status, usage, costUsd: cost, wallMs: Math.round(now() - startedAt), estimated })
  }

  const handle = async (request: Request): Promise<Response> => {
    const url = new URL(request.url)
    const match = /^\/r\/([^/]+)(\/.*)?$/.exec(url.pathname)
    if (match === null) {
      return new Response(JSON.stringify({ error: { message: 'bench proxy: route requests through /r/<runId>/...', type: 'invalid_request_error' } }), { status: 404, headers: { 'content-type': 'application/json' } })
    }
    const runId = decodeURIComponent(match[1]!)
    const rest = match[2] ?? '/'
    const api: WireApi = request.method === 'POST' ? wireApiForPath(rest) : 'other'
    let run = runs.get(runId)
    if (run === undefined) {
      if (requireRegistered || !SAFE_ID.test(runId)) return capErrorResponse(api, `bench proxy: unknown run "${runId}". This is a permanent error; do not retry.`)
      run = newRun(runId, options.defaultRunCaps)
      runs.set(runId, run)
    }
    const target = `${upstream}${rest}${url.search}`
    const headers = forwardHeaders(request.headers, api, options.upstreamApiKey)

    if (api === 'other') {
      // Model listings and similar: forwarded, not metered, still blocked once the sweep is stopped.
      if (stopReason !== undefined) return capErrorResponse(api, stopReason)
      const init: RequestInit = { method: request.method, headers }
      if (request.method !== 'GET' && request.method !== 'HEAD') init.body = await request.arrayBuffer()
      try {
        const upstreamResponse = await fetchImpl(target, init)
        return new Response(upstreamResponse.body, { status: upstreamResponse.status, headers: responseHeaders(upstreamResponse.headers) })
      } catch (error) {
        return new Response(JSON.stringify({ error: { message: `bench proxy: upstream unreachable: ${errorMessage(error)}` } }), { status: 502, headers: { 'content-type': 'application/json' } })
      }
    }

    const requestText = await request.text()
    let parsed: unknown
    try { parsed = JSON.parse(requestText) } catch { parsed = undefined }
    const model = isRecord(parsed) && typeof parsed.model === 'string' ? parsed.model : 'unknown'
    const meta: CallMeta = { method: request.method, path: `${rest}${url.search}`, requestHeaders: redactedHeaders(request.headers) }
    const refusal = checkCaps(run, model)
    if (refusal !== undefined) {
      run.rejected += 1
      run.lastRejectReason = refusal
      logCall(run, { ...meta, api, model, status: 400, wallMs: 0, requestBody: requestText, responseBody: `[bench cap refusal] ${refusal}` })
      return capErrorResponse(api, refusal)
    }
    let body = requestText
    if (injectStreamUsage && api === 'openai-chat' && isRecord(parsed) && parsed.stream === true && !isRecord(parsed.stream_options)) {
      body = JSON.stringify({ ...parsed, stream_options: { include_usage: true } })
    }
    run.calls += 1
    const startedAt = now()
    let upstreamResponse: Response
    try {
      upstreamResponse = await fetchImpl(target, { method: 'POST', headers, body })
    } catch (error) {
      run.upstreamErrors += 1
      return new Response(JSON.stringify({ error: { message: `bench proxy: upstream unreachable: ${errorMessage(error)}`, type: 'api_error' } }), { status: 502, headers: { 'content-type': 'application/json' } })
    }
    if (!upstreamResponse.ok) run.upstreamErrors += 1
    const status = upstreamResponse.status
    const outHeaders = responseHeaders(upstreamResponse.headers)
    if (upstreamResponse.body === null) {
      record(run, api, model, requestText, '', status, startedAt, meta)
      return new Response(null, { status, headers: outHeaders })
    }
    const [toClient, toMeter] = upstreamResponse.body.tee()
    const meterRun = run
    const metered = new Response(toMeter).text()
      .then(text => record(meterRun, api, model, requestText, text, status, startedAt, meta))
      .catch(() => record(meterRun, api, model, requestText, '', status, startedAt, meta))
    pending.add(metered)
    void metered.finally(() => pending.delete(metered))
    return new Response(toClient, { status, headers: outHeaders })
  }

  return {
    handle,
    registerRun(runId, caps, log) {
      if (!SAFE_ID.test(runId)) throw new Error(`run id must match ${SAFE_ID.source}: ${runId}`)
      runs.set(runId, newRun(runId, caps ?? options.defaultRunCaps, log?.callLogDir))
    },
    ledger(runId) { const run = runs.get(runId); return run === undefined ? undefined : snapshot(run) },
    ledgers() { return [...runs.values()].map(snapshot) },
    spentUsd() { return spent },
    stoppedReason() { return stopReason },
    async drain() { while (pending.size > 0) await Promise.all([...pending]) },
  }
}

/** Start the proxy on 127.0.0.1 (port 0 = any free port). */
export function startMeteringProxy(options: MeteringProxyOptions & { readonly port?: number }): MeteringProxy {
  const core = createMeteringCore(options)
  const server = Bun.serve({ hostname: '127.0.0.1', port: options.port ?? 0, idleTimeout: 255, fetch: request => core.handle(request) })
  const origin = `http://127.0.0.1:${server.port}`
  return {
    ...core,
    url: origin,
    baseUrlFor: runId => `${origin}/r/${encodeURIComponent(runId)}`,
    stop: () => server.stop(true),
  }
}
