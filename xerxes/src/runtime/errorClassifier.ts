// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../core/parse.js'

export const ErrorKind = {
  RATE_LIMIT: 'rate_limit', CONTEXT_OVERFLOW: 'context_overflow', PROVIDER_DOWN: 'provider_down',
  AUTH: 'auth', QUOTA_EXCEEDED: 'quota_exceeded', TIMEOUT: 'timeout', TRANSIENT: 'transient',
  BAD_REQUEST: 'bad_request', FATAL: 'fatal', UNKNOWN: 'unknown',
} as const
export type ErrorKind = (typeof ErrorKind)[keyof typeof ErrorKind]

/** Error code for a model that declined the request (e.g. Anthropic stop_reason refusal): not a provider fault, never retried. */
export const MODEL_REFUSAL_CODE = 'model_refusal'

export interface ClassifiedError {
  readonly kind: ErrorKind; readonly message: string; readonly original: unknown
  readonly retryable: boolean; readonly suggestedBackoffSeconds?: number
}
interface ErrorDetails { readonly code?: string; readonly message: string; readonly name: string; readonly status?: number }

const RETRYABLE_KINDS = new Set<ErrorKind>([ErrorKind.RATE_LIMIT, ErrorKind.PROVIDER_DOWN, ErrorKind.TIMEOUT, ErrorKind.TRANSIENT])
const PLAN_EXHAUSTED: readonly RegExp[] = [
  /usage[_ ]?limit/i, /insufficient[_ ]?(?:quota|balance|credits?)/i, /credit balance is too low/i,
  /exceeded your (?:current )?(?:quota|plan)/i,
  /(?:plan|subscription)(?:'s)? (?:quota|limit) (?:is |has been )?(?:exhausted|reached|exceeded)/i, /\bout of (?:credits|quota)\b/i,
]
const PATTERNS: ReadonlyArray<readonly [ErrorKind, readonly RegExp[]]> = [
  [ErrorKind.RATE_LIMIT, [/rate.?limit/i, /too many requests/i, /\b429\b/, /\bRESOURCE_EXHAUSTED\b/, /\bThrottlingException\b/, /\bThrottling error\b/i]],
  [ErrorKind.CONTEXT_OVERFLOW, [
    /context.{0,8}length/i, /maximum.{0,8}context/i, /context window/i, /too many tokens/i, /reduce.{0,8}messages/i,
    /prompt is too long/i, /exceeds? the available context size/i, /exceed_context_size/i,
    /exceeded.{0,32}model token limit/i, /input token count.{0,40}exceeds the maximum number of tokens/i,
    /input is too long for (?:the )?requested model/i, /maximum prompt length is/i,
    // Ported from pi-ai's OVERFLOW_PATTERNS (utils/overflow.ts) for the providers the list above missed.
    /request_too_large/i, /reduce the length of the messages/i, /exceeds (?:the )?maximum allowed input length/i,
    /is longer than the model'?s context length/i, /token count of [\d,]+ exceeds the limit of [\d,]+/i,
    /greater than the context length/i, /prompt has [\d,]+ tokens?, but the configured context size is/i,
    /model_context_window_exceeded/i, /range of input length should be/i, /token limit exceeded/i,
    /\b4(?:00|13)\s*(?:status code)?\s*\(no body\)/i,
  ]],
  [ErrorKind.AUTH, [
    /unauthorized/i, /invalid.{0,4}api.{0,4}key/i, /\b40[13]\b/, /forbidden/i, /\bUNAUTHENTICATED\b/, /\bPERMISSION_DENIED\b/,
    /api key not valid/i, /incorrect api key/i, /\bauthentication_error\b/, /\bpermission_error\b/,
  ]],
  [ErrorKind.QUOTA_EXCEEDED, [/quota/i, /insufficient.{0,8}credit/i, /billing/i, ...PLAN_EXHAUSTED]],
  [ErrorKind.PROVIDER_DOWN, [
    /\b(?:50[0-4]|52[0-49])\b/, /service unavailable/i, /overloaded/i, /bad gateway/i,
    /\bUNAVAILABLE\b/, /\bINTERNAL:/, /\bserver_error\b/i, /\binternal server error\b/i,
  ]],
  [ErrorKind.TIMEOUT, [/timeout/i, /timed out/i, /\b408\b/, /\bDEADLINE_EXCEEDED\b/]],
  [ErrorKind.BAD_REQUEST, [/\b400\b/, /invalid request/i, /malformed/i]],
  [ErrorKind.TRANSIENT, [
    /transient/i, /temporarily/i, /stream ended before/i, /socket hang up/i, /\bECONNRESET\b/, /connection reset/i,
    /upstream connect error/i, /stream disconnected before completion/i, /socket connection was closed unexpectedly/i,
    /\bfetch failed\b/i, /network connection lost/i, /ended without sending any chunks/i,
  ]],
]
const PATTERN_MAP = new Map<ErrorKind, readonly RegExp[]>(PATTERNS)
// pi-ai NON_OVERFLOW_PATTERNS: throttling text such as Bedrock's "Too many tokens, please wait"
// matches an overflow pattern but must stay a retryable rate limit, never trigger compaction.
const NON_OVERFLOW: readonly RegExp[] = [
  /^(?:Throttling error|Service unavailable):/i, /rate.?limit/i, /too many requests/i, /\bThrottlingException\b/,
]
const CONNECTION_CODES = new Set([
  'ConnectionRefused', 'ConnectionClosed', 'FailedToOpenSocket', 'ECONNABORTED', 'ECONNREFUSED',
  'ECONNRESET', 'EAI_AGAIN', 'ENETDOWN', 'ENETUNREACH', 'ENOTFOUND', 'EHOSTUNREACH', 'ETIMEDOUT', 'EPIPE',
])
const REPORTED_WINDOW: readonly RegExp[] = [
  /model token limit:?\s*(\d{4,})/i, /maximum context length is\s*(\d{4,})/i, /tokens?\s*>\s*(\d{4,})\s*maximum/i,
  /maximum number of tokens allowed\s*\(?\s*(\d{4,})/i, /maximum prompt length is\s*(\d{4,})/i,
]
const DURATION_UNIT = 'ms|milliseconds?|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s'
const RETRY_AFTER_RE = new RegExp(`retry[- ]after[:\\s]+(\\d+(?:\\.\\d+)?)\\s*(${DURATION_UNIT})?(?![a-z])`, 'i')
const DURATION_PART_RE = new RegExp(`\\s*(\\d+(?:\\.\\d+)?)\\s*(${DURATION_UNIT})(?![a-z])`, 'iy')
const TIMEOUT_NAMES = new Set(['TimeoutError', 'StreamInactivityError', 'CompletionDeadlineError'])
const CERT_ERR_RE = /unknown certificate verification error|certificate verify failed|unable to verify the first certificate|unable to get local issuer certificate/i

export class ErrorClassifier {
  classify(error: unknown): ClassifiedError {
    const d = describeError(error)
    const retryAfter = structuredRetryAfter(error) ?? parseRetryAfter(d.message)
    if (d.name === 'AbortError' || d.name === 'InterruptedError') return classified(ErrorKind.FATAL, error, 'user interrupt')
    if (TIMEOUT_NAMES.has(d.name) || d.code === 'ETIMEDOUT') return classified(ErrorKind.TIMEOUT, error, d.message, retryAfter)
    if (d.name === 'StreamFrameError' || d.name === 'StreamTruncatedError') return classified(ErrorKind.TRANSIENT, error, d.message, retryAfter)
    if (d.name === 'LocalProviderRelayError' && d.code === 'grant_unavailable' && isRecord(error) && error.restorable === true) {
      return classified(ErrorKind.TRANSIENT, error, d.message, retryAfter)
    }
    if (d.code === MODEL_REFUSAL_CODE) return classified(ErrorKind.FATAL, error, d.message)
    if (d.name === 'ConfigurationError' || d.name === 'DataBoundaryError') return classified(ErrorKind.FATAL, error, d.message, retryAfter)
    if (d.name === 'ValidationError') return classified(ErrorKind.BAD_REQUEST, error, d.message, retryAfter)
    if (d.name === 'ConnectionError' || (d.code !== undefined && CONNECTION_CODES.has(d.code)) || isRecoverableNetworkError(error)) {
      return classified(ErrorKind.PROVIDER_DOWN, error, d.message)
    }
    const statusKind = kindForStatus(d.status)
    if (statusKind !== undefined) {
      if ((d.status === 400 || d.status === 413) && isContextOverflowMessage(d.message)) return classified(ErrorKind.CONTEXT_OVERFLOW, error, d.message, retryAfter)
      if ((d.status === 400 || d.status === 429) && PLAN_EXHAUSTED.some(p => p.test(d.message))) return classified(ErrorKind.QUOTA_EXCEEDED, error, d.message, retryAfter)
      return classified(statusKind, error, d.message, retryAfter)
    }
    if (PLAN_EXHAUSTED.some(p => p.test(d.message))) return classified(ErrorKind.QUOTA_EXCEEDED, error, d.message, retryAfter)
    const windowKind = quotaWindowKind(d.message)
    if (windowKind !== undefined) return classified(windowKind, error, d.message, retryAfter)
    for (const [kind, regexes] of PATTERNS) if (regexes.some(p => p.test(d.message))) return classified(kind, error, d.message, retryAfter)
    return classified(ErrorKind.UNKNOWN, error, d.message, retryAfter)
  }

  isRetryable(error: unknown): boolean { return this.classify(error).retryable }
}

const defaultClassifier = new ErrorClassifier()
export const classifyError = (error: unknown): ClassifiedError => defaultClassifier.classify(error)
export const classify = classifyError

/** True when provider error text reports a context overflow and is not throttling in disguise. */
export function isContextOverflowMessage(message: string): boolean {
  return !NON_OVERFLOW.some(p => p.test(message)) && matchesPatterns(ErrorKind.CONTEXT_OVERFLOW, message)
}

export interface OverflowUsage {
  readonly inputTokens: number; readonly outputTokens: number
  readonly cacheReadTokens?: number; readonly cacheCreationTokens?: number
}

/**
 * Silent overflow (pi-ai isContextOverflow cases 2 and 3): some providers (z.ai) accept an
 * oversized prompt and answer anyway, others (Xiaomi MiMo) truncate it to the window and stop
 * for length with zero output. Neither raises an error, so the caller compares measured usage
 * with the known context window.
 */
export function isSilentContextOverflow(usage: OverflowUsage | undefined, contextWindow: number | undefined, finishReason?: string): boolean {
  if (usage === undefined || contextWindow === undefined || !Number.isFinite(contextWindow) || contextWindow <= 0) return false
  const input = usage.inputTokens + (usage.cacheReadTokens ?? 0) + (usage.cacheCreationTokens ?? 0)
  if (input > contextWindow) return true
  return finishReason === 'length' && usage.outputTokens === 0 && input >= contextWindow * 0.99
}

export function reportedContextLimit(message: string): number | undefined {
  for (const p of REPORTED_WINDOW) {
    const val = Number(p.exec(message)?.[1])
    if (Number.isSafeInteger(val) && val > 0) return val
  }
  return undefined
}

const classified = (kind: ErrorKind, original: unknown, message: string, suggestedBackoffSeconds?: number): ClassifiedError => ({
  kind, original, message, retryable: RETRYABLE_KINDS.has(kind),
  ...(suggestedBackoffSeconds === undefined ? {} : { suggestedBackoffSeconds }),
})

const strProp = (obj: Record<string, unknown>, k: string): string | undefined => (typeof obj[k] === 'string' ? obj[k] : undefined)
const numProp = (obj: Record<string, unknown>, ...keys: readonly string[]): number | undefined => {
  for (const k of keys) if (typeof obj[k] === 'number' && Number.isFinite(obj[k])) return obj[k]
  return undefined
}

function describeError(error: unknown): ErrorDetails {
  if (error instanceof Error) {
    const rec = error as unknown as Record<string, unknown>
    const det = isRecord(rec.details) ? rec.details : undefined
    const cause = isRecord(rec.cause) ? rec.cause : undefined
    const code = strProp(rec, 'code') ?? (det && strProp(det, 'code')) ?? (cause && strProp(cause, 'code'))
    const status = numProp(rec, 'status', 'statusCode') ?? (det && numProp(det, 'status', 'statusCode')) ?? (cause && numProp(cause, 'status', 'statusCode'))
    return { name: error.name || 'Error', message: error.message || error.name || 'Error', ...(code === undefined ? {} : { code }), ...(status === undefined ? {} : { status }) }
  }
  if (isRecord(error)) {
    const code = strProp(error, 'code'), status = numProp(error, 'status', 'statusCode')
    return { name: strProp(error, 'name') ?? 'Error', message: strProp(error, 'message') ?? String(error), ...(code === undefined ? {} : { code }), ...(status === undefined ? {} : { status }) }
  }
  return { name: typeof error, message: String(error) }
}

const matchesPatterns = (kind: ErrorKind, msg: string): boolean => PATTERN_MAP.get(kind)?.some(p => p.test(msg)) ?? false

function kindForStatus(s: number | undefined): ErrorKind | undefined {
  if (s === 429) return ErrorKind.RATE_LIMIT
  if (s === 402) return ErrorKind.QUOTA_EXCEEDED
  if (s === 413) return ErrorKind.CONTEXT_OVERFLOW
  if (s === 401 || s === 403) return ErrorKind.AUTH
  if (s === 400) return ErrorKind.BAD_REQUEST
  if (s === 408) return ErrorKind.TIMEOUT
  if (s !== undefined && ((s >= 500 && s <= 504) || (s >= 520 && s <= 524) || s === 529)) return ErrorKind.PROVIDER_DOWN
  return undefined
}

function quotaWindowKind(msg: string): ErrorKind | undefined {
  if (!/quota/i.test(msg) && !/\bRESOURCE_EXHAUSTED\b/.test(msg)) return undefined
  if (/per[ _-]?day/i.test(msg)) return ErrorKind.QUOTA_EXCEEDED
  return /per[ _-]?(?:minute|second)/i.test(msg) ? ErrorKind.RATE_LIMIT : undefined
}

function retryAfterFrom(obj: Record<string, unknown>): number | undefined {
  const sec = numProp(obj, 'retryAfterSeconds', 'retryAfter')
  if (sec !== undefined && sec >= 0) return sec
  const ms = numProp(obj, 'retryAfterMs')
  return ms !== undefined && ms >= 0 ? ms / 1000 : undefined
}

function structuredRetryAfter(error: unknown): number | undefined {
  if (!isRecord(error)) return undefined
  return retryAfterFrom(error) ?? (isRecord(error.details) ? retryAfterFrom(error.details) : undefined)
}

const unitSeconds = (unit: string | undefined): number => {
  const u = unit?.toLowerCase() ?? 's'
  return (u.startsWith('ms') || u.startsWith('milli')) ? 0.001 : u.startsWith('h') ? 3_600 : u.startsWith('m') ? 60 : 1
}

function parseDuration(text: string): number | undefined {
  DURATION_PART_RE.lastIndex = 0
  let total = 0, parts = 0
  for (let m = DURATION_PART_RE.exec(text); m?.[1]; m = DURATION_PART_RE.exec(text)) {
    total += Number(m[1]) * unitSeconds(m[2])
    parts += 1
  }
  return parts > 0 && Number.isFinite(total) ? total : undefined
}

function parseRetryAfter(msg: string): number | undefined {
  const ms = /retry[- ]after[- ]ms[:\s]+(\d+(?:\.\d+)?)/i.exec(msg)
  if (ms?.[1]) { const n = Number(ms[1]); return Number.isFinite(n) ? n / 1000 : undefined }
  const hdr = RETRY_AFTER_RE.exec(msg)
  if (hdr?.[1]) { const n = Number(hdr[1]); return Number.isFinite(n) ? n * unitSeconds(hdr[2]) : undefined }
  const delay = /"?retryDelay"?\s*:\s*"(\d+(?:\.\d+)?)s"/i.exec(msg)
  if (delay?.[1]) return Number(delay[1])
  const retryIn = /(?:retry|try again)\s+in\s+/i.exec(msg)
  if (retryIn) { const s = parseDuration(msg.slice(retryIn.index + retryIn[0].length)); if (s !== undefined) return s }
  const reset = /x-ratelimit-reset(?:-requests|-tokens)?["']?\s*[:=]?\s*["']?/i.exec(msg)
  if (reset) {
    const rest = msg.slice(reset.index + reset[0].length)
    const s = parseDuration(rest)
    if (s !== undefined) return s
    const bare = /^(\d+(?:\.\d+)?)(?![\d.a-z])/i.exec(rest)
    if (bare?.[1]) { const v = Number(bare[1]); return v > 1e9 ? Math.max(0, Math.ceil(v - Date.now() / 1_000)) : v }
  }
  return undefined
}

export function isRecoverableNetworkError(error: unknown, depth = 0): boolean {
  if (depth > 4) return false
  const d = describeError(error)
  if (d.name === 'AbortError' || d.name === 'ConfigurationError' || d.status !== undefined) return false
  return d.name === 'ConnectionError' || d.name === 'ProviderConnectTimeoutError' || d.name === 'StreamInactivityError'
    || (d.code !== undefined && CONNECTION_CODES.has(d.code))
    // Bun fetch reports EPROTO; a provider wrapper may preserve only the handshake text.
    // Keep this behind the HTTP status guard so a rejection is not retried as a disconnect.
    || d.code === 'EPROTO' || /\bTLS handshake failed\b/i.test(d.message)
    || (error instanceof TypeError && /(?:fetch failed|network(?: request)? failed)/i.test(d.message))
    || /Unable to connect\. Is the computer able to access the url\?/i.test(d.message)
    || CERT_ERR_RE.test(d.message)
    || (isRecord(error) && error.cause !== undefined && isRecoverableNetworkError(error.cause, depth + 1))
}
