// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Recovery-oriented categories for provider and network failures. */
export const ErrorKind = {
  RATE_LIMIT: 'rate_limit',
  CONTEXT_OVERFLOW: 'context_overflow',
  PROVIDER_DOWN: 'provider_down',
  AUTH: 'auth',
  QUOTA_EXCEEDED: 'quota_exceeded',
  TIMEOUT: 'timeout',
  TRANSIENT: 'transient',
  BAD_REQUEST: 'bad_request',
  FATAL: 'fatal',
  UNKNOWN: 'unknown',
} as const

export type ErrorKind = (typeof ErrorKind)[keyof typeof ErrorKind]

export interface ClassifiedError {
  readonly kind: ErrorKind
  readonly message: string
  readonly original: unknown
  readonly retryable: boolean
  /** Seconds supplied by a Retry-After-style message, when present. */
  readonly suggestedBackoffSeconds?: number
}

interface ErrorDetails {
  readonly code?: string
  readonly message: string
  readonly name: string
  readonly status?: number
}

const RETRYABLE_KINDS = new Set<ErrorKind>([
  ErrorKind.RATE_LIMIT,
  ErrorKind.PROVIDER_DOWN,
  ErrorKind.TIMEOUT,
  ErrorKind.TRANSIENT,
])

/**
 * A plan or balance that is used up, as opposed to a burst rate limit: the
 * wording OpenAI/Codex (`usage_limit_reached`, `insufficient_quota`),
 * Anthropic ("usage limit"), Z.ai ("Usage limit reached", "Insufficient
 * balance"), Kimi and OpenRouter ("insufficient credits") use. Waiting
 * seconds cannot fix these — only another account, key or the reset can.
 */
const PLAN_EXHAUSTED: readonly RegExp[] = [
  /usage[_ ]?limit/i,
  /insufficient[_ ]?(?:quota|balance|credits?)/i,
  /credit balance is too low/i,
  /exceeded your (?:current )?(?:quota|plan)/i,
  /(?:plan|subscription)(?:'s)? (?:quota|limit) (?:is |has been )?(?:exhausted|reached|exceeded)/i,
  /\bout of (?:credits|quota)\b/i,
]

const PATTERNS: ReadonlyArray<readonly [ErrorKind, readonly RegExp[]]> = [
  // RESOURCE_EXHAUSTED is the gRPC name Gemini/Vertex give a 429 when only the message survives.
  [ErrorKind.RATE_LIMIT, [/rate.?limit/i, /too many requests/i, /\b429\b/, /\bRESOURCE_EXHAUSTED\b/]],
  [
    ErrorKind.CONTEXT_OVERFLOW,
    [
      /context.{0,8}length/i,
      /maximum.{0,8}context/i,
      /context window/i,
      /too many tokens/i,
      /reduce.{0,8}messages/i,
      /prompt is too long/i,
      // llama.cpp's server: "the request exceeds the available context size" (exceed_context_size_error).
      /exceeds? the available context size/i,
      /exceed_context_size/i,
      // Kimi / Moonshot: "Your request exceeded model token limit: 1048576 (requested: 1232443)".
      /exceeded.{0,32}model token limit/i,
      // Gemini: "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576)".
      /input token count.{0,40}exceeds the maximum number of tokens/i,
      // Amazon Bedrock: "Input is too long for requested model".
      /input is too long for (?:the )?requested model/i,
      // xAI / Grok: "This model's maximum prompt length is 131072 but the request contains 140000 tokens".
      /maximum prompt length is/i,
    ],
  ],
  [ErrorKind.AUTH, [
    /unauthorized/i, /invalid.{0,4}api.{0,4}key/i, /\b40[13]\b/, /forbidden/i,
    // gRPC names (Gemini/Vertex), Gemini's and OpenAI's key wording, and Anthropic's error types,
    // seen without an HTTP status when only the message survives (goal rounds, relays).
    /\bUNAUTHENTICATED\b/, /\bPERMISSION_DENIED\b/, /api key not valid/i, /incorrect api key/i,
    /\bauthentication_error\b/, /\bpermission_error\b/,
  ]],
  [ErrorKind.QUOTA_EXCEEDED, [/quota/i, /insufficient.{0,8}credit/i, /billing/i, ...PLAN_EXHAUSTED]],
  [ErrorKind.PROVIDER_DOWN, [
    // 520-524 are Cloudflare's transient origin failures (unknown, refused, timed out).
    /\b(?:50[0-4]|52[0-49])\b/, /service unavailable/i, /overloaded/i, /bad gateway/i,
    // gRPC-style status names (Gemini/Vertex) and OpenAI's server_error, seen without an HTTP status
    // when only the message survives (goal rounds, relays). Upper-case only, so prose like
    // "model unavailable in your region" is not mistaken for an outage.
    /\bUNAVAILABLE\b/, /\bINTERNAL:/, /\bserver_error\b/i, /\binternal server error\b/i,
  ]],
  [ErrorKind.TIMEOUT, [/timeout/i, /timed out/i, /\b408\b/, /\bDEADLINE_EXCEEDED\b/]],
  [ErrorKind.BAD_REQUEST, [/\b400\b/, /invalid request/i, /malformed/i]],
  // `stream ended before` is StreamTruncatedError's wording. Goal rounds
  // classify the failure from its message alone, so the words must carry it.
  [ErrorKind.TRANSIENT, [
    /transient/i, /temporarily/i, /stream ended before/i,
    // Dropped connections whose error code did not survive (goal rounds, relays, stringified errors):
    // Node/undici, Envoy, Codex and Bun wording. A dropped connection is retried, never a verdict.
    /socket hang up/i, /\bECONNRESET\b/, /connection reset/i, /upstream connect error/i,
    /stream disconnected before completion/i, /socket connection was closed unexpectedly/i,
    /\bfetch failed\b/i, /network connection lost/i, /ended without sending any chunks/i,
  ]],
]

const CONNECTION_CODES = new Set([
  // Bun's fetch reports socket failures with its own codes rather than the
  // errno names Node uses: a refused loopback port is `ConnectionRefused`.
  'ConnectionRefused',
  'ConnectionClosed',
  'FailedToOpenSocket',
  'ECONNABORTED',
  'ECONNREFUSED',
  'ECONNRESET',
  'EAI_AGAIN',
  'ENETDOWN',
  'ENETUNREACH',
  'ENOTFOUND',
  'EHOSTUNREACH',
  'ETIMEDOUT',
  'EPIPE',
])

/** Stateless provider error classifier with JavaScript-native error detection. */
export class ErrorClassifier {
  classify(error: unknown): ClassifiedError {
    const details = describeError(error)
    const retryAfter = structuredRetryAfter(error) ?? parseRetryAfter(details.message)

    if (details.name === 'AbortError' || details.name === 'InterruptedError') {
      return classified(ErrorKind.FATAL, error, 'user interrupt')
    }
    if (
      details.name === 'TimeoutError'
      || details.name === 'StreamInactivityError'
      // completeLlm's default deadline raises this class; without it the
      // housekeeping stall looks like an unknown, non-retryable failure while
      // its TimeoutError-named twins are retryable.
      || details.name === 'CompletionDeadlineError'
      || details.code === 'ETIMEDOUT'
    ) {
      return classified(ErrorKind.TIMEOUT, error, details.message, retryAfter)
    }
    // A corrupt or cut-short stream is a transport fault, not a verdict on
    // the request: its dump of raw JSON must not be read for status words.
    if (details.name === 'StreamFrameError' || details.name === 'StreamTruncatedError') {
      return classified(ErrorKind.TRANSIENT, error, details.message, retryAfter)
    }
    // The desktop carrying this task's provider is reconnecting; it binds the
    // task again on its own, so the request is retried (on the bounded
    // schedule, about 40 s) rather than failed at the first attempt.
    if (isLostRelay(error, details)) {
      return classified(ErrorKind.TRANSIENT, error, details.message, retryAfter)
    }
    if (details.name === 'ConfigurationError') {
      return classified(ErrorKind.FATAL, error, details.message, retryAfter)
    }
    if (details.name === 'ValidationError') {
      return classified(ErrorKind.BAD_REQUEST, error, details.message, retryAfter)
    }
    if (
      details.name === 'ConnectionError'
      || (details.code !== undefined && CONNECTION_CODES.has(details.code))
      || isRecoverableNetworkError(error)
    ) {
      return classified(ErrorKind.PROVIDER_DOWN, error, details.message)
    }

    const statusKind = kindForStatus(details.status)
    if (statusKind !== undefined) {
      // Providers signal context overflow as HTTP 400 (OpenAI
      // context_length_exceeded, Anthropic "prompt is too long"); let the
      // message patterns win so compaction/recovery can engage instead of a
      // hard bad-request failure.
      if (details.status === 400 && matchesPatterns(ErrorKind.CONTEXT_OVERFLOW, details.message)) {
        return classified(ErrorKind.CONTEXT_OVERFLOW, error, details.message, retryAfter)
      }
      // Anthropic and OpenAI-compatible gateways also report exhausted credit
      // balances as HTTP 400 ("Your credit balance is too low") or HTTP 429
      // ("usage_limit_reached", "insufficient_quota"). Classify both as
      // non-retryable quota exhaustion so account failover can trigger.
      if ((details.status === 400 || details.status === 429) && PLAN_EXHAUSTED.some(pattern => pattern.test(details.message))) {
        return classified(ErrorKind.QUOTA_EXCEEDED, error, details.message, retryAfter)
      }
      return classified(statusKind, error, details.message, retryAfter)
    }

    // Message-only errors (e.g. "HTTP 429: You exceeded your current quota" or
    // "429 usage_limit_reached") contain both 429/rate-limit tokens and plan
    // exhaustion wording; check plan exhaustion before RATE_LIMIT so stringified
    // errors match their structured 429 counterparts.
    if (PLAN_EXHAUSTED.some(pattern => pattern.test(details.message))) {
      return classified(ErrorKind.QUOTA_EXCEEDED, error, details.message, retryAfter)
    }
    // Gemini's message-only quota errors name their window. A per-minute (or
    // per-second) window clears by waiting, as its structured 429 twin does;
    // a per-day one does not, so any per-day mention keeps it quota exhaustion.
    const windowKind = quotaWindowKind(details.message)
    if (windowKind !== undefined) {
      return classified(windowKind, error, details.message, retryAfter)
    }
    for (const [kind] of PATTERNS) {
      if (matchesPatterns(kind, details.message)) {
        return classified(kind, error, details.message, retryAfter)
      }
    }
    return classified(ErrorKind.UNKNOWN, error, details.message, retryAfter)
  }

  isRetryable(error: unknown): boolean {
    return this.classify(error).retryable
  }
}

const defaultClassifier = new ErrorClassifier()

/** Classify an error with the module's shared stateless classifier. */
export function classifyError(error: unknown): ClassifiedError {
  return defaultClassifier.classify(error)
}

/** Python-compatible concise alias for `classifyError`. */
export const classify = classifyError

const REPORTED_WINDOW: readonly RegExp[] = [
  /model token limit:?\s*(\d{4,})/i, // Kimi: "exceeded model token limit: 1048576"
  /maximum context length is\s*(\d{4,})/i, // OpenAI
  /tokens?\s*>\s*(\d{4,})\s*maximum/i, // Anthropic: "213000 tokens > 200000 maximum"
  /maximum number of tokens allowed\s*\(?\s*(\d{4,})/i, // Gemini: "... allowed (1048576)"
  /maximum prompt length is\s*(\d{4,})/i, // xAI: "maximum prompt length is 131072"
]

/**
 * The context window a provider states in its overflow error, when it states
 * one. Compaction sizes its target from it, and the next turn's threshold
 * check can fire before the window fills again.
 */
export function reportedContextLimit(message: string): number | undefined {
  for (const pattern of REPORTED_WINDOW) {
    const value = Number(pattern.exec(message)?.[1])
    if (Number.isSafeInteger(value) && value > 0) return value
  }
  return undefined
}

function classified(
  kind: ErrorKind,
  original: unknown,
  message: string,
  suggestedBackoffSeconds?: number,
): ClassifiedError {
  return {
    kind,
    original,
    message,
    retryable: RETRYABLE_KINDS.has(kind),
    ...(suggestedBackoffSeconds === undefined ? {} : { suggestedBackoffSeconds }),
  }
}

function describeError(error: unknown): ErrorDetails {
  if (error instanceof Error) {
    const record = error as unknown as Record<string, unknown>
    const structuredDetails = isRecord(record.details) ? record.details : undefined
    const causeRecord = isRecord(record.cause) ? record.cause : undefined
    const code = stringProperty(record, 'code')
      ?? (structuredDetails && stringProperty(structuredDetails, 'code'))
      ?? (causeRecord && stringProperty(causeRecord, 'code'))
    const status = numberProperty(record, 'status', 'statusCode')
      ?? (structuredDetails && numberProperty(structuredDetails, 'status', 'statusCode'))
      ?? (causeRecord && numberProperty(causeRecord, 'status', 'statusCode'))
    const optional: { code?: string; status?: number } = {}
    if (code !== undefined) optional.code = code
    if (status !== undefined) optional.status = status
    return {
      name: error.name || 'Error',
      message: error.message || error.name || 'Error',
      ...optional,
    }
  }
  if (isRecord(error)) {
    const message = stringProperty(error, 'message') ?? String(error)
    const name = stringProperty(error, 'name') ?? 'Error'
    const code = stringProperty(error, 'code')
    const status = numberProperty(error, 'status', 'statusCode')
    const optional: { code?: string; status?: number } = {}
    if (code !== undefined) optional.code = code
    if (status !== undefined) optional.status = status
    return {
      name,
      message,
      ...optional,
    }
  }
  return { name: typeof error, message: String(error) }
}

function matchesPatterns(kind: ErrorKind, message: string): boolean {
  const entry = PATTERNS.find(([patternKind]) => patternKind === kind)
  return entry !== undefined && entry[1].some(pattern => pattern.test(message))
}

function kindForStatus(status: number | undefined): ErrorKind | undefined {
  if (status === 429) return ErrorKind.RATE_LIMIT
  if (status === 402) return ErrorKind.QUOTA_EXCEEDED
  // 413 Request Entity Too Large: the request will never fit as sent. Treating it as an
  // overflow lets the loop reduce the history once (bounded by contextReductionAttempted).
  if (status === 413) return ErrorKind.CONTEXT_OVERFLOW
  if (status === 401 || status === 403) return ErrorKind.AUTH
  if (status === 400) return ErrorKind.BAD_REQUEST
  if (status === 408) return ErrorKind.TIMEOUT
  if (status !== undefined && ((status >= 500 && status <= 504) || (status >= 520 && status <= 524) || status === 529)) {
    return ErrorKind.PROVIDER_DOWN
  }
  return undefined
}

function quotaWindowKind(message: string): ErrorKind | undefined {
  if (!/quota/i.test(message) && !/\bRESOURCE_EXHAUSTED\b/.test(message)) return undefined
  if (/per[ _-]?day/i.test(message)) return ErrorKind.QUOTA_EXCEEDED
  if (/per[ _-]?(?:minute|second)/i.test(message)) return ErrorKind.RATE_LIMIT
  return undefined
}

function structuredRetryAfter(error: unknown): number | undefined {
  if (!isRecord(error)) return undefined
  const direct = numberProperty(error, 'retryAfterSeconds', 'retryAfter')
  if (direct !== undefined && direct >= 0) return direct
  const directMs = numberProperty(error, 'retryAfterMs')
  if (directMs !== undefined && directMs >= 0) return directMs / 1000
  const details = error.details
  if (!isRecord(details)) return undefined
  const nested = numberProperty(details, 'retryAfterSeconds', 'retryAfter')
  if (nested !== undefined && nested >= 0) return nested
  const nestedMs = numberProperty(details, 'retryAfterMs')
  return nestedMs !== undefined && nestedMs >= 0 ? nestedMs / 1000 : undefined
}

function parseRetryAfter(message: string): number | undefined {
  const msHeader = /retry[- ]after[- ]ms[:\s]+(\d+(?:\.\d+)?)/i.exec(message)
  if (msHeader?.[1]) {
    const parsedMs = Number(msHeader[1])
    return Number.isFinite(parsedMs) ? parsedMs / 1000 : undefined
  }
  const match = new RegExp(`retry[- ]after[:\\s]+(\\d+(?:\\.\\d+)?)\\s*(${DURATION_UNIT})?(?![a-z])`, 'i').exec(message)
  if (match?.[1]) {
    const parsed = Number(match[1])
    return Number.isFinite(parsed) ? parsed * unitSeconds(match[2]) : undefined
  }
  // Gemini's google.rpc.RetryInfo, carried in the error body: "retryDelay": "17s".
  const retryDelay = /"?retryDelay"?\s*:\s*"(\d+(?:\.\d+)?)s"/i.exec(message)
  if (retryDelay?.[1]) return Number(retryDelay[1])
  // OpenAI/Azure/Groq prose: "Please retry in 23.5s", "try again in 2m30s".
  const retryIn = /(?:retry|try again)\s+in\s+/i.exec(message)
  if (retryIn) {
    const seconds = parseDuration(message.slice(retryIn.index + retryIn[0].length))
    if (seconds !== undefined) return seconds
  }
  // A rate-limit reset header quoted in the message: seconds, a Go duration ("6m0s"), or epoch seconds.
  const reset = /x-ratelimit-reset(?:-requests|-tokens)?["']?\s*[:=]?\s*["']?/i.exec(message)
  if (reset) {
    const rest = message.slice(reset.index + reset[0].length)
    const seconds = parseDuration(rest)
    if (seconds !== undefined) return seconds
    const bare = /^(\d+(?:\.\d+)?)(?![\d.a-z])/i.exec(rest)
    if (bare?.[1]) {
      const value = Number(bare[1])
      return value > 1e9 ? Math.max(0, Math.ceil(value - Date.now() / 1_000)) : value
    }
  }
  return undefined
}

const DURATION_UNIT = 'ms|milliseconds?|hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s'

function unitSeconds(unit: string | undefined): number {
  const normalized = unit?.toLowerCase() ?? 's'
  if (normalized.startsWith('ms') || normalized.startsWith('milli')) return 0.001
  if (normalized.startsWith('h')) return 3_600
  if (normalized.startsWith('m')) return 60
  return 1
}

/** Sum a leading duration such as "23.5s", "2m30s" or "1 hour 5 minutes"; undefined without a unit. */
function parseDuration(text: string): number | undefined {
  const part = new RegExp(`\\s*(\\d+(?:\\.\\d+)?)\\s*(${DURATION_UNIT})(?![a-z])`, 'iy')
  let total = 0
  let parts = 0
  for (let match = part.exec(text); match?.[1]; match = part.exec(text)) {
    total += Number(match[1]) * unitSeconds(match[2])
    parts += 1
  }
  return parts > 0 && Number.isFinite(total) ? total : undefined
}

function isFetchNetworkFailure(error: unknown, message: string): boolean {
  return error instanceof TypeError && /(?:fetch failed|network(?: request)? failed)/i.test(message)
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object'
}

function stringProperty(value: Record<string, unknown>, key: string): string | undefined {
  const candidate = value[key]
  return typeof candidate === 'string' ? candidate : undefined
}

function numberProperty(value: Record<string, unknown>, ...keys: readonly string[]): number | undefined {
  for (const key of keys) {
    const candidate = value[key]
    if (typeof candidate === 'number' && Number.isFinite(candidate)) return candidate
  }
  return undefined
}

/** A local-provider relay whose binding is gone: a connection fault, not a verdict on the request. */
function isLostRelay(error: unknown, details: ErrorDetails): boolean {
  return details.name === 'LocalProviderRelayError' && details.code === 'grant_unavailable'
    && isRecord(error) && error.restorable === true
}

/** Retry connectivity and TLS verification failures without weakening TLS checks. */
export function isRecoverableNetworkError(error: unknown, depth = 0): boolean {
  if (depth > 4) return false
  const details = describeError(error)
  if (details.name === 'AbortError' || details.name === 'ConfigurationError') return false
  if (details.status !== undefined) return false
  // A stream that went silent is what a dropped network looks like from here:
  // a half-open connection sends nothing, and Claude Code retrying the API by
  // itself prints nothing between its attempts. It cost nothing, so it waits
  // for the network like a refused connection does, instead of failing the
  // task after five tries.
  return details.name === 'ConnectionError'
    || details.name === 'ProviderConnectTimeoutError'
    || details.name === 'StreamInactivityError'
    || (details.code !== undefined && CONNECTION_CODES.has(details.code))
    || isFetchNetworkFailure(error, details.message)
    || /Unable to connect\. Is the computer able to access the url\?/i.test(details.message)
    || /unknown certificate verification error|certificate verify failed|unable to verify the first certificate|unable to get local issuer certificate/i.test(details.message)
    || (isRecord(error) && error.cause !== undefined && isRecoverableNetworkError(error.cause, depth + 1))
}
