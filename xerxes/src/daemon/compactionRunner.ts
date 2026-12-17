// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { CompactionResponseShapeError, DEFAULT_COMPACTION_REQUEST_TOKENS, createCompactionAgent, type CompactionCompletionPort } from '../agents/compactionAgent.js'
import { DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS } from '../context/compactionProvisioner.js'
import { COMPACTION_ARCHIVE_NOTE, COMPACTION_REFERENCE_PREFIX, isCompactionSummaryMessage, type ContextMessage } from '../context/compressor.js'
import { estimateContextTokens } from '../context/windowUsage.js'
import { ConfigurationError } from '../core/errors.js'
import type { LlmClient } from '../llms/client.js'
import type { ProviderName } from '../llms/providerRegistry.js'
import { classifyError, ErrorKind } from '../runtime/errorClassifier.js'
import { getTurnOutcome } from '../types/turnOutcome.js'

export { compactionThresholdTokens, DEFAULT_AUTO_COMPACT_THRESHOLD, normalizeCompactionThreshold } from '../context/compactionThreshold.js'

export const COMPACTION_COMPLETION_TIMEOUT_MS = 180_000
export const COMPACTION_OUTPUT_RETRY_MAX_TOKENS = 64_000
export const COMPACTION_SUMMARY_BUDGETS = [
  DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS,
  Math.floor(DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS / 2),
  Math.floor(DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS / 4),
] as const
export const MAX_COMPACTION_SUMMARY_TOKENS = 32_768
/** Mid-turn summaries scale with the window like pre-turn ones, with a lower cap so the overflow path stays fast. */
export const MIN_OVERFLOW_SUMMARY_TOKENS = 4_096
export const MAX_OVERFLOW_SUMMARY_TOKENS = 16_384

const FALLBACK_KEEP_RECENT_TOOL_RESULTS = 8
const FINISHED_REASONS = new Set(['stop', 'completed', 'end_turn'])

export interface LazyCompactionPort { close(): Promise<void>; readonly port: CompactionCompletionPort }

export interface CompactionStamp {
  readonly archive_error?: string; readonly archive_path?: string; readonly compacted_at: string
  readonly fallback?: 'shed-tool-results'; readonly summary_error?: string
  readonly messages_summarized: number; readonly reason: string; readonly tokens_after: number; readonly tokens_before: number
}

export interface CompactMessagesRequest {
  readonly maxContextTokens?: number; readonly archivePath?: string; readonly completion: CompactionCompletionPort
  readonly messages: readonly ContextMessage[]; readonly model: string; readonly reason: string
  readonly summaryBudgets?: readonly number[]; readonly deterministicFallback?: boolean; readonly thresholdTokens?: number
}

export type CompactionSkipReason = 'below-threshold' | 'failed' | 'unchanged'
export type CompactionOutcome =
  | { readonly compacted: true; readonly messages: ContextMessage[]; readonly originalCount: number; readonly stamp: CompactionStamp }
  | { readonly compacted: false; readonly error?: string; readonly reason: CompactionSkipReason }

export function compactionSummaryBudgets(
  promptBudget: number | undefined,
  options: { readonly maxOutputTokens?: number; readonly midTurn?: boolean } = {},
): readonly number[] {
  const midTurn = options.midTurn === true
  const floor = midTurn ? MIN_OVERFLOW_SUMMARY_TOKENS : DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS
  const ceiling = midTurn ? MAX_OVERFLOW_SUMMARY_TOKENS : MAX_COMPACTION_SUMMARY_TOKENS
  const known = promptBudget !== undefined && Number.isFinite(promptBudget) && promptBudget > 0
  let first = known ? Math.min(ceiling, Math.max(floor, Math.floor(promptBudget * 0.02))) : floor
  const out = options.maxOutputTokens
  if (out !== undefined && Number.isFinite(out) && out > 0) first = Math.min(first, Math.max(512, Math.floor(out * 0.9)))
  return midTurn ? [first] : [first, Math.max(512, Math.floor(first / 2)), Math.max(512, Math.floor(first / 4))]
}

export function compactionAttemptIsRetryable(error: unknown): boolean {
  // A summary cut off by the output limit (even after the port's wider-window regeneration) may be retried;
  // every other unusable response shape is permanent.
  if (error instanceof CompactionResponseShapeError) return error.detail.startsWith('summary did not finish (length)')
  const c = classifyError(error)
  return c.kind === ErrorKind.CONTEXT_OVERFLOW || c.retryable
}

export function compactionCompletionPort(
  client: LlmClient, model: string, timeoutMs: number = COMPACTION_COMPLETION_TIMEOUT_MS, signal?: AbortSignal, provider?: string,
): CompactionCompletionPort {
  return async request => {
    throwIfCancelled(signal)
    const [llm, reasoning, modelsDev, registry] = await Promise.all([
      import('../llms/client.js'), import('../llms/reasoningLevels.js'), import('../llms/modelsDev.js'), import('../llms/providerRegistry.js'),
    ])
    const hint = resolveHintProvider(model, provider, registry.detectProvider, registry.isProviderName)
    const levels = reasoning.catalogReasoningLevels(model, hint) ?? reasoning.fallbackReasoningLevels(hint)
    const thinking = levels.shape === 'effort' && levels.levels.some(l => l.effort === 'low') ? { effort: 'low' } : undefined
    const deadline = isFiniteDeadline(timeoutMs) ? AbortSignal.timeout(timeoutMs) : undefined
    const completionSignal = !deadline ? signal : signal ? AbortSignal.any([deadline, signal]) : deadline
    const complete = async (maxTokens: number) => {
      const payload = { model, messages: [{ role: 'user' as const, content: request.prompt }], maxTokens, temperature: request.temperature, querySource: 'compaction' as const, ...(thinking ? { thinking } : {}) }
      const opts = isFiniteDeadline(timeoutMs) ? { timeoutMs, preferStream: true } : { preferStream: true }
      try { return await withCompletionDeadline(llm.completeLlm(client, payload, completionSignal, opts), timeoutMs, signal) }
      catch (error) {
        if (error instanceof llm.CompletionDeadlineError) throw namedError('TimeoutError', `compaction completion exceeded its ${timeoutMs}ms deadline`)
        throw error
      }
    }
    let result = await complete(request.maxTokens)
    const cap = hint ? modelsDev.wireCapability({ provider: hint, model }).maxOutputTokens : undefined
    const retryCap = typeof cap === 'number' && cap > 0 ? Math.min(COMPACTION_OUTPUT_RETRY_MAX_TOKENS, cap) : COMPACTION_OUTPUT_RETRY_MAX_TOKENS
    if (result.finishReason === 'length' && request.maxTokens < retryCap) { throwIfCancelled(signal); result = await complete(retryCap) }
    throwIfCancelled(signal)
    if (result.finishReason && !FINISHED_REASONS.has(result.finishReason)) {
      throw new CompactionResponseShapeError(`summary did not finish (${result.finishReason}); original history retained`)
    }
    return result.content
  }
}

export function lazyCompactionCompletionPort(
  createClient: () => LlmClient, model: string, timeoutMs: number = COMPACTION_COMPLETION_TIMEOUT_MS, signal?: AbortSignal, provider?: string,
): LazyCompactionPort {
  let resolved: { readonly ok: true; readonly client: LlmClient } | { readonly ok: false; readonly error: unknown } | undefined
  return {
    port: async request => {
      throwIfCancelled(signal)
      if (resolved === undefined) {
        try { resolved = { ok: true, client: createClient() } } catch (error) { resolved = { ok: false, error } }
      }
      if (!resolved.ok) throw resolved.error
      throwIfCancelled(signal)
      return compactionCompletionPort(resolved.client, model, timeoutMs, signal, provider)(request)
    },
    close: async () => { if (resolved?.ok === true) await (await import('../llms/client.js')).closeLlmClient(resolved.client) },
  }
}

export async function compactMessagesIfNeeded(request: CompactMessagesRequest): Promise<CompactionOutcome> {
  const original = [...request.messages]
  const count = (ms: readonly ContextMessage[]) => estimateContextTokens(ms, { model: request.model })
  const tokensBefore = count(original)
  if (request.thresholdTokens !== undefined && tokensBefore < request.thresholdTokens) return { compacted: false, reason: 'below-threshold' }
  let lastError: unknown
  const budgets = request.summaryBudgets ?? COMPACTION_SUMMARY_BUDGETS
  // A single budget (the mid-turn path) still gets exactly one retry on a transient or truncated failure.
  const attempts = budgets.length === 1 ? [budgets[0]!, budgets[0]!] : budgets
  for (const summaryMaxTokens of attempts) {
    let compacted: readonly ContextMessage[]
    try {
      compacted = await createCompactionAgent({
        completion: request.completion, model: request.model, summaryMaxTokens, maxRequestTokens: DEFAULT_COMPACTION_REQUEST_TOKENS,
        ...(request.maxContextTokens === undefined ? {} : { maxContextTokens: request.maxContextTokens }),
      }).summarizeMessages(original)
    } catch (error) {
      lastError = error
      if (classifyError(error).kind === ErrorKind.TIMEOUT || !compactionAttemptIsRetryable(error)) break
      continue
    }
    if (compacted.length === original.length && compacted.every((m, i) => JSON.stringify(m) === JSON.stringify(original[i]))) {
      return { compacted: false, reason: 'unchanged' }
    }
    let tokensAfter = count(compacted)
    if (request.archivePath !== undefined) {
      const noted = withArchiveNote(compacted)
      if (noted !== compacted) {
        const notedTokens = count(noted)
        if (notedTokens < tokensBefore) { compacted = noted; tokensAfter = notedTokens }
      }
    }
    const summaryIdx = compacted.findLastIndex(isCompactionSummaryMessage)
    return commitCompaction(request, original, [...compacted], {
      archiveReason: request.reason,
      messagesSummarized: Math.max(0, original.length - compacted.length),
      tokensBefore, tokensAfter,
      ...(summaryIdx < 0 ? {} : { retainedMessages: compacted.length - summaryIdx - 1 }),
    })
  }
  const summaryError = errMsg(lastError)
  if (request.deterministicFallback && request.archivePath !== undefined && request.maxContextTokens !== undefined) {
    const { shedToolResults } = await import('../context/toolResultPruner.js')
    const shed = shedToolResults(original, { budgetTokens: Math.floor(request.maxContextTokens / 2), keepRecent: FALLBACK_KEEP_RECENT_TOOL_RESULTS, count })
    const tokensAfter = shed.shedCount > 0 ? count(shed.messages) : tokensBefore
    if (shed.shedCount > 0 && tokensAfter < tokensBefore) {
      return commitCompaction(request, original, shed.messages, {
        archiveReason: `${request.reason}:shed-fallback`, fallback: 'shed-tool-results',
        messagesSummarized: 0, retainedMessages: shed.messages.length, summaryError, tokensBefore, tokensAfter,
      })
    }
  }
  return { compacted: false, reason: 'failed', error: summaryError }
}

export const precompactArchivePath = (transcriptPath: string): string => `${transcriptPath.replace(/\.json(?:\.zst)?$/u, '')}.precompact.jsonl`
export const precompactArchivePathFor = (directory: string, sessionId: string): string => precompactArchivePath(join(directory, `${sessionId}.json`))

async function commitCompaction(
  request: CompactMessagesRequest,
  original: readonly ContextMessage[],
  messages: ContextMessage[],
  meta: {
    readonly archiveReason: string; readonly fallback?: 'shed-tool-results'; readonly messagesSummarized: number
    readonly retainedMessages?: number; readonly summaryError?: string; readonly tokensAfter: number; readonly tokensBefore: number
  },
): Promise<CompactionOutcome> {
  let archivePath: string | undefined
  if (request.archivePath !== undefined) {
    const record = {
      archived_at: new Date().toISOString(),
      messages: original.map(m => { const o = getTurnOutcome(m); return o ? { ...m, turn_outcome: o } : m }),
      model: request.model, reason: meta.archiveReason,
      ...(meta.retainedMessages === undefined ? {} : { retained_messages: meta.retainedMessages }),
      tokens_after: meta.tokensAfter, tokens_before: meta.tokensBefore,
    }
    try {
      await mkdir(dirname(request.archivePath), { recursive: true })
      await appendFile(request.archivePath, `${JSON.stringify(record)}\n`, 'utf8')
      archivePath = request.archivePath
    } catch (error) { return { compacted: false, reason: 'failed', error: errMsg(error) } }
  }
  return {
    compacted: true, messages, originalCount: original.length,
    stamp: {
      ...(archivePath === undefined ? {} : { archive_path: archivePath }),
      compacted_at: new Date().toISOString(),
      ...(meta.fallback === undefined ? {} : { fallback: meta.fallback }),
      messages_summarized: meta.messagesSummarized, reason: request.reason,
      ...(meta.summaryError === undefined ? {} : { summary_error: meta.summaryError }),
      tokens_after: meta.tokensAfter, tokens_before: meta.tokensBefore,
    },
  }
}

function resolveHintProvider(
  model: string, provider: string | undefined, detect: (m: string) => ProviderName, isName: (n: string) => n is ProviderName,
): ProviderName | undefined {
  if (provider !== undefined) return isName(provider) ? provider : undefined
  try { return detect(model) } catch (error) { if (error instanceof ConfigurationError) return undefined; throw error }
}

async function withCompletionDeadline<T>(promise: Promise<T>, timeoutMs: number, signal?: AbortSignal): Promise<T> {
  if (!isFiniteDeadline(timeoutMs) && signal === undefined) return promise
  let timer: ReturnType<typeof setTimeout> | undefined
  let onAbort: (() => void) | undefined
  try {
    return await new Promise<T>((resolve, reject) => {
      if (isFiniteDeadline(timeoutMs)) {
        timer = setTimeout(() => reject(namedError('TimeoutError', `compaction completion exceeded its ${timeoutMs}ms deadline`)), timeoutMs)
        timer.unref?.()
      }
      if (signal !== undefined) {
        onAbort = () => reject(namedError('AbortError', 'compaction completion cancelled'))
        if (signal.aborted) onAbort()
        else signal.addEventListener('abort', onAbort, { once: true })
      }
      promise.then(resolve, reject)
    })
  } finally {
    if (timer !== undefined) clearTimeout(timer)
    if (signal !== undefined && onAbort !== undefined) signal.removeEventListener('abort', onAbort)
  }
}

function withArchiveNote(messages: readonly ContextMessage[]): readonly ContextMessage[] {
  let changed = false
  const noted = messages.map(m => {
    if (!isCompactionSummaryMessage(m) || typeof m.content !== 'string' || m.content.includes(COMPACTION_ARCHIVE_NOTE) || !m.content.startsWith(COMPACTION_REFERENCE_PREFIX)) return m
    changed = true
    return { ...m, content: `${COMPACTION_REFERENCE_PREFIX}\n${COMPACTION_ARCHIVE_NOTE}${m.content.slice(COMPACTION_REFERENCE_PREFIX.length)}` }
  })
  return changed ? noted : messages
}

const isFiniteDeadline = (ms: number): boolean => Number.isFinite(ms) && ms > 0
const throwIfCancelled = (signal?: AbortSignal): void => { if (signal?.aborted) throw namedError('AbortError', 'compaction completion cancelled') }
const errMsg = (e: unknown): string => e instanceof Error ? e.message : String(e)
const namedError = (name: string, message: string): Error => Object.assign(new Error(message), { name })
