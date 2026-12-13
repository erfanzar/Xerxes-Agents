// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  COMPACTION_SUMMARY_PREFIX, CompactionProvisioner, DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS,
  DEFAULT_COMPACTION_THRESHOLD_RATIO, buildCompactionPromptFromText, renderMessagesForSummary,
  stripCompactionAnalysis, type ContextMessage,
} from '../context/index.js'
import { COMPACTION_ARCHIVE_NOTE } from '../context/compressor.js'
import { SmartTokenCounter } from '../context/tokenCounter.js'
import { classifyError, ErrorKind } from '../runtime/errorClassifier.js'

export { COMPACTION_LENGTH_INSTRUCTIONS, type CompactionTargetLength } from '../context/index.js'

export interface CompactionCompletionRequest { readonly maxTokens: number; readonly prompt: string; readonly stream: false; readonly temperature: number }
export interface CompactionChoice { readonly message?: { readonly content?: unknown } }
export interface CompactionCompletion { readonly choices?: readonly CompactionChoice[]; readonly content?: unknown; readonly text?: unknown }
export type CompactionCompletionPort = (request: CompactionCompletionRequest) => Promise<CompactionCompletion | string> | CompactionCompletion | string
export interface CompactionAgentOptions {
  readonly completion: CompactionCompletionPort
  readonly maxRequestTokens?: number
  readonly maxContextTokens?: number
  readonly model?: string
  readonly summaryMaxTokens?: number
  readonly targetLength?: string
  readonly tokenCounter?: SmartTokenCounter
}
export type CompactionTextResult = { readonly ok: true; readonly text: string } | { readonly detail: string; readonly ok: false }

export class CompactionResponseShapeError extends TypeError {
  readonly detail: string
  constructor(detail: string) {
    super(`compaction completion returned an unusable response shape: ${detail}`)
    this.name = 'CompactionResponseShapeError'
    this.detail = detail
  }
}

const PLACEHOLDER = '__XERXES_COMPACTION_SUMMARY_PLACEHOLDER__'
export const DEFAULT_COMPACTION_REQUEST_TOKENS = 32_000

/** Model-backed context compactor with an injected completion boundary. */
export class CompactionAgent {
  readonly model: string
  readonly summaryMaxTokens: number
  readonly targetLength: string
  private readonly completion: CompactionCompletionPort
  private readonly tokenCounter: SmartTokenCounter
  private readonly maxContextTokens: number
  private readonly maxRequestTokens: number

  constructor(options: CompactionAgentOptions) {
    if (typeof options.completion !== 'function') throw new TypeError('completion must be a function')
    this.completion = options.completion
    this.model = options.model?.trim() || 'compaction'
    this.targetLength = options.targetLength?.trim() || 'concise'
    this.summaryMaxTokens = options.summaryMaxTokens ?? DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS
    if (!Number.isSafeInteger(this.summaryMaxTokens) || this.summaryMaxTokens < 1) throw new RangeError('summaryMaxTokens must be a positive integer')
    this.tokenCounter = options.tokenCounter ?? new SmartTokenCounter({ model: this.model })
    this.maxContextTokens = options.maxContextTokens ?? 64_000
    this.maxRequestTokens = options.maxRequestTokens ?? DEFAULT_COMPACTION_REQUEST_TOKENS
    if (!Number.isSafeInteger(this.maxRequestTokens) || this.maxRequestTokens < 4096) throw new RangeError('maxRequestTokens must be an integer of at least 4096')
    if (!Number.isSafeInteger(this.maxContextTokens) || this.maxContextTokens < 4096) throw new RangeError('maxContextTokens must be an integer of at least 4096')
  }

  async summarizeContext(context: string, preserveTopics: readonly string[] = []): Promise<string> {
    const result = await this.summarizeContextResult(context, preserveTopics)
    if (result.ok) return result.text
    throw new CompactionResponseShapeError(result.detail)
  }

  async summarizeContextResult(context: string, preserveTopics: readonly string[] = []): Promise<CompactionTextResult> {
    return this.summarizeWithBudget(context, preserveTopics, this.maxRequestTokens)
  }

  private async summarizeWithBudget(
    context: string,
    preserveTopics: readonly string[],
    requestBudget: number,
    outputBudget: number = this.summaryMaxTokens,
  ): Promise<CompactionTextResult> {
    if (!context || context.length < 200) return { ok: true, text: context }
    const overhead = this.tokenCounter.countTokens(buildCompactionPromptFromText({ context: '', targetLength: this.targetLength, preserveTopics }))
    const inputBudget = Math.max(512, Math.floor(Math.min(this.maxContextTokens, requestBudget) * 0.8) - overhead)
    if (this.tokenCounter.countTokens(context) > inputBudget) {
      const chunks: string[] = []
      let rem = context
      while (rem.length) {
        let lo = 1, hi = rem.length
        while (lo < hi) {
          const mid = Math.ceil((lo + hi) / 2)
          if (this.tokenCounter.countTokens(rem.slice(0, mid)) <= inputBudget) lo = mid
          else hi = mid - 1
        }
        if (lo < rem.length && /[\uD800-\uDBFF]/u.test(rem[lo - 1]!)) lo -= 1
        chunks.push(rem.slice(0, lo))
        rem = rem.slice(lo)
      }
      const summaries: string[] = []
      const concurrency = requestBudget === this.maxRequestTokens ? 3 : 1
      for (let i = 0; i < chunks.length; i += concurrency) {
        const parts = await Promise.allSettled(chunks.slice(i, i + concurrency).map(c =>
          this.summarizeWithBudget(c, preserveTopics, requestBudget, Math.min(outputBudget, 2048))))
        for (const s of parts) {
          if (s.status === 'rejected') throw s.reason
          if (!s.value.ok) return s.value
          if (!s.value.text.trim()) throw new Error('Compaction returned an empty chunk summary; original history retained')
          summaries.push(s.value.text)
        }
      }
      const combined = summaries.join('\n\n--- Next chronological segment ---\n\n')
      if (this.tokenCounter.countTokens(combined) >= this.tokenCounter.countTokens(context)) {
        throw new Error('Compaction did not reduce chunk summaries; original history retained')
      }
      return this.summarizeWithBudget(combined, preserveTopics, requestBudget, outputBudget)
    }
    let response: CompactionCompletion | string
    try {
      response = await this.completion({
        prompt: buildCompactionPromptFromText({ context, targetLength: this.targetLength, preserveTopics })
          + `\nKeep the complete summary within ${outputBudget} output tokens. Prioritize unfinished work, constraints and exact recovery references.`,
        temperature: 0.3,
        maxTokens: outputBudget,
        stream: false,
      })
    } catch (error) {
      if (classifyError(error).kind === ErrorKind.TIMEOUT && requestBudget > 4096) {
        return this.summarizeWithBudget(context, preserveTopics, Math.max(4096, Math.floor(requestBudget / 4)), outputBudget)
      }
      throw error
    }
    const extracted = completionText(response)
    return extracted.ok ? { ok: true, text: stripCompactionAnalysis(extracted.text) } : extracted
  }

  async summarizeMessages(messages: readonly ContextMessage[]): Promise<ContextMessage[]> {
    const original = [...messages]
    if (original.length < 2) return original
    const currentTokens = Math.max(1, this.tokenCounter.countTokens(original))
    const provisionMax = Math.max(1, this.maxContextTokens)
    let compactable: readonly ContextMessage[] | undefined
    const provision = new CompactionProvisioner({
      model: this.model,
      maxContextTokens: provisionMax,
      targetTokens: Math.max(1, Math.floor(Math.min(currentTokens, provisionMax) / 2)),
      thresholdTokens: Math.min(provisionMax, Math.max(1, Math.floor(provisionMax * DEFAULT_COMPACTION_THRESHOLD_RATIO))),
      tokenCounter: this.tokenCounter,
      summaryAgent: candidate => { compactable = candidate; return PLACEHOLDER },
    }).compact(original, { force: true })
    if (!provision.compacted) return original
    if (compactable === undefined || !provision.messages.some(m => JSON.stringify(m.content ?? '').includes(PLACEHOLDER))) return [...provision.messages]
    const summary = await this.summarizeContext(renderMessagesForSummary(compactable))
    if (!summary.trim()) return original
    let replaced = provision.messages.map(m => replaceSummaryPlaceholder(m, summary))
    const carried = provision.messages.map(carriedSummaryOf).find((t): t is string => t !== undefined)
    if (carried !== undefined && this.tokenCounter.countTokens(carried) + this.tokenCounter.countTokens(summary) > this.summaryMaxTokens * 2) {
      const consolidated = await this.summarizeContext(`Earlier summary of this session:\n\n${carried}\n\n--- What happened after that ---\n\n${summary}`)
      if (consolidated.trim()) {
        const merged = provision.messages.map(m => consolidateSummary(m, consolidated))
        if (this.tokenCounter.countTokens(merged) < this.tokenCounter.countTokens(replaced)) replaced = merged
      }
    }
    return this.tokenCounter.countTokens(replaced) >= currentTokens ? original : replaced
  }
}

export function createCompactionAgent(options: CompactionAgentOptions): CompactionAgent { return new CompactionAgent(options) }

export function buildCompactionPrompt(context: string, targetLength = 'concise', preserveTopics: readonly string[] = []): string {
  return buildCompactionPromptFromText({ context, targetLength, preserveTopics })
}

export function completionText(response: CompactionCompletion | string): CompactionTextResult {
  if (typeof response === 'string') return { ok: true, text: response }
  if (response === null || typeof response !== 'object') return { ok: false, detail: describeShape(response) }
  const text = response.choices?.[0]?.message?.content ?? response.content ?? response.text
  return typeof text === 'string' ? { ok: true, text } : { ok: false, detail: describeShape(response) }
}

function describeShape(r: unknown): string {
  if (r === null) return 'null'
  if (typeof r !== 'object') return typeof r
  const keys = Object.keys(r).sort().slice(0, 8)
  return keys.length ? `object with keys ${keys.join(', ')}` : 'object with no keys'
}

function stripSummaryPrefixes(text: string): string {
  let rest = text.trimStart()
  for (;;) {
    if (rest.startsWith(COMPACTION_SUMMARY_PREFIX)) rest = rest.slice(COMPACTION_SUMMARY_PREFIX.length).trimStart()
    else if (rest.startsWith(COMPACTION_ARCHIVE_NOTE)) rest = rest.slice(COMPACTION_ARCHIVE_NOTE.length).trimStart()
    else return rest
  }
}

function carriedSummaryOf(m: ContextMessage): string | undefined {
  if (typeof m.content !== 'string' || !m.content.includes(PLACEHOLDER)) return undefined
  return stripSummaryPrefixes(m.content.slice(0, m.content.indexOf(PLACEHOLDER))).replace(/\n*---\s*$/u, '').trim() || undefined
}

function consolidateSummary(m: ContextMessage, summary: string): ContextMessage {
  if (typeof m.content !== 'string' || !m.content.includes(PLACEHOLDER)) return m
  const trailing = m.content.slice(m.content.indexOf(PLACEHOLDER) + PLACEHOLDER.length).trim()
  const base = `${COMPACTION_SUMMARY_PREFIX}\n\n${stripSummaryPrefixes(summary)}`
  return { ...m, content: trailing ? `${base}\n\n${trailing}` : base }
}

function replaceSummaryPlaceholder(m: ContextMessage, summary: string): ContextMessage {
  if (typeof m.content !== 'string' || !m.content.includes(PLACEHOLDER)) return m
  const content = m.content.replace(PLACEHOLDER, summary)
  if (!content.startsWith(COMPACTION_SUMMARY_PREFIX)) throw new Error('compaction provisioner returned an unexpected summary message')
  return { ...m, content }
}
