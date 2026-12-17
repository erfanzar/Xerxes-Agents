// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { COMPACTION_REFERENCE_PREFIX, ContextCompressor, type ContextMessage, type Summarizer } from './compressor.js'
import { clamp, isRecord, nonEmptyStr, nonNegFinite, positiveInt, stableJson } from './shared.js'
import { pooledTokenCounter, type SmartTokenCounter } from './tokenCounter.js'
import { repairToolMessageSequence } from './toolPairRepair.js'
import { pruneToolResult, shedToolResults } from './toolResultPruner.js'
import { renderTrajectory } from './trajectory.js'

const SHED_KEEP_RECENT = 8
export { repairToolMessageSequence } from './toolPairRepair.js'
export const COMPACTION_SUMMARY_PREFIX = COMPACTION_REFERENCE_PREFIX
export const DEFAULT_COMPACTION_TAIL_RATIO = 0.35
export const DEFAULT_COMPACTION_TARGET_RATIO = 0.5
export const DEFAULT_COMPACTION_THRESHOLD_RATIO = 0.75
export const DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS = 8_192
export const DEFAULT_COMPACTION_SUMMARY_TEMPERATURE = 0.2
export const COMPACTION_ANALYSIS_OPEN_TAG = '<analysis>'
export const COMPACTION_ANALYSIS_CLOSE_TAG = '</analysis>'
export const SUMMARY_MAX_ARGUMENT_CHARS = 200
export const SUMMARY_MAX_OBSERVATION_CHARS = 1_200
export const SUMMARY_MAX_ERROR_CHARS = 4_000
export const COMPACTION_LENGTH_INSTRUCTIONS = Object.freeze({
  brief: 'Keep every section to its shortest useful form: one clause per bullet, no narration.',
  concise: 'Keep bullets to one or two lines and drop anything the next turn will not act on.',
  detailed: 'Keep full detail in every section: exact values, identifiers, and the reasoning behind each decision.',
})

export type CompactionTargetLength = keyof typeof COMPACTION_LENGTH_INSTRUCTIONS
export type CompactionSummaryAgent = (messages: readonly ContextMessage[], previousSummary?: string) => string
export type CompactionModelPort = (request: CompactionModelRequest) => string
export interface CompactionModelRequest {
  readonly maxTokens: number; readonly messages: readonly ContextMessage[]; readonly model: string
  readonly previousSummary?: string; readonly prompt: string; readonly temperature: number
}
export interface ProviderCompactionAgentOptions {
  readonly maxTokens?: number; readonly model: string; readonly modelPort: CompactionModelPort; readonly temperature?: number
}
export interface CompactionProvision {
  readonly compacted: boolean; readonly error: string; readonly keptCount: number; readonly messages: ContextMessage[]
  readonly reason: string; readonly summarizedCount: number; readonly tokensAfter: number; readonly tokensBefore: number
}
export interface CompactionProvisionerOptions {
  readonly maxContextTokens: number; readonly model: string; readonly modelPort?: CompactionModelPort
  /**
   * The summary agent folds the previous summary (its second argument) into one refreshed summary.
   * When omitted, model-port agents refresh and other agents are detected by arity (>= 2 parameters).
   */
  readonly refreshesPriorSummary?: boolean
  readonly summaryAgent?: CompactionSummaryAgent; readonly summaryMaxTokens?: number; readonly summaryTemperature?: number
  readonly tailRatio?: number; readonly targetRatio?: number; readonly targetTokens?: number
  readonly thresholdRatio?: number; readonly thresholdTokens?: number; readonly tokenCounter?: SmartTokenCounter
}
export interface CompactionDecisionOptions { readonly appendedMessages?: readonly ContextMessage[]; readonly force?: boolean }
export interface CompactOptions { readonly force?: boolean; readonly previousSummary?: string }
export interface CompactionPromptOptions {
  readonly context: string; readonly preserveTopics?: readonly string[]; readonly previousSummary?: string; readonly targetLength?: string
}

export class ProviderCompactionAgent {
  readonly maxTokens: number; readonly model: string; readonly temperature: number
  private readonly modelPort: CompactionModelPort

  constructor(options: ProviderCompactionAgentOptions) {
    this.model = nonEmptyStr(options.model, 'model')
    if (typeof options.modelPort !== 'function') throw new TypeError('modelPort must be a function')
    this.modelPort = options.modelPort
    this.maxTokens = Math.max(512, positiveInt(options.maxTokens ?? DEFAULT_COMPACTION_SUMMARY_MAX_TOKENS, 'maxTokens'))
    this.temperature = nonNegFinite(options.temperature ?? DEFAULT_COMPACTION_SUMMARY_TEMPERATURE, 'temperature')
  }

  summarize(messages: readonly ContextMessage[], previousSummary?: string): string {
    const summary = this.modelPort({
      model: this.model, messages, prompt: buildCompactionPrompt(messages, previousSummary),
      maxTokens: this.maxTokens, temperature: this.temperature,
      ...(previousSummary === undefined ? {} : { previousSummary }),
    })
    if (typeof summary !== 'string') throw new TypeError('compaction model port must return a string')
    return summary
  }

  toSummaryAgent(): CompactionSummaryAgent { return (m, prev) => this.summarize(m, prev) }
}

export const compactionSummaryAgentFromModelPort = (
  model: string, modelPort: CompactionModelPort, options: Omit<ProviderCompactionAgentOptions, 'model' | 'modelPort'> = {},
): CompactionSummaryAgent => new ProviderCompactionAgent({ model, modelPort, ...options }).toSummaryAgent()

export class CompactionProvisioner {
  readonly maxContextTokens: number; readonly model: string; readonly tailRatio: number
  readonly targetTokens: number; readonly thresholdTokens: number
  private readonly summaryAgent: CompactionSummaryAgent | undefined
  private readonly refreshesPriorSummary: boolean
  private readonly tokenCounter: SmartTokenCounter

  constructor(options: CompactionProvisionerOptions) {
    this.model = nonEmptyStr(options.model, 'model')
    this.maxContextTokens = positiveInt(options.maxContextTokens, 'maxContextTokens')
    const thrRatio = nonNegFinite(options.thresholdRatio ?? DEFAULT_COMPACTION_THRESHOLD_RATIO, 'thresholdRatio')
    const tgtRatio = nonNegFinite(options.targetRatio ?? DEFAULT_COMPACTION_TARGET_RATIO, 'targetRatio')
    this.thresholdTokens = Math.max(1, options.thresholdTokens === undefined ? Math.floor(this.maxContextTokens * thrRatio) : positiveInt(options.thresholdTokens, 'thresholdTokens'))
    const cfgTarget = options.targetTokens === undefined ? Math.floor(this.maxContextTokens * tgtRatio) : positiveInt(options.targetTokens, 'targetTokens')
    this.targetTokens = Math.max(1, Math.min(cfgTarget, this.thresholdTokens))
    this.tailRatio = clamp(nonNegFinite(options.tailRatio ?? DEFAULT_COMPACTION_TAIL_RATIO, 'tailRatio'), 0.05, 0.9)
    if (options.summaryAgent !== undefined && typeof options.summaryAgent !== 'function') throw new TypeError('summaryAgent must be a function')
    if (options.modelPort !== undefined && typeof options.modelPort !== 'function') throw new TypeError('modelPort must be a function')
    this.summaryAgent = options.summaryAgent ?? (options.modelPort === undefined ? undefined : compactionSummaryAgentFromModelPort(this.model, options.modelPort, {
      ...(options.summaryMaxTokens === undefined ? {} : { maxTokens: options.summaryMaxTokens }),
      ...(options.summaryTemperature === undefined ? {} : { temperature: options.summaryTemperature }),
    }))
    // Explicit flag first; the arity check is only a fallback for agents written before the flag existed.
    this.refreshesPriorSummary = options.refreshesPriorSummary
      ?? (options.summaryAgent === undefined ? options.modelPort !== undefined : options.summaryAgent.length >= 2)
    this.tokenCounter = options.tokenCounter ?? pooledTokenCounter(this.model)
  }

  countTokens(messages: readonly ContextMessage[]): number { return this.tokenCounter.countTokens(messages) }

  shouldCompact(messages: readonly ContextMessage[], options: CompactionDecisionOptions = {}): boolean {
    return options.force ? true : this.countTokens(options.appendedMessages?.length ? [...messages, ...options.appendedMessages] : messages) >= this.thresholdTokens
  }

  compactBeforeAppend(messages: readonly ContextMessage[], appended: readonly ContextMessage[]): CompactionProvision {
    const tokensBefore = this.countTokens([...messages, ...appended])
    if (tokensBefore < this.thresholdTokens) return unchanged(messages, tokensBefore, 'below_threshold')
    const p = this.compact(messages, { force: true })
    if (!p.compacted) return { ...unchanged(messages, tokensBefore, p.reason), error: p.error }
    return { ...p, tokensBefore, tokensAfter: this.countTokens([...p.messages, ...appended]) }
  }

  compact(messages: readonly ContextMessage[], options: CompactOptions = {}): CompactionProvision {
    const p = this.summarizeOrPrune(messages, options)
    if (p.error || (p.compacted ? p.tokensAfter : p.tokensBefore) <= this.maxContextTokens) return p
    const shed = shedToolResults(p.compacted ? p.messages : [...messages], {
      budgetTokens: this.targetTokens, keepRecent: SHED_KEEP_RECENT, count: c => this.countTokens(c),
    })
    if (!shed.shedCount) return p
    const tokensAfter = this.countTokens(shed.messages)
    if (tokensAfter >= p.tokensBefore) return p
    return {
      compacted: true, messages: shed.messages, tokensBefore: p.tokensBefore, tokensAfter,
      summarizedCount: p.compacted ? p.summarizedCount : 0, keptCount: p.keptCount,
      reason: p.compacted ? p.reason : 'pruned', error: '',
    }
  }

  private summarizeOrPrune(messages: readonly ContextMessage[], options: CompactOptions): CompactionProvision {
    const original = [...messages]
    const tokensBefore = this.countTokens(original)
    if (!options.force && tokensBefore < this.thresholdTokens) return unchanged(original, tokensBefore, 'below_threshold')
    if (this.summaryAgent === undefined) return unchanged(original, tokensBefore, 'no_summary_agent')
    const conv = original.filter(m => m.role !== 'system')
    const protectedTail = this.protectedTailCount(conv, tokensBefore)
    if (conv.length < 2 || protectedTail >= conv.length) return unchanged(original, tokensBefore, 'nothing_to_compact')
    // The live tail stays structurally verbatim; only results larger than the whole tail budget are
    // reduced to failure-salient previews, so an oversized newest round can still be compacted.
    const tailBudget = Math.max(1, Math.floor(this.targetTokens * this.tailRatio))
    const alias = new Map<ContextMessage, ContextMessage>()
    const convIn = conv.map((m, i) => {
      if (i < conv.length - protectedTail || m.role !== 'tool' || this.countTokens([m]) <= tailBudget) return m
      const p = pruneToolResult(m.content)
      if (!p.pruned) return m
      const r = { ...m, content: p.content }
      alias.set(m, r)
      return r
    })

    let summaryCalled = false; let summaryFailure: unknown; let summaryWasEmpty = false
    const summaryAgent = this.summaryAgent
    // Refreshing agents fold the previous summary into one summary; others keep the append path.
    const refreshes = this.refreshesPriorSummary
    const summarizer: Summarizer = (compactable, _budget, carried) => {
      summaryCalled = true
      try {
        const prev = options.previousSummary ?? carried
        const raw = prev === undefined ? summaryAgent(compactable) : summaryAgent(compactable, prev)
        if (typeof raw !== 'string') throw new TypeError('summaryAgent must return a string')
        const trimmed = stripCompactionAnalysis(raw)
        if (!trimmed) { summaryWasEmpty = true; return '' }
        return trimmed
      } catch (error) { summaryFailure = error; return '' }
    }
    const compressed = new ContextCompressor({
      contextWindow: this.maxContextTokens, forceSummarize: options.force === true, model: this.model,
      ...(options.previousSummary === undefined ? {} : { priorSummary: options.previousSummary }),
      pinUserRequests: true, protectFirst: 0, protectLast: protectedTail, refreshPriorSummary: refreshes,
      summarizer, summaryMaxTokens: this.targetTokens, summaryMinTokens: 1,
      threshold: clamp(this.thresholdTokens / this.maxContextTokens, Number.EPSILON, 1), tokenCounter: this.tokenCounter,
    }).compress(convIn)

    if (summaryFailure !== undefined) return { ...unchanged(original, tokensBefore, 'summary_agent_failed'), error: summaryFailure instanceof Error ? summaryFailure.message : String(summaryFailure) }
    if (summaryWasEmpty) return unchanged(original, tokensBefore, 'empty_summary')
    if (!compressed.compressed) return unchanged(original, tokensBefore, 'nothing_to_compact')

    const output = repairToolMessageSequence(mergeSystemMessages(original, compressed.messages, alias))
    const tokensAfter = this.countTokens(output)
    if (tokensAfter >= tokensBefore) return { ...unchanged(original, tokensBefore, 'summary_did_not_shrink'), tokensAfter }
    return {
      compacted: true, messages: output, tokensBefore, tokensAfter,
      summarizedCount: compressed.compressedCount, keptCount: protectedTail, reason: summaryCalled ? 'compacted' : 'pruned', error: '',
    }
  }

  /** Token-budgeted live tail that always contains the newest tool-call group whole (assistant call plus its results). */
  private protectedTailCount(messages: readonly ContextMessage[], totalTokens: number): number {
    if (!messages.length) return 0
    const tailBudget = Math.max(1, Math.floor(this.targetTokens * this.tailRatio))
    let start = messages.length; let tailTokens = 0
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      const m = messages[i]
      if (!m) continue
      const t = Math.max(1, this.countTokens([m]))
      if (start !== messages.length && tailTokens + t > tailBudget) break
      start = i; tailTokens += t
    }
    if (start === messages.length) start = messages.length - 1
    // Never split a call from its results. A trailing (in-progress) group is kept whole even past the
    // budget. A completed, oversized group that fits the window may fall into the summary, but the
    // user messages after it stay verbatim. Past the window the group stays whole and compact() sheds it.
    if (messages[start]?.role === 'tool') {
      let groupStart = start; let extra = 0
      while (groupStart > 0 && messages[groupStart]?.role === 'tool') {
        groupStart -= 1
        extra += Math.max(1, this.countTokens([messages[groupStart]!]))
        if (messages[groupStart]?.role === 'assistant') break
      }
      const userAfter = messages.slice(start).some(m => m.role === 'user')
      const summarizable = tailTokens + extra > tailBudget && totalTokens >= this.thresholdTokens && totalTokens <= this.maxContextTokens
      if (summarizable && userAfter) {
        while (start < messages.length - 1 && messages[start]?.role === 'tool') start += 1
      } else start = groupStart
    }
    return messages.length - start
  }
}

export function messageContentToText(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) return content.map(i => (isRecord(i) ? (typeof i.text === 'string' ? i.text : stableJson(i)) : String(i))).join('\n')
  return isRecord(content) ? stableJson(content) : content == null ? '' : String(content)
}

export const renderMessagesForSummary = (messages: readonly ContextMessage[]): string =>
  renderTrajectory(messages, { maxArgumentChars: SUMMARY_MAX_ARGUMENT_CHARS, maxObservationChars: SUMMARY_MAX_OBSERVATION_CHARS, maxErrorChars: SUMMARY_MAX_ERROR_CHARS })

const PROMPT_HEAD = [
  'You are the context-compaction engine for a long-running coding session. Rewrite the slice of\ntranscript below into a concise working record for the next turn. Preserve the information\nneeded to continue accurately without rereading the original transcript.',
  'WHERE YOUR OUTPUT LANDS\nThe summary replaces the slice below. The harness separately pins the session\'s first user request\nand its latest user request verbatim next to your summary, and keeps a preserved live tail of the most\nrecent messages, which the agent still reads verbatim. Cover the slice below and nothing else: do not\nrestate the system prompt, and do not re-describe the recent turns that follow you. Record which user\nrequests are done and which are still open; you need not copy the pinned requests out in full.',
  'Write only the final summary. Do not emit a scratchpad, analysis block, or preamble.\nSpend the available output budget on the durable record of the task and its evidence.',
  'WRITE THE SUMMARY, USING EXACTLY THESE SECTIONS',
  '## User requests\nPreserve unresolved user requests, corrections and standing constraints. Quote their operative\nwording. Group completed requests and repeated continuation prompts instead of repeating each\nhistorical turn. Distinguish completed, deferred and refused work; do not imply completion.',
  '## Current task\nThe instruction being worked on where the slice ends, quoted VERBATIM, then how far it got.\nDo not paraphrase the instruction itself.',
  '## Files touched\nOne bullet per file: absolute path, what was done to it (read, created, edited, deleted), and its\nstate now — saved, half-edited, reverted, or only inspected. Reproduce paths exactly.',
  '## Decisions\nEach decision with the reason behind it, so it is not reopened and re-argued.',
  '## Errors and fixes\nEach failure — error text, failing test, wrong output — its cause, and whether the fix landed.',
  '## Open questions\nUnresolved questions, unverified assumptions, and anything waiting on the user.',
  '## Next step\nThe single concrete action to take next. If the slice ends mid-edit, name the file and the change.',
  'RULES',
].join('\n\n')

const PROMPT_RULES = '- Reproduce identifiers exactly: paths, function names, commands, flags, versions, error strings.\n- Record outcomes, not narration. Drop chatter, restated plans, and duplicated text.\n- Never invent progress the slice does not show; write "unknown" rather than guessing.\n- Keep every section header, and write "none" under a section the slice leaves empty.'

export function buildCompactionPromptFromText(options: CompactionPromptOptions): string {
  const lenInst = COMPACTION_LENGTH_INSTRUCTIONS[options.targetLength as CompactionTargetLength] ?? COMPACTION_LENGTH_INSTRUCTIONS.concise
  const topics = (options.preserveTopics ?? []).filter(t => typeof t === 'string' && t.trim())
  const prior = options.previousSummary?.trim()
  return [
    PROMPT_HEAD, `- ${lenInst}`, PROMPT_RULES,
    ...(topics.length ? [`- Ensure these topics are covered: ${topics.join(', ')}`] : []), '',
    ...(prior ? ['EXISTING SUMMARY TO REFRESH (fold it into the sections above; do not append to it):', prior, ''] : []),
    'CONTEXT TO SUMMARIZE:', options.context, '', 'Begin with ## User requests.',
  ].join('\n')
}

export const buildCompactionPrompt = (messages: readonly ContextMessage[], previousSummary?: string): string =>
  buildCompactionPromptFromText({ context: renderMessagesForSummary(messages), ...(previousSummary === undefined ? {} : { previousSummary }) })

export function stripCompactionAnalysis(summary: string): string {
  if (typeof summary !== 'string') return ''
  let text = summary
  for (;;) {
    const open = text.indexOf(COMPACTION_ANALYSIS_OPEN_TAG)
    if (open < 0) break
    const close = text.indexOf(COMPACTION_ANALYSIS_CLOSE_TAG, open + COMPACTION_ANALYSIS_OPEN_TAG.length)
    if (close < 0) { text = text.slice(0, open); break }
    text = text.slice(0, open) + text.slice(close + COMPACTION_ANALYSIS_CLOSE_TAG.length)
  }
  return text.trim()
}

function mergeSystemMessages(
  original: readonly ContextMessage[], compacted: readonly ContextMessage[], alias: ReadonlyMap<ContextMessage, ContextMessage> = new Map(),
): ContextMessage[] {
  const out = [...compacted]
  const survived = new Set(compacted)
  let lead = 0; let seenConv = false
  for (let i = 0; i < original.length; i += 1) {
    const m = original[i]
    if (!m) continue
    if (m.role !== 'system') { seenConv = true; continue }
    if (!seenConv) { out.splice(lead++, 0, m); continue }
    let ins = out.length
    for (let j = i + 1; j < original.length; j += 1) {
      const o = original[j]; const c = o === undefined ? undefined : alias.get(o) ?? o
      if (c && c.role !== 'system' && survived.has(c)) { const idx = out.indexOf(c); if (idx >= 0) { ins = idx; break } }
    }
    out.splice(ins, 0, m)
  }
  return out
}

const unchanged = (messages: readonly ContextMessage[], tokens: number, reason: string): CompactionProvision =>
  ({ compacted: false, messages: [...messages], tokensBefore: tokens, tokensAfter: tokens, summarizedCount: 0, keptCount: 0, reason, error: '' })
