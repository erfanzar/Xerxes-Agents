// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  DEFAULT_SWE_WORKING_SET_BUDGET_CHARS, extractSweWorkingSet,
  hasSweWorkingSetEntries, renderSweWorkingSet, stripSweWorkingSet,
} from './sweWorkingSet.js'
import { pooledTokenCounter, type SmartTokenCounter } from './tokenCounter.js'
import { repairToolMessageSequence } from './toolPairRepair.js'
import { pruneToolMessages } from './toolResultPruner.js'

export const COMPACTION_REFERENCE_PREFIX = '[CONTEXT COMPACTION — REFERENCE ONLY]'
export const COMPACTION_SUMMARY_MARKER = 'xerxes_compaction_summary'
export const COMPACTION_ARCHIVE_NOTE =
  'Earlier turns are archived verbatim. If an exact value, path, error or decision is missing here, recover it with session_search.'

export type ContextMessage = Record<string, unknown>
export type Summarizer = (messages: readonly ContextMessage[], budgetTokens: number) => string

export interface CompressionResult {
  readonly compressed: boolean; readonly compressedCount: number; readonly messages: ContextMessage[]
  readonly metadata: Readonly<Record<string, unknown>>; readonly protectedFirst: number; readonly protectedLast: number
  readonly prunedToolResults: number; readonly summaryTokens: number; readonly tokensAfter: number; readonly tokensBefore: number
}
export interface ContextCompressorOptions {
  readonly contextWindow?: number; readonly forceSummarize?: boolean; readonly model?: string
  readonly priorSummary?: string; readonly protectFirst?: number; readonly protectLast?: number
  readonly summarizer?: Summarizer; readonly summaryBudgetRatio?: number; readonly summaryMaxTokens?: number
  readonly summaryMinTokens?: number; readonly threshold?: number; readonly tokenCounter?: SmartTokenCounter
  readonly workingSetBudgetChars?: number
}

/** Pre-prunes tool data then safely folds the unprotected middle into a reference-only summary. */
export class ContextCompressor {
  readonly contextWindow: number | undefined; readonly forceSummarize: boolean
  readonly protectFirst: number; readonly protectLast: number
  readonly summaryBudgetRatio: number; readonly summaryMaxTokens: number; readonly summaryMinTokens: number
  readonly threshold: number
  private readonly priorSummary: string | undefined; private readonly summarizer: Summarizer | undefined
  private readonly tokenCounter: SmartTokenCounter; private readonly workingSetBudgetChars: number

  constructor(options: ContextCompressorOptions = {}) {
    this.threshold = options.threshold ?? 0.75
    if (this.threshold <= 0 || this.threshold > 1) throw new Error('threshold must be in (0.0, 1.0]')
    this.contextWindow = options.contextWindow
    if (this.contextWindow !== undefined && (!Number.isSafeInteger(this.contextWindow) || this.contextWindow <= 0)) {
      throw new Error('contextWindow must be a positive safe integer when supplied')
    }
    this.protectFirst = options.protectFirst ?? 3
    this.protectLast = options.protectLast ?? 6
    if (this.protectFirst < 0 || this.protectLast < 0) throw new Error('protectFirst and protectLast must be >= 0')
    this.summaryMinTokens = options.summaryMinTokens ?? 2_000
    this.summaryMaxTokens = options.summaryMaxTokens ?? 12_000
    this.summaryBudgetRatio = options.summaryBudgetRatio ?? 0.2
    this.forceSummarize = options.forceSummarize ?? false
    this.priorSummary = options.priorSummary
    this.summarizer = options.summarizer
    this.tokenCounter = options.tokenCounter ?? pooledTokenCounter(options.model ?? 'gpt-4')
    this.workingSetBudgetChars = options.workingSetBudgetChars ?? DEFAULT_SWE_WORKING_SET_BUDGET_CHARS
  }

  compress(messages: readonly ContextMessage[]): CompressionResult {
    const tokensBefore = this.tokenCounter.countTokens(messages)
    if (!messages.length) return mkRes([], false, tokensBefore, tokensBefore, 0, 0, 0, 0, 0, {})
    const pruned = pruneToolMessages(messages, { protectLast: this.protectLast })
    const afterPrune = this.tokenCounter.countTokens(pruned.messages)
    const thresholdTokens = this.thresholdTokens()
    if ((thresholdTokens === undefined || afterPrune < thresholdTokens) && !this.forceSummarize) {
      if (!pruned.prunedCount) return mkRes([...pruned.messages], false, afterPrune, afterPrune, 0, 0, 0, 0, 0, {})
      return mkRes(pruned.messages, true, tokensBefore, afterPrune, Math.min(this.protectFirst, pruned.messages.length), Math.min(this.protectLast, pruned.messages.length), 0, pruned.prunedCount, 0, { strategy: 'prune-only' })
    }

    const n = pruned.messages.length
    const headCount = Math.min(this.protectFirst, n)
    const tailCount = Math.min(this.protectLast, Math.max(0, n - headCount))
    const midEnd = tailCount ? n - tailCount : n
    let head = pruned.messages.slice(0, headCount)
    const tail = tailCount ? pruned.messages.slice(n - tailCount) : []
    let middle = pruned.messages.slice(headCount, midEnd)
    let rawMiddle = messages.slice(headCount, midEnd)
    let callCtxEnd = headCount
    const bail = (strategy: string, pFirst: number) => mkRes(pruned.messages, pruned.prunedCount > 0, tokensBefore, afterPrune, pFirst, tailCount, 0, pruned.prunedCount, 0, { strategy })
    if (!middle.length) return bail('no-middle', headCount)
    if (!this.summarizer) return bail('no-summary-agent', headCount)

    let prior: string | undefined; let priorFromHead = false
    const headPrior = priorText(head.at(-1)); const midPrior = priorText(middle[0])
    if (headPrior !== undefined) { prior = headPrior; head = head.slice(0, -1); priorFromHead = true; callCtxEnd = Math.max(0, headCount - 1) }
    else if (midPrior !== undefined) { prior = midPrior; middle = middle.slice(1); rawMiddle = rawMiddle.slice(1) }
    const protectedFirst = head.length + (priorFromHead ? 1 : 0)
    if (!middle.length) return bail('no-middle', protectedFirst)

    const priorWs = prior ?? this.priorSummary
    const ledger = extractSweWorkingSet(rawMiddle, { ...(priorWs === undefined ? {} : { priorSummary: priorWs }), callContextMessages: messages.slice(0, callCtxEnd) })
    const budget = Math.min(this.summaryMaxTokens, Math.max(this.summaryMinTokens, Math.floor(this.tokenCounter.countTokens(middle) * this.summaryBudgetRatio)))
    const cap = Math.min(this.summaryMaxTokens, Math.max(budget, 320))
    let wsBudget = hasSweWorkingSetEntries(ledger) && this.workingSetBudgetChars > 0 ? Math.min(this.workingSetBudgetChars, Math.max(180, Math.floor(cap * 0.48) * 4)) : 0
    let wsBlock = wsBudget > 0 ? renderSweWorkingSet(ledger, wsBudget) : ''
    const rawSummary = this.summarizer(middle, Math.max(1, budget - (wsBlock ? this.tokenCounter.countTokens(wsBlock) : 0)))

    const proseWrapped = wrapSummary(prior, rawSummary, '')
    let wrapped = wsBlock ? wrapSummary(prior, rawSummary, wsBlock) : proseWrapped
    if (wsBlock) {
      if (this.tokenCounter.countTokens(proseWrapped) < cap) {
        while (wsBlock && this.tokenCounter.countTokens(wrapped) > cap) {
          wsBudget = Math.floor(wsBudget * 0.7)
          if (wsBudget < 96) { wsBlock = ''; wrapped = proseWrapped; break }
          wsBlock = renderSweWorkingSet(ledger, wsBudget)
          wrapped = wsBlock ? wrapSummary(prior, rawSummary, wsBlock) : proseWrapped
        }
      } else { wsBlock = ''; wrapped = proseWrapped }
    }

    const buildOut = (content: string) => repairToolMessageSequence([...head, { role: 'user', content, [COMPACTION_SUMMARY_MARKER]: true }, ...tail])
    let output = buildOut(wrapped)
    let tokensAfter = this.tokenCounter.countTokens(output)
    if (wsBlock && tokensAfter >= tokensBefore) {
      const proseOut = buildOut(proseWrapped); const proseAfter = this.tokenCounter.countTokens(proseOut)
      if (proseAfter < tokensBefore) {
        let shrink = Math.min(wsBudget, Math.max(96, (tokensBefore - proseAfter - 1) * 4)); let fitted = false
        for (let step = 0; step < 4 && shrink >= 96; step += 1) {
          const block = renderSweWorkingSet(ledger, shrink)
          if (!block) break
          const cw = wrapSummary(prior, rawSummary, block); const co = buildOut(cw); const ct = this.tokenCounter.countTokens(co)
          if (ct < tokensBefore) { wrapped = cw; output = co; tokensAfter = ct; fitted = true; break }
          shrink = Math.floor(shrink * 0.65)
        }
        if (!fitted) { wrapped = proseWrapped; output = proseOut; tokensAfter = proseAfter }
      }
    }

    return mkRes(output, true, tokensBefore, tokensAfter, protectedFirst, tailCount, middle.length, pruned.prunedCount, this.tokenCounter.countTokens(wrapped), { strategy: prior ? 'iterative' : 'first-pass' })
  }

  shouldCompact(messages: readonly ContextMessage[]): boolean {
    const threshold = this.thresholdTokens()
    return threshold !== undefined && this.tokenCounter.countTokens(messages) >= threshold
  }

  thresholdTokens(): number | undefined {
    return this.contextWindow === undefined ? undefined : Math.floor(this.contextWindow * this.threshold)
  }
}

export function naiveSummarizer(messages: readonly ContextMessage[], _budgetTokens: number): string {
  return messages.flatMap(m => {
    const first = contentText(m.content).trim().split(/\r?\n/, 1)[0] ?? ''
    return first ? [`- ${typeof m.role === 'string' ? m.role : '?'}: ${first.slice(0, 200)}${first.length > 200 ? '…' : ''}`] : []
  }).join('\n')
}

const contentText = (v: unknown): string => typeof v === 'string' ? v : Array.isArray(v) ? v.map(contentText).join(' ') : v == null ? '' : JSON.stringify(v)

export function isCompactionSummaryMessage(message: ContextMessage | undefined): boolean {
  if (!message) return false
  if (message[COMPACTION_SUMMARY_MARKER] === true) return true
  return message.role === 'user' && typeof message.content === 'string' && message.content.startsWith(COMPACTION_REFERENCE_PREFIX)
}

const priorText = (m: ContextMessage | undefined): string | undefined =>
  isCompactionSummaryMessage(m) && typeof m?.content === 'string' ? m.content : undefined

const mkRes = (
  messages: ContextMessage[], compressed: boolean, tokensBefore: number, tokensAfter: number,
  protectedFirst: number, protectedLast: number, compressedCount: number,
  prunedToolResults: number, summaryTokens: number, metadata: Readonly<Record<string, unknown>>,
): CompressionResult => ({ messages, compressed, tokensBefore, tokensAfter, protectedFirst, protectedLast, compressedCount, prunedToolResults, summaryTokens, metadata })

function stripHeaders(text: string): string {
  let rest = text.trimStart()
  for (;;) {
    if (rest.startsWith(COMPACTION_REFERENCE_PREFIX)) rest = rest.slice(COMPACTION_REFERENCE_PREFIX.length).trimStart()
    else if (rest.startsWith(COMPACTION_ARCHIVE_NOTE)) rest = rest.slice(COMPACTION_ARCHIVE_NOTE.length).trimStart()
    else return stripSweWorkingSet(rest)
  }
}

function wrapSummary(prior: string | undefined, summary: string, wsBlock: string): string {
  const p = prior === undefined ? '' : stripHeaders(prior)
  const s = stripHeaders(summary)
  const prose = p && s ? `${p}\n\n---\n\n${s}` : p || s
  return `${COMPACTION_REFERENCE_PREFIX}\n\n${prose && wsBlock ? `${prose}\n\n${wsBlock}` : prose || wsBlock}`
}
