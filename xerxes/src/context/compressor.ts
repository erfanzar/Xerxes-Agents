// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import {
  DEFAULT_SWE_WORKING_SET_BUDGET_CHARS, extractSweWorkingSet,
  hasSweWorkingSetEntries, renderSweWorkingSet, stripSweWorkingSet, type SweWorkingSetLedger,
} from './sweWorkingSet.js'
import { stripTurnContext } from './assembly.js'
import { safeSlicePrefix } from './failureSalientPreview.js'
import { pooledTokenCounter, type SmartTokenCounter } from './tokenCounter.js'
import { repairToolMessageSequence } from './toolPairRepair.js'
import { pruneToolMessages } from './toolResultPruner.js'

export const COMPACTION_REFERENCE_PREFIX = '[CONTEXT COMPACTION — REFERENCE ONLY]'
export const COMPACTION_SUMMARY_MARKER = 'xerxes_compaction_summary'
export const COMPACTION_ARCHIVE_NOTE =
  'Earlier turns are archived verbatim. If an exact value, path, error or decision is missing here, recover it with session_search.'
export const PINNED_REQUESTS_OPEN_TAG = '<pinned-user-requests>'
export const PINNED_REQUESTS_CLOSE_TAG = '</pinned-user-requests>'
export const PINNED_REQUEST_MAX_CHARS = 8_000
/** Pins are clipped to this size before being dropped when full pins would stop the summary from shrinking. */
export const PINNED_REQUEST_FALLBACK_CHARS = 600
/** Smallest working-set rendering kept while the summary still shrinks the conversation. */
export const MIN_WORKING_SET_CHARS = 600
const WORKING_SET_OMITTED_PREFIX = '[working set omitted to fit the summary budget:'

export type ContextMessage = Record<string, unknown>
/** `priorSummary` is the prose of the summary being replaced; a refreshing summarizer folds it in. */
export type Summarizer = (messages: readonly ContextMessage[], budgetTokens: number, priorSummary?: string) => string
export interface PinnedUserRequests { readonly first?: string; readonly latest?: string }

export interface CompressionResult {
  readonly compressed: boolean; readonly compressedCount: number; readonly messages: ContextMessage[]
  readonly metadata: Readonly<Record<string, unknown>>; readonly protectedFirst: number; readonly protectedLast: number
  readonly prunedToolResults: number; readonly summaryTokens: number; readonly tokensAfter: number; readonly tokensBefore: number
}
export interface ContextCompressorOptions {
  readonly contextWindow?: number; readonly forceSummarize?: boolean; readonly model?: string
  /** Copy the session's first and most recent user requests verbatim into the summary, built in code. */
  readonly pinUserRequests?: boolean
  readonly priorSummary?: string; readonly protectFirst?: number; readonly protectLast?: number
  /** The summarizer receives the prior summary and returns one refreshed summary, so prior prose is not appended. */
  readonly refreshPriorSummary?: boolean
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
  private readonly pinUserRequests: boolean; private readonly refreshPriorSummary: boolean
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
    this.pinUserRequests = options.pinUserRequests ?? false
    this.refreshPriorSummary = options.refreshPriorSummary ?? false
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
    const hasWs = hasSweWorkingSetEntries(ledger) && this.workingSetBudgetChars > 0
    // Floor: at most half the summary cap (≈4 chars/token), so a tight summaryMaxTokens is still honoured.
    const wsFloor = Math.min(this.workingSetBudgetChars, MIN_WORKING_SET_CHARS, Math.max(96, cap * 2))
    let wsBudget = hasWs ? Math.min(this.workingSetBudgetChars, Math.max(wsFloor, Math.floor(cap * 0.48) * 4)) : 0
    let wsBlock = wsBudget > 0 ? renderSweWorkingSet(ledger, wsBudget) : ''
    const omittedNote = hasWs ? workingSetOmittedNote(ledger) : ''
    // Each pin is bounded by the summary cap (≈2 chars per cap token), so pins never dominate a small summary.
    const pinMax = Math.min(PINNED_REQUEST_MAX_CHARS, Math.max(PINNED_REQUEST_FALLBACK_CHARS, cap * 2))
    const pins: PinnedUserRequests = this.pinUserRequests
      ? clipPins(selectPinnedRequests(head, middle, tail, priorWs === undefined ? undefined : parsePinnedRequests(priorWs)), pinMax)
      : {}
    let pinnedBlock = renderPinnedRequests(pins)
    const priorProse = priorWs === undefined ? undefined : stripHeaders(priorWs) || undefined
    const fixedTokens = (wsBlock ? this.tokenCounter.countTokens(wsBlock) : 0) + (pinnedBlock ? this.tokenCounter.countTokens(pinnedBlock) : 0)
    const rawSummary = this.summarizer(middle, Math.max(1, budget - fixedTokens), priorProse)

    const wrap = (ws: string) => wrapSummary(this.refreshPriorSummary ? undefined : prior, rawSummary, ws, pinnedBlock)
    let wsOmitted = hasWs && !wsBlock
    let wrapped = wrap(wsBlock || omittedNote)
    // The working set shrinks toward a floor but is never silently dropped for the prose budget.
    while (wsBlock && wsBudget > wsFloor && this.tokenCounter.countTokens(wrapped) > cap) {
      wsBudget = Math.max(wsFloor, Math.floor(wsBudget * 0.7))
      wsBlock = renderSweWorkingSet(ledger, wsBudget)
      wsOmitted = !wsBlock
      wrapped = wrap(wsBlock || omittedNote)
    }

    const buildOut = (content: string) => repairToolMessageSequence([...head, { role: 'user', content, [COMPACTION_SUMMARY_MARKER]: true }, ...tail])
    let output = buildOut(wrapped)
    let tokensAfter = this.tokenCounter.countTokens(output)
    // Verbatim pins must not make compaction a no-op on small slices: clip them, then drop them (recorded in metadata).
    let pinsReduced = false
    for (const limit of [PINNED_REQUEST_FALLBACK_CHARS, 0]) {
      if (!pinnedBlock || tokensAfter < tokensBefore) break
      pinnedBlock = limit ? renderPinnedRequests(clipPins(pins, limit)) : ''
      wrapped = wrap(wsBlock || omittedNote); output = buildOut(wrapped); tokensAfter = this.tokenCounter.countTokens(output); pinsReduced = true
    }
    if (wsBlock && tokensAfter >= tokensBefore) {
      // Below the floor only when the floor alone would stop compaction from shrinking anything.
      const noteWrapped = wrap(omittedNote); const noteOut = buildOut(noteWrapped); const noteAfter = this.tokenCounter.countTokens(noteOut)
      if (noteAfter < tokensBefore) {
        let shrink = Math.min(wsBudget, Math.max(96, (tokensBefore - noteAfter - 1) * 4)); let fitted = false
        for (let step = 0; step < 4 && shrink >= 96; step += 1) {
          const block = renderSweWorkingSet(ledger, shrink)
          if (!block) break
          const cw = wrap(block); const co = buildOut(cw); const ct = this.tokenCounter.countTokens(co)
          if (ct < tokensBefore) { wrapped = cw; output = co; tokensAfter = ct; fitted = true; break }
          shrink = Math.floor(shrink * 0.65)
        }
        if (!fitted) { wrapped = noteWrapped; output = noteOut; tokensAfter = noteAfter; wsOmitted = true }
      }
    }

    return mkRes(output, true, tokensBefore, tokensAfter, protectedFirst, tailCount, middle.length, pruned.prunedCount, this.tokenCounter.countTokens(wrapped), {
      strategy: prior ? 'iterative' : 'first-pass', ...(wsOmitted ? { workingSetOmitted: true } : {}),
      ...(pinsReduced ? { pinnedRequestsReduced: true } : {}),
    })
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
    else if (rest.startsWith(PINNED_REQUESTS_OPEN_TAG)) rest = splitPinnedBlock(rest).rest.trimStart()
    else return stripSweWorkingSet(rest).split('\n').filter(l => !l.startsWith(WORKING_SET_OMITTED_PREFIX)).join('\n').trim()
  }
}

function wrapSummary(prior: string | undefined, summary: string, wsBlock: string, pinnedBlock = ''): string {
  const p = prior === undefined ? '' : stripHeaders(prior)
  const s = stripHeaders(summary)
  const prose = p && s ? `${p}\n\n---\n\n${s}` : p || s
  return `${COMPACTION_REFERENCE_PREFIX}\n\n${[pinnedBlock, prose, wsBlock].filter(Boolean).join('\n\n')}`
}

function workingSetOmittedNote(ledger: SweWorkingSetLedger): string {
  const f = ledger.files.length; const v = ledger.verifications.length
  return `${WORKING_SET_OMITTED_PREFIX} ${f} file${f === 1 ? '' : 's'} and ${v} check${v === 1 ? '' : 's'} were tracked; recover exact paths and results with session_search]`
}

// ---- Pinned user requests: copied verbatim by code, never written by the summarizer. ----

const PIN_HEADER = 'Copied verbatim by the harness (not summarized). The first request opened this session; the latest is the most recent user request and may already be done, so check the summary for its status.'
const PIN_ITEM_RE = /<user-request kind="(first|latest)" chars="(\d+)">\n/uy
const PIN_ITEM_CLOSE = '\n</user-request>'
const CONTINUATION_RE = /^(?:continue|go on|go ahead|proceed|keep going|resume|carry on|next|ok(?:ay)?|yes|y|sure|do it|please continue)[.!]*$/iu
const HARNESS_USER_PREFIXES = ['[untrusted-', '[sub-agent events]', '<swe-working-set>', '<system-reminder>'] as const

/** Text of a genuine user request, or undefined for summaries, tool results and harness-injected user messages. */
export function userRequestText(m: ContextMessage | undefined): string | undefined {
  if (!m || m.role !== 'user' || isCompactionSummaryMessage(m) || m.origin === 'harness') return undefined
  const c = m.content
  const raw = typeof c === 'string' ? c : Array.isArray(c)
    ? c.flatMap(p => typeof p === 'string' ? [p] : p !== null && typeof p === 'object' && (p as Record<string, unknown>).type !== 'tool_result'
      && typeof (p as Record<string, unknown>).text === 'string' ? [(p as Record<string, unknown>).text as string] : []).join('\n')
    : ''
  const text = raw.trim()
  if (!text || isHarnessText(text) || HARNESS_USER_PREFIXES.some(p => text.startsWith(p))) return undefined
  return text
}

/** Loop and runner nudges are user-role messages written by the harness; they are never user requests. */
const isHarnessText = (text: string): boolean => text.startsWith('[harness]')

const isSubstantive = (t: string | undefined): t is string => t !== undefined && !(t.length <= 40 && CONTINUATION_RE.test(t))

function clipPinned(original: string, max = PINNED_REQUEST_MAX_CHARS): string {
  if (original.length <= max) return original
  // Context the harness put in front goes first, so it never uses up the room for the user's own words.
  const text = stripTurnContext(original).trim() || original
  if (text.length <= max) return text
  const kept = safeSlicePrefix(text, max)
  return `${kept}\n[pinned request clipped: showing ${kept.length} of ${text.length} chars; the full text is in the archived transcript (session_search)]`
}

const clipPins = (p: PinnedUserRequests, max: number): PinnedUserRequests => ({
  ...(p.first === undefined ? {} : { first: clipPinned(p.first, max) }),
  ...(p.latest === undefined ? {} : { latest: clipPinned(p.latest, max) }),
})

function selectPinnedRequests(
  head: readonly ContextMessage[], middle: readonly ContextMessage[], tail: readonly ContextMessage[], prior: PinnedUserRequests | undefined,
): PinnedUserRequests {
  const midTexts = middle.map(userRequestText).filter((t): t is string => t !== undefined)
  // Summaries written before harness nudges were filtered may carry one as a pin: drop it, never carry it forward.
  if (prior !== undefined) {
    prior = {
      ...(prior.first === undefined || isHarnessText(prior.first) ? {} : { first: prior.first }),
      ...(prior.latest === undefined || isHarnessText(prior.latest) ? {} : { latest: prior.latest }),
    }
  }
  // The first request is pinned only when the opening is not kept verbatim; after an earlier compaction
  // only the earlier pin is the session's real first request.
  const first = head.some(m => userRequestText(m) !== undefined) ? undefined : prior !== undefined ? prior.first : midTexts[0]
  const tailHasRequest = tail.some(m => isSubstantive(userRequestText(m)))
  const latest = tailHasRequest ? undefined
    : midTexts.filter(isSubstantive).at(-1) ?? prior?.latest ?? midTexts.at(-1)
  return {
    ...(first === undefined ? {} : { first: clipPinned(first) }),
    ...(latest === undefined || latest === first ? {} : { latest: clipPinned(latest) }),
  }
}

function renderPinnedRequests(p: PinnedUserRequests): string {
  const items = (['first', 'latest'] as const).flatMap(kind => {
    const text = p[kind]
    return text === undefined ? [] : [`<user-request kind="${kind}" chars="${text.length}">\n${text}${PIN_ITEM_CLOSE}`]
  })
  return items.length ? [PINNED_REQUESTS_OPEN_TAG, PIN_HEADER, ...items, PINNED_REQUESTS_CLOSE_TAG].join('\n') : ''
}

/** Splits a leading pinned block (length-delimited, so request text cannot forge the closing tags). */
function splitPinnedBlock(text: string): { readonly pinned: PinnedUserRequests; readonly rest: string } {
  if (!text.startsWith(PINNED_REQUESTS_OPEN_TAG)) return { pinned: {}, rest: text }
  const pinned: { first?: string; latest?: string } = {}
  let i = PINNED_REQUESTS_OPEN_TAG.length
  for (;;) {
    const close = text.indexOf(PINNED_REQUESTS_CLOSE_TAG, i)
    const item = text.indexOf('<user-request kind="', i)
    if (item < 0 || (close >= 0 && close < item)) {
      return { pinned, rest: close < 0 ? '' : text.slice(close + PINNED_REQUESTS_CLOSE_TAG.length) }
    }
    PIN_ITEM_RE.lastIndex = item
    const m = PIN_ITEM_RE.exec(text)
    if (!m?.[1] || !m[2]) return { pinned, rest: close < 0 ? '' : text.slice(close + PINNED_REQUESTS_CLOSE_TAG.length) }
    const start = item + m[0].length; const end = start + Number(m[2])
    if (end > text.length || !text.startsWith(PIN_ITEM_CLOSE, end)) return { pinned, rest: close < 0 ? '' : text.slice(close + PINNED_REQUESTS_CLOSE_TAG.length) }
    pinned[m[1] as 'first' | 'latest'] = text.slice(start, end)
    i = end + PIN_ITEM_CLOSE.length
  }
}

/** Reads the pinned requests carried by a compaction summary. */
export function parsePinnedRequests(summary: string): PinnedUserRequests {
  let rest = summary.trimStart()
  for (;;) {
    if (rest.startsWith(COMPACTION_REFERENCE_PREFIX)) rest = rest.slice(COMPACTION_REFERENCE_PREFIX.length).trimStart()
    else if (rest.startsWith(COMPACTION_ARCHIVE_NOTE)) rest = rest.slice(COMPACTION_ARCHIVE_NOTE.length).trimStart()
    else return splitPinnedBlock(rest).pinned
  }
}
