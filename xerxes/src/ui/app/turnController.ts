// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { LEGACY_RETRY_LABEL } from '../../client/retryProgress.js'
import { compactObj, isPlainObject } from '../../client/wireSchema.js'
import {
  REASONING_PULSE_MS, STREAM_BATCH_MS, STREAM_IDLE_BATCH_MS, STREAM_SCROLL_BATCH_MS, STREAM_TYPING_BATCH_MS
} from '../config/timing.js'
import { mergeSubagentProgress, subagentProgressId } from '../domain/subagentProgress.js'
import type { SessionInflightTool, SessionInterruptResponse, SubagentEventPayload } from '../gatewayTypes.js'
import { compact } from '../lib/compact.js'
import { appendToolShelfMessage, isToolShelfMessage } from '../lib/liveProgress.js'
import { hasReasoningTag, splitReasoning } from '../lib/reasoning.js'
import { ReasoningFilter } from '../lib/reasoningFilter.js'
import {
  boundedLiveRenderText, buildToolTrailLine, estimateTokensRough, isTransientTrailLine, sameToolTrailGroup, toolTrailLabel
} from '../lib/text.js'
import { summarizeToolStartDisplay } from '../lib/toolStartDisplay.js'
import type { ActiveTool, ActivityItem, Msg, SubagentProgress, TodoItem, ToolDiff, ToolLocation } from '../types.js'

import type { Notice } from './interfaces.js'
import { getOverlayState, patchOverlayState, resetFlowOverlays, resetOverlayState } from './overlayStore.js'
import { pushSnapshot } from './spawnHistoryStore.js'
import { getTurnState, patchTurnState, resetTurnState } from './turnStore.js'
import { getUiState, patchUiState } from './uiStore.js'

const INTERRUPT_COOLDOWN_MS = 1500
const REASONING_BATCH_MS = 33
const ACTIVITY_LIMIT = 8
const TRAIL_LIMIT = 8
const TODO_STATUSES = new Set<string>(['pending', 'in_progress', 'completed', 'cancelled'])

const diffSegmentBody = (msg: Msg): null | string =>
  msg.kind === 'diff' ? (/^```diff\n([\s\S]*?)\n```$/.exec(msg.text)?.[1] ?? null) : null

const hasDetails = (msg: Msg): boolean => Boolean(msg.thinking?.trim() || msg.tools?.length || msg.subagents?.length)

const archiveSubagentAtTurnBoundary = (a: SubagentProgress): SubagentProgress => ({
  ...a, notes: [...a.notes], thinking: [...a.thinking], tools: [...a.tools],
  status: a.status === 'queued' || a.status === 'running' ? 'interrupted' : a.status,
  ...(a.toolCalls ? { toolCalls: [...a.toolCalls] } : {})
})

const parseTodos = (value: unknown): null | TodoItem[] => {
  if (!Array.isArray(value)) return null
  const out: TodoItem[] = []
  for (const item of value) {
    if (!isPlainObject(item) || typeof item.status !== 'string' || !TODO_STATUSES.has(item.status)) continue
    const id = String(item.id ?? '').trim(), content = String(item.content ?? '').trim()
    if (id && content) out.push({ content, id, status: item.status as TodoItem['status'] })
  }
  return out
}

const finalTail = (finalText: string, segments: Msg[]) => {
  let tail = finalText
  for (const m of segments) {
    if (m.role !== 'assistant' || m.kind === 'diff') continue
    const trimmed = m.text.trim()
    if (trimmed && tail.startsWith(trimmed)) tail = tail.slice(trimmed.length).trimStart()
  }
  return tail
}

export interface InterruptDeps {
  gw: { request: <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T> }
  sid: string
  sys: (text: string) => void
}

type Timer = null | ReturnType<typeof setTimeout>
const clear = (t: Timer): null => { if (t) clearTimeout(t); return null }

class TurnController {
  bufRef = ''
  checksFailing = 0
  completedToolIds = new Set<string>()
  interrupted = false
  lastStatusNote = ''
  persistedToolIds = new Set<string>()
  persistedToolLabels = new Set<string>()
  protocolWarned = false
  reasoningText = ''
  segmentMessages: Msg[] = []
  pendingSegmentTools: string[] = []
  statusTimer: Timer = null
  toolTokenAcc = 0
  turnTools: string[] = []

  private activeTools: ActiveTool[] = []
  private activeReasoningText = ''
  private hasActiveReasoningContent = false
  private reasoningDirty = false
  private hasTransientTrail = false
  private reasoningSegmentIndex: null | number = null
  private activityId = 0
  private interruptRequestId = 0
  private liveReasoningFilter = new ReasoningFilter()
  private liveCompletedTools: string[] = []
  private liveVisibleText = ''
  private reasoningStreamingTimer: Timer = null
  private reasoningTimer: Timer = null
  private streamTimer: Timer = null
  private streamDelay = STREAM_IDLE_BATCH_MS
  private toolProgressTimer: Timer = null
  private pendingNotice: Notice | null = null
  private noticeTimer: Timer = null
  private noticeIdSeq = 0

  boostStreamingForTyping() { this.streamDelay = STREAM_TYPING_BATCH_MS }
  boostStreamingForScroll() { this.streamDelay = Math.max(this.streamDelay, STREAM_SCROLL_BATCH_MS) }
  relaxStreaming() { this.streamDelay = STREAM_IDLE_BATCH_MS }
  clearStatusTimer() { this.statusTimer = clear(this.statusTimer) }

  clearReasoning() {
    this.reasoningTimer = clear(this.reasoningTimer)
    this.activeReasoningText = ''; this.hasActiveReasoningContent = false; this.reasoningDirty = false
    this.reasoningSegmentIndex = null; this.reasoningText = ''; this.toolTokenAcc = 0
    patchTurnState({ reasoning: '', reasoningTokens: 0, toolTokens: 0 })
  }

  showNotice(notice: Notice) {
    const stamped: Notice = { ...notice, id: notice.id || `n${++this.noticeIdSeq}` }
    if (getUiState().busy) { this.pendingNotice = stamped; return }
    this.applyNotice(stamped)
  }

  clearNotice(key?: string) {
    if (this.pendingNotice && this.pendingNotice.key === key) this.pendingNotice = null
    if (getUiState().notice?.key === key) { this.noticeTimer = clear(this.noticeTimer); patchUiState({ notice: null }) }
  }

  private applyNotice(notice: Notice) {
    this.noticeTimer = clear(this.noticeTimer)
    patchUiState({ notice })
    if (notice.kind === 'ttl' && typeof notice.ttl_ms === 'number' && notice.ttl_ms > 0) {
      const id = notice.id
      this.noticeTimer = setTimeout(() => {
        this.noticeTimer = null
        if (getUiState().notice?.id === id) patchUiState({ notice: null })
      }, notice.ttl_ms)
    }
  }

  private flushPendingNotice() {
    if (!this.pendingNotice) return
    const notice = this.pendingNotice; this.pendingNotice = null
    this.applyNotice(notice)
  }

  private clearNoticeState() {
    this.pendingNotice = null; this.noticeTimer = clear(this.noticeTimer)
    if (getUiState().notice) patchUiState({ notice: null })
  }

  endReasoningPhase() {
    this.reasoningStreamingTimer = clear(this.reasoningStreamingTimer)
    if (this.reasoningDirty) {
      this.reasoningTimer = clear(this.reasoningTimer); this.reasoningDirty = false
      const segChanged = this.buildReasoningSegment()
      patchTurnState({
        reasoning: this.reasoningText, reasoningActive: false, reasoningStreaming: false,
        reasoningTokens: estimateTokensRough(this.reasoningText), ...(segChanged ? { streamSegments: this.segmentMessages } : {})
      })
      return
    }
    patchTurnState({ reasoningActive: false, reasoningStreaming: false })
  }

  private appendLiveVisibleText(text: string) { this.liveVisibleText += this.liveReasoningFilter.feed(text).visible }
  private flushLiveVisibleText() { this.liveVisibleText += this.liveReasoningFilter.flush().visible; return this.visibleStreamingText() }
  private resetLiveReasoningFilter() { this.liveReasoningFilter = new ReasoningFilter(); this.liveVisibleText = '' }
  private visibleStreamingText() { const v = this.liveVisibleText.trimStart(); return hasReasoningTag(v) ? splitReasoning(v).text : v }

  private clearToolTracking() {
    this.turnTools = []; this.hasTransientTrail = false
    this.completedToolIds.clear(); this.persistedToolIds.clear(); this.persistedToolLabels.clear()
  }

  private archiveSubagents(source = getTurnState().subagents): SubagentProgress[] {
    const subagents = source.map(archiveSubagentAtTurnBoundary)
    if (subagents.length) pushSnapshot(subagents, { sessionId: getUiState().sid, startedAt: null })
    return subagents
  }

  private finishTurnCleanup() {
    this.idle(); this.clearReasoning(); this.clearToolTracking()
    this.bufRef = ''; this.interrupted = false
    patchTurnState({ activity: [], outcome: '' })
  }

  idle() {
    this.reasoningTimer = clear(this.reasoningTimer); this.reasoningDirty = false
    this.endReasoningPhase()
    this.activeTools = []; this.streamTimer = clear(this.streamTimer); this.toolProgressTimer = clear(this.toolProgressTimer)
    this.bufRef = ''; this.resetLiveReasoningFilter()
    this.liveCompletedTools = []; this.pendingSegmentTools = []; this.segmentMessages = []; this.hasTransientTrail = false
    patchTurnState({ networkRetrying: false, retryProgress: null, providerWaiting: false, streamPendingTools: [], streamSegments: [], streaming: '', subagents: [], tools: [], turnTrail: [] })
    patchUiState({ busy: false, ...(getUiState().status === LEGACY_RETRY_LABEL ? { status: 'ready' } : {}) })
    resetFlowOverlays()
  }

  interruptTurn({ gw, sid, sys }: InterruptDeps) {
    const requestId = ++this.interruptRequestId
    this.interrupted = true; this.clearStatusTimer()
    patchUiState({ busy: true, status: 'interrupting…' })
    gw.request<SessionInterruptResponse>('session.interrupt', { session_id: sid }).catch((error: unknown) => {
      if (this.interrupted && requestId === this.interruptRequestId) {
        this.interrupted = false
        patchUiState({ status: getUiState().busy ? 'running…' : 'ready' })
        sys(`error: interrupt failed: ${error instanceof Error ? error.message : String(error)}`)
      }
    })
  }

  pruneTransient() {
    this.hasTransientTrail = false
    if (this.turnTools.some(isTransientTrailLine)) this.turnTools = this.turnTools.filter(l => !isTransientTrailLine(l))
    patchTurnState(state => {
      const hasTrail = state.turnTrail.some(isTransientTrailLine), outcomeChanged = state.outcome !== ''
      if (!hasTrail && !outcomeChanged) return state
      return { ...state, ...(hasTrail ? { turnTrail: state.turnTrail.filter(l => !isTransientTrailLine(l)) } : {}), ...(outcomeChanged ? { outcome: '' } : {}) }
    })
  }

  private buildReasoningSegment(): boolean {
    const thinking = this.activeReasoningText.trim()
    if (!thinking) return false
    const msg: Msg = {
      kind: 'trail', role: 'system', text: '', thinking, thinkingTokens: estimateTokensRough(thinking),
      ...(this.toolTokenAcc ? { toolTokens: this.toolTokenAcc } : {})
    }
    if (this.reasoningSegmentIndex === null) {
      this.reasoningSegmentIndex = this.segmentMessages.length
      this.segmentMessages = [...this.segmentMessages, msg]
    } else {
      this.segmentMessages = this.segmentMessages.map((item, i) => (i === this.reasoningSegmentIndex ? msg : item))
    }
    return true
  }

  private flushReasoningBatch() {
    this.reasoningTimer = clear(this.reasoningTimer)
    if (!this.reasoningDirty) return
    this.reasoningDirty = false
    const segChanged = this.buildReasoningSegment()
    patchTurnState({ reasoning: this.reasoningText, reasoningTokens: estimateTokensRough(this.reasoningText), ...(segChanged ? { streamSegments: this.segmentMessages } : {}) })
  }

  private closeReasoningSegment() {
    this.reasoningTimer = clear(this.reasoningTimer)
    if (this.reasoningDirty) this.flushReasoningBatch()
    else if (this.buildReasoningSegment()) patchTurnState({ streamSegments: this.segmentMessages })
    this.activeReasoningText = ''; this.hasActiveReasoningContent = false; this.reasoningSegmentIndex = null
  }

  private pushSegment(msg: Msg) { this.segmentMessages = appendToolShelfMessage(this.segmentMessages, msg) }

  private pushAnchoredSegment(msg: Msg) {
    this.closeReasoningSegment(); this.flushStreamingSegment()
    this.pushSegment(msg)
    patchTurnState({ streamSegments: this.segmentMessages })
  }

  flushStreamingSegment() {
    const raw = this.bufRef.trimStart(), text = this.flushLiveVisibleText()
    const split = raw ? (hasReasoningTag(raw) ? splitReasoning(raw) : { reasoning: '', text: raw }) : { reasoning: '', text: '' }
    if (split.reasoning && !this.reasoningText.trim()) {
      this.reasoningText = split.reasoning; this.activeReasoningText = split.reasoning
      this.hasActiveReasoningContent = true; this.reasoningDirty = false
      this.buildReasoningSegment()
      patchTurnState({ reasoning: this.reasoningText, reasoningTokens: estimateTokensRough(this.reasoningText), streamSegments: this.segmentMessages })
    }
    const msg: Msg = {
      role: text ? 'assistant' : 'system', text,
      ...(!text && { kind: 'trail' as const }), ...(this.pendingSegmentTools.length && { tools: this.pendingSegmentTools })
    }
    this.streamTimer = clear(this.streamTimer)
    if (text || hasDetails(msg)) this.pushSegment(msg)
    this.pendingSegmentTools = []; this.bufRef = ''; this.resetLiveReasoningFilter()
    patchTurnState({ streamPendingTools: this.liveCompletedTools, streamSegments: this.segmentMessages, streaming: '' })
  }

  pulseReasoningStreaming() {
    this.reasoningStreamingTimer = clear(this.reasoningStreamingTimer)
    const state = getTurnState()
    if (!state.reasoningActive || !state.reasoningStreaming) patchTurnState({ reasoningActive: true, reasoningStreaming: true })
    this.reasoningStreamingTimer = setTimeout(() => { this.reasoningStreamingTimer = null; patchTurnState({ reasoningStreaming: false }) }, REASONING_PULSE_MS)
  }

  recordTodos(value: unknown) {
    if (this.interrupted) return
    const todos = parseTodos(value)
    if (todos !== null) patchTurnState({ todos })
  }

  private flushPendingToolsIntoLastSegment() {
    if (!this.pendingSegmentTools.length) return false
    const next = appendToolShelfMessage(this.segmentMessages, { kind: 'trail', role: 'system', text: '', tools: this.pendingSegmentTools })
    if (next.length === this.segmentMessages.length + 1) return false
    this.segmentMessages = next; this.pendingSegmentTools = []
    patchTurnState({ streamPendingTools: this.liveCompletedTools, streamSegments: this.segmentMessages })
    return true
  }

  pushInlineDiffSegment(diffText: string, tools: string[] = []) {
    const stripped = diffText.replace(/^\s*┊[^\n]*\n?/, '').trim()
    if (!stripped) return
    this.flushStreamingSegment()
    const block = `\`\`\`diff\n${stripped}\n\`\`\``
    if (this.segmentMessages.at(-1)?.text === block) return
    this.segmentMessages = [...this.segmentMessages, { kind: 'diff', role: 'assistant', text: block, ...(tools.length && { tools }) }]
    patchTurnState({ streamSegments: this.segmentMessages })
  }

  pushActivity(text: string, tone: ActivityItem['tone'] = 'info', replaceLabel?: string) {
    patchTurnState(state => {
      const base = replaceLabel ? state.activity.filter(i => !sameToolTrailGroup(replaceLabel, i.text)) : state.activity
      const tail = base.at(-1)
      if (tail?.text === text && tail.tone === tone) return state
      return { ...state, activity: [...base, { id: ++this.activityId, text, tone }].slice(-ACTIVITY_LIMIT) }
    })
  }

  pushTrail(line: string) {
    if (this.interrupted) return
    patchTurnState(state => {
      if (state.turnTrail.at(-1) === line) return state
      const next = [...state.turnTrail.filter(i => !isTransientTrailLine(i)), line].slice(-TRAIL_LIMIT)
      this.turnTools = next
      if (isTransientTrailLine(line)) this.hasTransientTrail = true
      return { ...state, turnTrail: next }
    })
  }

  recordError(): Msg[] {
    this.closeReasoningSegment(); this.flushStreamingSegment()
    const subagents = this.archiveSubagents()
    const preserved = subagents.length ? [...this.segmentMessages, { kind: 'trail' as const, role: 'system' as const, subagents, text: '' }] : this.segmentMessages
    this.idle(); this.clearReasoning(); this.clearStatusTimer(); this.clearToolTracking(); this.flushPendingNotice()
    return preserved
  }

  recordMessageComplete(payload: { interrupted?: boolean; rendered?: string; reasoning?: string; text?: string }) {
    // A draft still waiting for a retry was never confirmed by the provider.
    if (payload.interrupted && getTurnState().retryProgress) this.bufRef = ''
    this.closeReasoningSegment()
    if (this.interrupted && (payload.interrupted === true || String(payload.text ?? '').trim() === '[interrupted]')) {
      const segments = this.segmentMessages, partial = this.bufRef.trimStart(), tools = this.pendingSegmentTools
      const subagents = this.archiveSubagents()
      this.finishTurnCleanup()
      const finalMessages: Msg[] = [...segments]
      if (partial || tools.length || subagents.length) {
        finalMessages.push({
          role: 'assistant', text: partial ? `${partial}\n\n*[interrupted]*` : '*[interrupted]*',
          ...(subagents.length && { subagents }), ...(tools.length && { tools })
        })
      }
      this.clearStatusTimer(); patchUiState({ status: 'interrupted' })
      this.statusTimer = setTimeout(() => { this.statusTimer = null; patchUiState({ status: 'ready' }) }, INTERRUPT_COOLDOWN_MS)
      this.flushPendingNotice(); this.checksFailing = 0
      return { checksFailing: 0, finalMessages, finalText: '', wasInterrupted: true }
    }

    const split = splitReasoning((payload.text ?? payload.rendered ?? this.bufRef).trimStart())
    const finalText = finalTail(split.text, this.segmentMessages)
    const savedReasoning = this.reasoningText.trim() || String(payload.reasoning ?? '').trim() || split.reasoning
    const savedToolTokens = this.toolTokenAcc
    let tools = this.pendingSegmentTools
    const last = this.segmentMessages.at(-1)
    if (tools.length && last !== undefined && isToolShelfMessage(last)) {
      this.segmentMessages = [...this.segmentMessages.slice(0, -1), { ...last, tools: [...(last.tools ?? []), ...tools] }]
      this.pendingSegmentTools = []; tools = []
    }

    const finalHasOwnDiffFence = /```(?:diff|patch)\b/i.test(finalText)
    const segments = this.segmentMessages.flatMap(msg => {
      const body = diffSegmentBody(msg)
      if (body === null || (!finalHasOwnDiffFence && !finalText.includes(body))) return [msg]
      return msg.tools?.length ? [{ kind: 'trail' as const, role: 'system' as const, text: '', tools: [...msg.tools] }] : []
    })

    const hasReasoningSegment = this.reasoningSegmentIndex !== null || segments.some(m => Boolean(m.thinking?.trim()))
    const finalThinking = hasReasoningSegment ? '' : savedReasoning.trim()
    const turnState = getTurnState()
    const finishedSubagents = this.archiveSubagents(turnState.subagents)
    const finalDetails: Msg = {
      kind: 'trail', role: 'system', text: '',
      ...(finalThinking ? { thinking: finalThinking, thinkingTokens: estimateTokensRough(finalThinking) } : {}),
      ...(savedToolTokens ? { toolTokens: savedToolTokens } : {}),
      ...(finishedSubagents.length && { subagents: finishedSubagents }), ...(tools.length && { tools }),
      toolRecords: turnState.toolRecords, toolLineToId: turnState.toolLineToId
    }
    const finalMessages: Msg[] = [...segments, ...(hasDetails(finalDetails) ? [finalDetails] : []), ...(finalText ? [{ role: 'assistant' as const, text: finalText }] : [])]

    this.finishTurnCleanup(); this.flushPendingNotice()
    const checksFailing = this.checksFailing; this.checksFailing = 0
    return { checksFailing, finalMessages, finalText, wasInterrupted: false }
  }

  recordMessageDelta({ text }: { rendered?: string; text?: string }) {
    if (this.interrupted || !text) return
    const state = getTurnState()
    if (this.hasTransientTrail || state.outcome !== '' || (state.turnTrail.length > 0 && state.turnTrail.some(isTransientTrailLine))) this.pruneTransient()
    if (this.reasoningDirty || this.reasoningStreamingTimer !== null || state.reasoningActive || state.reasoningStreaming) this.endReasoningPhase()
    this.bufRef += text; this.appendLiveVisibleText(text)
    if (getUiState().streaming) this.scheduleStreaming()
  }

  recordProviderRetry({ final, note }: { final: boolean; note: string }) {
    if (this.interrupted) return
    if (final) { this.closeReasoningSegment(); this.flushStreamingSegment(); return }
    const discarded = this.visibleStreamingText().trim() || this.bufRef.trim()
    this.streamTimer = clear(this.streamTimer); this.bufRef = ''; this.resetLiveReasoningFilter()
    if (discarded && note.trim()) this.pushSegment({ role: 'system', text: note.trim() })
    patchTurnState({ streamSegments: this.segmentMessages, streaming: '' })
  }

  recordHarnessNote({ failing, text }: { failing?: number; text: string }) {
    if (failing !== undefined) this.checksFailing = failing
    const value = text.trim()
    if (!this.interrupted && value) this.pushAnchoredSegment({ role: 'system', text: value })
  }

  recordUserSteer(text: string) {
    const value = text.trim()
    if (!this.interrupted && value) this.pushAnchoredSegment({ role: 'user', text: value })
  }

  recordReasoningAvailable(text: string, force = false) {
    if (this.interrupted || (!force && !getUiState().showReasoning)) return
    const incoming = text.trim()
    if (!incoming || this.reasoningText.trim()) return
    this.reasoningText = incoming; this.activeReasoningText = incoming
    this.hasActiveReasoningContent = true; this.reasoningDirty = true
    this.flushReasoningBatch(); this.pulseReasoningStreaming()
  }

  recordReasoningDelta(text: string, force = false) {
    if (this.interrupted || (!force && !getUiState().showReasoning)) return
    if (!this.hasActiveReasoningContent && this.pendingSegmentTools.length) this.flushStreamingSegment()
    this.reasoningText += text; this.activeReasoningText += text
    if (!this.hasActiveReasoningContent && text.trim().length > 0) this.hasActiveReasoningContent = true
    this.reasoningDirty = true
    this.scheduleReasoning(); this.pulseReasoningStreaming()
  }

  recordToolComplete(
    toolId: string, fallbackName?: string, error?: string, summary?: string,
    duration?: number, todos?: unknown, resultText?: string, reasoning?: string
  ) {
    if (this.interrupted) return
    this.recordTodos(todos)
    if (this.completedToolIds.has(toolId)) return
    this.completedToolIds.add(toolId)
    const alreadyPersisted = this.toolCompletionAlreadyPersisted(toolId, fallbackName)
    const line = this.completeTool(toolId, fallbackName, error, summary, duration, resultText, reasoning)
    if (!alreadyPersisted) {
      this.liveCompletedTools = [...this.liveCompletedTools, line]
      this.pendingSegmentTools = [...this.pendingSegmentTools, line]
      this.flushPendingToolsIntoLastSegment()
    }
    this.publishToolState()
  }

  recordInlineDiffToolComplete(
    diffText: string, toolId: string, fallbackName?: string, error?: string,
    duration?: number, resultText?: string, reasoning?: string
  ) {
    if (this.interrupted || this.completedToolIds.has(toolId)) return
    this.completedToolIds.add(toolId); this.flushStreamingSegment()
    const alreadyPersisted = this.toolCompletionAlreadyPersisted(toolId, fallbackName)
    const line = this.completeTool(toolId, fallbackName, error, '', duration, resultText, reasoning)
    if (!alreadyPersisted) {
      this.liveCompletedTools = [...this.liveCompletedTools, line]
      this.pushInlineDiffSegment(diffText, [line])
    }
    this.publishToolState()
  }

  private completeTool(
    toolId: string, fallbackName?: string, error?: string, summary?: string,
    duration?: number, resultText?: string, reasoning?: string
  ) {
    const done = this.activeTools.find(t => t.id === toolId)
    const name = done?.name ?? fallbackName ?? 'tool', label = toolTrailLabel(name)
    const fallbackDuration = done?.startedAt ? (Date.now() - done.startedAt) / 1000 : undefined
    const line = buildToolTrailLine(name, done?.context || '', Boolean(error), error ? error || summary || resultText || '' : '', duration ?? fallbackDuration)

    this.activeTools = this.activeTools.filter(t => t.id !== toolId)
    const next = this.turnTools.filter(item => !sameToolTrailGroup(label, item))
    if (!this.activeTools.length) { next.push('analyzing tool output…'); this.hasTransientTrail = true }
    this.turnTools = next.slice(-TRAIL_LIMIT)

    const cur = getTurnState()
    patchTurnState({
      toolLineToId: { ...cur.toolLineToId, [line]: toolId },
      toolRecords: {
        ...cur.toolRecords,
        [toolId]: { name, ...compactObj({ reasoning: reasoning || undefined, args: done?.rawArgs || undefined, result: resultText || undefined, error: error || undefined, durationS: duration }) }
      }
    })
    return line
  }

  private toolCompletionAlreadyPersisted(toolId: string, fallbackName?: string): boolean {
    if (this.persistedToolIds.has(toolId)) return true
    const active = this.activeTools.find(t => t.id === toolId)
    return this.persistedToolLabels.has(toolTrailLabel(active?.name ?? fallbackName ?? 'tool'))
  }

  private publishToolState() { patchTurnState({ streamPendingTools: this.liveCompletedTools, tools: this.activeTools, turnTrail: this.turnTools }) }

  recordToolProgress(toolName: string, preview: string) {
    if (this.interrupted) return
    const index = this.activeTools.findIndex(t => t.name === toolName)
    if (index < 0) return
    this.activeTools = this.activeTools.map((t, i) => (i === index ? { ...t, context: preview } : t))
    if (this.toolProgressTimer) return
    this.toolProgressTimer = setTimeout(() => { this.toolProgressTimer = null; patchTurnState({ tools: [...this.activeTools] }) }, STREAM_BATCH_MS)
  }

  recordToolUpdate(u: {
    diff?: ToolDiff; diffs?: ToolDiff[]; inputs?: Record<string, unknown>; kind?: string
    locations?: ToolLocation[]; name?: string; output?: string; status?: string; title?: string; toolId: string
  }) {
    if (this.interrupted || this.completedToolIds.has(u.toolId)) return
    const index = this.activeTools.findIndex(t => t.id === u.toolId)
    const ex = index >= 0 ? this.activeTools[index]! : undefined
    const name = u.name || ex?.name || 'tool', rawArgs = u.inputs ? JSON.stringify(u.inputs) : ex?.rawArgs
    const loc = u.locations?.[0], locLabel = loc ? `${loc.path}${loc.line !== undefined ? `:${loc.line}` : ''}` : ''
    const nextContext = u.title?.trim() || (rawArgs && u.inputs ? summarizeToolStartDisplay(name, '', rawArgs).context : '') ||
      locLabel || u.diff?.path || u.diffs?.[0]?.path || ex?.context || ''
    const nextOutput = u.output !== undefined ? u.output : ex?.output

    const updated = compact<ActiveTool>({
      context: nextContext || undefined, diff: u.diff ?? u.diffs?.[0] ?? ex?.diff, diffs: u.diffs ?? ex?.diffs,
      id: u.toolId, inputs: u.inputs ?? ex?.inputs, kind: u.kind ?? ex?.kind, locations: u.locations ?? ex?.locations,
      name, output: nextOutput, rawArgs, reasoning: ex?.reasoning, startedAt: ex?.startedAt ?? Date.now(),
      status: u.status ?? ex?.status, title: u.title ?? ex?.title
    })
    this.activeTools = index >= 0 ? this.activeTools.map((t, i) => (i === index ? updated : t)) : [...this.activeTools, updated]
    const cur = getTurnState()
    patchTurnState({
      tools: [...this.activeTools],
      toolRecords: { ...cur.toolRecords, [u.toolId]: { ...cur.toolRecords[u.toolId], name, ...(rawArgs ? { args: rawArgs } : {}), ...(nextOutput ? { result: nextOutput } : {}) } }
    })
  }

  recordToolStart(toolId: string, name: string, context: string, reasoning?: string, rawArgs?: string) {
    if (this.interrupted) return
    this.flushStreamingSegment(); this.closeReasoningSegment(); this.pruneTransient(); this.endReasoningPhase()
    const sample = `${name} ${context}`.trim()
    this.toolTokenAcc += sample ? estimateTokensRough(sample) : 0
    this.activeTools = [...this.activeTools, { context, id: toolId, name, ...(reasoning ? { reasoning } : {}), ...(rawArgs ? { rawArgs } : {}), startedAt: Date.now() }]
    patchTurnState({
      toolTokens: this.toolTokenAcc, tools: this.activeTools,
      toolRecords: { ...getTurnState().toolRecords, [toolId]: { name, ...(reasoning ? { reasoning } : {}), ...(rawArgs ? { args: rawArgs } : {}) } }
    })
  }

  reset() {
    this.interruptRequestId += 1; this.checksFailing = 0; this.lastStatusNote = ''; this.protocolWarned = false
    this.clearStatusTimer(); this.finishTurnCleanup(); this.clearNoticeState()
  }

  fullReset(preserveInspectors = false) {
    const pager = preserveInspectors ? getOverlayState().pager : null
    this.reset(); resetTurnState()
    if (!preserveInspectors) resetOverlayState()
    else if (pager) patchOverlayState({ pager })
  }

  scheduleReasoning() { if (!this.reasoningTimer) this.reasoningTimer = setTimeout(() => this.flushReasoningBatch(), REASONING_BATCH_MS) }

  scheduleStreaming() {
    if (this.streamTimer) return
    this.streamTimer = setTimeout(() => { this.streamTimer = null; patchTurnState({ streaming: boundedLiveRenderText(this.visibleStreamingText()) }) }, this.streamDelay)
  }

  hydrateStreamingText(text: string) {
    this.streamTimer = clear(this.streamTimer); this.bufRef = text; this.resetLiveReasoningFilter(); this.appendLiveVisibleText(text)
    patchTurnState({ streaming: boundedLiveRenderText(this.visibleStreamingText()) })
  }

  hydrateInflightTrail(input: { thinking?: string; tools?: readonly SessionInflightTool[] }) {
    const thinking = String(input.thinking ?? '')
    if (thinking.trim()) this.recordReasoningAvailable(thinking)
    for (const tool of input.tools ?? []) {
      const name = tool.name || 'tool', context = summarizeToolStartDisplay(name, tool.context ?? '', tool.arguments).context
      if (tool.ok === undefined) {
        const id = tool.id ?? `inflight-${name}-${this.activeTools.length}`
        if (!this.activeTools.some(a => a.id === id)) this.activeTools = [...this.activeTools, { context, id, name, startedAt: Date.now() }]
        continue
      }
      if (tool.id) { if (this.completedToolIds.has(tool.id)) continue; this.completedToolIds.add(tool.id) }
      const failed = tool.ok === false
      const line = buildToolTrailLine(name, context, failed, failed ? tool.error : undefined, tool.duration_ms === undefined ? undefined : tool.duration_ms / 1000)
      this.liveCompletedTools = [...this.liveCompletedTools, line]; this.pendingSegmentTools = [...this.pendingSegmentTools, line]
    }
    this.flushPendingToolsIntoLastSegment(); this.publishToolState()
  }

  hydrateSubagents(subagents: readonly SubagentProgress[]) {
    if (!subagents.length) return
    patchTurnState(state => {
      const known = new Set(state.subagents.map(i => i.id))
      const added = subagents.filter(i => !known.has(i.id))
      return added.length ? { ...state, subagents: [...state.subagents, ...added].sort((a, b) => a.depth - b.depth || a.index - b.index) } : state
    })
  }

  startMessage() {
    this.checksFailing = 0; this.endReasoningPhase(); this.clearReasoning(); this.activeTools = []
    this.resetLiveReasoningFilter(); this.liveCompletedTools = []; this.clearToolTracking(); this.interrupted = false
    const key = getUiState().notice?.key
    if (key === 'credits.usage' || key === 'credits.grant_spent') this.clearNotice(key)
    patchUiState({ busy: true, ...(getUiState().status === LEGACY_RETRY_LABEL ? { status: 'running…' } : {}) })
    patchTurnState({
      activity: [], networkRetrying: false, retryProgress: null, outcome: '', providerPromptTokens: 0,
      providerStarted: false, providerWaiting: false, subagents: [], toolTokens: 0, tools: [], turnTrail: []
    })
  }

  upsertSubagent(p: SubagentEventPayload, patch: (current: SubagentProgress) => Partial<SubagentProgress>, opts: { createIfMissing?: boolean } = { createIfMissing: true }) {
    const id = subagentProgressId(p)
    patchTurnState(state => {
      const existing = state.subagents.find(i => i.id === id)
      if (!existing && !opts.createIfMissing) return state
      const base: SubagentProgress = existing ?? compact<SubagentProgress>({
        agentType: p.agent_type, creatorId: p.creator_id ?? p.parent_id ?? null, depth: p.depth ?? 0,
        goal: p.goal, id, index: p.task_index, model: p.model, name: p.agent_name, notes: [],
        parentId: p.parent_id ?? null, rules: p.rules, startedAt: Date.now(), status: 'running',
        taskCount: p.task_count ?? 1, thinking: [], title: p.title, toolCount: p.tool_count ?? 0, tools: [], toolsets: p.toolsets
      })
      const next = mergeSubagentProgress(base, p, patch)
      const subagents = existing ? state.subagents.map(i => (i.id === id ? next : i)) : [...state.subagents, next].sort((a, b) => a.depth - b.depth || a.index - b.index)
      return { ...state, subagents }
    })
  }
}

export const turnController = new TurnController()
export type { TurnController }
