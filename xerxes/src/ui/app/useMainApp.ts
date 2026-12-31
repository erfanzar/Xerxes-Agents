// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { compactObj } from '../../client/wireSchema.js'
import { STARTUP_RESUME_ID } from '../config/env.js'
import { WHEEL_SCROLL_STEP } from '../config/limits.js'
import { hasLeadGap, prevRenderedMsg } from '../domain/blockLayout.js'
import { SECTION_NAMES, sectionMode } from '../domain/details.js'
import { composeTabTitle, shortCwd, terminalActivityMarker } from '../domain/paths.js'
import { formatBunDaemonStartupFailure, type GatewayClient } from '../gatewayClient.js'
import type { ClarifyRespondResponse, ConfigSetResponse, GatewayEvent, SessionActiveListResponse, SessionCloseResponse } from '../gatewayTypes.js'
import { useGitBranch } from '../hooks/useGitBranch.js'
import { useVirtualHistory } from '../hooks/useVirtualHistory.js'
import { composerPromptWidth } from '../lib/inputMetrics.js'
import { appendTranscriptMessage, capTranscriptHistory, hasTranscriptContent, removeTranscriptMessage, visibleTranscriptDetails, visibleTranscriptMessages } from '../lib/messages.js'
import { DEFAULT_VOICE_RECORD_KEY, isMac, type ParsedVoiceRecordKey } from '../lib/platform.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { subagentCardRows } from '../lib/subagentCards.js'
import { envDisablesTerminalNotifications } from '../lib/terminalNotify.js'
import { terminalParityHints } from '../lib/terminalParity.js'
import { useApp, useHasSelection, useSelection, useStdout, useTerminalTitle } from '../lib/terminalRuntime.opentui.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import { buildToolTrailLine, formatAbandonedClarify, sameToolTrailGroup, toolTrailLabel } from '../lib/text.js'
import { toolTrailSeconds } from '../lib/toolRun.js'
import { estimatedMsgHeight, messageHeightKey } from '../lib/virtualHeights.js'
import { configuredModelLabel } from '../opentui/appChrome.js'
import { bindLocalSuperagentGateway, handleLocalSuperagentEvent } from '../superagent/superagentSession.js'
import type { ClarifyAnswerPayload, ClarifyQuestion, DetailsMode, Msg, PanelSection, SectionVisibility, SlashCatalog } from '../types.js'
import { attachClipboardImage, attachDroppedImagePaths } from './clipboardPaste.js'
import { createGatewayEventHandler } from './createGatewayEventHandler.js'
import { createSlashHandler } from './createSlashHandler.js'
import { planGatewayRecovery } from './gatewayRecovery.js'
import { getInputSelection } from './inputSelectionStore.js'
import type { GatewayRpc, TranscriptRow } from './interfaces.js'
import { isLiveTailActive } from './liveTailScroll.js'
import { $overlayState, clearApprovalOverlay, clearClarifyOverlay, patchOverlayState } from './overlayStore.js'
import { scrollWithSelectionBy } from './scroll.js'
import { $thinkingVisibility, thinkingRowExpanded } from './thinkingVisibilityStore.js'
import { $toolRunVisibility, toolRunExpanded } from './toolRunStore.js'
import { turnController } from './turnController.js'
import { patchTurnState, useTurnSelector } from './turnStore.js'
import { $uiState, $uiTheme, getUiState, patchUiState } from './uiStore.js'
import { useComposerState } from './useComposerState.js'
import { useConfigSync } from './useConfigSync.js'
import { useInputHandlers } from './useInputHandlers.js'
import { useLearningSync } from './useLearningSync.js'
import { useLongRunToolCharms } from './useLongRunToolCharms.js'
import { useSessionLifecycle } from './useSessionLifecycle.js'
import { useSubmission } from './useSubmission.js'
import { useSwarmSync } from './useSwarmSync.js'

const GOOD_VIBES_RE = /\b(good bot|thanks|thank you|thx|ty|ily|love you)\b/i
const BRACKET_PASTE_ON = '\x1b[?2004h', BRACKET_PASTE_OFF = '\x1b[?2004l', MAX_HEIGHT_CACHE_BUCKETS = 12

const statusColorOf = (status: string, t: { error: string; muted: string; ok: string; warn: string }) =>
  status === 'ready' ? t.ok : status.startsWith('error') ? t.error : status === 'interrupted' ? t.warn : t.muted

function buildVirtualRows(
  items: Msg[],
  cols: number,
  detailsCtx: { commandOverride: boolean; detailsMode: DetailsMode; sections: SectionVisibility },
  messageId: (msg: Msg) => string
): TranscriptRow[] {
  const rows: TranscriptRow[] = items.map((msg, index) => ({
    index, key: `${messageId(msg)}:c${cols}`, leadGap: false, msg, rail: 'none', turnSeconds: 0, turnTools: 0
  }))
  let open = false
  for (const row of rows) {
    row.leadGap = hasLeadGap(prevRenderedMsg(i => rows[i]?.msg, row.index, detailsCtx), row.msg)
    if (row.msg.role === 'user') { open = true; continue }
    row.rail = open ? 'mid' : 'none'
    if (row.msg.kind === 'outcome') { row.rail = 'end'; open = false }
  }
  for (let i = 0; i < rows.length; i++) {
    const next = rows[i + 1]
    if (rows[i]!.rail === 'mid' && (!next || (next.rail !== 'mid' && next.msg.kind !== 'outcome'))) rows[i]!.rail = 'end'
  }
  let tally = 0, elapsed = 0
  for (const row of rows) {
    if (row.msg.role === 'user') { tally = 0; elapsed = 0 }
    tally += row.msg.tools?.length ?? 0
    for (const line of row.msg.tools ?? []) elapsed += toolTrailSeconds(line)
    if (row.rail === 'end') { row.turnTools = tally; row.turnSeconds = elapsed; tally = 0; elapsed = 0 }
    if (row.msg.kind === 'outcome' && typeof row.msg.durationMs === 'number') row.turnSeconds = row.msg.durationMs / 1000
  }
  return rows
}

function summarizeClarifyAnswer(answer: ClarifyAnswerPayload, questions?: ClarifyQuestion[]) {
  const isMultiAnswerMap = typeof answer === 'object' && answer !== null && !Array.isArray(answer)
  const displayAnswer = isMultiAnswerMap
    ? Object.entries(answer).map(([key, value]) => {
        const formatted = Array.isArray(value) ? value.join(', ') : value
        const matched = questions?.find(q => q.id === key)
        return matched && (questions?.length ?? 0) > 1 ? `${matched.question}: ${formatted}` : formatted
      }).filter(Boolean).join('\n')
    : Array.isArray(answer) ? answer.join(', ') : answer
  const hasAnswer = isMultiAnswerMap
    ? Object.values(answer).some(v => (Array.isArray(v) ? v.length > 0 : Boolean(v)))
    : Array.isArray(answer) ? answer.length > 0 : Boolean(answer)
  return { displayAnswer, hasAnswer, isMultiAnswerMap }
}

export interface PromptLiveSessionOptions {
  dispatchSubmission: (full: string) => void; maybeWarn: (value: unknown) => void; modelArg?: string
  newLiveSession: (msg?: string, title?: string) => Promise<null | string> | null | string | void
  onModelSwitched?: (value: string, result: ConfigSetResponse) => void
  prompt: string; rpc: GatewayRpc; sys: (text: string) => void
}

export async function startPromptLiveSession({
  dispatchSubmission, maybeWarn, modelArg, newLiveSession, onModelSwitched, prompt, rpc, sys
}: PromptLiveSessionOptions) {
  const trimmed = prompt.trim()
  if (!trimmed) return null
  const sid = (await newLiveSession('new live session started')) ?? null
  if (!sid) { sys('error: failed to start new live session'); return null }

  const requestedModel = modelArg?.trim()
  if (requestedModel) {
    const result = await rpc<ConfigSetResponse>('config.set', { key: 'model', session_id: sid, value: requestedModel })
    if (!result?.value) { sys('error: invalid response: model switch'); return sid }
    sys(`model → ${result.value}`); maybeWarn(result); onModelSwitched?.(result.value, result)
  }
  dispatchSubmission(trimmed)
  return sid
}

export function useMainApp(gw: GatewayClient) {
  useLearningSync(gw)
  useSwarmSync(gw)
  useEffect(() => {
    bindLocalSuperagentGateway(gw, () => $uiState.get().sid ?? undefined)
    return () => bindLocalSuperagentGateway(undefined)
  }, [gw])

  const { exit } = useApp(), { stdout } = useStdout()
  const [cols, setCols] = useState(stdout?.columns ?? 80)
  useEffect(() => {
    if (!stdout) return
    const sync = () => setCols(stdout.columns ?? 80)
    stdout.on('resize', sync)
    if (stdout.isTTY) stdout.write(BRACKET_PASTE_ON)
    return () => { stdout.off('resize', sync); if (stdout.isTTY) stdout.write(BRACKET_PASTE_OFF) }
  }, [stdout])

  const [historyItems, setHistoryItems] = useState<Msg[]>(() => [{ kind: 'intro', role: 'system', text: '' }])
  const [lastUserMsg, setLastUserMsg] = useState('')
  const [stickyPrompt, setStickyPrompt] = useState('')
  const [catalog, setCatalog] = useState<null | SlashCatalog>(null)
  const [voiceEnabled, setVoiceEnabled] = useState(false)
  const [voiceTts, setVoiceTts] = useState(false)
  const [voiceRecording, setVoiceRecording] = useState(false)
  const [voiceProcessing, setVoiceProcessing] = useState(false)
  const [voiceRecordKey, setVoiceRecordKey] = useState<ParsedVoiceRecordKey>(DEFAULT_VOICE_RECORD_KEY)
  const [sessionStartedAt, setSessionStartedAt] = useState(() => Date.now())
  const [turnStartedAt, setTurnStartedAt] = useState<null | number>(null)
  const [lastTurnEndedAt, setLastTurnEndedAt] = useState<null | number>(null)
  const [lastTurnDurationMs, setLastTurnDurationMs] = useState<null | number>(null)
  const [goodVibesTick, setGoodVibesTick] = useState(0)
  const [bellOnComplete, setBellOnComplete] = useState(() => !envDisablesTerminalNotifications())

  const ui = useStore($uiState), theme = useStore($uiTheme), overlay = useStore($overlayState)
  const turnLiveTailActive = useTurnSelector(isLiveTailActive)

  const slashFlightRef = useRef(0), slashRef = useRef<(cmd: string) => boolean>(() => false)
  const colsRef = useRef(cols), scrollRef = useRef<null | ScrollBoxHandle>(null)
  const onEventRef = useRef<(ev: GatewayEvent) => void>(() => {})
  const clipboardPasteRef = useRef<(quiet?: boolean) => Promise<void> | void>(() => {})
  const submitRef = useRef<(value: string) => void>(() => {})
  const terminalHintsShownRef = useRef(new Set<string>())
  const historyItemsRef = useRef(historyItems), lastUserMsgRef = useRef(lastUserMsg)
  const recoverSidRef = useRef<null | string>(null), recoveryAtRef = useRef<number[]>([])
  const msgIdsRef = useRef(new WeakMap<Msg, string>()), msgIdSeqRef = useRef(0)
  const heightCachesRef = useRef(new Map<string, Map<string, number>>()), lastCopiedVersionRef = useRef(-1)

  colsRef.current = cols; historyItemsRef.current = historyItems; lastUserMsgRef.current = lastUserMsg
  const hasSelection = useHasSelection(), selection = useSelection()

  useEffect(() => { selection.setSelectionBgColor(theme.color.selectionBg) }, [selection, theme.color.selectionBg])
  useEffect(() => {
    if (!isMac) return
    return selection.subscribe(() => {
      if (!selection.hasSelection() || (selection.getState() as { isDragging?: boolean } | null)?.isDragging) return
      const version = selection.version()
      if (version === lastCopiedVersionRef.current) return
      lastCopiedVersionRef.current = version
      void selection.copySelectionNoClear()
    })
  }, [selection])

  const clearSelection = useCallback(() => { selection.clearSelection(); getInputSelection()?.collapseToEnd() }, [selection])
  const appendMessage = useCallback((msg: Msg) => setHistoryItems(prev => capTranscriptHistory(appendTranscriptMessage(prev, msg))), [])
  const removeMessage = useCallback((target: Msg) => setHistoryItems(prev => removeTranscriptMessage(prev, target)), [])
  const sys = useCallback((text: string) => appendMessage({ role: 'system', text }), [appendMessage])
  const config = useCallback((text: string) => appendMessage({ kind: 'config', role: 'system', text }), [appendMessage])
  const page = useCallback((text: string, title?: string) => patchOverlayState({ pager: { lines: text.split('\n'), offset: 0, ...compactObj({ title }) } }), [])
  const panel = useCallback((title: string, sections: PanelSection[]) => appendMessage({ kind: 'panel', panelData: { sections, title }, role: 'system', text: '' }), [appendMessage])
  const maybeWarn = useCallback((v: unknown) => { const w = (v as { warning?: unknown } | null)?.warning; if (typeof w === 'string' && w) sys(`warning: ${w}`) }, [sys])
  const maybeGoodVibes = useCallback((text: string) => { if (GOOD_VIBES_RE.test(text)) setGoodVibesTick(v => v + 1) }, [])

  const composer = useComposerState({
    catalog, gw, submitRef, onClipboardPaste: quiet => clipboardPasteRef.current(quiet),
    onDroppedPath: async path => {
      const outcome = await attachDroppedImagePaths(path, getUiState().info?.cwd || process.cwd())
      for (const err of outcome.errors) sys(err)
      return outcome.consumed
    }
  })
  const { actions: composerActions, refs: composerRefs, state: composerState } = composer
  const visibleHistoryItems = useMemo(() => visibleTranscriptMessages(historyItems), [historyItems])
  const empty = !hasTranscriptContent(historyItems)

  useEffect(() => {
    void terminalParityHints().then(hints => {
      for (const h of hints) {
        if (terminalHintsShownRef.current.has(h.key)) continue
        terminalHintsShownRef.current.add(h.key)
        turnController.pushActivity(h.message, h.tone)
      }
    }).catch(() => {})
  }, [])

  const messageId = useCallback((msg: Msg) => {
    const hit = msgIdsRef.current.get(msg)
    if (hit) return hit
    const next = `${messageHeightKey(msg)}:${++msgIdSeqRef.current}`
    msgIdsRef.current.set(msg, next)
    return next
  }, [])

  const detailsCtx = useMemo(() => ({ commandOverride: ui.detailsModeCommandOverride, detailsMode: ui.detailsMode, sections: ui.sections }), [ui.detailsMode, ui.detailsModeCommandOverride, ui.sections])
  const sectionOf = (name: (typeof SECTION_NAMES)[number]) => sectionMode(name, ui.detailsMode, ui.sections, ui.detailsModeCommandOverride)
  const detailsLayoutKey = useMemo(() => `${sectionOf('thinking')}:${sectionOf('tools')}:${sectionOf('subagents')}`, [ui.detailsMode, ui.detailsModeCommandOverride, ui.sections])
  const [thinkingMode, toolsMode, subagentsMode] = detailsLayoutKey.split(':')
  const thinkingDetailsVisible = thinkingMode !== 'hidden', toolsDetailsVisible = toolsMode !== 'hidden', subagentsDetailsVisible = subagentsMode !== 'hidden'
  const detailsVisible = thinkingDetailsVisible || toolsDetailsVisible

  const virtualHistoryItems = useMemo(() => {
    const shown = new Set(visibleTranscriptDetails(visibleHistoryItems, { subagents: false, thinking: thinkingDetailsVisible, tools: toolsDetailsVisible }))
    return subagentsDetailsVisible ? historyItems.filter(i => shown.has(i) || (i.kind === 'trail' && Boolean(i.subagents?.length))) : [...shown]
  }, [historyItems, subagentsDetailsVisible, thinkingDetailsVisible, toolsDetailsVisible, visibleHistoryItems])

  const virtualRows = useMemo(() => buildVirtualRows(virtualHistoryItems, cols, detailsCtx, messageId), [cols, detailsCtx, messageId, virtualHistoryItems])

  const toolRunVisibility = useStore($toolRunVisibility)
  const previousToolRuns = useRef(toolRunVisibility)
  if (previousToolRuns.current !== toolRunVisibility) { heightCachesRef.current.clear(); previousToolRuns.current = toolRunVisibility }

  const heightCacheKey = `${ui.sid ?? 'draft'}:${cols}:${composerPromptWidth(ui.theme.brand.prompt)}:${ui.compact ? '1' : '0'}:${detailsLayoutKey}`
  const heightCache = useMemo(() => {
    let cache = heightCachesRef.current.get(heightCacheKey)
    if (!cache) {
      cache = new Map(); heightCachesRef.current.set(heightCacheKey, cache)
      if (heightCachesRef.current.size > MAX_HEIGHT_CACHE_BUCKETS) heightCachesRef.current.delete(heightCachesRef.current.keys().next().value!)
    }
    return cache
  }, [heightCacheKey, toolRunVisibility])

  const thinkingVisibility = useStore($thinkingVisibility)
  const estimateRowHeight = useCallback((index: number) => {
    const row = virtualRows[index]!
    const base = estimatedMsgHeight(row.msg, cols, {
      compact: ui.compact, details: detailsVisible, leadGap: row.leadGap, railEnd: row.rail === 'end',
      subagentsVisible: subagentsDetailsVisible, thinkingExpanded: thinkingRowExpanded(thinkingVisibility, row.key),
      thinkingVisible: thinkingDetailsVisible, toolsVisible: toolsDetailsVisible,
      toolRunExpanded: i => toolRunExpanded(toolRunVisibility, `${row.key}:run${i}`), userPrompt: ui.theme.brand.prompt
    })
    if (!subagentsDetailsVisible) return base
    const cards = subagentCardRows(row.msg.subagents)
    if (!cards) return base
    const otherPaint = Boolean(row.msg.text) || (thinkingDetailsVisible && Boolean(row.msg.thinking?.trim())) || (toolsDetailsVisible && Boolean(row.msg.tools?.length))
    return base - (otherPaint ? 0 : 1) + cards
  }, [cols, detailsVisible, subagentsDetailsVisible, thinkingDetailsVisible, thinkingVisibility, toolsDetailsVisible, toolRunVisibility, ui.compact, ui.detailsMode, ui.detailsModeCommandOverride, ui.sections, ui.theme.brand.prompt, virtualRows])

  const syncHeightCache = useCallback((heights: ReadonlyMap<string, number>) => {
    for (const row of virtualRows) { const h = heights.get(row.key); if (h) heightCache.set(row.key, h) }
  }, [heightCache, virtualRows])

  const virtualHistory = useVirtualHistory(scrollRef, virtualRows, cols, {
    estimateHeight: estimateRowHeight, initialHeights: heightCache, liveTailActive: turnLiveTailActive, onHeightsChange: syncHeightCache
  })
  const scrollWithSelection = useCallback((delta: number) => scrollWithSelectionBy(delta, { scrollRef, selection }), [selection])

  const rpc: GatewayRpc = useCallback(
    async <T extends Record<string, any> = Record<string, any>>(method: string, params: Record<string, unknown> = {}, options: { reportError?: boolean } = {}) => {
      try {
        const result = asRpcResult<T>(await gw.request<T>(method, params))
        if (result) return result
        if (options.reportError !== false) sys(`error: invalid response: ${method}`)
      } catch (e) { if (options.reportError !== false) sys(`error: ${rpcErrorMessage(e)}`) }
      return null
    },
    [gw, sys]
  )
  const gateway = useMemo(() => ({ gw, rpc }), [gw, rpc])

  const exitWith = useCallback((reason: string, code: number) => { gw.kill(reason); exit(); process.exit(code) }, [exit, gw])
  const die = useCallback(() => exitWith('app.die', 0), [exitWith])
  const dieWithCode = useCallback((code: number) => exitWith(`app.dieWithCode:${code}`, code), [exitWith])

  const session = useSessionLifecycle({
    colsRef, composerActions, gw, panel, rpc, scrollRef, setHistoryItems, setLastUserMsg,
    setSessionStartedAt, setStickyPrompt, setTurnStartedAt, setVoiceProcessing, setVoiceRecording, sys
  })

  useEffect(() => {
    if (ui.busy) setTurnStartedAt(prev => prev ?? Date.now())
    else if (turnStartedAt != null) {
      const endedAt = Date.now()
      setLastTurnEndedAt(endedAt); setLastTurnDurationMs(endedAt - turnStartedAt); setTurnStartedAt(null)
    }
  }, [ui.busy, turnStartedAt])

  useConfigSync({ gw, setBellOnComplete, setVoiceEnabled, setVoiceRecordKey, sid: ui.sid })

  useEffect(() => {
    if (!ui.sid) { patchUiState({ liveSessionCount: 0, sessionTabs: [] }); return }
    let stopped = false, inFlight = false
    const refresh = () => {
      if (inFlight) return
      inFlight = true
      gw.request<SessionActiveListResponse>('session.active_list', { current_session_id: getUiState().sid })
        .then(raw => {
          const result = asRpcResult<SessionActiveListResponse>(raw)
          if (stopped || !result?.sessions) return
          const liveSessionCount = result.sessions.length, currentSid = getUiState().sid
          const sessionTitle = result.sessions.find(s => s.current || s.id === currentSid)?.title?.trim() ?? ''
          const sessionTabs = result.sessions.filter(s => (s.kind ?? 'main') === 'main').map(s => ({ id: s.id, status: s.status, title: s.title?.trim() ?? '' }))
          const prev = getUiState()
          const tabsChanged = prev.sessionTabs.length !== sessionTabs.length ||
            sessionTabs.some((t, i) => { const b = prev.sessionTabs[i]; return !b || b.id !== t.id || b.status !== t.status || b.title !== t.title })
          if (prev.liveSessionCount !== liveSessionCount || prev.sessionTitle !== sessionTitle || tabsChanged) {
            patchUiState({ liveSessionCount, sessionTitle, sessionTabs })
          }
        })
        .catch(() => {}).finally(() => { inFlight = false })
    }
    refresh()
    const timer = setInterval(refresh, 1500)
    return () => { stopped = true; clearInterval(timer) }
  }, [gw, ui.sid])

  const model = ui.info?.model ? configuredModelLabel(ui.info.model) : ''
  const marker = terminalActivityMarker({ disconnected: ui.disconnected, busy: ui.busy, waiting: Boolean(overlay.approval || overlay.sudo || overlay.secret || overlay.clarify) })
  const tabCwd = ui.info?.cwd
  useTerminalTitle(model ? composeTabTitle(marker, ui.sessionTitle, model, tabCwd ? shortCwd(tabCwd, 24) : '') : 'Xerxes')

  useEffect(() => {
    if (!ui.sid || !stdout) return
    let timer: ReturnType<typeof setTimeout> | undefined
    const onResize = () => {
      clearTimeout(timer)
      timer = setTimeout(() => { timer = undefined; if (scrollRef.current?.isSticky()) scrollRef.current.scrollToBottom() }, 100)
    }
    stdout.on('resize', onResize)
    return () => { clearTimeout(timer); stdout.off('resize', onResize) }
  }, [stdout, ui.sid])

  const answerClarify = useCallback((answer: ClarifyAnswerPayload) => {
    const clarify = overlay.clarify
    if (!clarify) return
    const label = toolTrailLabel('clarify'), isProviderFlow = clarify.source === 'provider'
    const { displayAnswer, hasAnswer, isMultiAnswerMap } = summarizeClarifyAnswer(answer, clarify.questions)

    if (!isProviderFlow) {
      turnController.turnTools = turnController.turnTools.filter(line => !sameToolTrailGroup(label, line))
      patchTurnState({ turnTrail: turnController.turnTools })
    }
    const payload = isMultiAnswerMap ? { answers: answer, request_id: clarify.requestId } : { answer, request_id: clarify.requestId }
    rpc<ClarifyRespondResponse>('clarify.respond', payload)
      .then(r => {
        if (!r || r.ok === false) { if (r) sys(`error: ${r.error || 'clarify response was rejected'}`); return }
        if (!isProviderFlow) {
          if (hasAnswer) {
            if (clarify.toolId) turnController.persistedToolIds.add(clarify.toolId)
            else turnController.persistedToolLabels.add(label)
            appendMessage({ kind: 'trail', role: 'system', text: '', tools: [buildToolTrailLine('clarify', clarify.question)] })
            appendMessage({ role: 'user', text: displayAnswer })
          } else {
            appendMessage({ role: 'system', text: formatAbandonedClarify(clarify.question, clarify.choices, 'cancelled') })
          }
        }
        if (clearClarifyOverlay(clarify.requestId) && hasAnswer) patchUiState({ status: 'running…' })
      })
      .catch(error => sys(`error: ${rpcErrorMessage(error)}`))
  }, [appendMessage, overlay.clarify, rpc, sys])

  const paste = useCallback((quiet = false) => {
    void attachClipboardImage({ sessionId: ui.sid }).then(outcome => { if (!outcome.attached && !quiet) sys(outcome.message) })
  }, [sys, ui.sid])
  clipboardPasteRef.current = paste

  const { dispatchQueuedSubmission, dispatchSubmission, send, submit } = useSubmission({
    appendMessage, composerActions, composerRefs, composerState, gw,
    maybeGoodVibes, removeMessage, setLastUserMsg, slashRef, submitRef, sys
  })

  useEffect(() => {
    if (!ui.sid || ui.busy || ui.switching || composerRefs.queueEditRef.current !== null || !composerRefs.queueRef.current.length) return
    const next = composerActions.dequeue()
    if (next) dispatchQueuedSubmission(next)
  }, [ui.sid, ui.busy, ui.switching, composerActions, composerRefs, dispatchQueuedSubmission])

  const { pagerPageSize } = useInputHandlers({
    actions: { answerClarify, appendMessage, die, dispatchQueuedSubmission, dispatchSubmission, getHistoryItems: () => historyItemsRef.current, guardBusySessionSwitch: session.guardBusySessionSwitch, newSession: session.newSession, sys },
    composer: { actions: composerActions, refs: composerRefs, state: composerState },
    gateway,
    terminal: { hasSelection, scrollRef, scrollWithSelection, selection, ...compactObj({ stdout }) },
    voice: { enabled: voiceEnabled, recordKey: voiceRecordKey, recording: voiceRecording, setProcessing: setVoiceProcessing, setRecording: setVoiceRecording, setVoiceEnabled, setVoiceTts },
    wheelStep: WHEEL_SCROLL_STEP
  })

  const onEvent = useMemo(() => createGatewayEventHandler({
    composer: { setInput: composerActions.setInput }, gateway, onSuperagentEvent: handleLocalSuperagentEvent,
    session: { STARTUP_RESUME_ID, colsRef, newSession: session.newSession, recoverSidRef, resetSession: session.resetSession, resumeById: session.resumeById, setCatalog },
    submission: { submitRef }, system: { bellOnComplete, ...compactObj({ stdout }), sys },
    transcript: { appendMessage, panel, setHistoryItems },
    voice: { setProcessing: setVoiceProcessing, setRecording: setVoiceRecording, setVoiceEnabled, setVoiceTts }
  }), [appendMessage, bellOnComplete, clearSelection, composerActions.setInput, gateway, panel, session.newSession, session.resetSession, session.resumeById, setVoiceEnabled, setVoiceProcessing, setVoiceRecording, stdout, submitRef, sys])
  onEventRef.current = onEvent

  useEffect(() => {
    const startGateway = () => void gw.start().catch((err: unknown) => {
      const message = formatBunDaemonStartupFailure(err)
      patchUiState({ status: `error: ${message}` }); sys(`error: ${message}`)
    })
    const handler = (ev: GatewayEvent) => onEventRef.current(ev)
    const closedHandler = () => {
      if (!gw.hasConnectionLease) turnController.reset()
      else patchTurnState({ networkRetrying: false, retryProgress: null })
      patchOverlayState({ approval: null, clarify: null, confirm: null, sudo: null, secret: null })
      const cur = getUiState()
      const plan = planGatewayRecovery(cur.sid, recoverSidRef.current, recoveryAtRef.current, Date.now(), cur.disconnected ? cur.info?.session_id ?? null : null)
      recoveryAtRef.current = plan.attempts
      patchUiState({ disconnected: true, busy: false, sid: null, status: 'gateway connection lost' })
      if (plan.recover && plan.sid) {
        recoverSidRef.current = plan.sid
        turnController.pushActivity('gateway connection lost · recovering session…', 'warn')
        sys(gw.hasConnectionLease ? 'gateway connection lost — recovering your session' : 'gateway connection lost — reopening saved state; live work may have been interrupted')
        return startGateway()
      }
      recoverSidRef.current = null
      turnController.pushActivity('gateway connection lost · /logs to inspect', 'error')
      sys('error: gateway connection lost')
    }
    gw.on('event', handler); gw.on('gateway.closed', closedHandler); gw.drain(); startGateway()
    return () => { gw.off('event', handler); gw.off('gateway.closed', closedHandler) }
  }, [gw, sys])

  useLongRunToolCharms()

  const slash = useMemo(() => createSlashHandler({
    composer: { enqueue: composerActions.enqueue, hasSelection, paste, queueRef: composerRefs.queueRef, selection, setInput: composerActions.setInput },
    gateway,
    local: { bellOnComplete, catalog, getHistoryItems: () => historyItemsRef.current, getLastUserMsg: () => lastUserMsgRef.current, maybeWarn, setBellOnComplete, setCatalog },
    session: { closeSession: session.closeSession, die, dieWithCode, guardBusySessionSwitch: session.guardBusySessionSwitch, newLiveSession: session.newLiveSession, newSession: session.newSession, resetVisibleHistory: session.resetVisibleHistory, resumeById: session.resumeById, setSessionStartedAt },
    slashFlightRef,
    transcript: { config, dispatch: dispatchSubmission, page, panel, send, setHistoryItems, sys, trimLastExchange: session.trimLastExchange },
    voice: { setVoiceEnabled, setVoiceRecordKey, setVoiceTts }
  }), [bellOnComplete, catalog, composerActions, config, composerRefs, die, dieWithCode, dispatchSubmission, gateway, hasSelection, maybeWarn, page, panel, paste, selection, send, session, sys])
  slashRef.current = slash

  const respondWith = useCallback((method: string, params: Record<string, unknown>, done: () => void) => rpc(method, params).then(r => r && done()), [rpc])
  const answerApproval = useCallback((choice: string, optionId?: string) => {
    const requestId = overlay.approval?.requestId
    if (!requestId) return
    return respondWith('approval.respond', { choice, ...compactObj({ option_id: optionId || undefined }), request_id: requestId, session_id: ui.sid }, () => {
      clearApprovalOverlay(requestId)
      patchTurnState({ outcome: choice === 'deny' || choice === 'reject' ? 'denied' : `approved (${choice})` })
      patchUiState({ status: 'running…' })
    })
  }, [overlay.approval?.requestId, respondWith, ui.sid])
  const answerSudo = useCallback((pw: string) => overlay.sudo && respondWith('sudo.respond', { password: pw, request_id: overlay.sudo.requestId }, () => { patchOverlayState({ sudo: null }); patchUiState({ status: 'running…' }) }), [overlay.sudo, respondWith])
  const answerSecret = useCallback((value: string) => overlay.secret && respondWith('secret.respond', { request_id: overlay.secret.requestId, value }, () => { patchOverlayState({ secret: null }); patchUiState({ status: 'running…' }) }), [overlay.secret, respondWith])
  const onModelSelect = useCallback((value: string) => { patchOverlayState({ modelPicker: false }); slashRef.current(`/model ${value}`) }, [])
  const onReasoningSelect = useCallback((value: string) => { patchOverlayState({ reasoningPicker: false }); slashRef.current(`/reasoning ${value}`) }, [])

  const closeLiveSession = useCallback(async (id: string) => {
    patchUiState({ status: 'closing session…' })
    try { const res = (await session.closeSession(id)) as null | SessionCloseResponse; patchUiState({ status: 'ready' }); return res }
    catch (e: unknown) { sys(`error: ${e instanceof Error ? e.message : String(e)}`); patchUiState({ status: 'ready' }); throw e }
  }, [session, sys])

  const newPromptSession = useCallback((prompt: string, modelArg?: string) => {
    void startPromptLiveSession({
      dispatchSubmission, maybeWarn, ...compactObj({ modelArg }), newLiveSession: session.newLiveSession,
      onModelSwitched: value => patchUiState(state => ({ ...state, info: state.info ? { ...state.info, model: value } : { model: value, skills: {}, tools: {} } })),
      prompt, rpc, sys
    })
  }, [dispatchSubmission, maybeWarn, rpc, session.newLiveSession, sys])

  const hasReasoning = useTurnSelector(state => Boolean(state.reasoning.trim()))
  const anyPanelVisible = SECTION_NAMES.some(s => sectionOf(s) !== 'hidden')
  const activityPanelVisible = sectionOf('activity') !== 'hidden'
  const showProgressArea = useTurnSelector(state =>
    anyPanelVisible
      ? Boolean(
          ui.busy || state.outcome || state.streamPendingTools.length ||
          state.streamSegments.some(seg => {
            const trailVisible = (thinkingDetailsVisible && Boolean(seg.thinking?.trim())) || ((toolsDetailsVisible || activityPanelVisible) && Boolean(seg.tools?.length))
            return seg.kind === 'trail' && !seg.text ? trailVisible : Boolean(seg.text?.trim()) || trailVisible
          }) ||
          state.subagents.length || state.tools.length || state.todos.length || state.turnTrail.length ||
          (thinkingDetailsVisible && hasReasoning) || state.activity.length
        )
      : state.activity.some(item => item.tone !== 'info')
  )

  const appActions = useMemo(() => ({
    activateLiveSession: session.activateLiveSession, closeLiveSession, answerApproval, answerClarify, answerSecret,
    answerSudo, clearSelection, newLiveSession: () => session.newLiveSession(), newPromptSession, onModelSelect,
    onReasoningSelect, resumeById: (id: string) => session.attachSavedSession(id), setStickyPrompt, sys
  }), [answerApproval, answerClarify, answerSecret, answerSudo, clearSelection, closeLiveSession, newPromptSession, onModelSelect, onReasoningSelect, session.activateLiveSession, session.attachSavedSession, session.newLiveSession, session.resumeById, sys])

  const appComposer = useMemo(() => ({
    cols, compIdx: composerState.compIdx, compReplace: composerState.compReplace, completions: composerState.completions,
    empty, handleTextPaste: composerActions.handleTextPaste, input: composerState.input, inputBuf: composerState.inputBuf,
    pagerPageSize, queueEditIdx: composerState.queueEditIdx, queuedDisplay: composerState.queuedDisplay,
    submit, updateInput: composerActions.setInput, voiceRecordKey
  }), [cols, composerActions, composerState, empty, pagerPageSize, submit, voiceRecordKey])

  const appProgress = useMemo(() => ({ showProgressArea }), [showProgressArea])
  const cwd = ui.info?.cwd || process.env.XERXES_PROJECT_DIR || process.env.XERXES_CWD || process.cwd()
  const gitBranch = useGitBranch(cwd)

  const appStatus = useMemo(() => ({
    cwdLabel: shortCwd(cwd, Math.max(24, Math.min(160, cols - 46))),
    goodVibesTick,
    lastTurnDurationMs: ui.sid ? lastTurnDurationMs : null,
    lastTurnEndedAt: ui.sid ? lastTurnEndedAt : null,
    sessionStartedAt: ui.sid ? sessionStartedAt : null,
    showStickyPrompt: !!stickyPrompt,
    statusColor: statusColorOf(ui.status, theme.color),
    stickyPrompt,
    turnStartedAt: ui.sid ? turnStartedAt : null,
    voiceLabel: voiceRecording ? '● REC' : voiceProcessing ? '◉ STT' : `voice ${voiceEnabled ? 'on' : 'off'}${voiceTts ? ' [tts]' : ''}`
  }), [cols, cwd, gitBranch, goodVibesTick, lastTurnDurationMs, lastTurnEndedAt, sessionStartedAt, stickyPrompt, theme, turnStartedAt, ui, voiceEnabled, voiceProcessing, voiceRecording, voiceTts])

  const appTranscript = useMemo(() => ({ historyItems: visibleHistoryItems, scrollRef, virtualHistory, virtualRows }), [virtualHistory, virtualRows, visibleHistoryItems])

  return { appActions, appComposer, appProgress, appStatus, appTranscript, gateway }
}
