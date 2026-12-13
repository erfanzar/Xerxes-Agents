// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { writeFileSync } from 'node:fs'

import { type RefObject, useCallback, useRef } from 'react'

import { compactObj, trimStr } from '../../client/wireSchema.js'
import { buildSetupRequiredSections, SETUP_REQUIRED_TITLE } from '../content/setup.js'
import { introMsg, toTranscriptMessages } from '../domain/messages.js'
import { subagentProgressFromSnapshot } from '../domain/subagentProgress.js'
import { ZERO } from '../domain/usage.js'
import { looksLikeInternalUserPrompt } from '../gatewayAdapter.js'
import type { GatewayClient } from '../gatewayClient.js'
import type {
  SessionActivateResponse, SessionCreateResponse, SessionInflightTurn,
  SessionResumeResponse, SessionTitleResponse, SetupStatusResponse, SubagentSnapshotPayload
} from '../gatewayTypes.js'
import { capTranscriptHistory } from '../lib/messages.js'
import { asRpcResult } from '../lib/rpc.js'
import { releaseTerminalCaches } from '../lib/terminalRuntime.opentui.js'
import type { ScrollBoxHandle } from '../lib/terminalTypes.js'
import type { Msg, PanelSection, SessionInfo, SubagentProgress, Usage } from '../types.js'
import type { ComposerActions, GatewayRpc, StateSetter } from './interfaces.js'
import { patchOverlayState } from './overlayStore.js'
import { restoreSessionSnapshot } from './spawnHistoryStore.js'
import { turnController } from './turnController.js'
import { beginTurnPulse, patchTurnState } from './turnStore.js'
import { getUiState, patchUiState } from './uiStore.js'
import { hydrateSwarmSession } from './useSwarmSync.js'

const NON_TERMINAL_STATUSES = new Set<SubagentProgress['status']>(['queued', 'running'])
const usageFrom = (info: null | SessionInfo): Usage => (info?.usage ? { ...ZERO, ...info.usage } : ZERO)
const statusFromLiveSession = (status?: string, running = false) =>
  status === 'waiting' ? 'waiting for input…' : status === 'starting' ? 'starting agent…' : running || status === 'working' ? 'running…' : 'ready'

export const writeActiveSessionFile = (sessionId: null | string, file = process.env.XERXES_TUI_ACTIVE_SESSION_FILE) => {
  if (!file || !sessionId) return
  try { writeFileSync(file, JSON.stringify({ session_id: sessionId }), { mode: 0o600 }) } catch { /* best-effort */ }
}

export const liveSessionInflightMessages = (inflight?: null | SessionInflightTurn): Msg[] => {
  const user = String(inflight?.user ?? '').trim()
  return user && !looksLikeInternalUserPrompt(user) ? [{ role: 'user', text: user }] : []
}

export const hydrateLiveSessionInflight = (inflight?: null | SessionInflightTurn) => {
  const assistant = String(inflight?.assistant ?? '')
  if (inflight?.streaming) turnController.hydrateInflightTrail({ thinking: inflight.thinking, tools: inflight.tools })
  if (assistant || inflight?.streaming) turnController.hydrateStreamingText(assistant)
}

const subagentTrailFromSnapshots = (snapshots: SubagentSnapshotPayload[] | undefined, sessionId: string, running: boolean): Msg | null => {
  if (!snapshots?.length) return null
  const subagents = snapshots.map((row, i) => subagentProgressFromSnapshot(row, i))
  const live = running ? subagents.filter(item => NON_TERMINAL_STATUSES.has(item.status)) : []
  const liveIds = new Set(live.map(item => item.id))
  const archived = liveIds.size ? subagents.filter(item => !liveIds.has(item.id)) : subagents
  turnController.hydrateSubagents(live)
  if (!archived.length) return null
  restoreSessionSnapshot(archived, { sessionId, startedAt: null })
  return { kind: 'trail', role: 'system', subagents: archived, text: '' }
}

const seedTurnClock = (inflight: null | SessionInflightTurn | undefined, running: boolean, setTurnStartedAt?: StateSetter<null | number>) => {
  const startedAt = inflight?.started_at
  if (!running || typeof startedAt !== 'number' || !Number.isFinite(startedAt) || startedAt <= 0) return
  const startedMs = startedAt * 1000
  beginTurnPulse(startedMs); setTurnStartedAt?.(startedMs)
}

export const trimLastExchange = (items: Msg[]): Msg[] => {
  const start = items.findLastIndex(item => item.role === 'user')
  if (start < 0) return items
  let keepFrom = items.length
  while (keepFrom > start + 1 && items[keepFrom - 1]?.kind === 'slash') keepFrom--
  return [...items.slice(0, start), ...items.slice(keepFrom)]
}

export interface UseSessionLifecycleOptions {
  colsRef: { current: number }; composerActions: ComposerActions; gw: GatewayClient
  panel: (title: string, sections: PanelSection[]) => void; rpc: GatewayRpc
  scrollRef: RefObject<null | ScrollBoxHandle>; setHistoryItems: StateSetter<Msg[]>
  setLastUserMsg: StateSetter<string>; setSessionStartedAt: StateSetter<number>
  setStickyPrompt: StateSetter<string>; setTurnStartedAt?: StateSetter<null | number>
  setVoiceProcessing: StateSetter<boolean>; setVoiceRecording: StateSetter<boolean>; sys: (text: string) => void
}

type AttachableResponse = SessionActivateResponse | SessionResumeResponse

export function useSessionLifecycle(opts: UseSessionLifecycleOptions) {
  const {
    colsRef, composerActions, gw, panel, rpc, scrollRef, setHistoryItems,
    setLastUserMsg, setSessionStartedAt, setStickyPrompt, setTurnStartedAt,
    setVoiceProcessing, setVoiceRecording, sys
  } = opts
  const switchGenRef = useRef(0)
  const clientSwitchTailRef = useRef<Promise<void>>(Promise.resolve())

  const runClientSwitch = useCallback(<T,>(gen: number, request: () => Promise<T>): Promise<null | T> => {
    const queued = clientSwitchTailRef.current.then(() => (gen === switchGenRef.current ? request() : null))
    clientSwitchTailRef.current = queued.then(() => undefined, () => undefined)
    return queued
  }, [])

  const beginSwitch = useCallback(() => { patchUiState({ switching: true }); return ++switchGenRef.current }, [])
  const settleSwitch = useCallback((gen: number) => {
    if (gen !== switchGenRef.current) return
    composerActions.releaseSwitchHold()
    if (getUiState().switching) patchUiState({ switching: false })
  }, [composerActions])

  const closeSession = useCallback(async (_targetSid?: null | string) => null, [])

  const ensureSetup = useCallback(async (gen: number) => {
    const setup = await rpc<SetupStatusResponse>('setup.status', {})
    if (gen !== switchGenRef.current) return false
    if (setup?.provider_configured === false) {
      panel(SETUP_REQUIRED_TITLE, buildSetupRequiredSections())
      patchUiState({ status: 'setup required' })
      return false
    }
    return true
  }, [panel, rpc])

  const resetSession = useCallback(() => {
    turnController.fullReset()
    setVoiceRecording(false); setVoiceProcessing(false)
    patchUiState({ acpBinding: null, disconnected: false, info: null, sessionTitle: '', sid: null, usage: ZERO })
    setHistoryItems([]); setLastUserMsg(''); setStickyPrompt(''); composerActions.setPasteSnips([])
    releaseTerminalCaches('half')
  }, [composerActions, setHistoryItems, setLastUserMsg, setStickyPrompt, setVoiceProcessing, setVoiceRecording])

  const resetVisibleHistory = useCallback((info: null | SessionInfo = null) => {
    turnController.idle(); turnController.clearReasoning()
    turnController.turnTools = []; turnController.persistedToolLabels.clear()
    setHistoryItems(info ? [introMsg(info)] : []); setStickyPrompt(''); setLastUserMsg('')
    composerActions.setPasteSnips([]); patchTurnState({ activity: [] })
    patchUiState({ info, usage: usageFrom(info) })
  }, [composerActions, setHistoryItems, setLastUserMsg, setStickyPrompt])

  const createSessionFor = useCallback(
    async (gen: number, msg?: string, title?: string, keepCurrent = false, agentPreset?: string) => {
      if (!(await ensureSetup(gen))) return null
      if (!keepCurrent) { await closeSession(getUiState().sid); if (gen !== switchGenRef.current) return null }
      const r = await runClientSwitch(gen, () =>
        rpc<SessionCreateResponse>('session.create', { cols: colsRef.current, ...compactObj({ agent_id: trimStr(agentPreset) }) })
      )
      if (gen !== switchGenRef.current) return null
      if (!r) { patchUiState({ status: 'ready' }); return null }

      const info = r.info ?? null, requestedTitle = title?.trim() ?? ''
      composerActions.activateSessionQueue(r.session_id)
      resetSession(); setSessionStartedAt(Date.now()); writeActiveSessionFile(r.session_id)
      patchUiState({
        acpBinding: info?.acp_binding ?? null, info, sessionTitle: requestedTitle, sid: r.session_id,
        status: info?.version ? 'ready' : 'starting agent…', switching: false, usage: usageFrom(info)
      })
      if (info) setHistoryItems([introMsg(info)])
      if (info?.credential_warning) sys(`warning: ${info.credential_warning}`)
      if (info?.config_warning) sys(`warning: ${info.config_warning}`)
      if (msg) sys(msg)
      if (requestedTitle) {
        rpc<SessionTitleResponse>('session.title', { session_id: r.session_id, title: requestedTitle })
          .then(res => {
            if (res && getUiState().sid === r.session_id) {
              sys(`session title set: ${(res.title ?? requestedTitle).trim()}${res.pending ? ' (queued while session initializes)' : ''}`)
            }
          })
          .catch((err: unknown) => {
            if (getUiState().sid === r.session_id) sys(`warning: failed to set session title: ${err instanceof Error ? err.message : String(err)}`)
          })
      }
      return r.session_id
    },
    [closeSession, colsRef, composerActions, ensureSetup, resetSession, rpc, runClientSwitch, setHistoryItems, setSessionStartedAt, sys]
  )

  const startNewSession = useCallback(async (msg?: string, title?: string, keepCurrent = false, agentPreset?: string) => {
    const gen = beginSwitch()
    try { return await createSessionFor(gen, msg, title, keepCurrent, agentPreset) } finally { settleSwitch(gen) }
  }, [beginSwitch, createSessionFor, settleSwitch])

  const newSession = useCallback((msg?: string, title?: string, agentPreset?: string) => startNewSession(msg, title, false, agentPreset), [startNewSession])
  const newLiveSession = useCallback((msg = 'new live session started', title?: string) => {
    patchOverlayState({ sessions: false }); return startNewSession(msg, title, true)
  }, [startNewSession])

  const commitSessionAttach = useCallback(
    (attach: { gen: number; kind: 'activate' | 'resume'; keepCurrent?: boolean; preserveView?: boolean; previousSid: null | string; request: () => Promise<AttachableResponse> }) => {
      const { gen, kind, keepCurrent, preserveView, previousSid, request } = attach
      let held: null | string = null
      return runClientSwitch(gen, request)
        .then(raw => {
          const r = asRpcResult<AttachableResponse>(raw)
          if (gen !== switchGenRef.current) { if (r?.recovery_pending) gw.discardSessionRecovery(r.session_id); return }
          if (!r) { gw.discardSessionRecovery(); sys(`error: invalid response: session.${kind}`); return patchUiState({ status: 'ready' }) }
          if (r.recovery_pending) held = r.session_id

          const info = r.info ?? null
          const running = Boolean(r.running || r.status === 'working' || r.status === 'waiting')
          const recovering = kind === 'resume' && preserveView === true && (previousSid ?? getUiState().info?.session_id) === r.session_id
          const replaying = recovering && (r as SessionResumeResponse).reconnected === true
          const scrollPos = recovering ? scrollRef.current?.getScrollTop() : undefined
          const followedBottom = recovering ? scrollRef.current?.isSticky() : true

          composerActions.activateSessionQueue(r.session_id)
          if (!replaying) { if (recovering) turnController.fullReset(true); else resetSession() }
          setSessionStartedAt(r.started_at ? r.started_at * 1000 : Date.now())
          seedTurnClock(r.inflight, running, setTurnStartedAt)
          if (!replaying) {
            const subagentTrail = subagentTrailFromSnapshots(r.subagent_snapshots, r.session_id, running)
            const transcript = [...toTranscriptMessages(r.messages), ...(subagentTrail ? [subagentTrail] : []), ...liveSessionInflightMessages(r.inflight)]
            setHistoryItems(capTranscriptHistory(info ? [introMsg(info), ...transcript] : transcript))
          }
          writeActiveSessionFile(kind === 'activate' ? ((r as SessionActivateResponse).session_key ?? r.session_id) : ((r as SessionResumeResponse).resumed ?? r.session_id))
          patchUiState({
            acpBinding: info?.acp_binding ?? null, disconnected: false, busy: running, info,
            ...(r.title !== undefined ? { sessionTitle: r.title } : replaying ? {} : { sessionTitle: '' }),
            sid: r.session_id, status: statusFromLiveSession(r.status, running), switching: false, usage: usageFrom(info)
          })
          if (!replaying) { hydrateLiveSessionInflight(r.inflight); turnController.recordTodos(r.todos) }
          void hydrateSwarmSession(gw, r.session_id)
          held = null
          if (r.recovery_pending) gw.finishSessionRecovery(r.session_id)
          if (recovering) patchTurnState(s => ({ ...s, activity: s.activity.filter(i => i.text !== 'gateway connection lost · recovering session…') }))
          if (kind === 'resume' && !keepCurrent && previousSid && previousSid !== r.session_id) void closeSession(previousSid)
          setTimeout(() => {
            if (gen !== switchGenRef.current) return
            if (recovering && !followedBottom && scrollPos !== undefined) scrollRef.current?.scrollTo(scrollPos)
            else scrollRef.current?.scrollToBottom()
          }, 0)
        })
        .catch((e: Error) => {
          if (held) gw.discardSessionRecovery(held)
          if (gen !== switchGenRef.current) return
          if (kind === 'resume' && preserveView && /saved conversation is missing/i.test(e.message)) {
            sys('The runtime restarted and this chat had no finished turn, so it was not saved. Started a new chat; /daemon status shows why the runtime restarted.')
            void newSession(); return
          }
          sys(`error: ${e.message}`); patchUiState({ status: 'ready' })
        })
    },
    [closeSession, composerActions, gw, newSession, resetSession, runClientSwitch, scrollRef, setHistoryItems, setSessionStartedAt, setTurnStartedAt, sys]
  )

  const activateLiveSession = useCallback((id: string) => {
    patchOverlayState({ sessions: false })
    if (id === getUiState().sid) return
    const gen = beginSwitch()
    patchUiState({ status: 'switching session…' })
    void commitSessionAttach({
      gen, kind: 'activate', previousSid: null,
      request: () => gw.request<SessionActivateResponse>('session.activate', { session_id: id })
    }).finally(() => settleSwitch(gen))
  }, [beginSwitch, commitSessionAttach, gw, settleSwitch])

  const resumeById = useCallback((id: string, options: { keepCurrent?: boolean; preserveView?: boolean } = {}) => {
    const gen = beginSwitch()
    patchOverlayState({ sessions: false }); patchUiState({ status: 'resuming…' })
    void ensureSetup(gen).then(ok => {
      if (!ok) return
      return commitSessionAttach({
        gen, kind: 'resume', previousSid: getUiState().sid, ...compactObj(options),
        request: () => gw.request<SessionResumeResponse>('session.resume', { cols: colsRef.current, session_id: id, ...(options.preserveView ? { preserve_view: true } : {}) })
      })
    }).finally(() => settleSwitch(gen))
  }, [beginSwitch, colsRef, commitSessionAttach, ensureSetup, gw, settleSwitch])

  const attachSavedSession = useCallback((id: string) => resumeById(id, { keepCurrent: true }), [resumeById])
  const guardBusySessionSwitch = useCallback((what = 'switch sessions') => {
    if (!getUiState().busy) return false
    sys(`interrupt the current turn before trying to ${what}`)
    return true
  }, [sys])

  return {
    activateLiveSession, attachSavedSession, closeSession, guardBusySessionSwitch,
    newLiveSession, newSession, resetSession, resetVisibleHistory, resumeById, trimLastExchange
  }
}
