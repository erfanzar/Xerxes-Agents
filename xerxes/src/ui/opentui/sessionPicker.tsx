// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { KeyEvent } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useGateway } from '../app/gatewayContext.js'
import type { AppLayoutActions } from '../app/interfaces.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId, $uiTheme, patchUiState } from '../app/uiStore.js'
import { type NocturneState, stateSkin } from '../domain/nocturne.js'
import type {
  BackgroundStartResponse, GatewayTranscriptMessage, LiveSessionStatus, PromptSubmitResponse,
  SessionActiveItem, SessionActiveListResponse, SessionListItem, SessionListResponse,
  SessionPeekResponse, SessionSteerResponse
} from '../gatewayTypes.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { compactPreview as compact } from '../lib/text.js'
import type { Theme } from '../theme.js'
import { GroupCaption } from './nocturne.js'
import { applyTextEditKey, BOLD, clampIndex, consumeKey, cycleList, decodePasteText, isPlainKey, useAliveRef } from './overlayKit.js'
import { DrawerTabBar, InlineSearchRow, KeyboardFooter, type DrawerTab, type KeyboardHint } from './pickerChrome.js'

const POLL_MS = 1_500, PAGE_SIZE_MAX = 10
export type SessionPickerActions = Pick<AppLayoutActions, 'activateLiveSession' | 'resumeById'>
export interface SessionPickerProps { actions: SessionPickerActions; currentSessionId?: null | string; onCancel?: () => void; t?: Theme }

type SessionTab = 'all' | 'active' | 'saved'
type SessionGroup = 'needs-input' | 'working' | 'review' | 'saved'
type SessionRow =
  | { group: SessionGroup; id: string; item: SessionActiveItem; kind: 'live' }
  | { group: SessionGroup; id: string; item: SessionListItem; kind: 'saved' }
interface PeekState { inflight?: null | { assistant?: string; user?: string }; messages: GatewayTranscriptMessage[]; rowId: string; status: LiveSessionStatus }

const SESSION_TABS: readonly DrawerTab[] = [{ id: 'all', label: 'All' }, { id: 'active', label: 'Active' }, { id: 'saved', label: 'Saved' }]
const TAB_ORDER: readonly SessionTab[] = ['all', 'active', 'saved']
const GROUP_LABEL: Record<SessionGroup, string> = { 'needs-input': 'NEEDS INPUT', review: 'READY TO REVIEW', saved: 'SAVED CHATS', working: 'WORKING' }
const GROUP_STATE: Record<SessionGroup, NocturneState> = { 'needs-input': 'needsInput', review: 'done', saved: 'working', working: 'working' }
const GROUP_RANK: Record<SessionGroup, number> = { 'needs-input': 0, working: 1, review: 2, saved: 3 }
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'] as const

export const sessionRowAccent = (group: SessionGroup, t: Theme): string | undefined => (group === 'needs-input' ? t.color.accent : undefined)
const shortId = (id: string) => (id.length > 10 ? `${id.slice(0, 9)}…` : id)
const shortModel = (model = '') => model.replace(/^.*\//, '') || ''
const padStartCols = (value: string, cols: number) => { const w = stringWidth(value); return w >= cols ? value : `${' '.repeat(cols - w)}${value}` }
const fitRowTitle = (text: string, maxCols: number) => (maxCols <= 1 ? '' : compact(text, maxCols))

function isListedConversation(item: SessionActiveItem | SessionListItem): boolean {
  if (item.kind?.trim().toLowerCase() === 'subagent' || item.subagent_id?.trim()) return false
  const status = item.status?.trim().toLowerCase() ?? 'idle'
  if (status === 'working' || status === 'starting' || status === 'waiting' || (item.message_count ?? 0) > 0) return true
  return Boolean(item.title?.trim() || item.preview?.trim() || ('activity' in item && item.activity?.trim()))
}

const isCurrentRow = (row: SessionRow, effectiveSessionId: null | string | undefined) =>
  (row.kind === 'live' && Boolean(row.item.current)) || (Boolean(effectiveSessionId) && row.id === effectiveSessionId)

function conversationTitle(item: SessionActiveItem | SessionListItem, isCurrent = false): string {
  const explicit = item.title?.trim()
  if (explicit) return explicit
  if ('activity' in item && item.activity?.trim()) return compact(item.activity.trim(), 72)
  return isCurrent ? 'Current conversation' : `Conversation ${shortId(item.id)}`
}

function relativeAge(timestamp?: number): string {
  if (!timestamp) return ''
  const min = Math.floor(Math.max(0, Date.now() / 1000 - timestamp) / 60)
  if (min < 1) return 'just now'
  if (min < 60) return `${min}m ago`
  const hr = Math.floor(min / 60), day = Math.floor(hr / 24)
  if (hr < 24) return `${hr}h ago`
  if (day < 7) return `${day}d ago`
  const date = new Date(timestamp * 1000)
  return `${MONTHS[date.getMonth()] ?? 'Jan'} ${date.getDate()}`
}

const groupForLive = (status: LiveSessionStatus): SessionGroup =>
  status === 'waiting' ? 'needs-input' : status === 'starting' || status === 'working' ? 'working' : 'review'

const buildSessionRows = (active: readonly SessionActiveItem[], saved: readonly SessionListItem[]): SessionRow[] => [
  ...active.map(item => ({ group: groupForLive(item.status), id: item.id, item, kind: 'live' as const })),
  ...saved.map(item => ({ group: 'saved' as const, id: item.id, item, kind: 'saved' as const })),
].sort((a, b) => GROUP_RANK[a.group] - GROUP_RANK[b.group])

function previewLines(peek: PeekState, width: number, maxRows: number): string[] {
  const lines = peek.messages
    .filter(m => m.text?.trim() || m.thinking?.trim() || m.error?.trim())
    .map(m => {
      const role = m.role === 'assistant' ? 'assistant' : m.role === 'user' ? 'you' : m.role
      const text = m.text?.trim() || m.thinking?.trim() || m.error?.trim() || ''
      return `${role}: ${compact(text, Math.max(12, width - role.length - 8))}`
    })
  const inflight = peek.inflight?.assistant?.trim()
  if (inflight) lines.push(`assistant: ${compact(inflight, Math.max(12, width - 15))}`)
  return lines.length ? lines.slice(-Math.max(1, maxRows)) : ['No messages to preview']
}

/** Exported for the assembled-screen test; keeps legacy grouped-row shape working cleanly. */
export function SessionListRow({ onSelect, counts, firstInGroup, maxLabelWidth, row, selected, t }: {
  compactMode?: boolean; onSelect?: () => void; roomy?: boolean; counts: Record<SessionGroup, number>
  firstInGroup: boolean; maxLabelWidth: number; row: SessionRow; selected: boolean; t: Theme
}) {
  const current = row.kind === 'live' && Boolean(row.item.current)
  const age = relativeAge(row.kind === 'live' ? row.item.last_active ?? row.item.started_at : row.item.last_message_at ?? row.item.started_at)
  const right = `${row.item.message_count ?? 0} msgs${age ? `  ${age}` : ''}`
  return (
    <>
      {firstInGroup ? (
        <box flexShrink={0} height={1} paddingLeft={1} paddingRight={1} width="100%">
          <GroupCaption count={counts[row.group]} label={GROUP_LABEL[row.group]} t={t} tone={stateSkin(GROUP_STATE[row.group], t.ds).dot} width={maxLabelWidth} />
        </box>
      ) : null}
      <box flexDirection="row" flexShrink={0} height={1} onMouseDown={onSelect} paddingLeft={1} paddingRight={1} width="100%">
        <box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <text flexShrink={0} truncate width="100%" wrapMode="none">
            <span attributes={selected ? BOLD : undefined} fg={t.color.accent}>{selected ? '> ' : '  '}</span>
            {current ? <span attributes={BOLD} fg={selected ? t.ds.strong : t.color.accent}>{'[CURRENT] '}</span> : null}
            <span attributes={selected ? BOLD : undefined} fg={selected ? t.ds.strong : t.color.text}>{fitRowTitle(conversationTitle(row.item, current), Math.max(8, maxLabelWidth - right.length - 14))}</span>
          </text>
        </box>
        <box flexShrink={0}><text fg={t.ds.meta} flexShrink={0}>{`  ${right}`}</text></box>
      </box>
    </>
  )
}

export function SessionPicker({ actions, currentSessionId, onCancel, t: suppliedTheme }: SessionPickerProps) {
  const { gw } = useGateway(), storeSessionId = useStore($uiSessionId), storeTheme = useStore($uiTheme)
  const { height: terminalHeight, width: terminalWidth } = useTerminalDimensions()
  const width = Math.max(20, terminalWidth), t = suppliedTheme ?? storeTheme
  const effectiveSessionId = currentSessionId === undefined ? storeSessionId : currentSessionId

  const [activeSessions, setActiveSessions] = useState<SessionActiveItem[]>([])
  const [savedSessions, setSavedSessions] = useState<SessionListItem[]>([])
  const [tab, setTab] = useState<SessionTab>('all'), [search, setSearch] = useState(''), [dispatching, setDispatching] = useState(false)
  const [draft, setDraft] = useState(''), [error, setError] = useState(''), [loading, setLoading] = useState(true)
  const [notice, setNotice] = useState(''), [peek, setPeek] = useState<null | PeekState>(null), [selected, setSelected] = useState(0), [submitting, setSubmitting] = useState(false)
  const lastActive = useRef<SessionActiveItem[]>([]), lastSaved = useRef<SessionListItem[]>([])
  const searchRef = useRef(''), draftRef = useRef(''), selectedIdRef = useRef('')
  const alive = useAliveRef(), closedRef = useRef(false), peekGenRef = useRef(0), pendingPeekIdRef = useRef('')

  const invalidatePeek = useCallback(() => { peekGenRef.current += 1; pendingPeekIdRef.current = '' }, [])
  const setSearchVal = useCallback((next: string) => { searchRef.current = next; setSearch(next) }, [])
  const setDraftVal = useCallback((next: string) => { draftRef.current = next; setDraft(next) }, [])
  const close = useCallback(() => { closedRef.current = true; invalidatePeek(); patchOverlayState({ sessions: false }); onCancel?.() }, [invalidatePeek, onCancel])

  useEffect(() => () => { invalidatePeek() }, [invalidatePeek])

  const refresh = useCallback(async () => {
    const [liveRes, histRes] = await Promise.allSettled([
      gw.request<SessionActiveListResponse>('session.active_list', { current_session_id: effectiveSessionId }),
      gw.request<SessionListResponse>('session.list', { kind: 'main', limit: 0 }),
    ])
    const errs: string[] = []
    let nextActive = lastActive.current, nextSaved = lastSaved.current
    if (liveRes.status === 'fulfilled') {
      const p = asRpcResult<SessionActiveListResponse>(liveRes.value)
      if (Array.isArray(p?.sessions)) nextActive = p.sessions.filter(isListedConversation)
      else errs.push('invalid response: session.active_list')
    } else errs.push(`live chats: ${rpcErrorMessage(liveRes.reason)}`)
    if (histRes.status === 'fulfilled') {
      const p = asRpcResult<SessionListResponse>(histRes.value)
      if (Array.isArray(p?.sessions)) nextSaved = p.sessions.filter(isListedConversation)
      else errs.push('invalid response: session.list')
    } else errs.push(`saved chats: ${rpcErrorMessage(histRes.reason)}`)

    lastActive.current = nextActive; lastSaved.current = nextSaved
    const seen = new Set(nextActive.map(s => s.id))
    nextSaved = nextSaved.filter(s => (seen.has(s.id) ? false : (seen.add(s.id), true)))
    if (alive.current) {
      setActiveSessions(nextActive); setSavedSessions(nextSaved)
      setError(errs.length ? `list may be stale · ${errs.join(' · ')}` : ''); setLoading(false)
    }
    return { active: nextActive, saved: nextSaved }
  }, [alive, effectiveSessionId, gw])

  useEffect(() => {
    let stopped = false, inFlight = false, initialized = false
    const poll = () => {
      if (stopped || inFlight) return
      inFlight = true
      void refresh().then(({ active, saved }) => {
        if (stopped || initialized) return
        initialized = true
        const all = buildSessionRows(active, saved)
        const initial = Math.max(0, all.findIndex(r => isCurrentRow(r, effectiveSessionId)))
        selectedIdRef.current = all[initial]?.id ?? ''; setSelected(initial)
      }).finally(() => { inFlight = false })
    }
    poll()
    const timer = setInterval(poll, POLL_MS)
    timer.unref?.()
    return () => { stopped = true; clearInterval(timer) }
  }, [effectiveSessionId, refresh])

  const allRows = useMemo(() => buildSessionRows(activeSessions, savedSessions), [activeSessions, savedSessions])
  const tabRows = useMemo(() => (tab === 'active' ? allRows.filter(r => r.kind === 'live') : tab === 'saved' ? allRows.filter(r => r.kind === 'saved') : allRows), [allRows, tab])
  const rows = useMemo(() => {
    const trimmed = search.trim()
    if (!trimmed) return tabRows
    const m = /^title:(.*)$/i.exec(trimmed)
    if (m) {
      const needle = (m[1] ?? '').trim()
      return needle ? fuzzyRank(tabRows, needle, r => conversationTitle(r.item, isCurrentRow(r, effectiveSessionId))).map(e => e.item) : tabRows
    }
    return fuzzyRank(tabRows, trimmed, r => `${conversationTitle(r.item, isCurrentRow(r, effectiveSessionId))} ${r.id} ${r.kind === 'live' ? `${shortModel(r.item.model)} ${r.item.activity ?? ''}` : ''}`).map(e => e.item)
  }, [effectiveSessionId, search, tabRows])

  useEffect(() => {
    const selOk = !selectedIdRef.current || rows.some(r => r.id === selectedIdRef.current)
    const pendOk = !pendingPeekIdRef.current || rows.some(r => r.id === pendingPeekIdRef.current)
    const peekOk = !peek || allRows.some(r => r.id === peek.rowId)
    if (!selOk || !pendOk || !peekOk) invalidatePeek()
    setSelected(idx => {
      const preserved = rows.findIndex(r => r.id === selectedIdRef.current)
      const next = preserved >= 0 ? preserved : clampIndex(idx, rows.length)
      selectedIdRef.current = rows[next]?.id ?? ''
      return next
    })
    if (!peekOk) setPeek(null)
  }, [allRows, invalidatePeek, peek, rows])

  const select = useCallback((next: number | ((index: number) => number)) => {
    setSelected(idx => {
      const clamped = clampIndex(typeof next === 'function' ? next(idx) : next, rows.length)
      const nextId = rows[clamped]?.id ?? ''
      if (nextId !== selectedIdRef.current) { invalidatePeek(); setNotice('') }
      selectedIdRef.current = nextId
      return clamped
    })
  }, [invalidatePeek, rows])

  const attach = useCallback(() => {
    const row = rows[selected]
    if (!row) return
    close()
    if (row.kind === 'live') actions.activateLiveSession(row.item.id)
    else actions.resumeById(row.item.id)
  }, [actions, close, rows, selected])

  const openPeek = useCallback(() => {
    const row = rows[selected]
    if (closedRef.current || !row) return
    const gen = ++peekGenRef.current
    pendingPeekIdRef.current = ''
    if (row.kind === 'saved') { setNotice('Attach to a saved chat to inspect or reply.'); return }
    pendingPeekIdRef.current = row.item.id; setNotice('loading preview…')
    void gw.request<SessionPeekResponse>('session.peek', { session_id: row.item.id })
      .then(raw => {
        if (closedRef.current || !alive.current || gen !== peekGenRef.current) return
        const res = asRpcResult<SessionPeekResponse>(raw)
        if (!res?.messages || !res.status) throw new Error('invalid response: session.peek')
        pendingPeekIdRef.current = ''
        setPeek({ inflight: res.inflight, messages: res.messages, rowId: row.item.id, status: res.status })
        setNotice('')
      })
      .catch(cause => { if (alive.current && gen === peekGenRef.current) { pendingPeekIdRef.current = ''; setNotice(`preview failed: ${rpcErrorMessage(cause)}`) } })
  }, [alive, gw, rows, selected])

  const submitDraft = useCallback(() => {
    const text = draftRef.current.trim()
    if (!text || submitting) return
    setSubmitting(true); setError('')
    if (peek) {
      if (peek.status === 'waiting') { setNotice('This chat needs structured input. Attach to answer it.'); setSubmitting(false); return }
      const method = peek.status === 'working' || peek.status === 'starting' ? 'session.steer' : 'prompt.submit'
      void gw.request<PromptSubmitResponse | SessionSteerResponse>(method, { session_id: peek.rowId, text })
        .then(raw => {
          const res = asRpcResult<PromptSubmitResponse | SessionSteerResponse>(raw)
          if (res?.ok === false || (res && 'status' in res && res.status === 'rejected')) throw new Error('the running chat rejected that instruction')
          setDraftVal(''); setNotice(method === 'session.steer' ? 'instruction sent to running chat' : 'reply sent'); void refresh()
        })
        .catch(cause => setError(rpcErrorMessage(cause)))
        .finally(() => setSubmitting(false))
      return
    }
    void gw.request<BackgroundStartResponse>('prompt.background', { session_id: effectiveSessionId, text })
      .then(raw => {
        const res = asRpcResult<BackgroundStartResponse>(raw)
        if (!res?.task_id) throw new Error('invalid response: prompt.background')
        patchUiState(s => ({ ...s, bgTasks: new Set(s.bgTasks).add(res.task_id!) }))
        setDraftVal(''); setDispatching(false); setNotice(`dispatched ${shortId(res.task_id)}`); void refresh()
      })
      .catch(cause => setError(rpcErrorMessage(cause)))
      .finally(() => setSubmitting(false))
  }, [effectiveSessionId, gw, peek, refresh, setDraftVal, submitting])

  const maxDrawerHeight = Math.max(8, Math.min(terminalHeight, 16)), padTop = terminalHeight >= 24 ? 1 : 0
  const pageSize = Math.max(1, Math.min(PAGE_SIZE_MAX, maxDrawerHeight - (7 + padTop + (error || notice ? 1 : 0))))

  useKeyboard(useCallback((event: KeyEvent) => {
    const name = event.name.toLowerCase(), seq = event.sequence ?? ''
    if (name === 'escape') {
      consumeKey(event)
      if (peek) { invalidatePeek(); setPeek(null); setDraftVal(''); setNotice('') }
      else if (dispatching) { setDispatching(false); setDraftVal(''); setNotice('') }
      else if (searchRef.current) { setSearchVal(''); setSelected(0) }
      else close()
      return
    }
    if (peek || dispatching) {
      if (!draftRef.current && peek && isPlainKey(event, 'n')) { consumeKey(event); invalidatePeek(); setPeek(null); setDispatching(true); setDraftVal(''); setNotice(''); return }
      if (isAcceptKey(event)) { consumeKey(event); if (draftRef.current.trim()) submitDraft(); return }
      const edited = applyTextEditKey(draftRef.current, event)
      if (edited !== null) { consumeKey(event); setDraftVal(edited) }
      return
    }
    if (name === 'tab') { consumeKey(event); setTab(cycleList(TAB_ORDER, tab, event.shift ? -1 : 1) ?? 'all'); setSelected(0); return }
    if (event.ctrl && name === 'n') { consumeKey(event); setDispatching(true); setDraftVal(''); setNotice(''); return }
    if (name === 'up' || (event.ctrl && name === 'p')) { consumeKey(event); select(i => i - 1); return }
    if (name === 'down') { consumeKey(event); select(i => i + 1); return }
    if (name === 'left' || isPageUpKey(event)) { consumeKey(event); select(i => i - pageSize); return }
    if (name === 'right' || isPageDownKey(event)) { consumeKey(event); select(i => i + pageSize); return }
    if (name === 'home' || name === 'end') { consumeKey(event); select(name === 'home' ? 0 : rows.length - 1); return }
    if (!searchRef.current && (name === 'space' || seq === ' ')) { consumeKey(event); openPeek(); return }
    if (isAcceptKey(event)) { consumeKey(event); attach(); return }
    const edited = applyTextEditKey(searchRef.current, event)
    if (edited !== null) { consumeKey(event); setSearchVal(edited); setSelected(0) }
  }, [attach, close, dispatching, invalidatePeek, openPeek, pageSize, peek, rows.length, select, setDraftVal, setSearchVal, submitDraft, tab]))

  usePaste(event => {
    event.preventDefault(); event.stopPropagation()
    if (peek || dispatching) setDraftVal(draftRef.current + decodePasteText(event.bytes, false))
    else { setSearchVal(searchRef.current + decodePasteText(event.bytes, true)); setSelected(0) }
  })

  const pageStart = Math.floor(selected / pageSize) * pageSize, pageEnd = Math.min(rows.length, pageStart + pageSize)
  const visibleRows = rows.slice(pageStart, pageEnd)
  const peekRow = peek ? allRows.find(r => r.id === peek.rowId) : undefined
  const peekText = peek ? previewLines(peek, Math.max(24, width - 4), Math.max(2, pageSize - 1)) : []
  const showModelCol = width >= 84, showMsgsCol = width >= 54, ageColW = 9, msgsColW = showMsgsCol ? 11 : 0, modelColW = showModelCol ? 18 : 0
  const titleBudget = Math.max(12, width - (ageColW + msgsColW + modelColW + (showModelCol ? 4 : showMsgsCol ? 2 : 0)) - 6)

  const keyboardHints: KeyboardHint[] = peek
    ? [{ key: 'enter', label: 'Reply/Steer' }, ...(draft ? [] : [{ key: 'n', label: 'New chat' }]), { key: 'esc', label: 'Go back' }]
    : dispatching ? [{ key: 'enter', label: 'Dispatch' }, { key: 'esc', label: 'Go back' }]
    : [{ key: '↑/↓', label: 'Navigate' }, { key: '←/→', label: 'Page' }, { key: 'enter', label: 'Select' }, { key: 'tab', label: 'Switch tab' },
      ...(rows[selected]?.kind === 'live' && !search ? [{ key: 'space', label: 'Peek' }] : []),
      { key: 'ctrl+n', label: 'New chat' }, { key: 'esc', label: search ? 'Clear search' : 'Go back / Clear search' }]

  const draftPrompt = (placeholder: string) => (
    <text flexShrink={0} truncate width="100%" wrapMode="none">
      <span attributes={BOLD} fg={t.color.accent}>{'> '}</span>
      <span fg={draft ? t.ds.strong : t.ds.meta}>{draft || placeholder}{submitting ? ' …' : '▎'}</span>
    </text>
  )

  return (
    <box flexDirection="column" flexShrink={0} maxHeight={maxDrawerHeight} paddingLeft={0} paddingRight={1} paddingTop={padTop} width="100%">
      {terminalHeight >= 14 ? (
        <box flexShrink={0} marginBottom={terminalHeight >= 18 ? 1 : 0} paddingLeft={1} width="100%">
          <DrawerTabBar activeId={tab} hint="(tab to cycle)" onSelect={id => { setTab(id as SessionTab); setSelected(0) }} t={t} tabs={SESSION_TABS} />
        </box>
      ) : null}
      <box flexDirection="row" flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
        <text fg={t.ds.strong} flexShrink={0} truncate width="100%" wrapMode="none">
          <b>{peek && peekRow ? `Conversations  ›  ${conversationTitle(peekRow.item, isCurrentRow(peekRow, effectiveSessionId))}` : 'Conversations'}</b>
        </text>
      </box>
      {peek ? (
        <box flexDirection="column" flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
          {peekText.map((line, i) => <text fg={t.color.text} flexShrink={0} key={`peek-${i}`} truncate width="100%" wrapMode="none">{line}</text>)}
          {draftPrompt(width < 48 ? 'Reply or steer…' : 'Reply or steer this conversation…')}
        </box>
      ) : dispatching ? (
        <box flexDirection="column" flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
          <text fg={t.ds.meta} flexShrink={0} truncate width="100%" wrapMode="none">Dispatch a new independent background chat</text>
          {draftPrompt('Describe a task to dispatch…')}
        </box>
      ) : (
        <>
          <InlineSearchRow {...(width >= 68 ? { hint: '(type title:<query> to filter by title)' } : {})} padX={2} placeholder="Type to search conversations..." t={t} value={search} width={width - 1} />
          {error || notice ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={error ? t.color.error : t.color.warn} flexShrink={0} truncate width="100%" wrapMode="none">{error ? `error: ${error}` : notice}</text>
            </box>
          ) : null}
          {loading || !visibleRows.length ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.ds.meta} flexShrink={0}>{loading ? 'Loading conversations…' : search.trim() ? 'No matching conversations.' : 'No conversations yet. Press ctrl+n to start one.'}</text>
            </box>
          ) : (
            <box flexDirection="column" flexShrink={1} minHeight={0} overflow="hidden" width="100%">
              {visibleRows.map((row, idx) => {
                const abs = pageStart + idx, sel = abs === selected, current = isCurrentRow(row, effectiveSessionId)
                const ts = row.kind === 'live' ? row.item.last_active ?? row.item.started_at : row.item.last_message_at ?? row.item.started_at
                const msgCount = row.item.message_count ?? 0, msgsText = msgCount > 0 ? `${msgCount} ${msgCount === 1 ? 'msg' : 'msgs'}` : ''
                const tag = row.kind === 'live' ? (row.item.status === 'waiting' ? 'needs input' : row.item.status === 'working' || row.item.status === 'starting' ? 'working' : shortModel(row.item.model)) : ''
                const tagColor = row.kind === 'live' && row.item.status === 'waiting' ? t.color.warn : row.kind === 'live' && (row.item.status === 'working' || row.item.status === 'starting') ? t.color.accent : t.ds.meta
                const currentPrefix = current ? '[CURRENT] ' : ''
                return (
                  <box flexDirection="row" flexShrink={0} height={1} key={`${row.kind}:${row.id}`} onMouseDown={() => select(abs)} paddingLeft={0} paddingRight={1} width="100%">
                    <box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                      <text flexShrink={0} truncate width="100%" wrapMode="none">
                        <span attributes={sel ? BOLD : undefined} fg={t.color.accent}>{sel ? '> ' : '  '}</span>
                        {current ? <span attributes={BOLD} fg={sel ? t.ds.strong : t.color.accent}>{currentPrefix}</span> : null}
                        <span attributes={sel ? BOLD : undefined} fg={sel ? t.ds.strong : t.color.text}>{fitRowTitle(conversationTitle(row.item, current), Math.max(8, titleBudget - currentPrefix.length))}</span>
                      </text>
                    </box>
                    <box flexDirection="row" flexShrink={0}>
                      {showModelCol ? <text fg={tagColor} flexShrink={0}>{`  ${padStartCols(compact(tag, modelColW), modelColW)}`}</text> : null}
                      {showMsgsCol ? <text fg={t.ds.meta} flexShrink={0}>{`  ${padStartCols(msgsText, msgsColW)}`}</text> : null}
                      <text fg={t.ds.meta} flexShrink={0}>{`  ${padStartCols(relativeAge(ts), ageColW)}`}</text>
                    </box>
                  </box>
                )
              })}
            </box>
          )}
          {rows.length > 0 ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.ds.meta} flexShrink={0} truncate width="100%" wrapMode="none">{`[${pageStart + 1}-${pageEnd} of ${rows.length} ${rows.length === 1 ? 'item' : 'items'}]`}</text>
            </box>
          ) : null}
        </>
      )}
      <box flexShrink={0} marginTop={terminalHeight >= 18 ? 1 : 0} paddingLeft={1}><KeyboardFooter hints={keyboardHints} t={t} width={width - 2} /></box>
    </box>
  )
}
