// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** @jsxImportSource @opentui/react */
import type { KeyEvent } from '@opentui/core'
import { createTextAttributes } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useGateway } from '../app/gatewayContext.js'
import type { AppLayoutActions } from '../app/interfaces.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId, $uiTheme, patchUiState } from '../app/uiStore.js'
import type {
  BackgroundStartResponse,
  GatewayTranscriptMessage,
  LiveSessionStatus,
  PromptSubmitResponse,
  SessionActiveItem,
  SessionActiveListResponse,
  SessionListItem,
  SessionListResponse,
  SessionPeekResponse,
  SessionSteerResponse
} from '../gatewayTypes.js'
import { type NocturneState, stateSkin } from '../domain/nocturne.js'
import { fuzzyRank } from '../lib/fuzzy.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { stringWidth } from '../lib/terminalRuntime.opentui.js'
import { compactPreview as compact } from '../lib/text.js'
import type { Theme } from '../theme.js'
import { GroupCaption } from './nocturne.js'
import { DrawerTabBar, KeyboardFooter, type DrawerTab, type KeyboardHint } from './pickerChrome.js'

const POLL_MS = 1_500
const PAGE_SIZE_MAX = 10

export type SessionPickerActions = Pick<AppLayoutActions, 'activateLiveSession' | 'resumeById'>

export interface SessionPickerProps {
  actions: SessionPickerActions
  currentSessionId?: null | string
  onCancel?: () => void
  t?: Theme
}

type SessionTab = 'all' | 'active' | 'saved'
type SessionGroup = 'needs-input' | 'working' | 'review' | 'saved'
type SessionRow =
  | { group: SessionGroup; id: string; item: SessionActiveItem; kind: 'live' }
  | { group: SessionGroup; id: string; item: SessionListItem; kind: 'saved' }

interface PeekState {
  inflight?: null | { assistant?: string; user?: string }
  messages: GatewayTranscriptMessage[]
  rowId: string
  status: LiveSessionStatus
}

const SESSION_TABS: readonly DrawerTab[] = [
  { id: 'all', label: 'All' },
  { id: 'active', label: 'Active' },
  { id: 'saved', label: 'Saved' }
]

const GROUP_LABEL: Record<SessionGroup, string> = {
  'needs-input': 'NEEDS INPUT',
  review: 'READY TO REVIEW',
  saved: 'SAVED CHATS',
  working: 'WORKING'
}

const GROUP_STATE: Record<SessionGroup, NocturneState> = {
  'needs-input': 'needsInput',
  review: 'done',
  saved: 'working',
  working: 'working'
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'] as const
const BOLD = createTextAttributes({ bold: true })

const consume = (event: KeyEvent) => {
  event.preventDefault()
  event.stopPropagation()
}

export const sessionRowAccent = (group: SessionGroup, t: Theme): string | undefined =>
  group === 'needs-input' ? t.color.accent : undefined

const decodePaste = (bytes: Uint8Array): string => new TextDecoder().decode(bytes)

const shortId = (id: string) => (id.length > 10 ? `${id.slice(0, 9)}…` : id)

const shortModel = (model = '') => model.replace(/^.*\//, '') || ''

const isMainSession = (item: SessionActiveItem | SessionListItem) => {
  const kind = item.kind?.trim().toLowerCase()

  return kind !== 'subagent' && !item.subagent_id?.trim()
}

const isEmptyUnstartedSession = (item: SessionActiveItem | SessionListItem): boolean => {
  const status = item.status?.trim().toLowerCase() ?? 'idle'
  if (status === 'working' || status === 'starting' || status === 'waiting') {
    return false
  }
  if ((item.message_count ?? 0) > 0) {
    return false
  }
  const hasTitle = Boolean(item.title?.trim())
  const hasPreview = Boolean(item.preview?.trim())
  const hasActivity = 'activity' in item && Boolean(item.activity?.trim())
  return !hasTitle && !hasPreview && !hasActivity
}

const isListedConversation = (item: SessionActiveItem | SessionListItem): boolean =>
  isMainSession(item) && !isEmptyUnstartedSession(item)

const isCurrentRow = (row: SessionRow, effectiveSessionId: null | string | undefined): boolean =>
  (row.kind === 'live' && Boolean(row.item.current)) || (Boolean(effectiveSessionId) && row.id === effectiveSessionId)

const conversationTitle = (item: SessionActiveItem | SessionListItem, isCurrent = false): string => {
  const explicit = item.title?.trim()
  if (explicit) return explicit
  if ('activity' in item && item.activity?.trim()) return compact(item.activity.trim(), 72)
  if (isCurrent) return 'Current conversation'
  return `Conversation ${shortId(item.id)}`
}

const relativeAge = (timestamp?: number): string => {
  if (!timestamp) return ''

  const elapsed = Math.max(0, Date.now() / 1000 - timestamp)
  const minutes = Math.floor(elapsed / 60)

  if (minutes < 1) return 'just now'
  if (minutes < 60) return `${minutes}m ago`

  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ago`

  const days = Math.floor(hours / 24)
  if (days < 7) return `${days}d ago`

  const date = new Date(timestamp * 1000)
  return `${MONTHS[date.getMonth()] ?? 'Jan'} ${date.getDate()}`
}

const groupForLive = (status: LiveSessionStatus): SessionGroup => {
  if (status === 'waiting') return 'needs-input'
  if (status === 'starting' || status === 'working') return 'working'

  return 'review'
}

const groupOrder = (group: SessionGroup) =>
  group === 'needs-input' ? 0 : group === 'working' ? 1 : group === 'review' ? 2 : 3

const padStartCols = (value: string, cols: number): string => {
  const w = stringWidth(value)
  return w >= cols ? value : `${' '.repeat(cols - w)}${value}`
}

const fitRowTitle = (text: string, maxCols: number): string => {
  if (maxCols <= 1) return ''
  return compact(text, maxCols)
}

/** Exported for the assembled-screen test; keeps legacy grouped-row shape working cleanly. */
export function SessionListRow({
  onSelect,
  counts,
  firstInGroup,
  maxLabelWidth,
  row,
  selected,
  t
}: {
  compactMode?: boolean
  onSelect?: () => void
  roomy?: boolean
  counts: Record<SessionGroup, number>
  firstInGroup: boolean
  maxLabelWidth: number
  row: SessionRow
  selected: boolean
  t: Theme
}) {
  const current = row.kind === 'live' && Boolean(row.item.current)
  const title = conversationTitle(row.item, current)
  const age = relativeAge(
    row.kind === 'live' ? row.item.last_active ?? row.item.started_at : row.item.last_message_at ?? row.item.started_at
  )
  const msgCount = row.item.message_count ?? 0
  const right = `${msgCount} msgs${age ? `  ${age}` : ''}`
  const caption = firstInGroup ? (
    <box flexShrink={0} height={1} paddingLeft={1} paddingRight={1} width="100%">
      <GroupCaption
        count={counts[row.group]}
        label={GROUP_LABEL[row.group]}
        t={t}
        tone={stateSkin(GROUP_STATE[row.group], t.ds).dot}
        width={maxLabelWidth}
      />
    </box>
  ) : null

  return (
    <>
      {caption}
      <box flexDirection="row" flexShrink={0} height={1} onMouseDown={onSelect} paddingLeft={1} paddingRight={1} width="100%">
        <box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
          <text flexShrink={0} truncate width="100%" wrapMode="none">
            <span attributes={selected ? BOLD : undefined} fg={t.color.accent}>
              {selected ? '> ' : '  '}
            </span>
            {current ? (
              <span attributes={BOLD} fg={selected ? t.ds.strong : t.color.accent}>
                {'[CURRENT] '}
              </span>
            ) : null}
            <span attributes={selected ? BOLD : undefined} fg={selected ? t.ds.strong : t.color.text}>
              {fitRowTitle(title, Math.max(8, maxLabelWidth - right.length - 14))}
            </span>
          </text>
        </box>
        <box flexShrink={0}>
          <text fg={t.ds.meta} flexShrink={0}>
            {`  ${right}`}
          </text>
        </box>
      </box>
    </>
  )
}

const previewLines = (peek: PeekState, width: number, maxRows: number): string[] => {
  const messages = peek.messages
    .filter(message => message.text?.trim() || message.thinking?.trim() || message.error?.trim())
    .map(message => {
      const role = message.role === 'assistant' ? 'assistant' : message.role === 'user' ? 'you' : message.role
      const text = message.text?.trim() || message.thinking?.trim() || message.error?.trim() || ''

      return `${role}: ${compact(text, Math.max(12, width - role.length - 8))}`
    })
  const inflight = peek.inflight?.assistant?.trim()
  if (inflight) messages.push(`assistant: ${compact(inflight, Math.max(12, width - 15))}`)

  return messages.length ? messages.slice(-Math.max(1, maxRows)) : ['No messages to preview']
}

export function SessionPicker({ actions, currentSessionId, onCancel, t: suppliedTheme }: SessionPickerProps) {
  const { gw } = useGateway()
  const storeSessionId = useStore($uiSessionId)
  const storeTheme = useStore($uiTheme)
  const { height: terminalHeight, width: terminalWidth } = useTerminalDimensions()
  const width = Math.max(20, terminalWidth)
  const t = suppliedTheme ?? storeTheme
  const effectiveSessionId = currentSessionId === undefined ? storeSessionId : currentSessionId

  const [activeSessions, setActiveSessions] = useState<SessionActiveItem[]>([])
  const [savedSessions, setSavedSessions] = useState<SessionListItem[]>([])
  const lastActive = useRef<SessionActiveItem[]>([])
  const lastSaved = useRef<SessionListItem[]>([])
  const [tab, setTab] = useState<SessionTab>('all')
  const [search, setSearch] = useState('')
  const searchRef = useRef('')
  const [dispatching, setDispatching] = useState(false)
  const [draft, setDraft] = useState('')
  const draftRef = useRef('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const [notice, setNotice] = useState('')
  const [peek, setPeek] = useState<null | PeekState>(null)
  const [selected, setSelected] = useState(0)
  const selectedIdRef = useRef('')
  const [submitting, setSubmitting] = useState(false)
  const mountedRef = useRef(true)
  const closedRef = useRef(false)
  const peekGenerationRef = useRef(0)
  const pendingPeekRowIdRef = useRef('')

  const invalidatePeek = useCallback(() => {
    peekGenerationRef.current += 1
    pendingPeekRowIdRef.current = ''
  }, [])

  const updateSearch = useCallback((update: string | ((value: string) => string)) => {
    const next = typeof update === 'function' ? update(searchRef.current) : update
    searchRef.current = next
    setSearch(next)
  }, [])

  const updateDraft = useCallback((update: string | ((value: string) => string)) => {
    const next = typeof update === 'function' ? update(draftRef.current) : update
    draftRef.current = next
    setDraft(next)
  }, [])

  const close = useCallback(() => {
    closedRef.current = true
    invalidatePeek()
    patchOverlayState({ sessions: false })
    onCancel?.()
  }, [invalidatePeek, onCancel])

  useEffect(() => {
    mountedRef.current = true

    return () => {
      mountedRef.current = false
      invalidatePeek()
    }
  }, [invalidatePeek])

  const refresh = useCallback(async () => {
    const results = await Promise.allSettled([
      gw.request<SessionActiveListResponse>('session.active_list', {
        current_session_id: effectiveSessionId
      }),
      gw.request<SessionListResponse>('session.list', { kind: 'main', limit: 0 })
    ])
    const errors: string[] = []
    let nextActive = lastActive.current
    let nextSaved = lastSaved.current
    const liveResult = results[0]
    const historyResult = results[1]

    if (liveResult.status === 'fulfilled') {
      const parsed = asRpcResult<SessionActiveListResponse>(liveResult.value)
      if (Array.isArray(parsed?.sessions)) nextActive = parsed.sessions.filter(isListedConversation)
      else errors.push('invalid response: session.active_list')
    } else {
      errors.push(`live chats: ${rpcErrorMessage(liveResult.reason)}`)
    }

    if (historyResult.status === 'fulfilled') {
      const parsed = asRpcResult<SessionListResponse>(historyResult.value)
      if (Array.isArray(parsed?.sessions)) nextSaved = parsed.sessions.filter(isListedConversation)
      else errors.push('invalid response: session.list')
    } else {
      errors.push(`saved chats: ${rpcErrorMessage(historyResult.reason)}`)
    }

    lastActive.current = nextActive
    lastSaved.current = nextSaved
    const liveIds = new Set(nextActive.map(session => session.id))
    const savedIds = new Set<string>()
    nextSaved = nextSaved.filter(session => {
      if (liveIds.has(session.id) || savedIds.has(session.id)) return false
      savedIds.add(session.id)

      return true
    })

    if (mountedRef.current) {
      setActiveSessions(nextActive)
      setSavedSessions(nextSaved)
      setError(errors.length ? `list may be stale · ${errors.join(' · ')}` : '')
      setLoading(false)
    }

    return { active: nextActive, saved: nextSaved }
  }, [effectiveSessionId, gw])

  useEffect(() => {
    let stopped = false
    let inFlight = false
    let initialized = false

    const poll = () => {
      if (stopped || inFlight) return
      inFlight = true
      void refresh()
        .then(({ active, saved }) => {
          if (stopped || initialized) return
          initialized = true
          const all = [
            ...active.map(item => ({ group: groupForLive(item.status), id: item.id, item, kind: 'live' as const })),
            ...saved.map(item => ({ group: 'saved' as const, id: item.id, item, kind: 'saved' as const }))
          ].sort((a, b) => groupOrder(a.group) - groupOrder(b.group))
          const current = all.findIndex(row => isCurrentRow(row, effectiveSessionId))
          const initial = current >= 0 ? current : 0
          selectedIdRef.current = all[initial]?.id ?? ''
          setSelected(initial)
        })
        .finally(() => {
          inFlight = false
        })
    }

    poll()
    const timer = setInterval(poll, POLL_MS)
    timer.unref?.()

    return () => {
      stopped = true
      clearInterval(timer)
    }
  }, [effectiveSessionId, refresh])

  const allRows = useMemo<SessionRow[]>(
    () =>
      [
        ...activeSessions.map(item => ({
          group: groupForLive(item.status),
          id: item.id,
          item,
          kind: 'live' as const
        })),
        ...savedSessions.map(item => ({ group: 'saved' as const, id: item.id, item, kind: 'saved' as const }))
      ].sort((a, b) => groupOrder(a.group) - groupOrder(b.group)),
    [activeSessions, savedSessions]
  )

  const tabRows = useMemo(() => {
    if (tab === 'active') return allRows.filter(row => row.kind === 'live')
    if (tab === 'saved') return allRows.filter(row => row.kind === 'saved')
    return allRows
  }, [allRows, tab])

  const rows = useMemo(() => {
    const trimmed = search.trim()
    if (!trimmed) return tabRows
    const titleMatch = /^title:(.*)$/i.exec(trimmed)
    if (titleMatch) {
      const needle = (titleMatch[1] ?? '').trim()
      if (!needle) return tabRows
      return fuzzyRank(tabRows, needle, row => conversationTitle(row.item, isCurrentRow(row, effectiveSessionId))).map(
        result => result.item
      )
    }
    return fuzzyRank(tabRows, trimmed, row => {
      const title = conversationTitle(row.item, isCurrentRow(row, effectiveSessionId))
      const model = row.kind === 'live' ? shortModel(row.item.model) : ''
      const activity = row.kind === 'live' ? row.item.activity ?? '' : ''
      return `${title} ${row.id} ${model} ${activity}`
    }).map(result => result.item)
  }, [effectiveSessionId, search, tabRows])

  useEffect(() => {
    const selectedStillExists = !selectedIdRef.current || rows.some(row => row.id === selectedIdRef.current)
    const pendingStillExists = !pendingPeekRowIdRef.current || rows.some(row => row.id === pendingPeekRowIdRef.current)
    const peekStillExists = !peek || allRows.some(row => row.id === peek.rowId)
    if (!selectedStillExists || !pendingStillExists || !peekStillExists) invalidatePeek()

    setSelected(index => {
      const preserved = rows.findIndex(row => row.id === selectedIdRef.current)
      const next = preserved >= 0 ? preserved : Math.max(0, Math.min(index, Math.max(0, rows.length - 1)))
      selectedIdRef.current = rows[next]?.id ?? ''

      return next
    })
    if (!peekStillExists) setPeek(null)
  }, [allRows, invalidatePeek, peek, rows])

  const select = useCallback(
    (next: number | ((index: number) => number)) => {
      setSelected(index => {
        const candidate = typeof next === 'function' ? next(index) : next
        const clamped = Math.max(0, Math.min(candidate, Math.max(0, rows.length - 1)))
        const nextId = rows[clamped]?.id ?? ''
        if (nextId !== selectedIdRef.current) {
          invalidatePeek()
          setNotice('')
        }
        selectedIdRef.current = nextId

        return clamped
      })
    },
    [invalidatePeek, rows]
  )

  const attachRow = useCallback(
    (row: SessionRow | undefined) => {
      if (!row) return

      close()
      if (row.kind === 'live') actions.activateLiveSession(row.item.id)
      else actions.resumeById(row.item.id)
    },
    [actions, close]
  )

  const attach = useCallback(() => {
    attachRow(rows[selected])
  }, [attachRow, rows, selected])

  const openPeek = useCallback(() => {
    if (closedRef.current) return
    const row = rows[selected]
    if (!row) return
    const generation = peekGenerationRef.current + 1
    peekGenerationRef.current = generation
    pendingPeekRowIdRef.current = ''
    if (row.kind === 'saved') {
      setNotice('Attach to a saved chat to inspect or reply.')

      return
    }

    pendingPeekRowIdRef.current = row.item.id
    setNotice('loading preview…')
    void gw
      .request<SessionPeekResponse>('session.peek', { session_id: row.item.id })
      .then(raw => {
        if (closedRef.current || !mountedRef.current || generation !== peekGenerationRef.current) return
        const result = asRpcResult<SessionPeekResponse>(raw)
        if (!result?.messages || !result.status) throw new Error('invalid response: session.peek')
        pendingPeekRowIdRef.current = ''
        setPeek({
          inflight: result.inflight,
          messages: result.messages,
          rowId: row.item.id,
          status: result.status
        })
        setNotice('')
      })
      .catch(cause => {
        if (mountedRef.current && generation === peekGenerationRef.current) {
          pendingPeekRowIdRef.current = ''
          setNotice(`preview failed: ${rpcErrorMessage(cause)}`)
        }
      })
  }, [gw, rows, selected])

  const submitDraft = useCallback(() => {
    const text = draftRef.current.trim()
    if (!text || submitting) return

    setSubmitting(true)
    setError('')

    if (peek) {
      if (peek.status === 'waiting') {
        setNotice('This chat needs structured input. Attach to answer it.')
        setSubmitting(false)

        return
      }

      const method = peek.status === 'working' || peek.status === 'starting' ? 'session.steer' : 'prompt.submit'
      void gw
        .request<PromptSubmitResponse | SessionSteerResponse>(method, {
          session_id: peek.rowId,
          text
        })
        .then(raw => {
          const result = asRpcResult<PromptSubmitResponse | SessionSteerResponse>(raw)
          if (result?.ok === false || (result && 'status' in result && result.status === 'rejected')) {
            throw new Error('the running chat rejected that instruction')
          }
          updateDraft('')
          setNotice(method === 'session.steer' ? 'instruction sent to running chat' : 'reply sent')
          void refresh()
        })
        .catch(cause => setError(rpcErrorMessage(cause)))
        .finally(() => setSubmitting(false))

      return
    }

    void gw
      .request<BackgroundStartResponse>('prompt.background', {
        session_id: effectiveSessionId,
        text
      })
      .then(raw => {
        const result = asRpcResult<BackgroundStartResponse>(raw)
        if (!result?.task_id) throw new Error('invalid response: prompt.background')
        patchUiState(state => ({ ...state, bgTasks: new Set(state.bgTasks).add(result.task_id!) }))
        updateDraft('')
        setDispatching(false)
        setNotice(`dispatched ${shortId(result.task_id)}`)
        void refresh()
      })
      .catch(cause => setError(rpcErrorMessage(cause)))
      .finally(() => setSubmitting(false))
  }, [effectiveSessionId, gw, peek, refresh, submitting, updateDraft])

  const maxDrawerHeight = Math.max(8, Math.min(terminalHeight, 16))
  const padTop = terminalHeight >= 24 ? 1 : 0
  const chromeRows = 7 + padTop + (error || notice ? 1 : 0)
  const pageSize = Math.max(1, Math.min(PAGE_SIZE_MAX, maxDrawerHeight - chromeRows))

  const handleKey = useCallback(
    (event: KeyEvent) => {
      const name = event.name.toLowerCase()
      const sequence = event.sequence ?? ''

      if (name === 'escape') {
        consume(event)
        if (peek) {
          invalidatePeek()
          setPeek(null)
          updateDraft('')
          setNotice('')
        } else if (dispatching) {
          setDispatching(false)
          updateDraft('')
          setNotice('')
        } else if (searchRef.current) {
          updateSearch('')
          setSelected(0)
        } else {
          close()
        }

        return
      }

      if (peek || dispatching) {
        if (name === 'backspace' || name === 'delete') {
          consume(event)
          updateDraft(value => Array.from(value).slice(0, -1).join(''))
          return
        }
        if (event.ctrl && name === 'u') {
          consume(event)
          updateDraft('')
          return
        }
        if (!draftRef.current && peek && !event.ctrl && !event.meta && !event.super && name === 'n') {
          consume(event)
          invalidatePeek()
          setPeek(null)
          setDispatching(true)
          updateDraft('')
          setNotice('')
          return
        }
        if (isAcceptKey(event)) {
          consume(event)
          if (draftRef.current.trim()) submitDraft()
          return
        }
        if (!event.ctrl && !event.meta && !event.super && sequence && !/[\x00-\x1f\x7f]/u.test(sequence)) {
          consume(event)
          updateDraft(value => value + sequence)
        }
        return
      }

      if (name === 'tab') {
        consume(event)
        const order: readonly SessionTab[] = ['all', 'active', 'saved']
        const nextIdx = (order.indexOf(tab) + (event.shift ? order.length - 1 : 1)) % order.length
        setTab(order[nextIdx]!)
        setSelected(0)
        return
      }

      if (event.ctrl && name === 'n') {
        consume(event)
        setDispatching(true)
        updateDraft('')
        setNotice('')
        return
      }

      if (name === 'backspace' || name === 'delete') {
        consume(event)
        updateSearch(value => Array.from(value).slice(0, -1).join(''))
        setSelected(0)
        return
      }

      if (event.ctrl && name === 'u') {
        consume(event)
        updateSearch('')
        setSelected(0)
        return
      }

      if (name === 'up' || (event.ctrl && name === 'p')) {
        consume(event)
        select(index => index - 1)
        return
      }

      if (name === 'down' || (event.ctrl && name === 'n')) {
        consume(event)
        select(index => index + 1)
        return
      }

      if (name === 'left' || isPageUpKey(event)) {
        consume(event)
        select(index => index - pageSize)
        return
      }

      if (name === 'right' || isPageDownKey(event)) {
        consume(event)
        select(index => index + pageSize)
        return
      }

      if (name === 'home') {
        consume(event)
        select(0)
        return
      }

      if (name === 'end') {
        consume(event)
        select(rows.length - 1)
        return
      }

      if (!searchRef.current && (name === 'space' || sequence === ' ')) {
        consume(event)
        openPeek()
        return
      }

      if (isAcceptKey(event)) {
        consume(event)
        attach()
        return
      }

      if (!event.ctrl && !event.meta && !event.super && sequence && !/[\x00-\x1f\x7f]/u.test(sequence)) {
        consume(event)
        updateSearch(value => value + sequence)
        setSelected(0)
      }
    },
    [
      attach,
      close,
      dispatching,
      invalidatePeek,
      openPeek,
      pageSize,
      peek,
      rows.length,
      select,
      submitDraft,
      tab,
      updateDraft,
      updateSearch
    ]
  )

  useKeyboard(handleKey)

  usePaste(event => {
    event.preventDefault()
    event.stopPropagation()
    const text = decodePaste(event.bytes)
    if (peek || dispatching) updateDraft(value => value + text)
    else {
      updateSearch(value => value + text.replace(/[\r\n]/g, ' '))
      setSelected(0)
    }
  })

  const pageIndex = Math.floor(selected / pageSize)
  const pageStart = pageIndex * pageSize
  const pageEnd = Math.min(rows.length, pageStart + pageSize)
  const visibleRows = rows.slice(pageStart, pageEnd)
  const peekRow = peek ? allRows.find(row => row.id === peek.rowId) : undefined
  const peekText = peek ? previewLines(peek, Math.max(24, width - 4), Math.max(2, pageSize - 1)) : []

  const showModelCol = width >= 84
  const showMsgsCol = width >= 54
  const ageColWidth = 9
  const msgsColWidth = showMsgsCol ? 11 : 0
  const modelColWidth = showModelCol ? 18 : 0
  const rightTotalWidth = ageColWidth + msgsColWidth + modelColWidth + (showModelCol ? 4 : showMsgsCol ? 2 : 0)
  const titleBudget = Math.max(12, width - rightTotalWidth - 6)

  const keyboardHints: KeyboardHint[] = peek
    ? [
        { key: 'enter', label: 'Reply/Steer' },
        ...(draft ? [] : [{ key: 'n', label: 'New chat' }]),
        { key: 'esc', label: 'Go back' }
      ]
    : dispatching
      ? [
          { key: 'enter', label: 'Dispatch' },
          { key: 'esc', label: 'Go back' }
        ]
      : [
          { key: '↑/↓', label: 'Navigate' },
          { key: '←/→', label: 'Page' },
          { key: 'enter', label: 'Select' },
          { key: 'tab', label: 'Switch tab' },
          ...(rows[selected]?.kind === 'live' && !search ? [{ key: 'space', label: 'Peek' }] : []),
          { key: 'ctrl+n', label: 'New chat' },
          { key: 'esc', label: search ? 'Clear search' : 'Go back / Clear search' }
        ]

  return (
    <box
      flexDirection="column"
      flexShrink={0}
      maxHeight={maxDrawerHeight}
      paddingLeft={0}
      paddingRight={1}
      paddingTop={padTop}
      width="100%"
    >
      {terminalHeight >= 14 ? (
        <box flexShrink={0} marginBottom={terminalHeight >= 18 ? 1 : 0} paddingLeft={1} width="100%">
          <DrawerTabBar
            activeId={tab}
            hint="(tab to cycle)"
            onSelect={id => {
              setTab(id as SessionTab)
              setSelected(0)
            }}
            t={t}
            tabs={SESSION_TABS}
          />
        </box>
      ) : null}

      <box flexDirection="row" flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
        <text fg={t.ds.strong} flexShrink={0} truncate width="100%" wrapMode="none">
          <b>{peek && peekRow ? `Conversations  ›  ${conversationTitle(peekRow.item, isCurrentRow(peekRow, effectiveSessionId))}` : 'Conversations'}</b>
        </text>
      </box>

      {peek ? (
        <box flexDirection="column" flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
          {peekText.map((line, index) => (
            <text fg={t.color.text} flexShrink={0} key={`peek-${index}`} truncate width="100%" wrapMode="none">
              {line}
            </text>
          ))}
          <text flexShrink={0} truncate width="100%" wrapMode="none">
            <span attributes={BOLD} fg={t.color.accent}>{'> '}</span>
            <span fg={draft ? t.ds.strong : t.ds.meta}>
              {draft || (width < 48 ? 'Reply or steer…' : 'Reply or steer this conversation…')}
              {submitting ? ' …' : '▎'}
            </span>
          </text>
        </box>
      ) : dispatching ? (
        <box flexDirection="column" flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
          <text fg={t.ds.meta} flexShrink={0} truncate width="100%" wrapMode="none">
            Dispatch a new independent background chat
          </text>
          <text flexShrink={0} truncate width="100%" wrapMode="none">
            <span attributes={BOLD} fg={t.color.accent}>{'> '}</span>
            <span fg={draft ? t.ds.strong : t.ds.meta}>
              {draft || 'Describe a task to dispatch…'}
              {submitting ? ' …' : '▎'}
            </span>
          </text>
        </box>
      ) : (
        <>
          <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
            <text flexShrink={0} truncate width="100%" wrapMode="none">
              {search ? (
                <>
                  <span fg={t.ds.meta}>Search: </span>
                  <span attributes={BOLD} fg={t.color.accent}>{`${search}▎`}</span>
                </>
              ) : (
                <>
                  <span fg={t.ds.meta}>Type to search conversations...</span>
                  {width >= 68 ? <span fg={t.ds.caption}>{'  (type title:<query> to filter by title)'}</span> : null}
                </>
              )}
            </text>
          </box>

          {error ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.color.error} flexShrink={0} truncate width="100%" wrapMode="none">
                {`error: ${error}`}
              </text>
            </box>
          ) : notice ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.color.warn} flexShrink={0} truncate width="100%" wrapMode="none">
                {notice}
              </text>
            </box>
          ) : null}

          {loading ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.ds.meta} flexShrink={0}>
                Loading conversations…
              </text>
            </box>
          ) : visibleRows.length === 0 ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.ds.meta} flexShrink={0}>
                {search.trim() ? 'No matching conversations.' : 'No conversations yet. Press ctrl+n to start one.'}
              </text>
            </box>
          ) : (
            <box flexDirection="column" flexShrink={1} minHeight={0} overflow="hidden" width="100%">
              {visibleRows.map((row, rowIndex) => {
                const absoluteIndex = pageStart + rowIndex
                const isSelected = absoluteIndex === selected
                const current = isCurrentRow(row, effectiveSessionId)
                const title = conversationTitle(row.item, current)
                const timestamp =
                  row.kind === 'live'
                    ? row.item.last_active ?? row.item.started_at
                    : row.item.last_message_at ?? row.item.started_at
                const age = relativeAge(timestamp)
                const msgCount = row.item.message_count ?? 0
                const msgsText = msgCount > 0 ? `${msgCount} ${msgCount === 1 ? 'msg' : 'msgs'}` : ''
                const tag =
                  row.kind === 'live'
                    ? row.item.status === 'waiting'
                      ? 'needs input'
                      : row.item.status === 'working' || row.item.status === 'starting'
                        ? 'working'
                        : shortModel(row.item.model)
                    : ''
                const tagColor =
                  row.kind === 'live' && row.item.status === 'waiting'
                    ? t.color.warn
                    : row.kind === 'live' && (row.item.status === 'working' || row.item.status === 'starting')
                      ? t.color.accent
                      : t.ds.meta
                const currentPrefix = current ? '[CURRENT] ' : ''
                const truncatedTitle = fitRowTitle(title, Math.max(8, titleBudget - currentPrefix.length))

                return (
                  <box
                    flexDirection="row"
                    flexShrink={0}
                    height={1}
                    key={`${row.kind}:${row.id}`}
                    onMouseDown={() => select(absoluteIndex)}
                    paddingLeft={0}
                    paddingRight={1}
                    width="100%"
                  >
                    <box flexGrow={1} flexShrink={1} minWidth={0} overflow="hidden">
                      <text flexShrink={0} truncate width="100%" wrapMode="none">
                        <span attributes={isSelected ? BOLD : undefined} fg={t.color.accent}>
                          {isSelected ? '> ' : '  '}
                        </span>
                        {current ? (
                          <span attributes={BOLD} fg={isSelected ? t.ds.strong : t.color.accent}>
                            {currentPrefix}
                          </span>
                        ) : null}
                        <span attributes={isSelected ? BOLD : undefined} fg={isSelected ? t.ds.strong : t.color.text}>
                          {truncatedTitle}
                        </span>
                      </text>
                    </box>
                    <box flexDirection="row" flexShrink={0}>
                      {showModelCol ? (
                        <text fg={tagColor} flexShrink={0}>
                          {`  ${padStartCols(compact(tag, modelColWidth), modelColWidth)}`}
                        </text>
                      ) : null}
                      {showMsgsCol ? (
                        <text fg={t.ds.meta} flexShrink={0}>
                          {`  ${padStartCols(msgsText, msgsColWidth)}`}
                        </text>
                      ) : null}
                      <text fg={t.ds.meta} flexShrink={0}>
                        {`  ${padStartCols(age, ageColWidth)}`}
                      </text>
                    </box>
                  </box>
                )
              })}
            </box>
          )}

          {rows.length > 0 ? (
            <box flexShrink={0} paddingLeft={2} paddingRight={1} width="100%">
              <text fg={t.ds.meta} flexShrink={0} truncate width="100%" wrapMode="none">
                {`[${pageStart + 1}-${pageEnd} of ${rows.length} ${rows.length === 1 ? 'item' : 'items'}]`}
              </text>
            </box>
          ) : null}
        </>
      )}

      <box flexShrink={0} marginTop={terminalHeight >= 18 ? 1 : 0} paddingLeft={1}>
        <KeyboardFooter hints={keyboardHints} t={t} width={width - 2} />
      </box>
    </box>
  )
}
