// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { cancelRun, acknowledgeRun, inspectRun, listRunPage, type RunDetail } from '../lib/runs.js'
import type { Theme } from '../theme.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'
import { DialogEmpty, DialogSection, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { RunEvents } from './runEvents.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'

export function RunOverlay({ t, scheduleId, onClose }: { t: Theme; scheduleId?: string; onClose?: () => void }) {
  const gateway = useOptionalGateway()
  const terminal = useTerminalDimensions()
  const size = overlayPanelSize(terminal, { maxWidth: 132, minWidth: 32, maxHeight: 42 })
  const kinds = ['', 'agent', 'terminal', 'schedule', 'monitor']
  const states = ['', 'running', 'failed', 'interrupted', 'cancelled', 'succeeded']
  const [kindIndex, setKindIndex] = useState(0)
  const [stateIndex, setStateIndex] = useState(0)
  const kind = kinds[kindIndex]!
  const state = states[stateIndex]!
  const [pages, setPages] = useState<{ startedAt: number; id: string }[]>([])
  const before = pages.at(-1)
  const [selection, setSelected] = useState('')
  const [eventsTarget, setEventsTarget] = useState<{ id: string; title: string; scope: typeof scope } | null>(null)
  const [detail, setDetail] = useState<RunDetail | null>(null)
  const [unread, setUnread] = useState(false)
  const [workspaceScope, setWorkspaceScope] = useState(true)
  const scope = workspaceScope ? 'workspace' : 'session'
  const queryKey = JSON.stringify([scope, scheduleId, kind, state, unread, before])
  const [snapshot, setSnapshot] = useState<{ key: string; page?: Awaited<ReturnType<typeof listRunPage>>; error: string; loading: boolean } | null>(null)
  const currentPage = snapshot?.key === queryKey ? snapshot : null
  const { runs = [], hasMore = false, upcoming = [], upcomingTotal = 0, attention = [], attentionTotal = 0 } = currentPage?.page ?? {}
  const selected = runs.find(run => run.id === selection)?.id ?? runs[0]?.id ?? ''
  const listError = currentPage?.error ?? ''
  const loading = currentPage?.loading ?? true
  const [detailError, setDetailError] = useState('')
  const [actionError, setActionError] = useState('')
  const error = [listError, detailError, actionError].filter(Boolean).join('\n')
  const [refresh, setRefresh] = useState(0)
  const cancelling = useRef(false)
  const [cancelPending, setCancelPending] = useState(false)
  const [acknowledging, setAcknowledging] = useState(false)
  const alive = useRef(true)
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => {
    let current = true
    let timer: ReturnType<typeof setTimeout> | undefined
    if (!gateway) { setSnapshot({ key: queryKey, error: 'Run history requires a connected daemon.', loading: false }); return }
    const load = async () => {
      try {
        const page = await listRunPage(gateway.rpc, unread, scope, scheduleId, before, { ...(kind ? { kind } : {}), ...(state ? { state } : {}) })
        if (!current) return
        setSnapshot({ key: queryKey, page, error: '', loading: false })
        setSelected(previous => page.runs.some(run => run.id === previous) ? previous : page.runs[0]?.id ?? '')
      } catch (failure) { if (current) setSnapshot(previous => ({ ...(previous?.key === queryKey ? previous : {}), key: queryKey, error: String(failure), loading: false })) }
      finally {
        if (current) timer = setTimeout(() => { void load() }, 2000)
      }
    }
    setSnapshot(previous => ({ ...(previous?.key === queryKey ? previous : {}), key: queryKey, error: '', loading: true }))
    void load()
    return () => { current = false; if (timer) clearTimeout(timer) }
  }, [gateway, unread, refresh, scope, scheduleId, before, kind, state, queryKey])
  const selectedRun = runs.find(run => run.id === selected)
  useEffect(() => {
    setDetail(null)
    setDetailError('')
    scroll.current?.scrollTo(0)
  }, [selected, scope])
  useEffect(() => {
    let current = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      if (!gateway || !selected) return
      try {
        const value = await inspectRun(gateway.rpc, selected, scope)
        if (current) {
          setDetail(value)
          setDetailError('')
          if (value.state === 'running' || (value.reactionHealth && ['waiting', 'queued', 'running', 'cancelling', 'awaiting-cleanup'].includes(value.reactionHealth.state))) timer = setTimeout(() => { void load() }, 2000)
        }
      } catch (failure) { if (current) setDetailError(String(failure)) }
    }
    void load()
    return () => { current = false; if (timer) clearTimeout(timer) }
  }, [gateway, selected, selectedRun?.revision, refresh, scope])
  const acknowledge = () => {
    if (!gateway || !detail || !detail.unread || acknowledging) return
    setActionError('')
    setAcknowledging(true)
    void acknowledgeRun(gateway.rpc, detail, scope).then(() => {
      if (alive.current) setRefresh(value => value + 1)
    }).catch(failure => { if (alive.current) setActionError(String(failure)) })
      .finally(() => { if (alive.current) setAcknowledging(false) })
  }
  const cancelSelected = () => {
    if (!gateway || !detail?.cancelLabel || cancelling.current) return
    setActionError('')
    cancelling.current = true
    setCancelPending(true)
    void cancelRun(gateway.rpc, detail, scope).then(() => { if (alive.current) setRefresh(value => value + 1) })
      .catch(failure => { if (alive.current) setActionError(String(failure)) })
      .finally(() => { cancelling.current = false; if (alive.current) setCancelPending(false) })
  }
  useKeyboard(key => {
    if (eventsTarget) return
    if (key.eventType === 'release') return
    if (key.name === 'escape') { key.preventDefault(); key.stopPropagation(); onClose ? onClose() : patchOverlayState({ runs: false }); return }
    if (!isPageUpKey(key) && !isPageDownKey(key) && !['up', 'down', 'home', 'end', 'a', 'u', 'r', 'w', 'n', 'p', 'k', 's', 'x', 't', 'e', 'v'].includes(key.name)) return
    key.preventDefault(); key.stopPropagation()
    const index = runs.findIndex(run => run.id === selected)
    if (key.name === 'up' || key.name === 'down') setSelected(runs[Math.max(0, Math.min(runs.length - 1, index + (key.name === 'up' ? -1 : 1)))]?.id ?? '')
    else if (key.name === 'n') { if (hasMore && !loading && runs.length) { const last = runs.at(-1)!; setPages(value => [...value, { startedAt: last.startedAt, id: last.id }]) } }
    else if (key.name === 'k') { if (!scheduleId) { setPages([]); setKindIndex(value => (value + 1) % kinds.length) } }
    else if (key.name === 's') { setPages([]); setStateIndex(value => (value + 1) % states.length) }
    else if (key.name === 'p') setPages(value => value.slice(0, -1))
    else if (key.name === 'u') { setPages([]); setUnread(value => !value) }
    else if (key.name === 'w') { setPages([]); setWorkspaceScope(value => !value) }
    else if (key.name === 'r') setRefresh(value => value + 1)
    else if (key.name === 't' && !scheduleId) patchOverlayState({ runs: false, schedules: true })
    else if (key.name === 'e' && attentionTotal > 0) { onClose ? onClose() : patchOverlayState({ runs: false }) }
    else if (key.name === 'a') acknowledge()
    else if (key.name === 'v' && selected) setEventsTarget({ id: selected, title: selectedRun?.title ?? selected, scope })
    else if (key.name === 'x') cancelSelected()
    else if (key.name === 'home') scroll.current?.scrollTo(0)
    else if (key.name === 'end') scroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
    else if (isPageUpKey(key) || isPageDownKey(key)) scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, size.height - 10))
  })
  const wide = size.width >= 100
  const nextRows = workspaceScope && !scheduleId ? upcoming.slice(0, wide ? 3 : 1) : []
  const attentionRows = attention.slice(0, wide ? 3 : 1)
  const availableHeight = size.height - 7 - (attentionRows.length ? attentionRows.length + 1 : 0) - (nextRows.length ? nextRows.length * 2 + 1 : 0)
  const listHeight = wide ? availableHeight : Math.max(3, Math.floor(availableHeight / 3))
  const visibleCount = Math.max(1, Math.floor(listHeight / 2))
  const selectedIndex = runs.findIndex(run => run.id === selected)
  const start = Math.max(0, selectedIndex - visibleCount + 1)
  if (eventsTarget) {
    return (
      <FullScreenCanvasShell t={t}>
        <RunEvents key={`${eventsTarget.scope}:${eventsTarget.id}`} t={t} runId={eventsTarget.id} title={eventsTarget.title} scope={eventsTarget.scope} onClose={() => setEventsTarget(null)} />
      </FullScreenCanvasShell>
    )
  }
  const footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2))
  const runHints: KeyboardHint[] = [
    { key: 'K', label: 'kind' },
    { key: 'S', label: 'state' },
    { key: 'N/P', label: 'pages' },
    { key: '↑/↓', label: 'select' },
    { key: 'U', label: 'unread' },
    { key: 'A', label: 'acknowledge' },
    { key: 'W', label: 'scope' },
    { key: 'R', label: 'refresh' },
    { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' },
    { key: 'Esc', label: scheduleId ? 'back' : 'close' }
  ]
  return (
    <FullScreenCanvasShell
      footer={
        acknowledging ? (
          <Text color={t.ds.secondary}>Acknowledging…</Text>
        ) : (
          <Box flexDirection="row" flexShrink={0} gap={2} width="100%">
            {size.width >= 30 ? (
              <Box flexShrink={0} onMouseDown={() => { if (selected) setEventsTarget({ id: selected, title: selectedRun?.title ?? selected, scope }) }}>
                <Text bold color={t.color.accent}>V events</Text>
              </Box>
            ) : null}
            <Box flexGrow={1} minWidth={0}>
              <KeyboardFooter hints={runHints} padX={0} t={t} width={Math.max(12, footerWidth - (size.width >= 30 ? 10 : 0))} />
            </Box>
          </Box>
        )
      }
      subtitle="A record of your work, with results ready to review."
      t={t}
      title={<>{scheduleId ? 'Schedule history' : 'Runs'} · {workspaceScope ? 'Workspace' : 'Session'}{unread ? ' · Unread' : ''} · {runs.length} · Page {pages.length + 1}</>}
    >
      <Text color={t.ds.secondary}>K {scheduleId ? 'schedule' : kind || 'all kinds'} · S {state || 'all states'}</Text>
      {attentionRows.length ? <Box flexDirection="column" flexShrink={0} onMouseDown={() => { onClose ? onClose() : patchOverlayState({ runs: false }) }}>
        <Text color={t.color.warn} wrap="truncate-end">Session attention · {attentionTotal} · E chat</Text>
        {attentionRows.map(item => <Text key={item.id} color={t.color.text} wrap="truncate-end">{item.kind}: {item.title}</Text>)}
      </Box> : null}
      {nextRows.length ? <Box flexDirection="column" flexShrink={0} onMouseDown={() => patchOverlayState({ runs: false, schedules: true })}>
        <Text color={t.color.accent} wrap="truncate-end">Scheduled next · {upcomingTotal} · T manage</Text>
        {nextRows.map(job => <Box key={job.id} flexDirection="column" flexShrink={0}><Text color={t.color.text} wrap="truncate-end">{job.title}</Text><Text color={t.ds.secondary} wrap="truncate-end">{job.nextRunAt}</Text></Box>)}
      </Box> : null}
      {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
      {!runs.length ? (listError ? null : <DialogEmpty t={t} title={loading ? 'Loading runs…' : kind || state || scheduleId || unread || before ? 'No runs match this view' : `No recorded runs in this ${scope} yet`} description="Results from agents, terminals and schedules appear here." symbol="≡" />) : (<Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} minHeight={0}>
        <Box width={wide ? '38%' : '100%'} height={wide ? '100%' : listHeight} flexDirection="column" paddingRight={wide ? 2 : 0}>
          {runs.slice(start, start + visibleCount).map(run => <Box key={run.id} flexDirection="column" height={2} onMouseDown={() => setSelected(run.id)}>
            <Text bold={run.id === selected} color={run.id === selected ? t.ds.strong : run.unread ? t.color.accent : t.color.text} wrap="truncate-end">{run.id === selected ? '> ' : '  '}{run.unread ? '●' : '·'} {run.title}</Text>
            <Text color={t.ds.secondary} wrap="truncate-end">  {run.kind} · {run.state}{workspaceScope ? ` · ${run.ownerSessionId.slice(0, 8)}` : ''}</Text>
          </Box>)}
        </Box>
        <Box
          {...(wide ? { borderColor: t.ds.divider, borderSides: ['left' as const], paddingLeft: 2 } : { borderColor: t.ds.divider, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 })}
          flexDirection="column"
          flexGrow={1}
          minHeight={0}
          minWidth={0}
        >
          <scrollbox ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} contentOptions={{ flexDirection: 'column' }}>
            {(wide || !detail) && (detail || !detailError) ? <Text bold color={t.color.text} wrap="wrap">{detail?.title ?? (selected ? 'Loading result…' : 'Select a run to inspect its result.')}</Text> : null}
            {detail ? <Box flexDirection="column" flexShrink={0}>
              <Text color={t.ds.secondary} wrap="wrap">{detail.kind} · {detail.state} · {detail.workspace}</Text>
              {detail.tokenUsage ? <Text color={t.ds.secondary} wrap="wrap">Tokens: {detail.tokenUsage.inputTokens} input · {detail.tokenUsage.outputTokens} output{detail.tokenUsage.complete ? '' : ' · partial; some usage unavailable'}</Text> : detail.kind === 'schedule' ? <Text color={t.ds.secondary}>Token usage unavailable.</Text> : null}
              {detail.cancelLabel ? <Box onMouseDown={cancelSelected}><Text color={t.color.warn}>{cancelPending ? 'Requesting cancellation…' : `X · ${detail.cancelLabel}`}</Text></Box> : null}
              {detail.reactionHealth ? <Box flexDirection="column">
                <Text color={t.color.accent} wrap="wrap">Reactions: {detail.reactionHealth.state} · {detail.reactionHealth.attempts}/{detail.reactionHealth.maxReactions} attempts · {detail.reactionHealth.pendingEvents} queued events</Text>
                {detail.reactionHealth.usage ? <Text color={t.ds.secondary} wrap="wrap">Measured reaction tokens: {detail.reactionHealth.usage.inputTokens} input · {detail.reactionHealth.usage.outputTokens} output{detail.reactionHealth.usage.complete ? "" : " · incomplete usage"}</Text> : null}
                {detail.reactionHealth.lastError ? <Text color={t.color.warn} wrap="wrap">{detail.reactionHealth.lastError}</Text> : null}
              </Box> : null}
              {detail.error ? <Text color={t.color.warn} wrap="wrap">{detail.error}</Text> : null}
              {detail.outputTruncated ? <Text color={t.ds.secondary}>Earlier output was omitted.</Text> : null}
              {terminal.height >= 26 ? <DialogSection t={t}>OUTPUT</DialogSection> : null}<Text color={t.color.text} wrap="wrap">{detail.output || 'No output recorded.'}</Text>
              <Text color={t.ds.secondary} wrap="wrap">Run {detail.id} · revision {detail.revision}</Text>
              <Text color={t.ds.secondary} wrap="wrap">Session {detail.ownerSessionId} · source {detail.sourceId}</Text>
              <Text color={t.ds.secondary} wrap="wrap">Started {new Date(detail.startedAt).toLocaleString()}{detail.endedAt === undefined ? '' : ` · ended ${new Date(detail.endedAt).toLocaleString()}`}</Text>
              {detail.terminalKind || detail.exitCode !== undefined ? <Text color={t.ds.secondary} wrap="wrap">{detail.terminalKind ?? 'Terminal'}{detail.exitCode === undefined ? '' : ` · exit ${detail.exitCode}`}</Text> : null}
            </Box> : null}
          </scrollbox>
        </Box>
      </Box>)}
    </FullScreenCanvasShell>
  )
}
