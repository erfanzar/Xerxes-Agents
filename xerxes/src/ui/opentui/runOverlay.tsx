// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { acknowledgeRun, cancelRun, inspectRun, listRunPage, type RunDetail } from '../lib/runs.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, DialogSection, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { consumeKey, SplitPane, StatusMessage, stepIndex, useAliveRef } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'
import { RunEvents } from './runEvents.js'

const KINDS = ['', 'agent', 'terminal', 'schedule', 'monitor'] as const
const STATES = ['', 'running', 'failed', 'interrupted', 'cancelled', 'succeeded'] as const
const ACTIVE_REACTIONS = new Set(['waiting', 'queued', 'running', 'cancelling', 'awaiting-cleanup'])

export function RunOverlay({ t, scheduleId, onClose }: { t: Theme; scheduleId?: string; onClose?: () => void }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions()
  const size = overlayPanelSize(terminal, { maxWidth: 132, minWidth: 32, maxHeight: 42 })
  const [flt, setFlt] = useState({ kind: 0, state: 0, unread: false, ws: true, pages: [] as { startedAt: number; id: string }[] })
  const [selection, setSelected] = useState(''), [eventsTarget, setEventsTarget] = useState<{ id: string; title: string; scope: 'workspace' | 'session' } | null>(null)
  const [detail, setDetail] = useState<RunDetail | null>(null), [detailError, setDetailError] = useState(''), [actionError, setActionError] = useState('')
  const [refresh, setRefresh] = useState(0), [cancelPending, setCancelPending] = useState(false), [acknowledging, setAcknowledging] = useState(false)
  const kind = KINDS[flt.kind]!, state = STATES[flt.state]!, before = flt.pages.at(-1), scope: 'workspace' | 'session' = flt.ws ? 'workspace' : 'session'
  const queryKey = JSON.stringify([scope, scheduleId, kind, state, flt.unread, before])
  const [snapshot, setSnapshot] = useState<{ key: string; page?: Awaited<ReturnType<typeof listRunPage>>; error: string; loading: boolean } | null>(null)
  const currentPage = snapshot?.key === queryKey ? snapshot : null
  const { runs = [], hasMore = false, upcoming = [], upcomingTotal = 0, attention = [], attentionTotal = 0 } = currentPage?.page ?? {}
  const selected = runs.find(r => r.id === selection)?.id ?? runs[0]?.id ?? '', selectedRun = runs.find(r => r.id === selected)
  const listError = currentPage?.error ?? '', loading = currentPage?.loading ?? true, error = [listError, detailError, actionError].filter(Boolean).join('\n')
  const cancelling = useRef(false), alive = useAliveRef(), scroll = useRef<ScrollBoxRenderable | null>(null)
  const close = () => { if (onClose) onClose(); else patchOverlayState({ runs: false }) }
  useEffect(() => {
    let cur = true, timer: ReturnType<typeof setTimeout> | undefined
    if (!gateway) { setSnapshot({ key: queryKey, error: 'Run history requires a connected daemon.', loading: false }); return }
    const load = async () => {
      try {
        const page = await listRunPage(gateway.rpc, flt.unread, scope, scheduleId, before, { ...(kind ? { kind } : {}), ...(state ? { state } : {}) })
        if (!cur) return
        setSnapshot({ key: queryKey, page, error: '', loading: false }); setSelected(prev => (page.runs.some(r => r.id === prev) ? prev : page.runs[0]?.id ?? ''))
      } catch (e) { if (cur) setSnapshot(prev => ({ ...(prev?.key === queryKey ? prev : {}), key: queryKey, error: String(e), loading: false })) }
      finally { if (cur) timer = setTimeout(() => { void load() }, 2000) }
    }
    setSnapshot(prev => ({ ...(prev?.key === queryKey ? prev : {}), key: queryKey, error: '', loading: true })); void load()
    return () => { cur = false; if (timer) clearTimeout(timer) }
  }, [gateway, flt.unread, refresh, scope, scheduleId, before, kind, state, queryKey])
  useEffect(() => { setDetail(null); setDetailError(''); scroll.current?.scrollTo(0) }, [selected, scope])
  useEffect(() => {
    let cur = true, timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      if (!gateway || !selected) return
      try {
        const value = await inspectRun(gateway.rpc, selected, scope); if (!cur) return
        setDetail(value); setDetailError('')
        if (value.state === 'running' || (value.reactionHealth && ACTIVE_REACTIONS.has(value.reactionHealth.state))) timer = setTimeout(() => { void load() }, 2000)
      } catch (e) { if (cur) setDetailError(String(e)) }
    }
    void load(); return () => { cur = false; if (timer) clearTimeout(timer) }
  }, [gateway, selected, selectedRun?.revision, refresh, scope])
  const runAction = (isCancel: boolean) => {
    if (!gateway || !detail || (isCancel ? !detail.cancelLabel || cancelling.current : !detail.unread || acknowledging)) return
    setActionError(''); if (isCancel) { cancelling.current = true; setCancelPending(true) } else setAcknowledging(true)
    void (isCancel ? cancelRun : acknowledgeRun)(gateway.rpc, detail, scope).then(() => { if (alive.current) setRefresh(v => v + 1) })
      .catch(e => { if (alive.current) setActionError(String(e)) })
      .finally(() => { if (isCancel) cancelling.current = false; if (alive.current) (isCancel ? setCancelPending : setAcknowledging)(false) })
  }
  useKeyboard(key => {
    const n = key.name, paging = isPageUpKey(key) || isPageDownKey(key)
    if (eventsTarget || key.eventType === 'release') return
    if (n === 'escape') { consumeKey(key); close(); return }
    if (!paging && !['up', 'down', 'home', 'end', 'a', 'u', 'r', 'w', 'n', 'p', 'k', 's', 'x', 't', 'e', 'v'].includes(n)) return
    consumeKey(key)
    if (n === 'up' || n === 'down') setSelected(runs[stepIndex(runs.findIndex(r => r.id === selected), n === 'up' ? -1 : 1, runs.length)]?.id ?? '')
    else if (n === 'n' && hasMore && !loading && runs.length) { const last = runs.at(-1)!; setFlt(f => ({ ...f, pages: [...f.pages, { startedAt: last.startedAt, id: last.id }] })) }
    else if (n === 'k' && !scheduleId) setFlt(f => ({ ...f, pages: [], kind: (f.kind + 1) % KINDS.length }))
    else if (n === 's') setFlt(f => ({ ...f, pages: [], state: (f.state + 1) % STATES.length }))
    else if (n === 'p') setFlt(f => ({ ...f, pages: f.pages.slice(0, -1) }))
    else if (n === 'u') setFlt(f => ({ ...f, pages: [], unread: !f.unread }))
    else if (n === 'w') setFlt(f => ({ ...f, pages: [], ws: !f.ws }))
    else if (n === 'r') setRefresh(v => v + 1)
    else if (n === 't' && !scheduleId) patchOverlayState({ runs: false, schedules: true })
    else if (n === 'e' && attentionTotal > 0) close()
    else if (n === 'a' || n === 'x') runAction(n === 'x')
    else if (n === 'v' && selected) setEventsTarget({ id: selected, title: selectedRun?.title ?? selected, scope })
    else if (n === 'home' || n === 'end') scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else if (paging) scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, size.height - 10))
  })
  if (eventsTarget) return <FullScreenCanvasShell t={t}><RunEvents key={`${eventsTarget.scope}:${eventsTarget.id}`} onClose={() => setEventsTarget(null)} runId={eventsTarget.id} scope={eventsTarget.scope} t={t} title={eventsTarget.title} /></FullScreenCanvasShell>
  const wide = size.width >= 100, nextRows = flt.ws && !scheduleId ? upcoming.slice(0, wide ? 3 : 1) : [], attentionRows = attention.slice(0, wide ? 3 : 1)
  const availH = size.height - 7 - (attentionRows.length ? attentionRows.length + 1 : 0) - (nextRows.length ? nextRows.length * 2 + 1 : 0)
  const listHeight = wide ? availH : Math.max(3, Math.floor(availH / 3)), visibleCount = Math.max(1, Math.floor(listHeight / 2))
  const start = Math.max(0, runs.findIndex(r => r.id === selected) - visibleCount + 1), footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2))
  const runHints: KeyboardHint[] = [{ key: 'K', label: 'kind' }, { key: 'S', label: 'state' }, { key: 'N/P', label: 'pages' }, { key: '↑/↓', label: 'select' }, { key: 'U', label: 'unread' }, { key: 'A', label: 'acknowledge' }, { key: 'W', label: 'scope' }, { key: 'R', label: 'refresh' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: scheduleId ? 'back' : 'close' }]
  return (
    <FullScreenCanvasShell footer={acknowledging ? <Text color={t.ds.secondary}>Acknowledging…</Text> : <Box flexDirection="row" flexShrink={0} gap={2} width="100%">{size.width >= 30 ? <Box flexShrink={0} onMouseDown={() => { if (selected) setEventsTarget({ id: selected, title: selectedRun?.title ?? selected, scope }) }}><Text bold color={t.color.accent}>V events</Text></Box> : null}<Box flexGrow={1} minWidth={0}><KeyboardFooter hints={runHints} padX={0} t={t} width={Math.max(12, footerWidth - (size.width >= 30 ? 10 : 0))} /></Box></Box>} subtitle="A record of your work, with results ready to review." t={t} title={<>{scheduleId ? 'Schedule history' : 'Runs'} · {flt.ws ? 'Workspace' : 'Session'}{flt.unread ? ' · Unread' : ''} · {runs.length} · Page {flt.pages.length + 1}</>}>
      <Text color={t.ds.secondary}>K {scheduleId ? 'schedule' : kind || 'all kinds'} · S {state || 'all states'}</Text>
      {attentionRows.length ? <Box flexDirection="column" flexShrink={0} onMouseDown={close}><Text color={t.color.warn} wrap="truncate-end">Session attention · {attentionTotal} · E chat</Text>{attentionRows.map(i => <Text color={t.color.text} key={i.id} wrap="truncate-end">{i.kind}: {i.title}</Text>)}</Box> : null}
      {nextRows.length ? <Box flexDirection="column" flexShrink={0} onMouseDown={() => patchOverlayState({ runs: false, schedules: true })}><Text color={t.color.accent} wrap="truncate-end">Scheduled next · {upcomingTotal} · T manage</Text>{nextRows.map(j => <Box flexDirection="column" flexShrink={0} key={j.id}><Text color={t.color.text} wrap="truncate-end">{j.title}</Text><Text color={t.ds.secondary} wrap="truncate-end">{j.nextRunAt}</Text></Box>)}</Box> : null}
      <StatusMessage t={t} text={error} tone="warn" />
      {!runs.length ? (listError ? null : <DialogEmpty description="Results from agents, terminals and schedules appear here." symbol="≡" t={t} title={loading ? 'Loading runs…' : kind || state || scheduleId || flt.unread || before ? 'No runs match this view' : `No recorded runs in this ${scope} yet`} />) : (
        <SplitPane left={runs.slice(start, start + visibleCount).map(run => <Box flexDirection="column" height={2} key={run.id} onMouseDown={() => setSelected(run.id)}><Text bold={run.id === selected} color={run.id === selected ? t.ds.strong : run.unread ? t.color.accent : t.color.text} wrap="truncate-end">{run.id === selected ? '> ' : '  '}{run.unread ? '●' : '·'} {run.title}</Text><Text color={t.ds.secondary} wrap="truncate-end">  {run.kind} · {run.state}{flt.ws ? ` · ${run.ownerSessionId.slice(0, 8)}` : ''}</Text></Box>)} leftHeight={listHeight} leftWidth="38%" right={<scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>{(wide || !detail) && (detail || !detailError) ? <Text bold color={t.color.text} wrap="wrap">{detail?.title ?? (selected ? 'Loading result…' : 'Select a run to inspect its result.')}</Text> : null}{detail ? <Box flexDirection="column" flexShrink={0}><Text color={t.ds.secondary} wrap="wrap">{`${detail.kind} · ${detail.state} · ${detail.workspace}${detail.tokenUsage ? `\nTokens: ${detail.tokenUsage.inputTokens} input · ${detail.tokenUsage.outputTokens} output${detail.tokenUsage.complete ? '' : ' · partial; some usage unavailable'}` : detail.kind === 'schedule' ? '\nToken usage unavailable.' : ''}`}</Text>{detail.cancelLabel ? <Box onMouseDown={() => runAction(true)}><Text color={t.color.warn}>{cancelPending ? 'Requesting cancellation…' : `X · ${detail.cancelLabel}`}</Text></Box> : null}{detail.reactionHealth ? <Box flexDirection="column"><Text color={t.color.accent} wrap="wrap">Reactions: {detail.reactionHealth.state} · {detail.reactionHealth.attempts}/{detail.reactionHealth.maxReactions} attempts · {detail.reactionHealth.pendingEvents} queued events</Text>{detail.reactionHealth.usage ? <Text color={t.ds.secondary} wrap="wrap">Measured reaction tokens: {detail.reactionHealth.usage.inputTokens} input · {detail.reactionHealth.usage.outputTokens} output{detail.reactionHealth.usage.complete ? '' : ' · incomplete usage'}</Text> : null}{detail.reactionHealth.lastError ? <Text color={t.color.warn} wrap="wrap">{detail.reactionHealth.lastError}</Text> : null}</Box> : null}{detail.error ? <Text color={t.color.warn} wrap="wrap">{detail.error}</Text> : null}{detail.outputTruncated ? <Text color={t.ds.secondary}>Earlier output was omitted.</Text> : null}{terminal.height >= 26 ? <DialogSection t={t}>OUTPUT</DialogSection> : null}<Text color={t.color.text} wrap="wrap">{detail.output || 'No output recorded.'}</Text><Text color={t.ds.secondary} wrap="wrap">{[`Run ${detail.id} · revision ${detail.revision}`, `Session ${detail.ownerSessionId} · source ${detail.sourceId}`, `Started ${new Date(detail.startedAt).toLocaleString()}${detail.endedAt === undefined ? '' : ` · ended ${new Date(detail.endedAt).toLocaleString()}`}`, ...(detail.terminalKind || detail.exitCode !== undefined ? [`${detail.terminalKind ?? 'Terminal'}${detail.exitCode === undefined ? '' : ` · exit ${detail.exitCode}`}`] : [])].join('\n')}</Text></Box> : null}</scrollbox>} t={t} wide={wide} />
      )}
    </FullScreenCanvasShell>
  )
}
