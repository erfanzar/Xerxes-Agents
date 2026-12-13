// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { patchOverlayState } from '../app/overlayStore.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { consumeKey, StatusMessage, stepIndex } from './overlayKit.js'
import { Box, Span, Text } from './primitives.js'
import { isActive, useActivity, type ActivityRow } from './useActivity.js'

const FILTERS = [['all', 'All activity'], ['shell', 'Shells'], ['watcher', 'Watchers'], ['schedule', 'Schedules']] as const

export function activityAction(row: ActivityRow): { method: string; params: Record<string, unknown> } | null {
  if (!row.action) return null
  if (row.kind === 'shell') return { method: 'terminal.control', params: { terminal_id: row.id, action: 'kill' } }
  if (row.kind === 'watcher') return { method: 'monitor.stop', params: { monitor_id: row.id } }
  return { method: row.action === 'cancel' ? 'schedule.cancel' : 'schedule.pause', params: { schedule_id: row.id, revision: row.revision } }
}

export function ActivityOverlay({ sessionId, t }: { sessionId: string | null; t: Theme }) {
  const { rows, omitted, now, error, hasSnapshot, loading, refresh, revision, gateway } = useActivity(sessionId)
  const fullHeight = Math.max(12, Math.floor(useTerminalDimensions().height))
  const [selected, setSelected] = useState(''), [inspecting, setInspecting] = useState<{ kind: ActivityRow['kind']; id: string; sessionId: string | null } | null>(null)
  const [output, setOutput] = useState(''), [filter, setFilter] = useState(0), [busy, setBusy] = useState(false), [actionError, setActionError] = useState('')
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const visible = rows.filter(r => filter === 0 || r.kind === FILTERS[filter]![0])
  const index = Math.max(0, visible.findIndex(r => `${r.kind}:${r.id}` === selected))
  const row = inspecting ? rows.find(r => inspecting.sessionId === sessionId && r.kind === inspecting.kind && r.id === inspecting.id) : visible[index]
  const actionLabel = row?.action === 'pause' ? 'Pause schedule' : row?.action === 'cancel' ? 'Cancel current run' : row?.kind === 'watcher' ? 'Stop watch / reactions' : 'Stop shell'
  const stop = async () => {
    const action = row && sessionId && gateway && !busy ? activityAction(row) : null
    if (!action) return
    setBusy(true); setActionError('')
    try {
      const res = await gateway!.gw.request<{ ok?: boolean; error?: string; requested?: boolean }>(action.method, { ...action.params, session_id: sessionId })
      if (!res?.ok || res.requested === false) throw new Error(res?.error ?? 'Work already stopped; refresh its status.')
      refresh()
    } catch (e) { setActionError(e instanceof Error ? e.message : String(e)) }
    finally { setBusy(false) }
  }
  useEffect(() => {
    if (!inspecting || !row || !gateway) return
    let active = true; setOutput('Loading details…')
    const method = row.kind === 'shell' ? 'terminal.inspect' : row.kind === 'watcher' ? 'monitor.inspect' : 'schedule.inspect'
    const params = row.kind === 'shell' ? { terminal_id: row.id, max_output_chars: 20000 } : row.kind === 'watcher' ? { monitor_id: row.id } : { schedule_id: row.id }
    void gateway.gw.request<Record<string, unknown>>(method, { ...params, session_id: sessionId }).then(res => {
      if (res.ok !== true) throw new Error(String(res.error ?? 'Inspection failed'))
      const val = res.terminal ?? res.monitor ?? res.job ?? res, d = val && typeof val === 'object' ? val as Record<string, unknown> : {}
      const body = row.kind === 'shell' ? String(d.output || '(No output yet)')
        : row.kind === 'watcher' ? [row.detail, `State: ${row.state}`, ...(Array.isArray(d.events) ? d.events.map((ev: unknown) => (ev && typeof ev === 'object' && 'text' in ev ? String(ev.text) : '')) : [])].join('\n\n')
        : [row.detail, `State: ${row.state}`, row.nextRunAt ? `Next run: ${new Date(row.nextRunAt).toLocaleString()}` : 'No next run', row.lastState ? `Last run: ${row.lastState}` : 'No previous run'].join('\n\n')
      if (active) setOutput(body.slice(0, 30000))
    }).catch(e => { if (active) setOutput(String(e)) })
    return () => { active = false }
  }, [inspecting, row?.id, row?.state, sessionId, gateway, revision])
  useKeyboard(key => {
    const page = isPageUpKey(key) || isPageDownKey(key), n = key.name
    if (key.eventType === 'release' || (!(inspecting && page) && !isAcceptKey(key) && !['escape', 'up', 'down', 'tab', 's', 'r'].includes(n))) return
    consumeKey(key)
    if (inspecting && (page || n === 'up' || n === 'down')) scroll.current?.scrollBy((page ? Math.max(1, fullHeight - 13) : 1) * (isPageUpKey(key) || n === 'up' ? -1 : 1))
    else if (n === 'escape') { if (inspecting) setInspecting(null); else patchOverlayState({ activity: false }) }
    else if (n === 'tab') { if (!inspecting) setFilter(f => (f + 1) % FILTERS.length) }
    else if (n === 's') void stop()
    else if (n === 'r') refresh()
    else if (isAcceptKey(key)) { if (row && !inspecting) setInspecting({ kind: row.kind, id: row.id, sessionId }) }
    else { const next = visible[stepIndex(index, n === 'down' ? 1 : -1, visible.length)]; if (next) setSelected(`${next.kind}:${next.id}`) }
  })
  const count = Math.max(1, Math.floor(Math.max(3, fullHeight - (fullHeight >= 24 ? 15 : 10)) / 2)), start = Math.max(0, index - count + 1)
  const inspectStatus = !gateway?.gw ? 'Daemon disconnected' : !sessionId ? 'No active session' : inspecting?.sessionId !== sessionId ? 'Session changed' : error || (hasSnapshot ? 'Item no longer available' : 'Loading activity…')
  const summaryMeta = `${rows.filter(isActive).length} active · ${rows.filter(r => r.state === 'scheduled').length} scheduled${omitted ? ` · ${omitted} older omitted` : ''}`
  const hints: KeyboardHint[] = [
    ...(inspecting ? [{ key: '⌃b/⌃f', label: 'page' }, { key: '↑↓', label: 'scroll' }, { key: 'R', label: 'refresh' }, ...(row?.action ? [{ key: 'S', label: actionLabel.toLowerCase() }] : [])]
      : [{ key: 'Tab', label: 'filter' }, { key: '↑↓', label: 'select' }, ...(row ? [{ key: 'Enter', label: 'details' }] : []), ...(row?.action ? [{ key: 'S', label: actionLabel.toLowerCase() }] : []), { key: 'R', label: 'refresh' }]),
    { key: 'Esc', label: inspecting ? 'back' : 'close' }
  ]
  return (
    <FullScreenCanvasShell keyboardHints={hints} {...(!inspecting ? { subtitle: 'Shells and watches in this chat · schedules in this workspace' } : {})} t={t} title={inspecting && row ? `Activity · ${row.title}` : 'Background activity'} titleMeta={inspecting && row ? `${row.kind} · ${row.state}` : summaryMeta}>
      {!inspecting ? <Box flexDirection="row" flexShrink={0} gap={1} overflow="hidden" width="100%">{FILTERS.map(([id, label], i) => <Box backgroundColor={filter === i ? t.ds.selected : undefined} flexShrink={0} key={id} onClick={() => setFilter(i)} paddingX={1}><Text bold={filter === i} color={filter === i ? t.color.accent : t.ds.meta} wrap="truncate-end">{label}</Text></Box>)}</Box> : null}
      {inspecting ? (
        <scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, marginTop: 1 }}>
          <Text color={t.color.text} wrap="wrap">{row ? `${row.title}\n\n${output}` : inspectStatus}</Text>
        </scrollbox>
      ) : (
        <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingTop={1}>
          {!gateway?.gw || !sessionId ? <Text color={t.ds.secondary}>{!gateway?.gw ? 'Daemon disconnected' : 'No active session'}</Text>
            : loading ? <Text color={t.ds.secondary}>Loading activity…</Text>
            : !visible.length && !error ? <DialogEmpty description="Background commands, watches and schedules appear automatically." t={t} title="Nothing running here." /> : null}
          {visible.slice(start, start + count).map(item => {
            const sel = item === row, elapsed = item.startedAt !== null ? ` · ${Math.max(0, Math.floor(((item.endedAt ?? now) - item.startedAt) / 1000))}s` : ''
            return <Box backgroundColor={sel ? t.ds.selected : undefined} flexDirection="column" flexShrink={0} key={`${item.kind}:${item.id}`} onClick={() => setSelected(`${item.kind}:${item.id}`)} paddingX={1}>
              <Text wrap="truncate-end"><Span color={sel ? t.color.accent : t.ds.meta}>{sel ? '> ' : '  '}</Span><Span color={item.state === 'failed' ? t.color.warn : isActive(item) ? t.color.accent : t.ds.meta}>{isActive(item) ? '● ' : '○ '}</Span><Span bold={sel} color={item.state === 'failed' ? t.color.warn : sel ? t.color.accent : t.color.text}>{item.title}</Span></Text>
              <Text color={t.ds.secondary} wrap="truncate-end">{`    ${item.kind} · ${item.state}${elapsed}${item.scope === 'workspace' ? ' · workspace' : ''}`}</Text>
            </Box>
          })}
        </Box>
      )}
      {!inspecting && row ? <Box {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 } : {})} flexDirection="column" flexShrink={0} width="100%">
        <Text bold color={t.color.text} wrap="truncate-end">{row.title}</Text>
        {row.detail ? <Text color={t.ds.secondary} wrap="truncate-end">{row.detail}</Text> : null}
        {row.nextRunAt ? <Text color={t.ds.meta} wrap="truncate-end">Next run: {new Date(row.nextRunAt).toLocaleString()}</Text> : null}
        {busy ? <Text color={t.color.warn} wrap="truncate-end">Requesting…</Text> : null}
      </Box> : null}
      <StatusMessage t={t} text={actionError || (!inspecting ? error : '')} tone="warn" />
    </FullScreenCanvasShell>
  )
}
