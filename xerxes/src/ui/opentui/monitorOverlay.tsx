// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { listMonitors, monitorAction, type MonitorView } from '../lib/monitors.js'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, DialogSection, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { MonitorCreate } from './monitorCreate.js'
import { MonitorPolicy } from './monitorPolicy.js'
import { SplitPane, StatusMessage, consumeKey, isPlainKey, stepIndex, useAliveRef } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'

const srcTitle = (m: MonitorView, sep: string) =>
  m.source?.kind === 'file' ? `File changes${sep}${m.source.path}` : m.source?.kind === 'websocket' ? `Websocket${sep}${m.source.url}` : m.source?.kind === 'webhook' ? `Webhook${sep}${m.source.name}` : sep === ': ' ? `Match: ${m.match}` : m.match
const srcSub = (m: MonitorView) =>
  m.source?.kind === 'file' ? m.source.workspace : m.source?.kind === 'websocket' ? 'server push' : m.source?.kind === 'webhook' ? 'configured source' : m.terminalId
const srcNote = (m: MonitorView) =>
  m.source?.kind === 'file' ? `Workspace: ${m.source.workspace} · metadata changes only` : m.source?.kind === 'websocket' ? 'Text-only server push · duplicates suppressed · reconnect gaps possible' : m.source?.kind === 'webhook' ? 'Configured webhook · text-only payloads · delivery gaps possible' : ''

function poll(fn: (live: () => boolean) => Promise<void>, onErr: (e: unknown) => void) {
  let live = true, timer: ReturnType<typeof setTimeout> | undefined
  const run = async () => { try { await fn(() => live) } catch (e) { if (live) onErr(e) } finally { if (live) timer = setTimeout(() => { void run() }, 2000) } }
  void run()
  return () => { live = false; if (timer) clearTimeout(timer) }
}

export function MonitorOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions(), alive = useAliveRef(), scroll = useRef<ScrollBoxRenderable | null>(null)
  const [editing, setEditing] = useState<MonitorView | null>(null), [creating, setCreating] = useState(false)
  const size = overlayPanelSize(terminal, { maxWidth: creating ? 120 : 124, maxHeight: 38, minWidth: 32, ...(creating ? { desiredHeight: 32 } : {}) })
  const [rows, setRows] = useState<MonitorView[]>([]), [selected, setSelected] = useState(''), [detail, setDetail] = useState<MonitorView | null>(null)
  const [error, setError] = useState(''), [busy, setBusy] = useState(false), [refresh, setRefresh] = useState(0)
  useEffect(() => poll(async live => {
    if (!gateway) throw new Error('Connect to a daemon to inspect monitors.')
    const v = await listMonitors(gateway.rpc); if (!live()) return
    setRows(v); setSelected(id => v.some(r => r.id === id) ? id : v[0]?.id ?? '')
  }, e => setError(String(e))), [gateway, refresh])
  useEffect(() => {
    setDetail(null); scroll.current?.scrollTo(0)
    if (!gateway || !selected) return
    return poll(async live => { const v = await monitorAction(gateway.rpc, selected, 'inspect'); if (live()) setDetail(v) }, e => setError(String(e)))
  }, [gateway, selected, refresh])
  const selectedView = detail?.id === selected ? detail : rows.find(r => r.id === selected), action = selectedView?.stopAction
  const [confirm, setConfirm] = useState<{ id: string; action: NonNullable<typeof action> } | null>(null)
  const actionLabel = action === 'stop-watch' ? 'S stop' : action === 'cancel-reactions' ? 'S cancel reactions' : selectedView?.state === 'detached' ? 'Owned by another daemon' : 'No cancellable work'
  const stop = () => {
    if (!gateway || !selected || busy || !action) return
    setBusy(true)
    void monitorAction(gateway.rpc, selected, 'stop').then(() => { if (alive.current) setRefresh(v => v + 1) }).catch(e => { if (alive.current) setError(String(e)) }).finally(() => { if (alive.current) setBusy(false) })
  }
  useKeyboard(k => {
    if (k.eventType === 'release' || creating || editing) return
    if (confirm) { consumeKey(k); if (isPlainKey(k, 'y') || isAcceptKey(k)) { if (confirm.id === selected && confirm.action === action) stop(); setConfirm(null) } else if (k.name === 'escape' || isPlainKey(k, 'n')) setConfirm(null); return }
    const paging = isPageUpKey(k) || isPageDownKey(k)
    if (!paging && !['escape', 'up', 'down', 's', 'r', 'n', 'e', 'home', 'end'].includes(k.name)) return
    consumeKey(k)
    if (k.name === 'escape') patchOverlayState({ monitors: false })
    else if (k.name === 'e' && selectedView?.policy) setEditing(selectedView)
    else if (k.name === 'n') setCreating(true)
    else if (k.name === 's' && action && !busy) setConfirm({ id: selected, action })
    else if (k.name === 'r') { setError(''); setRefresh(v => v + 1) }
    else if (k.name === 'up' || k.name === 'down') setSelected(rows[stepIndex(rows.findIndex(r => r.id === selected), k.name === 'up' ? -1 : 1, rows.length)]?.id ?? '')
    else if (k.name === 'home' || k.name === 'end') scroll.current?.scrollTo(k.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else scroll.current?.scrollBy((isPageUpKey(k) ? -1 : 1) * Math.max(1, size.height - 10))
  })
  if (editing || creating) return <FullScreenCanvasShell t={t}>{editing ? <MonitorPolicy monitor={editing} onClose={() => setEditing(null)} onSaved={() => { setEditing(null); setRefresh(v => v + 1) }} t={t} /> : <MonitorCreate onClose={() => setCreating(false)} onCreated={id => { setCreating(false); setSelected(id); setRefresh(v => v + 1) }} t={t} />}</FullScreenCanvasShell>
  const wide = size.width >= 100, count = wide ? Math.max(1, Math.floor((size.height - 13) / 2)) : 3, start = Math.max(0, rows.findIndex(r => r.id === selected) - count + 1)
  const footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2)), narrowActionBanner = !confirm && !busy && rows.length > 0 && footerWidth < 56
  const actionHint: KeyboardHint = action === 'stop-watch' ? { key: 'S', label: 'stop' } : action === 'cancel-reactions' ? { key: 'S', label: 'cancel reactions' } : { key: '', label: actionLabel }
  const hints: KeyboardHint[] = !rows.length ? [{ key: 'N', label: 'new' }, { key: 'R', label: 'refresh' }, { key: 'Esc', label: 'close' }]
    : [...(narrowActionBanner ? [] : [actionHint]), { key: 'N', label: 'new' }, { key: '↑/↓', label: 'select' }, { key: 'E', label: size.width < 60 ? 'limits' : 'edit limits' }, { key: 'R', label: 'refresh' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: 'close' }]
  const note = detail ? srcNote(detail) : ''
  return (
    <FullScreenCanvasShell
      {...(confirm || busy ? { footer: <Text color={confirm ? t.color.warn : t.ds.secondary} wrap="wrap">{confirm ? `${confirm.action === 'stop-watch' ? 'Stop monitor' : 'Cancel reactions for'} ${confirm.id}? Y/Enter confirm · N/Esc back` : 'Applying cancellation…'}</Text> } : narrowActionBanner ? { footer: <Box flexDirection="column" flexShrink={0} width="100%"><Text bold={Boolean(action)} color={action ? t.color.accent : t.ds.meta} wrap="truncate-end">{actionLabel}</Text><KeyboardFooter hints={hints} padX={0} t={t} width={footerWidth} /></Box> } : { keyboardHints: hints })}
      subtitle="Watch for changes. Keep the important events in view." t={t} title={<>Monitors · {rows.filter(r => r.state === 'watching').length} watching</>} {...(rows.length ? { titleMeta: `${rows.length} total` } : {})}
    >
      <StatusMessage t={t} text={error} tone="warn" />
      {!rows.length ? <DialogEmpty action="+ N  Create monitor" description="Watch a file, terminal or connected source." onAction={() => setCreating(true)} symbol="◎" t={t} title="No watches in this session." />
        : <SplitPane left={<>{rows.slice(start, start + count).map(r => <Box flexDirection="column" height={2} key={r.id} onMouseDown={() => setSelected(r.id)}><Text bold={r.id === selected} color={r.id === selected ? t.ds.strong : t.color.text} wrap="truncate-end">{r.id === selected ? '> ' : '  '}{srcTitle(r, ' · ')}</Text><Text color={t.ds.secondary} wrap="truncate-end">  {r.state} · {srcSub(r)}</Text></Box>)}</>} leftHeight={Math.min(6, rows.length * 2 + 1)} leftWidth="35%" right={<scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>{detail ? <Box flexDirection="column" flexShrink={0}><DialogSection t={t}>SOURCE</DialogSection><Text bold color={t.color.text} wrap="wrap">{srcTitle(detail, ': ')}</Text><Text color={t.ds.secondary} wrap="wrap">{detail.state} · {detail.reaction}</Text>{note ? <Text color={t.ds.secondary} wrap="wrap">{note}</Text> : null}<Text color={t.ds.secondary} wrap="wrap">Expires: {new Date(detail.expiresAt).toLocaleString()}</Text>{detail.sourceStatus ? <Text color={t.ds.secondary} wrap="wrap">{detail.sourceStatus}</Text> : null}{detail.error ? <Text color={t.color.warn} wrap="wrap">{detail.error}</Text> : null}{detail.omittedEvents ? <Text color={t.ds.secondary}>Earlier events: {detail.omittedEvents} · inspect Runs for history</Text> : null}<DialogSection t={t}>RECENT EVENTS</DialogSection><Text color={t.color.text} wrap="wrap">{detail.events.join('\n\n') || 'No matching events yet.'}</Text></Box> : <Text color={t.ds.secondary}>Select a watch to inspect.</Text>}</scrollbox>} t={t} wide={wide} />}
    </FullScreenCanvasShell>
  )
}
