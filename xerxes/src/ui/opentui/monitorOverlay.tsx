// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { listMonitors, monitorAction, type MonitorView } from '../lib/monitors.js'
import type { Theme } from '../theme.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { isPlainLetter } from './settingsFormLayout.js'
import { overlayPanelSize } from './overlayLayout.js'
import { MonitorPolicy } from './monitorPolicy.js'
import { MonitorCreate } from './monitorCreate.js'
import { Box, Text } from './primitives.js'
import { DialogEmpty, DialogSection, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'

export function MonitorOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway()
  const terminal = useTerminalDimensions()
  const [editing, setEditing] = useState<MonitorView | null>(null)
  const [creating, setCreating] = useState(false)
  const size = overlayPanelSize(terminal, { maxWidth: creating ? 120 : 124, maxHeight: 38, minWidth: 32, ...(creating ? { desiredHeight: 32 } : {}) })
  const [rows, setRows] = useState<MonitorView[]>([])
  const [selected, setSelected] = useState('')
  const [detail, setDetail] = useState<MonitorView | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [refresh, setRefresh] = useState(0)
  const alive = useRef(true)
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => {
    let current = true
    let timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => {
      try {
        if (!gateway) throw new Error('Connect to a daemon to inspect monitors.')
        const values = await listMonitors(gateway.rpc)
        if (!current) return
        setRows(values)
        setSelected(id => values.some(row => row.id === id) ? id : values[0]?.id ?? '')
      } catch (failure) { if (current) setError(String(failure)) }
      finally { if (current) timer = setTimeout(() => { void load() }, 2000) }
    }
    void load()
    return () => { current = false; if (timer) clearTimeout(timer) }
  }, [gateway, refresh])
  useEffect(() => {
    let current = true
    let timer: ReturnType<typeof setTimeout> | undefined
    setDetail(null)
    scroll.current?.scrollTo(0)
    const load = async () => {
      if (!gateway || !selected) return
      try {
        const value = await monitorAction(gateway.rpc, selected, 'inspect')
        if (current) setDetail(value)
      } catch (failure) { if (current) setError(String(failure)) }
      finally { if (current) timer = setTimeout(() => { void load() }, 2000) }
    }
    void load()
    return () => { current = false; if (timer) clearTimeout(timer) }
  }, [gateway, selected, refresh])
  const selectedView = detail?.id === selected ? detail : rows.find(row => row.id === selected)
  const action = selectedView?.stopAction
  const [confirm, setConfirm] = useState<{ id: string; action: NonNullable<typeof action> } | null>(null)
  const actionLabel = action === 'stop-watch' ? 'S stop' : action === 'cancel-reactions' ? 'S cancel reactions' : selectedView?.state === 'detached' ? 'Owned by another daemon' : 'No cancellable work'
  const stop = () => {
    if (!gateway || !selected || busy || !action) return
    setBusy(true)
    void monitorAction(gateway.rpc, selected, 'stop').then(() => {
      if (alive.current) setRefresh(value => value + 1)
    }).catch(failure => { if (alive.current) setError(String(failure)) })
      .finally(() => { if (alive.current) setBusy(false) })
  }
  useKeyboard(key => {
    if (key.eventType === 'release' || creating || editing) return
    if (confirm) {
      key.preventDefault(); key.stopPropagation()
      if (isPlainLetter(key, 'y') || isAcceptKey(key)) { if (confirm.id === selected && confirm.action === action) stop(); setConfirm(null) }
      else if (key.name === 'escape' || isPlainLetter(key, 'n')) setConfirm(null)
      return
    }
    const paging = isPageUpKey(key) || isPageDownKey(key)
    if (!paging && !['escape', 'up', 'down', 's', 'r', 'n', 'e', 'home', 'end'].includes(key.name)) return
    key.preventDefault(); key.stopPropagation()
    if (key.name === 'escape') patchOverlayState({ monitors: false })
    else if (key.name === 'e' && selectedView?.policy) setEditing(selectedView)
    else if (key.name === 'n') setCreating(true)
    else if (key.name === 's' && action && !busy) setConfirm({ id: selected, action })
    else if (key.name === 'r') { setError(''); setRefresh(value => value + 1) }
    else if (key.name === 'up' || key.name === 'down') {
      const next = Math.max(0, Math.min(rows.length - 1, rows.findIndex(row => row.id === selected) + (key.name === 'up' ? -1 : 1)))
      setSelected(rows[next]?.id ?? '')
    } else if (key.name === 'home') scroll.current?.scrollTo(0)
    else if (key.name === 'end') scroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
    else scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, size.height - 10))
  })
  const wide = size.width >= 100
  const count = wide ? Math.max(1, Math.floor((size.height - 13) / 2)) : 3
  const start = Math.max(0, rows.findIndex(row => row.id === selected) - count + 1)
  if (editing || creating) {
    return (
      <FullScreenCanvasShell t={t}>
        {editing ? (
          <MonitorPolicy t={t} monitor={editing} onClose={() => setEditing(null)} onSaved={() => { setEditing(null); setRefresh(value => value + 1) }} />
        ) : (
          <MonitorCreate t={t} onClose={() => setCreating(false)} onCreated={id => { setCreating(false); setSelected(id); setRefresh(value => value + 1) }} />
        )}
      </FullScreenCanvasShell>
    )
  }
  const actionHint: KeyboardHint =
    action === 'stop-watch'
      ? { key: 'S', label: 'stop' }
      : action === 'cancel-reactions'
        ? { key: 'S', label: 'cancel reactions' }
        : { key: '', label: actionLabel }
  const footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2))
  const narrowActionBanner = !confirm && !busy && rows.length > 0 && footerWidth < 56
  const keyboardHints: KeyboardHint[] = !rows.length
    ? [
        { key: 'N', label: 'new' },
        { key: 'R', label: 'refresh' },
        { key: 'Esc', label: 'close' }
      ]
    : [
        ...(narrowActionBanner ? [] : [actionHint]),
        { key: 'N', label: 'new' },
        { key: '↑/↓', label: 'select' },
        { key: 'E', label: size.width < 60 ? 'limits' : 'edit limits' },
        { key: 'R', label: 'refresh' },
        { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' },
        { key: 'Esc', label: 'close' }
      ]
  return (
    <FullScreenCanvasShell
      footer={
        confirm || busy ? (
          <Text wrap="wrap" color={confirm ? t.color.warn : t.ds.secondary}>
            {confirm ? `${confirm.action === 'stop-watch' ? 'Stop monitor' : 'Cancel reactions for'} ${confirm.id}? Y/Enter confirm · N/Esc back` : 'Applying cancellation…'}
          </Text>
        ) : narrowActionBanner ? (
          <Box flexDirection="column" flexShrink={0} width="100%">
            <Text bold={Boolean(action)} color={action ? t.color.accent : t.ds.meta} wrap="truncate-end">{actionLabel}</Text>
            <KeyboardFooter hints={keyboardHints} padX={0} t={t} width={footerWidth} />
          </Box>
        ) : undefined
      }
      keyboardHints={confirm || busy || narrowActionBanner ? undefined : keyboardHints}
      subtitle="Watch for changes. Keep the important events in view."
      t={t}
      title={<>Monitors · {rows.filter(row => row.state === 'watching').length} watching</>}
      titleMeta={rows.length ? `${rows.length} total` : undefined}
    >
      {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
      {!rows.length ? <DialogEmpty t={t} title="No watches in this session." description="Watch a file, terminal or connected source." action="+ N  Create monitor" onAction={() => setCreating(true)} symbol="◎" /> : (<Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} minHeight={0}>
        <Box width={wide ? '35%' : '100%'} height={wide ? '100%' : Math.min(6, rows.length * 2 + 1)} flexDirection="column" paddingRight={wide ? 2 : 0}>
          {rows.slice(start, start + count).map(row => <Box key={row.id} height={2} flexDirection="column" onMouseDown={() => setSelected(row.id)}>
            <Text bold={row.id === selected} color={row.id === selected ? t.ds.strong : t.color.text} wrap="truncate-end">{row.id === selected ? '> ' : '  '}{row.source?.kind === 'file' ? `File changes · ${row.source.path}` : row.source?.kind === 'websocket' ? `Websocket · ${row.source.url}` : row.source?.kind === 'webhook' ? `Webhook · ${row.source.name}` : row.match}</Text>
            <Text color={t.ds.secondary} wrap="truncate-end">  {row.state} · {row.source?.kind === 'file' ? row.source.workspace : row.source?.kind === 'websocket' ? 'server push' : row.source?.kind === 'webhook' ? 'configured source' : row.terminalId}</Text>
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
            {detail ? <Box flexDirection="column" flexShrink={0}>
              <DialogSection t={t}>SOURCE</DialogSection><Text bold color={t.color.text} wrap="wrap">{detail.source?.kind === 'file' ? `File changes: ${detail.source.path}` : detail.source?.kind === 'websocket' ? `Websocket: ${detail.source.url}` : detail.source?.kind === 'webhook' ? `Webhook: ${detail.source.name}` : `Match: ${detail.match}`}</Text>
              <Text color={t.ds.secondary} wrap="wrap">{detail.state} · {detail.reaction}</Text>
              {detail.source?.kind === 'file' ? <Text color={t.ds.secondary} wrap="wrap">Workspace: {detail.source.workspace} · metadata changes only</Text> : null}
              {detail.source?.kind === 'websocket' ? <Text color={t.ds.secondary} wrap="wrap">Text-only server push · duplicates suppressed · reconnect gaps possible</Text> : null}
              {detail.source?.kind === 'webhook' ? <Text color={t.ds.secondary} wrap="wrap">Configured webhook · text-only payloads · delivery gaps possible</Text> : null}
              <Text color={t.ds.secondary} wrap="wrap">Expires: {new Date(detail.expiresAt).toLocaleString()}</Text>
              {detail.sourceStatus ? <Text color={t.ds.secondary} wrap="wrap">{detail.sourceStatus}</Text> : null}
              {detail.error ? <Text color={t.color.warn} wrap="wrap">{detail.error}</Text> : null}
              {detail.omittedEvents ? <Text color={t.ds.secondary}>Earlier events: {detail.omittedEvents} · inspect Runs for history</Text> : null}
              <DialogSection t={t}>RECENT EVENTS</DialogSection><Text color={t.color.text} wrap="wrap">{detail.events.join('\n\n') || 'No matching events yet.'}</Text>
            </Box> : <Text color={t.ds.secondary}>Select a watch to inspect.</Text>}
          </scrollbox>
        </Box>
      </Box>)}
    </FullScreenCanvasShell>
  )
}
