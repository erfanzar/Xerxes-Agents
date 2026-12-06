// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import type { Theme } from '../theme.js'
import { TopIdentityBar } from './appChrome.js'
import { KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { Box, Span, Text } from './primitives.js'
import { DialogEmpty } from './dialogChrome.js'
import { isActive, useActivity, type ActivityRow } from './useActivity.js'

export function activityAction(row: ActivityRow): { method: string; params: Record<string, unknown> } | null {
  if (!row.action) return null
  if (row.kind === 'shell') return { method: 'terminal.control', params: { terminal_id: row.id, action: 'kill' } }
  if (row.kind === 'watcher') return { method: 'monitor.stop', params: { monitor_id: row.id } }
  return { method: row.action === 'cancel' ? 'schedule.cancel' : 'schedule.pause', params: { schedule_id: row.id, revision: row.revision } }
}
export function ActivityOverlay({ sessionId, t }: { sessionId: string | null; t: Theme }) {
  const { rows, omitted, now, error, hasSnapshot, loading, refresh, revision, gateway } = useActivity(sessionId)
  const terminal = useTerminalDimensions()
  const uiState = useStore($uiState)
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - 4)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))
  const [selected, setSelected] = useState('')
  const [inspecting, setInspecting] = useState<{ kind: ActivityRow['kind']; id: string; sessionId: string | null } | null>(null)
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  const [output, setOutput] = useState('')
  const [filter, setFilter] = useState(0)
  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState('')
  const filters = ['all', 'shell', 'watcher', 'schedule'] as const
  const visible = rows.filter(row => filter === 0 || row.kind === filters[filter])
  const index = Math.max(0, visible.findIndex(row => row.kind + ':' + row.id === selected))
  const row = inspecting ? rows.find(item => inspecting.sessionId === sessionId && item.kind === inspecting.kind && item.id === inspecting.id) : visible[index]
  const actionLabel = row?.action === 'pause' ? 'Pause schedule' : row?.action === 'cancel' ? 'Cancel current run' : row?.kind === 'watcher' ? 'Stop watch / reactions' : 'Stop shell'
  const stop = async () => {
    if (!row || !sessionId || !gateway || busy) return
    const action = activityAction(row)
    if (!action) return
    setBusy(true); setActionError('')
    try {
      const result = await gateway.gw.request<{ ok?: boolean; error?: string; requested?: boolean }>(action.method, { ...action.params, session_id: sessionId })
      if (!result?.ok || result.requested === false) throw new Error(result?.error ?? 'Work already stopped; refresh its status.')
      refresh()
    } catch (error) { setActionError(error instanceof Error ? error.message : String(error)) }
    finally { setBusy(false) }
  }
  const inspect = () => { if (row && !inspecting) setInspecting({ kind: row.kind, id: row.id, sessionId }) }
  useEffect(() => {
    if (!inspecting || !row || !gateway) return
    let active = true
    setOutput('Loading details…')
    const method = row.kind === 'shell' ? 'terminal.inspect' : row.kind === 'watcher' ? 'monitor.inspect' : 'schedule.inspect'
    const params = row.kind === 'shell' ? { terminal_id: row.id, max_output_chars: 20000 } : row.kind === 'watcher' ? { monitor_id: row.id } : { schedule_id: row.id }
    void gateway.gw.request<Record<string, unknown>>(method, { ...params, session_id: sessionId }).then(result => {
      if (result.ok !== true) throw new Error(String(result.error ?? 'Inspection failed'))
      const value = result.terminal ?? result.monitor ?? result.job ?? result
      const detail = value && typeof value === 'object' ? value as Record<string, unknown> : {}
      const body = row.kind === 'shell' ? String(detail.output || '(No output yet)') : row.kind === 'watcher'
        ? [row.detail, 'State: ' + row.state, ...(Array.isArray(detail.events) ? detail.events.map((event: unknown) => event && typeof event === 'object' && 'text' in event ? String(event.text) : '') : [])].join('\n\n')
        : [row.detail, 'State: ' + row.state, row.nextRunAt ? 'Next run: ' + new Date(row.nextRunAt).toLocaleString() : 'No next run', row.lastState ? 'Last run: ' + row.lastState : 'No previous run'].join('\n\n')
      if (active) setOutput(body.slice(0, 30000))
    }).catch(error => { if (active) setOutput(String(error)) })
    return () => { active = false }
  }, [inspecting, row?.id, row?.state, sessionId, gateway, revision])
  useKeyboard(key => {
    const page = isPageUpKey(key) || isPageDownKey(key)
    if (key.eventType === 'release' || !(inspecting && page) && !isAcceptKey(key) && !['escape', 'up', 'down', 'tab', 's', 'r'].includes(key.name)) return
    key.preventDefault(); key.stopPropagation()
    if (inspecting && (page || key.name === 'up' || key.name === 'down')) scroll.current?.scrollBy((page ? Math.max(1, fullHeight - 13) : 1) * (isPageUpKey(key) || key.name === 'up' ? -1 : 1))
    else if (key.name === 'escape') { if (inspecting) setInspecting(null); else patchOverlayState({ activity: false }) }
    else if (key.name === 'tab') { if (!inspecting) setFilter(n => (n + 1) % filters.length) }
    else if (key.name === 's') void stop()
    else if (key.name === 'r') refresh()
    else if (isAcceptKey(key)) inspect()
    else { const next = visible[Math.max(0, Math.min(visible.length - 1, index + (key.name === 'down' ? 1 : -1)))]; if (next) setSelected(next.kind + ':' + next.id) }
  })
  const listViewportRows = Math.max(3, fullHeight - (fullHeight >= 24 ? 15 : 10))
  const count = Math.max(1, Math.floor(listViewportRows / 2))
  const start = Math.max(0, index - count + 1)
  const inspectionStatus = !gateway?.gw ? 'Daemon disconnected' : !sessionId ? 'No active session' : inspecting?.sessionId !== sessionId ? 'Session changed' : error || (hasSnapshot ? 'Item no longer available' : 'Loading activity…')
  const activeCount = rows.filter(isActive).length
  const scheduledCount = rows.filter(item => item.state === 'scheduled').length
  const summaryMeta = `${activeCount} active · ${scheduledCount} scheduled${omitted ? ` · ${omitted} older omitted` : ''}`
  const filterLabel = (name: typeof filters[number]): string =>
    name === 'all' ? 'All activity' : name === 'shell' ? 'Shells' : name === 'watcher' ? 'Watchers' : 'Schedules'

  return (
    <box
      backgroundColor={canvasBg}
      flexDirection="column"
      height="100%"
      left={0}
      position="absolute"
      top={0}
      width="100%"
      zIndex={150}
    >
      {fullHeight >= 20 ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box
        flexDirection="column"
        flexGrow={1}
        flexShrink={1}
        minHeight={0}
        overflow="hidden"
        paddingBottom={fullHeight >= 24 ? 1 : 0}
        paddingTop={fullHeight >= 24 ? 1 : 0}
        paddingX={2}
        width="100%"
      >
        <SectionRuleHeader
          label={inspecting && row ? `Activity · ${row.title}` : 'Background activity'}
          meta={inspecting && row ? `${row.kind} · ${row.state}` : summaryMeta}
          t={t}
          width={innerWidth}
        />
        {!inspecting && fullHeight >= 24 ? (
          <Text color={t.ds.secondary} wrap="truncate-end">
            Shells and watches in this chat · schedules in this workspace
          </Text>
        ) : null}
        {!inspecting ? (
          <Box flexDirection="row" flexShrink={0} gap={1} marginTop={fullHeight >= 24 ? 1 : 0} overflow="hidden" width="100%">
            {filters.map((name, i) => {
              const isCurrent = filter === i
              return (
                <Box
                  backgroundColor={isCurrent ? t.ds.selected : undefined}
                  flexShrink={0}
                  key={name}
                  onClick={() => setFilter(i)}
                  paddingX={1}
                >
                  <Text bold={isCurrent} color={isCurrent ? t.color.accent : t.ds.meta} wrap="truncate-end">
                    {filterLabel(name)}
                  </Text>
                </Box>
              )
            })}
          </Box>
        ) : null}
        {inspecting ? (
          <scrollbox ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0, marginTop: 1 }} contentOptions={{ flexDirection: 'column' }}>
            <Text color={t.color.text} wrap="wrap">{row ? row.title + '\n\n' + output : inspectionStatus}</Text>
          </scrollbox>
        ) : (
          <Box flexGrow={1} flexShrink={1} minHeight={0} flexDirection="column" overflow="hidden" paddingTop={1}>
            {!gateway?.gw || !sessionId ? (
              <Text color={t.ds.secondary}>{!gateway?.gw ? 'Daemon disconnected' : 'No active session'}</Text>
            ) : loading ? (
              <Text color={t.ds.secondary}>Loading activity…</Text>
            ) : !visible.length && !error ? (
              <DialogEmpty t={t} title="Nothing running here." description="Background commands, watches and schedules appear automatically." />
            ) : null}
            {visible.slice(start, start + count).map(item => {
              const isSelected = item === row
              const elapsed = item.startedAt !== null ? ` · ${Math.max(0, Math.floor(((item.endedAt ?? now) - item.startedAt) / 1000))}s` : ''
              return (
                <Box
                  backgroundColor={isSelected ? t.ds.selected : undefined}
                  flexDirection="column"
                  flexShrink={0}
                  key={item.kind + ':' + item.id}
                  onClick={() => setSelected(item.kind + ':' + item.id)}
                  paddingX={1}
                >
                  <Text wrap="truncate-end">
                    <Span color={isSelected ? t.color.accent : t.ds.meta}>{isSelected ? '> ' : '  '}</Span>
                    <Span color={item.state === 'failed' ? t.color.warn : isActive(item) ? t.color.accent : t.ds.meta}>
                      {isActive(item) ? '● ' : '○ '}
                    </Span>
                    <Span bold={isSelected} color={item.state === 'failed' ? t.color.warn : isSelected ? t.color.accent : t.color.text}>
                      {item.title}
                    </Span>
                  </Text>
                  <Text color={t.ds.secondary} wrap="truncate-end">
                    {`    ${item.kind} · ${item.state}${elapsed}${item.scope === 'workspace' ? ' · workspace' : ''}`}
                  </Text>
                </Box>
              )
            })}
          </Box>
        )}
        {!inspecting && row ? (
          <Box
            {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
            flexDirection="column"
            flexShrink={0}
            marginTop={fullHeight >= 24 ? 1 : 0}
            paddingTop={fullHeight >= 24 ? 1 : 0}
            width="100%"
          >
            <Text bold color={t.color.text} wrap="truncate-end">{row.title}</Text>
            {row.detail ? <Text color={t.ds.secondary} wrap="truncate-end">{row.detail}</Text> : null}
            {row.nextRunAt ? <Text color={t.ds.meta} wrap="truncate-end">Next run: {new Date(row.nextRunAt).toLocaleString()}</Text> : null}
            {busy ? <Text color={t.color.warn} wrap="truncate-end">Requesting…</Text> : null}
          </Box>
        ) : null}
        {actionError || (!inspecting && error) ? (
          <Box flexShrink={0} marginTop={1}>
            <Text color={t.color.warn} wrap="wrap">{actionError || error}</Text>
          </Box>
        ) : null}
        <Box
          {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexShrink={0}
          marginTop={fullHeight >= 24 ? 1 : 0}
          width="100%"
        >
          <KeyboardHintFooter
            optional={
              inspecting
                ? [
                    { key: '⌃b/⌃f', action: 'page' },
                    { key: '↑↓', action: 'scroll' },
                    { key: 'R', action: 'refresh' },
                    ...(row?.action ? [{ key: 'S', action: actionLabel.toLowerCase() }] : [])
                  ]
                : [
                    { key: 'Tab', action: 'filter' },
                    { key: '↑↓', action: 'select' },
                    ...(row ? [{ key: 'Enter', action: 'details' }] : []),
                    ...(row?.action ? [{ key: 'S', action: actionLabel.toLowerCase() }] : []),
                    { key: 'R', action: 'refresh' }
                  ]
            }
            pinned={[{ key: 'Esc', action: inspecting ? 'back' : 'close' }]}
            t={t}
            width={innerWidth}
          />
        </Box>
      </Box>
    </box>
  )
}
