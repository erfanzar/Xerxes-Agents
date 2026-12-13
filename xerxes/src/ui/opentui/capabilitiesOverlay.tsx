// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiState } from '../app/uiStore.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DrawerTabBar, FullScreenCanvasShell, InlineSearchRow, StyledMarkdownDoc, truncateEnd, type DrawerTab, type KeyboardHint } from './dialogChrome.js'
import { applyTextEditKey, clampIndex, consumeKey, decodePasteText, SplitPane, stepIndex } from './overlayKit.js'
import { Box, Span, Text } from './primitives.js'

type Entry = { name: string; description: string; uses: number; source?: string; tags?: string[]; platform_supported?: boolean; exposure?: string }
type Catalog = { ok: boolean; skills: Entry[]; tools: Entry[]; total_skills?: number; tools_source?: string; error?: string; model?: string; provider_profile?: string; reasoning_effort?: string }

const TOOL_GROUPS: readonly (readonly [RegExp, string])[] = [
  [/mcp/i, 'MCP integrations'],
  [/skill|memory/i, 'Skills & memory'],
  [/agent|spawn|delegate|taskget|tasklist|await|swarm|read_board|post_message/i, 'Agents & delegation'],
  [/shell|exec|terminal|process|command/i, 'Terminal & processes'],
  [/file|read|write|edit|patch|grep|glob|dir/i, 'Files & code'],
  [/browser|web|search|fetch/i, 'Web & browser'],
  [/goal|todo|schedule|cron|monitor|watch/i, 'Planning & background work'],
]

export const toolGroup = (name: string): string => TOOL_GROUPS.find(([re]) => re.test(name))?.[1] ?? 'Other tools'

const DESTINATIONS = [
  { name: 'Models & provider profiles', detail: 'Choose the provider profile first, then a model. /model', key: 'modelPicker' },
  { name: 'Reasoning effort', detail: 'Choose the effort supported by the current model. /reasoning', key: 'reasoningPicker' },
  { name: 'Session & goal artifacts', detail: 'Browse, read and copy saved reports, plans and goal logs. /artifacts', key: 'artifacts' },
  { name: 'MCP connections', detail: 'Inspect connected servers, tools and configuration. /mcp', key: 'mcpSettings' },
  { name: 'Schedules & templates', detail: 'Start from a task example, preview timing and choose delivery. /schedules', key: 'schedules' },
  { name: 'Custom agents', detail: 'Inspect, edit or generate a specialist from a description. /custom-agents', key: 'customAgentEditor' },
  { name: 'Side question', detail: 'Ask an ephemeral read-only question without interrupting or polluting chat. /btw', key: 'sideQuestion' },
  { name: 'Immortals board', detail: 'Inspect live Immortals members, channels and shared board messages. /immortals', key: 'swarm' },
  { name: 'Remote workspaces', detail: 'Browse SSH hosts and remote project folders. /machine', key: 'machinePicker' },
] as const

export function CapabilitiesOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway(), ui = useStore($uiState), terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(10, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - (fullWidth >= 60 ? 4 : 2))

  const [tab, setTab] = useState(0), [query, setQuery] = useState(''), [selected, setSelected] = useState(0)
  const [popular, setPopular] = useState(true), [refresh, setRefresh] = useState(0)
  const [catalog, setCatalog] = useState<Catalog | null>(null), [error, setError] = useState(''), [preview, setPreview] = useState('')
  const queryRef = useRef(''), scroll = useRef<ScrollBoxRenderable | null>(null)
  const setQ = (next: string) => { queryRef.current = next; setQuery(next) }

  useEffect(() => {
    let current = true
    setCatalog(null); setError('')
    if (!gateway) { setError('Connect to a daemon to inspect capabilities.'); return }
    void gateway.rpc<Catalog>('capabilities.list', {})
      .then(res => {
        if (!current) return
        if (!res?.ok || !Array.isArray(res.skills) || !Array.isArray(res.tools)) throw new Error(res?.error || 'Invalid capability catalog')
        if (![...res.skills, ...res.tools].every(r => typeof r?.name === 'string' && typeof r.uses === 'number')) throw new Error('Invalid capability record')
        setCatalog(res)
      })
      .catch(err => { if (current) setError(String(err)) })
    return () => { current = false }
  }, [gateway, ui.sid, refresh])

  const source: Entry[] = tab === 0 ? (catalog?.skills ?? []) : tab === 1 ? (catalog?.tools ?? []) : DESTINATIONS.map(d => ({ name: d.name, description: d.detail, uses: 0 }))
  const needle = query.toLowerCase()
  const rows = source
    .filter(r => `${r.name} ${r.description} ${tab === 1 ? toolGroup(r.name) : r.tags?.join(' ') ?? ''}`.toLowerCase().includes(needle))
    .sort((a, b) => (tab === 1 ? toolGroup(a.name).localeCompare(toolGroup(b.name)) : 0) || (popular ? b.uses - a.uses : 0) || a.name.localeCompare(b.name))
  const index = clampIndex(selected, rows.length), row = rows[index]

  useEffect(() => {
    let current = true
    scroll.current?.scrollTo(0); setPreview('')
    if (tab !== 0 || !row || !gateway) return
    setPreview('Loading instructions…')
    void gateway.rpc<{ ok: boolean; instructions?: string; truncated?: boolean; error?: string }>('capabilities.inspect', { name: row.name })
      .then(res => {
        if (current) setPreview(res?.ok ? `${res.instructions ?? ''}${res.truncated ? '\n[Preview shortened; open the source for full instructions.]' : ''}` : res?.error || 'Preview unavailable')
      })
      .catch(err => { if (current) setPreview(String(err)) })
    return () => { current = false }
  }, [tab, row?.name, gateway, refresh, ui.sid])

  const changeTab = (next: number) => { setTab(next); setQ(''); setSelected(0) }

  useKeyboard(key => {
    if (key.eventType === 'release') return
    const name = key.name?.toLowerCase() ?? ''
    if (name === 'escape') { consumeKey(key); patchOverlayState({ capabilities: false }); return }
    if (name === 'tab') { consumeKey(key); changeTab((tab + (key.shift ? 2 : 1)) % 3); return }
    if (name === 'up' || name === 'down') { consumeKey(key); setSelected(stepIndex(index, name === 'up' ? -1 : 1, rows.length)); return }
    if (isPageUpKey(key) || isPageDownKey(key)) { consumeKey(key); scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * 8); return }
    if (key.ctrl && name === 'r') { consumeKey(key); setRefresh(v => v + 1); return }
    if (key.ctrl && name === 's') { consumeKey(key); setPopular(v => !v); return }
    if (isAcceptKey(key)) {
      consumeKey(key)
      const dest = tab === 2 && row ? DESTINATIONS.find(d => d.name === row.name) : undefined
      if (dest) patchOverlayState({ capabilities: false, [dest.key]: true })
      return
    }
    const edited = applyTextEditKey(queryRef.current, key)
    if (edited !== null) { consumeKey(key); setQ(edited); setSelected(0) }
  })

  usePaste(event => {
    event.preventDefault(); event.stopPropagation()
    const text = decodePasteText(event.bytes, true)
    if (text) { setQ(queryRef.current + text); setSelected(0) }
  })

  const wide = innerWidth >= 90
  const leftWidth = wide ? Math.max(34, Math.min(58, Math.floor(innerWidth * 0.38))) : innerWidth
  const leftCols = Math.max(12, leftWidth - (wide ? 2 : 0))
  const overhead = (fullHeight >= 26 ? 12 : fullHeight >= 20 ? 10 : 7) + (error ? 1 : 0)
  const count = wide ? Math.max(2, Math.floor((fullHeight - overhead) / 2)) : Math.max(2, Math.min(4, fullHeight - 10))
  const start = Math.max(0, index - count + 1)
  const tabItems: readonly DrawerTab[] = [
    { id: '0', label: `Skills ${catalog?.skills.length ?? '…'}` },
    { id: '1', label: `Tools ${catalog?.tools.length ?? '…'}` },
    { id: '2', label: 'Controls' },
  ]
  const metaLine = tab === 2
    ? `${catalog?.model || ui.info?.model || 'Model unavailable'} · profile: ${catalog?.provider_profile || 'not reported'} · reasoning: ${catalog?.reasoning_effort || ui.info?.reasoning_effort || 'not reported'}`
    : `${rows.length} ${rows.length === 1 ? 'match' : 'matches'} · ${popular ? 'Most used' : 'Name order'} · counts: retained session history`
  const keyboardHints: KeyboardHint[] = [
    { key: '↑/↓', label: 'Select' }, { key: 'Tab', label: 'Category' },
    ...(tab === 2 ? [{ key: 'Enter', label: 'Open' }] : []),
    { key: PAGE_KEY_HINT.replace(' page', ''), label: 'Page' },
    { key: 'Ctrl+S', label: 'Sort' }, { key: 'Ctrl+R', label: 'Refresh' }, { key: 'Esc', label: 'close' },
  ]

  const leftPane = (
    <Box flexDirection="column" flexShrink={0} overflow="hidden" width="100%">
      {!rows.length && catalog ? <Text color={t.ds.secondary}>No matching capabilities.</Text> : null}
      {rows.slice(start, start + count).map((item, offset) => {
        const sel = index === start + offset, suffix = tab < 2 ? ` · ${item.uses}` : ''
        const desc = tab === 1 ? toolGroup(item.name) : item.tags?.join(' · ') || item.description
        return (
          <Box flexDirection="column" flexShrink={0} key={item.name} onMouseDown={() => setSelected(start + offset)} width="100%">
            <Text wrap="truncate-end">
              <Span bold={sel} color={sel ? t.color.accent : t.ds.meta}>{sel ? '> ' : '  '}</Span>
              <Span bold={sel} color={sel ? t.ds.strong : t.color.text}>{truncateEnd(item.name, Math.max(8, leftCols - 2 - suffix.length))}</Span>
              {suffix ? <Span color={t.ds.meta}>{suffix}</Span> : null}
            </Text>
            {wide ? <Text color={t.ds.meta} wrap="truncate-end">{`  ${truncateEnd(desc, Math.max(8, leftCols - 2))}`}</Text> : null}
          </Box>
        )
      })}
    </Box>
  )

  const rightPane = (
    <scrollbox contentOptions={{ flexDirection: 'column' }} flexGrow={1} minHeight={0} ref={scroll}>
      {row ? (
        <>
          <Text bold color={t.color.accent} wrap="wrap">{row.name}</Text>
          <Text color={t.color.text} wrap="wrap">{row.description || 'No description supplied.'}</Text>
          {tab === 0 ? (
            <>
              {row.source ? <Text color={t.ds.meta} wrap="wrap">{row.source}</Text> : null}
              <Text color={t.ds.secondary} wrap="wrap">{`${row.platform_supported === false ? 'Unsupported on this host' : 'Discovered · tool readiness not checked'} · /skill ${row.name}`}</Text>
              <StyledMarkdownDoc content={preview} t={t} />
            </>
          ) : tab === 1 ? (
            <>
              <Text color={t.ds.secondary} wrap="wrap">{`${toolGroup(row.name)} · ${row.exposure || 'Registered'} · ${row.uses} calls in retained history`}</Text>
              <Text color={t.ds.meta} wrap="wrap">Registration does not imply permission or connection readiness.</Text>
            </>
          ) : <Box marginTop={1}><Text bold color={t.color.accent}>{'> Enter to open'}</Text></Box>}
        </>
      ) : null}
    </scrollbox>
  )

  return (
    <FullScreenCanvasShell keyboardHints={keyboardHints} subtitle="Discover expertise, inspect tools and configure your workspace." t={t} title="Capabilities" titleMeta={tab < 2 ? `${rows.length} ${tab === 0 ? 'skills' : 'tools'}` : `${DESTINATIONS.length} controls`}>
      <DrawerTabBar activeId={String(tab)} hint={fullWidth >= 56 ? '(tab to cycle)' : ''} onSelect={id => changeTab(Number(id))} padX={0} t={t} tabs={tabItems} />
      <InlineSearchRow padX={0} placeholder="Type to search names, descriptions, or groups..." t={t} value={query} width={innerWidth} />
      <Box flexShrink={0} marginBottom={fullHeight >= 24 ? 1 : 0} width="100%"><Text color={t.ds.meta} wrap="truncate-end">{truncateEnd(metaLine, innerWidth)}</Text></Box>
      {error ? <Text color={t.color.warn} wrap="wrap">{`${error} · Ctrl+R retry`}</Text> : null}
      {tab === 0 && (catalog?.total_skills ?? 0) > (catalog?.skills.length ?? 0) ? <Text color={t.ds.meta}>{`Showing the first ${catalog?.skills.length} of ${catalog?.total_skills} skills.`}</Text> : null}
      {tab === 1 && catalog?.tools_source === 'unavailable' ? <Text color={t.color.warn}>Tool inventory unavailable for this session.</Text> : null}
      {!catalog && !error ? <Text color={t.ds.secondary}>Loading capabilities…</Text> : null}
      <SplitPane left={leftPane} leftHeight={Math.max(1, Math.min(rows.length, count))} leftWidth={leftWidth} right={rightPane} t={t} wide={wide} />
    </FullScreenCanvasShell>
  )
}
