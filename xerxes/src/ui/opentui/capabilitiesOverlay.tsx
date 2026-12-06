// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useStore } from '@nanostores/react'
import { $uiState } from '../app/uiStore.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import type { Theme } from '../theme.js'
import { Box, Span, Text } from './primitives.js'
import {
  DrawerTabBar,
  FullScreenCanvasShell,
  InlineSearchRow,
  StyledMarkdownDoc,
  truncateEnd,
  type DrawerTab,
  type KeyboardHint
} from './dialogChrome.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'

type Entry = {
  name: string
  description: string
  uses: number
  source?: string
  tags?: string[]
  platform_supported?: boolean
  exposure?: string
}
type Catalog = {
  ok: boolean
  skills: Entry[]
  tools: Entry[]
  total_skills?: number
  tools_source?: string
  error?: string
  model?: string
  provider_profile?: string
  reasoning_effort?: string
}

export function toolGroup(name: string): string {
  if (/mcp/i.test(name)) return 'MCP integrations'
  if (/skill|memory/i.test(name)) return 'Skills & memory'
  if (/agent|spawn|delegate|taskget|tasklist|await|swarm|read_board|post_message/i.test(name)) return 'Agents & delegation'
  if (/shell|exec|terminal|process|command/i.test(name)) return 'Terminal & processes'
  if (/file|read|write|edit|patch|grep|glob|dir/i.test(name)) return 'Files & code'
  if (/browser|web|search|fetch/i.test(name)) return 'Web & browser'
  if (/goal|todo|schedule|cron|monitor|watch/i.test(name)) return 'Planning & background work'
  return 'Other tools'
}

const destinations = [
  { name: 'Models & provider profiles', detail: 'Choose the provider profile first, then a model. /model', key: 'modelPicker' },
  { name: 'Reasoning effort', detail: 'Choose the effort supported by the current model. /reasoning', key: 'reasoningPicker' },
  { name: 'Session & goal artifacts', detail: 'Browse, read and copy saved reports, plans and goal logs. /artifacts', key: 'artifacts' },
  { name: 'MCP connections', detail: 'Inspect connected servers, tools and configuration. /mcp', key: 'mcpSettings' },
  { name: 'Schedules & templates', detail: 'Start from a task example, preview timing and choose delivery. /schedules', key: 'schedules' },
  { name: 'Custom agents', detail: 'Inspect, edit or generate a specialist from a description. /custom-agents', key: 'customAgentEditor' },
  { name: 'Side question', detail: 'Ask an ephemeral read-only question without interrupting or polluting chat. /btw', key: 'sideQuestion' },
  { name: 'Immortals board', detail: 'Inspect live Immortals members, channels and shared board messages. /immortals', key: 'swarm' },
  { name: 'Remote workspaces', detail: 'Browse SSH hosts and remote project folders. /machine', key: 'machinePicker' }
] as const

const decodePaste = (bytes: Uint8Array): string => new TextDecoder().decode(bytes)

export function CapabilitiesOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway()
  const ui = useStore($uiState)
  const terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(10, Math.floor(terminal.height))
  const padX = fullWidth >= 60 ? 2 : 1
  const innerWidth = Math.max(16, fullWidth - padX * 2)

  const [tab, setTab] = useState(0)
  const [query, setQuery] = useState('')
  const queryRef = useRef('')
  const [selected, setSelected] = useState(0)
  const [popular, setPopular] = useState(true)
  const [refresh, setRefresh] = useState(0)
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [error, setError] = useState('')
  const [preview, setPreview] = useState('')
  const scroll = useRef<ScrollBoxRenderable | null>(null)

  const updateQuery = (update: string | ((prev: string) => string)) => {
    const next = typeof update === 'function' ? update(queryRef.current) : update
    queryRef.current = next
    setQuery(next)
  }

  useEffect(() => {
    let current = true
    setCatalog(null)
    setError('')
    if (!gateway) {
      setError('Connect to a daemon to inspect capabilities.')
      return
    }
    void gateway
      .rpc<Catalog>('capabilities.list', {})
      .then(result => {
        if (!current) return
        if (!result?.ok || !Array.isArray(result.skills) || !Array.isArray(result.tools)) {
          throw new Error(result?.error || 'Invalid capability catalog')
        }
        if (![...result.skills, ...result.tools].every(row => typeof row?.name === 'string' && typeof row.uses === 'number')) {
          throw new Error('Invalid capability record')
        }
        setCatalog(result)
      })
      .catch(failure => {
        if (current) setError(String(failure))
      })
    return () => {
      current = false
    }
  }, [gateway, ui.sid, refresh])

  const source: Entry[] =
    tab === 0
      ? catalog?.skills ?? []
      : tab === 1
        ? catalog?.tools ?? []
        : destinations.map(row => ({ name: row.name, description: row.detail, uses: 0 }))

  const rows = source
    .filter(row =>
      `${row.name} ${row.description} ${tab === 1 ? toolGroup(row.name) : row.tags?.join(' ') ?? ''}`
        .toLowerCase()
        .includes(query.toLowerCase())
    )
    .sort(
      (a, b) =>
        (tab === 1 ? toolGroup(a.name).localeCompare(toolGroup(b.name)) : 0) ||
        (popular ? b.uses - a.uses : 0) ||
        a.name.localeCompare(b.name)
    )

  const index = Math.min(selected, Math.max(0, rows.length - 1))
  const row = rows[index]

  useEffect(() => {
    let current = true
    scroll.current?.scrollTo(0)
    setPreview('')
    if (tab !== 0 || !row || !gateway) return
    setPreview('Loading instructions…')
    void gateway
      .rpc<{ ok: boolean; instructions?: string; truncated?: boolean; error?: string }>('capabilities.inspect', {
        name: row.name
      })
      .then(result => {
        if (current) {
          setPreview(
            result?.ok
              ? `${result.instructions ?? ''}${result.truncated ? '\n[Preview shortened; open the source for full instructions.]' : ''}`
              : result?.error || 'Preview unavailable'
          )
        }
      })
      .catch(failure => {
        if (current) setPreview(String(failure))
      })
    return () => {
      current = false
    }
  }, [tab, row?.name, gateway, refresh, ui.sid])

  const changeTab = (value: number) => {
    setTab(value)
    updateQuery('')
    setSelected(0)
  }

  const open = () => {
    if (tab !== 2 || !row) return
    const destination = destinations.find(value => value.name === row.name)
    if (destination) patchOverlayState({ capabilities: false, [destination.key]: true })
  }

  useKeyboard(key => {
    if (key.eventType === 'release') return
    const name = key.name?.toLowerCase() ?? ''
    const seq = key.sequence ?? ''
    if (name === 'escape') {
      key.preventDefault()
      key.stopPropagation()
      patchOverlayState({ capabilities: false })
      return
    }
    if (name === 'tab') {
      key.preventDefault()
      key.stopPropagation()
      changeTab((tab + (key.shift ? 2 : 1)) % 3)
      return
    }
    if (name === 'up' || name === 'down') {
      key.preventDefault()
      key.stopPropagation()
      setSelected(Math.max(0, Math.min(rows.length - 1, index + (name === 'up' ? -1 : 1))))
      return
    }
    if (isPageUpKey(key) || isPageDownKey(key)) {
      key.preventDefault()
      key.stopPropagation()
      scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * 8)
      return
    }
    if (key.ctrl && name === 'r') {
      key.preventDefault()
      key.stopPropagation()
      setRefresh(value => value + 1)
      return
    }
    if (key.ctrl && name === 's') {
      key.preventDefault()
      key.stopPropagation()
      setPopular(value => !value)
      return
    }
    if (key.ctrl && name === 'u') {
      key.preventDefault()
      key.stopPropagation()
      updateQuery('')
      setSelected(0)
      return
    }
    if (isAcceptKey(key)) {
      key.preventDefault()
      key.stopPropagation()
      open()
      return
    }
    if (name === 'backspace' || name === 'delete') {
      key.preventDefault()
      key.stopPropagation()
      updateQuery(prev => Array.from(prev).slice(0, -1).join(''))
      setSelected(0)
      return
    }
    if (!key.ctrl && !key.meta && !key.super && seq && !/[\x00-\x1f\x7f]/u.test(seq)) {
      key.preventDefault()
      key.stopPropagation()
      updateQuery(prev => prev + seq)
      setSelected(0)
    }
  })

  usePaste(event => {
    event.preventDefault()
    event.stopPropagation()
    const text = decodePaste(event.bytes).replace(/[\r\n]+/g, ' ')
    if (text) {
      updateQuery(prev => prev + text)
      setSelected(0)
    }
  })

  const wide = innerWidth >= 90
  const leftWidth = wide ? Math.max(34, Math.min(58, Math.floor(innerWidth * 0.38))) : innerWidth
  const leftInnerCols = Math.max(12, leftWidth - (wide ? 2 : 0))
  const listOverhead = (fullHeight >= 26 ? 12 : fullHeight >= 20 ? 10 : 7) + (error ? 1 : 0)
  const count = wide ? Math.max(2, Math.floor((fullHeight - listOverhead) / 2)) : Math.max(2, Math.min(4, fullHeight - 10))
  const start = Math.max(0, index - count + 1)

  const tabItems: readonly DrawerTab[] = [
    { id: '0', label: `Skills ${catalog?.skills.length ?? '…'}` },
    { id: '1', label: `Tools ${catalog?.tools.length ?? '…'}` },
    { id: '2', label: 'Controls' }
  ]

  const metaLine =
    tab === 2
      ? `${catalog?.model || ui.info?.model || 'Model unavailable'} · profile: ${catalog?.provider_profile || 'not reported'} · reasoning: ${catalog?.reasoning_effort || ui.info?.reasoning_effort || 'not reported'}`
      : `${rows.length} ${rows.length === 1 ? 'match' : 'matches'} · ${popular ? 'Most used' : 'Name order'} · counts: retained session history`

  const keyboardHints: KeyboardHint[] = [
    { key: '↑/↓', label: 'Select' },
    { key: 'Tab', label: 'Category' },
    ...(tab === 2 ? [{ key: 'Enter', label: 'Open' }] : []),
    { key: PAGE_KEY_HINT.replace(' page', ''), label: 'Page' },
    { key: 'Ctrl+S', label: 'Sort' },
    { key: 'Ctrl+R', label: 'Refresh' },
    { key: 'Esc', label: 'close' }
  ]

  return (
    <FullScreenCanvasShell
      keyboardHints={keyboardHints}
      subtitle="Discover expertise, inspect tools and configure your workspace."
      t={t}
      title="Capabilities"
      titleMeta={tab < 2 ? `${rows.length} ${tab === 0 ? 'skills' : 'tools'}` : `${destinations.length} controls`}
    >
      <DrawerTabBar
        activeId={String(tab)}
        hint={fullWidth >= 56 ? '(tab to cycle)' : ''}
        onSelect={id => changeTab(Number(id))}
        padX={0}
        t={t}
        tabs={tabItems}
      />

      <InlineSearchRow
        padX={0}
        placeholder="Type to search names, descriptions, or groups..."
        t={t}
        value={query}
        width={innerWidth}
      />

      <Box flexShrink={0} marginBottom={fullHeight >= 24 ? 1 : 0} width="100%">
        <Text color={t.ds.meta} wrap="truncate-end">
          {truncateEnd(metaLine, innerWidth)}
        </Text>
      </Box>

      {error ? (
        <Text color={t.color.warn} wrap="wrap">
          {`${error} · Ctrl+R retry`}
        </Text>
      ) : null}
      {tab === 0 && (catalog?.total_skills ?? 0) > (catalog?.skills.length ?? 0) ? (
        <Text color={t.ds.meta}>{`Showing the first ${catalog?.skills.length} of ${catalog?.total_skills} skills.`}</Text>
      ) : null}
      {tab === 1 && catalog?.tools_source === 'unavailable' ? (
        <Text color={t.color.warn}>Tool inventory unavailable for this session.</Text>
      ) : null}
      {!catalog && !error ? <Text color={t.ds.secondary}>Loading capabilities…</Text> : null}

      <Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} minHeight={0} width="100%">
        <Box
          flexDirection="column"
          flexShrink={0}
          overflow="hidden"
          paddingRight={wide ? 2 : 0}
          width={wide ? leftWidth : '100%'}
        >
          {!rows.length && catalog ? <Text color={t.ds.secondary}>No matching capabilities.</Text> : null}
          {rows.slice(start, start + count).map((item, offset) => {
            const isSelected = index === start + offset
            const countSuffix = tab < 2 ? ` · ${item.uses}` : ''
            const nameCols = Math.max(8, leftInnerCols - 2 - countSuffix.length)
            const descSource = tab === 1 ? toolGroup(item.name) : item.tags?.join(' · ') || item.description
            const descText = truncateEnd(descSource, Math.max(8, leftInnerCols - 2))

            return (
              <Box
                flexDirection="column"
                flexShrink={0}
                key={item.name}
                onMouseDown={() => setSelected(start + offset)}
                width="100%"
              >
                <Text wrap="truncate-end">
                  <Span bold={isSelected} color={isSelected ? t.color.accent : t.ds.meta}>
                    {isSelected ? '> ' : '  '}
                  </Span>
                  <Span bold={isSelected} color={isSelected ? t.ds.strong : t.color.text}>
                    {truncateEnd(item.name, nameCols)}
                  </Span>
                  {countSuffix ? <Span color={t.ds.meta}>{countSuffix}</Span> : null}
                </Text>
                {wide ? (
                  <Text color={t.ds.meta} wrap="truncate-end">
                    {`  ${descText}`}
                  </Text>
                ) : null}
              </Box>
            )
          })}
        </Box>

        <Box
          {...(wide
            ? { borderColor: t.ds.divider, borderSides: ['left' as const], paddingLeft: 2 }
            : { borderColor: t.ds.divider, borderSides: ['top' as const], marginTop: 1, paddingTop: 1 })}
          flexDirection="column"
          flexGrow={1}
          minHeight={0}
          minWidth={0}
        >
          <scrollbox contentOptions={{ flexDirection: 'column' }} flexGrow={1} minHeight={0} ref={scroll}>
            {row ? (
              <>
                <Text bold color={t.color.accent} wrap="wrap">
                  {row.name}
                </Text>
                <Text color={t.color.text} wrap="wrap">
                  {row.description || 'No description supplied.'}
                </Text>
                {tab === 0 ? (
                  <>
                    {row.source ? (
                      <Text color={t.ds.meta} wrap="wrap">
                        {row.source}
                      </Text>
                    ) : null}
                    <Text color={t.ds.secondary} wrap="wrap">
                      {`${row.platform_supported === false ? 'Unsupported on this host' : 'Discovered · tool readiness not checked'} · /skill ${row.name}`}
                    </Text>
                    <StyledMarkdownDoc content={preview} t={t} />
                  </>
                ) : tab === 1 ? (
                  <>
                    <Text color={t.ds.secondary} wrap="wrap">
                      {`${toolGroup(row.name)} · ${row.exposure || 'Registered'} · ${row.uses} calls in retained history`}
                    </Text>
                    <Text color={t.ds.meta} wrap="wrap">
                      Registration does not imply permission or connection readiness.
                    </Text>
                  </>
                ) : (
                  <Box marginTop={1}>
                    <Text bold color={t.color.accent}>
                      {'> Enter to open'}
                    </Text>
                  </Box>
                )}
              </>
            ) : null}
          </scrollbox>
        </Box>
      </Box>
    </FullScreenCanvasShell>
  )
}
