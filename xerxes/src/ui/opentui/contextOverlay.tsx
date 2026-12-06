// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useEffect, useRef, useState } from 'react'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiState } from '../app/uiStore.js'
import { shortCwd } from '../domain/paths.js'
import { TopIdentityBar } from './appChrome.js'
import { KeyboardHintFooter, solidCanvasBg } from './diffPanel.js'
import { MiniProgressBar, SectionRuleHeader } from './immortalSprites.js'
import { Box, Span, Text } from './primitives.js'
import type { Theme } from '../theme.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'

const sections = ['instructions', 'memory', 'conversation', 'tools', 'compaction'] as const
interface ContextPage {
  controls_revision?: number
  generation: string; note: string; section: string; offset: number; next_offset: number | null
  sections: Array<{ id: string; count: number; available: boolean; estimated_tokens: number; provenance: string }>
  entries: Array<{ index: number; title: string; text: string; truncated: boolean; estimated_tokens: number;
    control?: { scope: string; path: string; pinned: boolean; excluded: boolean } }>
}
function parse(value: unknown): ContextPage {
  if (!value || typeof value !== 'object') throw new Error('Invalid context response')
  const row = value as Record<string, unknown>
  if (row.ok !== true) throw new Error(typeof row.error === 'string' ? row.error : 'Context unavailable')
  if (typeof row.generation !== 'string' || typeof row.note !== 'string' || !sections.includes(row.section as typeof sections[number])
    || typeof row.offset !== 'number' || !Number.isSafeInteger(row.offset) || row.offset < 0
    || (row.next_offset !== null && (typeof row.next_offset !== 'number' || !Number.isSafeInteger(row.next_offset) || row.next_offset <= row.offset))
    || !Array.isArray(row.sections) || row.sections.length !== sections.length || !Array.isArray(row.entries) || row.entries.length > 20) throw new Error('Invalid context response')
  for (const item of row.sections) if (!item || typeof item !== 'object' || typeof item.id !== 'string' || typeof item.available !== 'boolean' || typeof item.count !== 'number' || typeof item.estimated_tokens !== 'number' || typeof item.provenance !== 'string') throw new Error('Invalid context section')
  for (const item of row.entries) if (!item || typeof item !== 'object' || typeof item.title !== 'string' || typeof item.text !== 'string' || typeof item.truncated !== 'boolean' || typeof item.estimated_tokens !== 'number') throw new Error('Invalid context entry')
  for (const item of row.entries) if (item.control !== undefined) {
    const control = item.control
    if (!control || typeof control !== 'object' || !['global', 'project'].includes(control.scope) || typeof control.path !== 'string' || typeof control.pinned !== 'boolean' || typeof control.excluded !== 'boolean'
      || typeof row.controls_revision !== 'number' || !Number.isSafeInteger(row.controls_revision) || row.controls_revision < 0) throw new Error('Invalid context control')
  }
  return row as unknown as ContextPage
}
export function ContextOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway()
  const terminal = useTerminalDimensions()
  const uiState = useStore($uiState)
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(12, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - 4)
  const canvasBg = solidCanvasBg(t)
  const rawCwd = uiState.info?.cwd?.trim() || process.cwd()
  const cwdLabel = shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16)))
  const [section, setSection] = useState(0)
  const [offset, setOffset] = useState(0)
  const [refresh, setRefresh] = useState(0)
  const [loadedPage, setPage] = useState<ContextPage | null>(null)
  const page = loadedPage?.section === sections[section] && loadedPage.offset === offset ? loadedPage : null
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [selected, setSelected] = useState(0)
  const [notice, setNotice] = useState('')
  const mutating = useRef(false)
  const generation = useRef<string | undefined>(undefined)
  const scroll = useRef<ScrollBoxRenderable | null>(null)
  useEffect(() => { setNotice('') }, [section, offset])
  useEffect(() => {
    let current = true
    setLoading(true); setError(''); setPage(null)
    if (!gateway) { setError('Connect to a daemon to inspect context.'); setLoading(false); return }
    void gateway.rpc<Record<string, unknown>>('context.inspect', { section: sections[section], offset, ...(generation.current ? { generation: generation.current } : {}) })
      .then(value => {
        if (!current) return
        const next = parse(value)
        if (next.section !== sections[section] || next.offset !== offset) throw new Error('Context response does not match the requested page; refresh the inspector')
        generation.current = next.generation; setPage(next); setSelected(0); scroll.current?.scrollTo(0)
      })
      .catch(failure => { if (current) setError(failure instanceof Error ? failure.message : String(failure)) })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [gateway, section, offset, refresh])
  useEffect(() => {
    if (page?.section !== 'memory') return
    const timer = setTimeout(() => scroll.current?.scrollChildIntoView(`memory-entry-${selected}`), 0)
    return () => clearTimeout(timer)
  }, [selected, page])
  useKeyboard(key => {
    if (key.eventType === 'release') return
    const paging = isPageUpKey(key) || isPageDownKey(key)
    if (!paging && !['escape', 'tab', 'left', 'right', 'n', 'p', 'r', 'j', 'k', 'i', 'x', 'up', 'down', 'home', 'end'].includes(key.name)) return
    key.preventDefault(); key.stopPropagation()
    if (key.name === 'escape') patchOverlayState({ contextInspector: false })
    else if (mutating.current) return
    else if (['j', 'k'].includes(key.name) && page?.section === 'memory') setSelected(value => Math.max(0, Math.min(page.entries.length - 1, value + (key.name === 'j' ? 1 : -1))))
    else if (['i', 'x'].includes(key.name) && !loading && !error && page?.section === 'memory' && sections[section] === 'memory') {
      const control = page.entries[selected]?.control
      if (!control || !gateway) return
      const target = page.entries[selected]?.title || control.path
      mutating.current = true; setNotice(`Saving ${target}…`)
      const action = key.name === 'i' ? control.pinned ? 'unpin' : 'pin' : control.excluded ? 'include' : 'exclude'
      void gateway.rpc<Record<string, unknown>>('context.control', { action, scope: control.scope, path: control.path, revision: page.controls_revision, generation: page.generation })
        .then(result => {
          if (result?.ok !== true) throw new Error(typeof result?.error === 'string' ? result.error : 'Context control failed')
          setNotice(`Saved ${target} · applies on the next turn`); generation.current = undefined; setRefresh(value => value + 1)
        }).catch(failure => { setNotice(''); setError(`${target}: ${failure instanceof Error ? failure.message : String(failure)}`) })
        .finally(() => { mutating.current = false })
    }
    else if (key.name === 'r') { generation.current = undefined; setOffset(0); setRefresh(value => value + 1) }
    else if (key.name === 'tab' || key.name === 'left' || key.name === 'right') { setSection(value => (value + (key.name === 'left' || key.shift ? sections.length - 1 : 1)) % sections.length); setOffset(0) }
    else if (!loading && !error && page?.section === sections[section] && page.offset === offset && key.name === 'n' && page.next_offset !== null) setOffset(page.next_offset)
    else if (!loading && !error && page?.section === sections[section] && page.offset === offset && key.name === 'p') setOffset(Math.max(0, page.offset - 20))
    else if (key.name === 'home') scroll.current?.scrollTo(0)
    else if (key.name === 'end') scroll.current?.scrollTo(Number.MAX_SAFE_INTEGER)
    else if (paging || ['up', 'down'].includes(key.name)) scroll.current?.scrollBy((key.name === 'up' || isPageUpKey(key) ? -1 : 1) * (paging ? Math.max(1, fullHeight - 8) : 1))
  })
  const summary = page?.sections.find(item => item.id === page.section)
  const totalModelTokens = page
    ? page.sections.filter(item => item.id !== 'compaction' && item.available).reduce((sum, item) => sum + Math.max(0, item.estimated_tokens), 0)
    : 0
  const sectionMeta = `${sections[section]}${offset ? ` · ${offset + 1}+` : ''}${loading ? ' · loading…' : ''}`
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
        paddingX={2}
        paddingTop={fullHeight >= 24 ? 1 : 0}
        width="100%"
      >
        <SectionRuleHeader label="Context" meta={sectionMeta} t={t} width={innerWidth} />
        <Box flexDirection="row" flexShrink={0} gap={1} overflow="hidden" width="100%">
          {sections.map((name, idx) => {
            const tabSummary = page?.sections.find(item => item.id === name)
            const showTabTokens =
              innerWidth >= 88 && tabSummary?.available && name !== 'compaction' && tabSummary.estimated_tokens > 0
            const isCurrent = idx === section
            return (
              <Box
                backgroundColor={isCurrent ? t.ds.selected : undefined}
                flexShrink={0}
                key={name}
                onClick={() => {
                  setSection(idx)
                  setOffset(0)
                }}
                paddingX={1}
              >
                <Text
                  bold={isCurrent}
                  color={isCurrent ? t.color.accent : t.ds.meta}
                  wrap="truncate-end"
                >
                  {name}
                  {showTabTokens ? <Span color={t.ds.secondary}>{` ~${tabSummary.estimated_tokens}`}</Span> : null}
                </Text>
              </Box>
            )
          })}
        </Box>
        <Box alignItems="center" flexDirection="row" flexShrink={0} gap={2} width="100%">
          <Text color={t.ds.secondary} wrap="wrap">
            {summary
              ? summary.available
                ? `${summary.count} entries · ${page?.section === 'compaction' ? 'not in model context' : '~' + summary.estimated_tokens + ' tokens'} · ${summary.provenance}`
                : 'Not assembled yet'
              : 'Read-only inspection'}
          </Text>
          {summary?.available && page?.section !== 'compaction' && totalModelTokens > 0 && innerWidth >= 72 && fullHeight >= 24 ? (
            <MiniProgressBar done={summary.estimated_tokens} t={t} total={totalModelTokens} width={10} />
          ) : null}
        </Box>
        {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
        {notice ? <Text color={t.ds.secondary} wrap="wrap">{notice}</Text> : null}
        <scrollbox ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} contentOptions={{ flexDirection: 'column' }}>
          <Text color={t.ds.secondary} wrap="wrap">{page?.note ?? 'Local estimates; no provider request is made.'}</Text>
          {page && page.entries.length === 0 ? (
            <Box marginTop={1}>
              <Text color={t.ds.meta}>No entries in this section.</Text>
            </Box>
          ) : null}
          {page?.entries.map((entry, index) => <Box key={entry.index} flexDirection="column" flexShrink={0} marginTop={1}>
            <Box id={`memory-entry-${index}`} flexShrink={0}>
              <Text bold color={entry.control && index === selected ? t.color.accent : t.ds.title} wrap="wrap">
                {entry.control && index === selected ? '> ' : ''}
                {entry.title}
                <Span color={t.ds.meta}>
                  {entry.control ? entry.control.pinned ? ' · pinned' : entry.control.excluded ? ' · excluded' : ' · optional source' : page.section === 'compaction' ? '' : ' · ~' + entry.estimated_tokens + ' tokens'}
                </Span>
              </Text>
            </Box>
            {!entry.control || index === selected ? <Text color={t.color.text} wrap="wrap">{entry.text}</Text> : null}
            {entry.truncated && (!entry.control || index === selected) ? <Text color={t.color.warn}>Excerpt truncated at 8000 characters</Text> : null}
          </Box>)}
        </scrollbox>
        <Box
          {...(fullHeight >= 24 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})}
          flexDirection="column"
          flexShrink={0}
          marginTop={fullHeight >= 24 ? 1 : 0}
          width="100%"
        >
          {page?.section === 'conversation' ? <Text color={t.ds.meta} wrap="truncate-end">Branch after closing: /branch --through-turn N</Text> : null}
          <KeyboardHintFooter
            optional={[
              ...(page?.section === 'memory'
                ? [
                    { key: 'J/K', action: 'select' },
                    { key: 'I', action: 'pin' },
                    { key: 'X', action: 'exclude' }
                  ]
                : []),
              { key: 'Tab', action: 'section' },
              { key: 'N/P', action: 'next/prev' },
              { key: 'R', action: 'refresh' },
              { key: '↑↓', action: 'scroll' },
              { key: '⌃b/⌃f', action: 'page' }
            ]}
            pinned={[{ key: 'Esc', action: 'close' }]}
            t={t}
            width={innerWidth}
          />
        </Box>
      </Box>
    </box>
  )
}
