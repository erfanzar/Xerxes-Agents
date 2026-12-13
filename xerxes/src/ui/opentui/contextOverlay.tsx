// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { MiniProgressBar } from './immortalSprites.js'
import { consumeKey, StatusMessage, stepIndex, useScrollIntoView } from './overlayKit.js'
import { Box, Span, Text } from './primitives.js'

const SECTIONS = ['instructions', 'memory', 'conversation', 'tools', 'compaction'] as const
interface ContextPage {
  controls_revision?: number; generation: string; note: string; section: string; offset: number; next_offset: number | null
  sections: Array<{ id: string; count: number; available: boolean; estimated_tokens: number; provenance: string }>
  entries: Array<{ index: number; title: string; text: string; truncated: boolean; estimated_tokens: number; control?: { scope: string; path: string; pinned: boolean; excluded: boolean } }>
}
function parse(value: unknown): ContextPage {
  if (!value || typeof value !== 'object') throw new Error('Invalid context response')
  const r = value as Record<string, unknown>
  if (r.ok !== true) throw new Error(typeof r.error === 'string' ? r.error : 'Context unavailable')
  if (typeof r.generation !== 'string' || typeof r.note !== 'string' || !SECTIONS.includes(r.section as typeof SECTIONS[number]) || typeof r.offset !== 'number' || !Number.isSafeInteger(r.offset) || r.offset < 0 || (r.next_offset !== null && (typeof r.next_offset !== 'number' || !Number.isSafeInteger(r.next_offset) || r.next_offset <= r.offset)) || !Array.isArray(r.sections) || r.sections.length !== SECTIONS.length || !Array.isArray(r.entries) || r.entries.length > 20) throw new Error('Invalid context response')
  for (const s of r.sections) if (!s || typeof s !== 'object' || typeof s.id !== 'string' || typeof s.available !== 'boolean' || typeof s.count !== 'number' || typeof s.estimated_tokens !== 'number' || typeof s.provenance !== 'string') throw new Error('Invalid context section')
  for (const e of r.entries) {
    if (!e || typeof e !== 'object' || typeof e.title !== 'string' || typeof e.text !== 'string' || typeof e.truncated !== 'boolean' || typeof e.estimated_tokens !== 'number') throw new Error('Invalid context entry')
    if (e.control !== undefined && (!e.control || typeof e.control !== 'object' || !['global', 'project'].includes(e.control.scope) || typeof e.control.path !== 'string' || typeof e.control.pinned !== 'boolean' || typeof e.control.excluded !== 'boolean' || typeof r.controls_revision !== 'number' || !Number.isSafeInteger(r.controls_revision) || r.controls_revision < 0)) throw new Error('Invalid context control')
  }
  return r as unknown as ContextPage
}

export function ContextOverlay({ t }: { t: Theme }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(12, Math.floor(terminal.height)), innerWidth = Math.max(16, fullWidth - 4)
  const [section, setSection] = useState(0), [offset, setOffset] = useState(0), [refresh, setRefresh] = useState(0)
  const [loadedPage, setPage] = useState<ContextPage | null>(null), [error, setError] = useState(''), [loading, setLoading] = useState(false)
  const [selected, setSelected] = useState(0), [notice, setNotice] = useState('')
  const mutating = useRef(false), generation = useRef<string | undefined>(undefined), scroll = useRef<ScrollBoxRenderable | null>(null)
  const sectionId = SECTIONS[section]!, page = loadedPage?.section === sectionId && loadedPage.offset === offset ? loadedPage : null
  useEffect(() => { setNotice('') }, [section, offset])
  useEffect(() => {
    let cur = true; setLoading(true); setError(''); setPage(null)
    if (!gateway) { setError('Connect to a daemon to inspect context.'); setLoading(false); return }
    void gateway.rpc<Record<string, unknown>>('context.inspect', { section: sectionId, offset, ...(generation.current ? { generation: generation.current } : {}) }).then(v => {
      if (!cur) return
      const next = parse(v)
      if (next.section !== sectionId || next.offset !== offset) throw new Error('Context response does not match the requested page; refresh the inspector')
      generation.current = next.generation; setPage(next); setSelected(0); scroll.current?.scrollTo(0)
    }).catch(e => { if (cur) setError(e instanceof Error ? e.message : String(e)) }).finally(() => { if (cur) setLoading(false) })
    return () => { cur = false }
  }, [gateway, sectionId, offset, refresh])
  useScrollIntoView(scroll, page?.section === 'memory' ? `memory-entry-${selected}` : null, [selected, page])
  useKeyboard(key => {
    const n = key.name, paging = isPageUpKey(key) || isPageDownKey(key)
    if (key.eventType === 'release' || (!paging && !['escape', 'tab', 'left', 'right', 'n', 'p', 'r', 'j', 'k', 'i', 'x', 'up', 'down', 'home', 'end'].includes(n))) return
    consumeKey(key)
    if (n === 'escape') { patchOverlayState({ contextInspector: false }); return }
    if (mutating.current) return
    if ((n === 'j' || n === 'k') && page?.section === 'memory') setSelected(v => stepIndex(v, n === 'j' ? 1 : -1, page.entries.length))
    else if ((n === 'i' || n === 'x') && !loading && !error && page?.section === 'memory' && sectionId === 'memory') {
      const ctrl = page.entries[selected]?.control
      if (!ctrl || !gateway) return
      const target = page.entries[selected]?.title || ctrl.path, action = n === 'i' ? (ctrl.pinned ? 'unpin' : 'pin') : (ctrl.excluded ? 'include' : 'exclude')
      mutating.current = true; setNotice(`Saving ${target}…`)
      void gateway.rpc<Record<string, unknown>>('context.control', { action, scope: ctrl.scope, path: ctrl.path, revision: page.controls_revision, generation: page.generation }).then(res => {
        if (res?.ok !== true) throw new Error(typeof res?.error === 'string' ? res.error : 'Context control failed')
        setNotice(`Saved ${target} · applies on the next turn`); generation.current = undefined; setRefresh(v => v + 1)
      }).catch(e => { setNotice(''); setError(`${target}: ${e instanceof Error ? e.message : String(e)}`) }).finally(() => { mutating.current = false })
    } else if (n === 'r') { generation.current = undefined; setOffset(0); setRefresh(v => v + 1) }
    else if (n === 'tab' || n === 'left' || n === 'right') { setSection(v => stepIndex(v, n === 'left' || key.shift ? -1 : 1, SECTIONS.length, true)); setOffset(0) }
    else if (!loading && !error && page && n === 'n' && page.next_offset !== null) setOffset(page.next_offset)
    else if (!loading && !error && page && n === 'p') setOffset(Math.max(0, page.offset - 20))
    else if (n === 'home' || n === 'end') scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else if (paging || n === 'up' || n === 'down') scroll.current?.scrollBy((n === 'up' || isPageUpKey(key) ? -1 : 1) * (paging ? Math.max(1, fullHeight - 8) : 1))
  })
  const summary = page?.sections.find(s => s.id === page.section)
  const totalTokens = page ? page.sections.filter(s => s.id !== 'compaction' && s.available).reduce((sum, s) => sum + Math.max(0, s.estimated_tokens), 0) : 0
  const sectionMeta = `${sectionId}${offset ? ` · ${offset + 1}+` : ''}${loading ? ' · loading…' : ''}`
  const hints: KeyboardHint[] = [...(page?.section === 'memory' ? [{ key: 'J/K', label: 'select' }, { key: 'I', label: 'pin' }, { key: 'X', label: 'exclude' }] : []), { key: 'Tab', label: 'section' }, { key: 'N/P', label: 'next/prev' }, { key: 'R', label: 'refresh' }, { key: '↑↓', label: 'scroll' }, { key: '⌃b/⌃f', label: 'page' }, { key: 'Esc', label: 'close' }]
  return (
    <FullScreenCanvasShell {...(page?.section === 'conversation' ? { footer: <Box flexDirection="column" flexShrink={0} width="100%"><Text color={t.ds.meta} wrap="truncate-end">Branch after closing: /branch --through-turn N</Text><KeyboardFooter hints={hints} padX={0} t={t} width={innerWidth} /></Box> } : { keyboardHints: hints })} t={t} title={`Context · ${sectionMeta}`}>
      <Box flexDirection="row" flexShrink={0} gap={1} overflow="hidden" width="100%">
        {SECTIONS.map((name, idx) => {
          const tab = page?.sections.find(s => s.id === name), cur = idx === section
          return <Box backgroundColor={cur ? t.ds.selected : undefined} flexShrink={0} key={name} onClick={() => { setSection(idx); setOffset(0) }} paddingX={1}><Text bold={cur} color={cur ? t.color.accent : t.ds.meta} wrap="truncate-end">{name}{innerWidth >= 88 && tab?.available && name !== 'compaction' && tab.estimated_tokens > 0 ? <Span color={t.ds.secondary}>{` ~${tab.estimated_tokens}`}</Span> : null}</Text></Box>
        })}
      </Box>
      <Box alignItems="center" flexDirection="row" flexShrink={0} gap={2} width="100%">
        <Text color={t.ds.secondary} wrap="wrap">{summary ? (summary.available ? `${summary.count} entries · ${page?.section === 'compaction' ? 'not in model context' : `~${summary.estimated_tokens} tokens`} · ${summary.provenance}` : 'Not assembled yet') : 'Read-only inspection'}</Text>
        {summary?.available && page?.section !== 'compaction' && totalTokens > 0 && innerWidth >= 72 && fullHeight >= 24 ? <MiniProgressBar done={summary.estimated_tokens} t={t} total={totalTokens} width={10} /> : null}
      </Box>
      <StatusMessage t={t} text={error} tone="warn" />
      <StatusMessage t={t} text={notice} tone="info" />
      <scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}>
        <Text color={t.ds.secondary} wrap="wrap">{page?.note ?? 'Local estimates; no provider request is made.'}</Text>
        {page && !page.entries.length ? <Box marginTop={1}><Text color={t.ds.meta}>No entries in this section.</Text></Box> : null}
        {page?.entries.map((e, i) => <Box flexDirection="column" flexShrink={0} key={e.index} marginTop={1}>
          <Box flexShrink={0} id={`memory-entry-${i}`}><Text bold color={e.control && i === selected ? t.color.accent : t.ds.title} wrap="wrap">{e.control && i === selected ? '> ' : ''}{e.title}<Span color={t.ds.meta}>{e.control ? (e.control.pinned ? ' · pinned' : e.control.excluded ? ' · excluded' : ' · optional source') : page.section === 'compaction' ? '' : ` · ~${e.estimated_tokens} tokens`}</Span></Text></Box>
          {!e.control || i === selected ? <Text color={t.color.text} wrap="wrap">{e.text}</Text> : null}
          {e.truncated && (!e.control || i === selected) ? <Text color={t.color.warn}>Excerpt truncated at 8000 characters</Text> : null}
        </Box>)}
      </scrollbox>
    </FullScreenCanvasShell>
  )
}
