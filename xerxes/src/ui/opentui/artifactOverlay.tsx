// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { MacOSScrollAccel, type ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { compactObj, isPlainObject, nonNegNum, trimStr } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId } from '../app/uiStore.js'
import { copyTextToClipboard, formatCopyOutcome, type CopyOutcome } from '../lib/copyText.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, InlineSearchRow, StyledMarkdownDoc, truncateEnd, type KeyboardHint } from './dialogChrome.js'
import { applyTextEditKey, consumeKey, decodePasteText, isPlainKey, SplitPane, stepIndex, useAliveRef } from './overlayKit.js'
import { Box, Span, Text } from './primitives.js'

export interface ArtifactSummaryRow {
  readonly id: string; readonly title: string; readonly kind: string; readonly language?: string
  readonly size: number; readonly created_at: string; readonly updated_at: string
  readonly pinned: boolean; readonly version: number
}
export interface ArtifactDocument extends ArtifactSummaryRow { readonly content: string }
export interface ArtifactOverlayProps { t: Theme; initialQuery?: string; copyFn?: (text: string) => Promise<CopyOutcome> }

type ArtifactsListReply = { ok?: boolean; artifacts?: unknown[]; error?: string }
type ArtifactReadReply = { ok?: boolean; artifact?: unknown; error?: string }

function parseArtifactSummary(value: unknown): ArtifactSummaryRow | null {
  if (!isPlainObject(value)) return null
  const id = typeof value.id === 'string' && value.id.trim() ? value.id : ''
  if (!id) return null
  const createdAt = typeof value.created_at === 'string' ? value.created_at : ''
  return {
    id, title: trimStr(value.title) ?? id, kind: trimStr(value.kind) ?? 'text',
    ...compactObj({ language: trimStr(value.language) }),
    size: nonNegNum(value.size) ?? 0, created_at: createdAt,
    updated_at: typeof value.updated_at === 'string' ? value.updated_at : createdAt,
    pinned: value.pinned === true,
    version: typeof value.version === 'number' && Number.isFinite(value.version) ? Math.max(1, Math.floor(value.version)) : 1,
  }
}

function parseArtifactDocument(value: unknown): ArtifactDocument | null {
  const summary = parseArtifactSummary(value)
  return summary ? { ...summary, content: isPlainObject(value) && typeof value.content === 'string' ? value.content : '' } : null
}

export function formatArtifactBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B'
  if (bytes < 1024) return `${Math.round(bytes)} B`
  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatArtifactTime(iso: string): string {
  if (!iso) return ''
  const ms = Date.parse(iso)
  if (!Number.isFinite(ms)) return iso.slice(0, 16)
  const sec = Math.max(0, Math.floor((Date.now() - ms) / 1000))
  if (sec < 60) return 'just now'
  const min = Math.floor(sec / 60), hr = Math.floor(min / 60), day = Math.floor(hr / 24)
  return min < 60 ? `${min}m ago` : hr < 24 ? `${hr}h ago` : day < 7 ? `${day}d ago` : iso.slice(0, 10)
}

export function resolveInitialArtifactIndex(rows: readonly ArtifactSummaryRow[], rawQuery: string | undefined): number {
  const needle = (rawQuery ?? '').trim().toLowerCase()
  if (!needle || !rows.length) return -1
  const checks: readonly ((r: ArtifactSummaryRow) => boolean)[] = [
    r => r.id.toLowerCase() === needle, r => r.title.toLowerCase() === needle,
    r => r.id.toLowerCase().startsWith(needle), r => r.title.toLowerCase().startsWith(needle),
    r => r.title.toLowerCase().includes(needle) || r.id.toLowerCase().includes(needle),
  ]
  for (const match of checks) { const idx = rows.findIndex(match); if (idx >= 0) return idx }
  return -1
}

export function ArtifactOverlay({ copyFn, initialQuery, t }: ArtifactOverlayProps) {
  const gateway = useOptionalGateway(), sid = useStore($uiSessionId), terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width)), fullHeight = Math.max(10, Math.floor(terminal.height))
  const innerWidth = Math.max(16, fullWidth - (fullWidth >= 60 ? 4 : 2))

  const [artifacts, setArtifacts] = useState<ArtifactSummaryRow[]>([])
  const [selectedId, setSelectedId] = useState('')
  const [query, setQuery] = useState('')
  const queryRef = useRef('')
  const [loadingList, setLoadingList] = useState(true)
  const [loadingDoc, setLoadingDoc] = useState(false)
  const [doc, setDoc] = useState<ArtifactDocument | null>(null)
  const [error, setError] = useState('')
  const [docError, setDocError] = useState('')
  const [notice, setNotice] = useState('')
  const [refresh, setRefresh] = useState(0)
  const initialApplied = useRef(false), alive = useAliveRef(), scrollRef = useRef<ScrollBoxRenderable | null>(null)
  const setQ = (next: string) => { queryRef.current = next; setQuery(next) }

  useEffect(() => {
    let current = true
    setLoadingList(true); setError('')
    if (!gateway) { setArtifacts([]); setSelectedId(''); setError('Connect to a daemon to inspect session artifacts.'); setLoadingList(false); return }
    void gateway.rpc<ArtifactsListReply>('artifacts.list', sid ? { session_id: sid } : {})
      .then(res => {
        if (!current) return
        if (!res?.ok || !Array.isArray(res.artifacts)) throw new Error(res?.error || 'Could not load artifacts.')
        const parsed = res.artifacts.map(parseArtifactSummary).filter((x): x is ArtifactSummaryRow => x !== null)
        setArtifacts(parsed)
        setSelectedId(prev => {
          if (!initialApplied.current && initialQuery?.trim()) {
            initialApplied.current = true
            const matched = resolveInitialArtifactIndex(parsed, initialQuery)
            if (matched >= 0) return parsed[matched]!.id
            setQ(initialQuery.trim())
            return parsed[0]?.id ?? ''
          }
          return prev && parsed.some(r => r.id === prev) ? prev : (parsed[0]?.id ?? '')
        })
      })
      .catch(e => { if (current) { setError(e instanceof Error ? e.message : String(e)); setArtifacts([]); setSelectedId('') } })
      .finally(() => { if (current) setLoadingList(false) })
    return () => { current = false }
  }, [gateway, sid, refresh, initialQuery])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return !needle ? artifacts : artifacts.filter(r =>
      r.title.toLowerCase().includes(needle) || r.id.toLowerCase().includes(needle) || r.kind.toLowerCase().includes(needle) || (r.language?.toLowerCase().includes(needle) ?? false))
  }, [artifacts, query])

  const selectedIndex = !filtered.length ? -1 : Math.max(0, filtered.findIndex(r => r.id === selectedId))
  const activeSummary = selectedIndex >= 0 ? filtered[selectedIndex] : undefined
  const activeId = activeSummary?.id ?? ''
  const scrollAccel = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])

  useEffect(() => {
    let current = true
    scrollRef.current?.scrollTo(0); setDoc(null); setDocError('')
    if (!gateway || !activeId) { setLoadingDoc(false); return }
    setLoadingDoc(true)
    void gateway.rpc<ArtifactReadReply>('artifacts.read', { ...(sid ? { session_id: sid } : {}), id: activeId })
      .then(res => {
        if (!current) return
        if (!res?.ok) throw new Error(res?.error || 'Could not read artifact.')
        const parsed = parseArtifactDocument(res.artifact)
        if (!parsed) throw new Error('Invalid artifact payload.')
        setDoc(parsed)
      })
      .catch(e => { if (current) setDocError(e instanceof Error ? e.message : String(e)) })
      .finally(() => { if (current) setLoadingDoc(false) })
    return () => { current = false }
  }, [gateway, sid, activeId, refresh])

  const copyActive = () => {
    if (!doc) return
    void (copyFn ?? copyTextToClipboard)(doc.content)
      .then(outcome => { if (alive.current) setNotice(`${formatCopyOutcome(outcome)} · ${doc.title}`) })
      .catch(e => { if (alive.current) setNotice(`Copy failed: ${e instanceof Error ? e.message : String(e)}`) })
  }

  const togglePin = () => {
    if (!gateway || !activeSummary) return
    const nextPinned = !activeSummary.pinned
    void gateway.rpc<ArtifactReadReply>('artifacts.pin', { ...(sid ? { session_id: sid } : {}), id: activeSummary.id, pinned: nextPinned })
      .then(res => {
        if (!alive.current) return
        if (!res?.ok) throw new Error(res?.error || 'Could not update pin state.')
        setNotice(`${nextPinned ? 'Pinned' : 'Unpinned'} ${activeSummary.title}`); setRefresh(v => v + 1)
      })
      .catch(e => { if (alive.current) setNotice(e instanceof Error ? e.message : String(e)) })
  }

  useKeyboard(key => {
    if (key.eventType === 'release') return
    const name = key.name?.toLowerCase() ?? ''
    if (name === 'escape') { consumeKey(key); if (queryRef.current) { setQ(''); setNotice('') } else patchOverlayState({ artifacts: false }); return }
    if (name === 'up' || name === 'down') {
      consumeKey(key)
      const next = filtered[stepIndex(selectedIndex, name === 'up' ? -1 : 1, filtered.length)]
      if (next) { setSelectedId(next.id); setNotice('') }
      return
    }
    if (isPageUpKey(key) || isPageDownKey(key)) { consumeKey(key); scrollRef.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(4, fullHeight - 12)); return }
    if (name === 'home' || name === 'end') { consumeKey(key); scrollRef.current?.scrollTo(name === 'home' ? 0 : Number.MAX_SAFE_INTEGER); return }
    if (key.ctrl && name === 'r') { consumeKey(key); setNotice(''); setRefresh(v => v + 1); return }
    if ((key.ctrl && name === 'y') || (!queryRef.current && isPlainKey(key, 'c'))) { consumeKey(key); copyActive(); return }
    if ((key.ctrl && name === 'p') || (!queryRef.current && isPlainKey(key, 'p'))) { consumeKey(key); togglePin(); return }
    const edited = applyTextEditKey(queryRef.current, key)
    if (edited !== null) { consumeKey(key); setQ(edited); if (name !== 'backspace' && name !== 'delete') setNotice('') }
  })

  usePaste(event => {
    event.preventDefault(); event.stopPropagation()
    const text = decodePasteText(event.bytes, true)
    if (text) { setQ(queryRef.current + text); setNotice('') }
  })

  const wide = innerWidth >= 88
  const leftWidth = wide ? Math.max(30, Math.min(48, Math.floor(innerWidth * 0.34))) : innerWidth
  const leftCols = Math.max(12, leftWidth - (wide ? 2 : 0))
  const overhead = (fullHeight >= 26 ? 11 : fullHeight >= 20 ? 9 : 6) + (error || notice ? 1 : 0)
  const visibleCount = wide ? Math.max(2, Math.floor((fullHeight - overhead) / 2)) : Math.max(1, Math.min(3, fullHeight - 10))
  const listStart = Math.max(0, selectedIndex - visibleCount + 1)
  const keyboardHints: KeyboardHint[] = [
    { key: '↑/↓', label: 'Select' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'Page' },
    ...(doc ? [{ key: query ? 'Ctrl+Y' : 'c', label: 'Copy' }] : []),
    ...(activeSummary ? [{ key: query ? 'Ctrl+P' : 'p', label: activeSummary.pinned ? 'Unpin' : 'Pin' }] : []),
    { key: 'Ctrl+R', label: 'Refresh' }, { key: 'Esc', label: query ? 'clear' : 'close' },
  ]
  const contentLines = useMemo(() => (!doc || doc.kind === 'markdown' ? [] : doc.content.replace(/\r\n/g, '\n').split('\n')), [doc])

  const leftPane = (
    <Box flexDirection="column" flexShrink={0} overflow="hidden" width="100%">
      {!filtered.length ? <Text color={t.ds.secondary}>No matching artifacts.</Text> : filtered.slice(listStart, listStart + visibleCount).map((row, off) => {
        const sel = listStart + off === selectedIndex
        const sub = [row.language ? `${row.kind} · ${row.language}` : row.kind, formatArtifactBytes(row.size), formatArtifactTime(row.updated_at)].filter(Boolean).join(' · ')
        return (
          <Box flexDirection="column" flexShrink={0} key={row.id} onMouseDown={() => { setSelectedId(row.id); setNotice('') }} width="100%">
            <Text wrap="truncate-end">
              <Span bold={sel} color={sel ? t.color.accent : t.ds.meta}>{sel ? '> ' : '  '}</Span>
              {row.pinned ? <Span color={t.color.accent}>{'★ '}</Span> : null}
              <Span bold={sel} color={sel ? t.ds.strong : t.color.text}>{truncateEnd(row.title, Math.max(8, leftCols - 2 - (row.pinned ? 2 : 0)))}</Span>
            </Text>
            {wide ? <Text color={t.ds.meta} wrap="truncate-end">{`  ${truncateEnd(sub, Math.max(8, leftCols - 2))}`}</Text> : null}
          </Box>
        )
      })}
    </Box>
  )

  const rightPane = (
    <scrollbox contentOptions={{ flexDirection: 'column' }} flexGrow={1} minHeight={0} ref={scrollRef} scrollAcceleration={scrollAccel} verticalScrollbarOptions={{ visible: false }}>
      {activeSummary ? (
        <>
          <Text bold color={t.color.accent} wrap="wrap">{`${activeSummary.pinned ? '★ ' : ''}${activeSummary.title}`}</Text>
          <Text color={t.ds.meta} wrap="wrap">{[activeSummary.language ? `${activeSummary.kind} (${activeSummary.language})` : activeSummary.kind, `v${activeSummary.version}`, formatArtifactBytes(activeSummary.size), formatArtifactTime(activeSummary.updated_at), activeSummary.id].filter(Boolean).join(' · ')}</Text>
          {loadingDoc ? <Box marginTop={1}><Text color={t.ds.secondary}>Loading artifact…</Text></Box>
            : docError ? <Box marginTop={1}><Text color={t.color.warn} wrap="wrap">{docError}</Text></Box>
            : doc ? (doc.kind === 'markdown' ? <StyledMarkdownDoc content={doc.content} t={t} /> : (
              <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
                {contentLines.map((line, i) => (
                  <Text color={t.color.text} key={`line-${i}`} wrap="wrap">
                    {doc.kind === 'code' && wide ? <><Span color={t.ds.meta}>{`${String(i + 1).padStart(4)}  `}</Span>{line}</> : (line || ' ')}
                  </Text>
                ))}
              </Box>
            )) : null}
        </>
      ) : <Text color={t.ds.secondary}>Select an artifact to inspect.</Text>}
    </scrollbox>
  )

  return (
    <FullScreenCanvasShell keyboardHints={keyboardHints} subtitle="Reports, plans, and goal logs saved for this session." t={t} title="Artifacts" {...(artifacts.length ? { titleMeta: `${filtered.length}/${artifacts.length} saved` } : {})}>
      <InlineSearchRow padX={0} placeholder="Type to filter artifacts..." t={t} value={query} width={innerWidth} />
      {error ? <Text color={t.color.warn} wrap="wrap">{`${error} · Ctrl+R retry`}</Text> : null}
      {notice ? <Text color={t.color.accent} wrap="truncate-end">{notice}</Text> : null}
      {loadingList ? <Box flexGrow={1} marginTop={1}><Text color={t.ds.secondary}>Loading artifacts…</Text></Box>
        : !artifacts.length ? <DialogEmpty description="Reports, plans, and goal logs saved with ArtifactTool appear here." symbol="◇" t={t} title="No artifacts in this session yet." />
        : <Box flexDirection="column" flexGrow={1} marginTop={fullHeight >= 24 ? 1 : 0} minHeight={0} width="100%">
            <SplitPane left={leftPane} leftHeight={Math.max(1, Math.min(filtered.length, visibleCount))} leftWidth={leftWidth} right={rightPane} t={t} wide={wide} />
          </Box>}
    </FullScreenCanvasShell>
  )
}
