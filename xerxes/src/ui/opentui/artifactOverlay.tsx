// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { MacOSScrollAccel, type ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, usePaste, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId } from '../app/uiStore.js'
import { copyTextToClipboard, formatCopyOutcome, type CopyOutcome } from '../lib/copyText.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import {
  DialogEmpty,
  FullScreenCanvasShell,
  InlineSearchRow,
  StyledMarkdownDoc,
  truncateEnd,
  type KeyboardHint
} from './dialogChrome.js'
import { Box, Span, Text } from './primitives.js'

export interface ArtifactSummaryRow {
  readonly id: string
  readonly title: string
  readonly kind: string
  readonly language?: string
  readonly size: number
  readonly created_at: string
  readonly updated_at: string
  readonly pinned: boolean
  readonly version: number
}

export interface ArtifactDocument extends ArtifactSummaryRow {
  readonly content: string
}

interface ArtifactsListReply {
  ok?: boolean
  artifacts?: unknown[]
  error?: string
}

interface ArtifactReadReply {
  ok?: boolean
  artifact?: unknown
  error?: string
}

export interface ArtifactOverlayProps {
  t: Theme
  initialQuery?: string
  copyFn?: (text: string) => Promise<CopyOutcome>
}

const decodePaste = (bytes: Uint8Array): string => new TextDecoder().decode(bytes)

function parseArtifactSummary(value: unknown): ArtifactSummaryRow | null {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  const row = value as Record<string, unknown>
  if (typeof row.id !== 'string' || !row.id.trim()) return null
  const title = typeof row.title === 'string' && row.title.trim() ? row.title.trim() : row.id
  const kind = typeof row.kind === 'string' && row.kind.trim() ? row.kind.trim() : 'text'
  const language = typeof row.language === 'string' && row.language.trim() ? row.language.trim() : undefined
  const size = typeof row.size === 'number' && Number.isFinite(row.size) ? Math.max(0, row.size) : 0
  const createdAt = typeof row.created_at === 'string' ? row.created_at : ''
  const updatedAt = typeof row.updated_at === 'string' ? row.updated_at : createdAt
  const pinned = row.pinned === true
  const version = typeof row.version === 'number' && Number.isFinite(row.version) ? Math.max(1, Math.floor(row.version)) : 1
  return {
    id: row.id,
    title,
    kind,
    ...(language !== undefined ? { language } : {}),
    size,
    created_at: createdAt,
    updated_at: updatedAt,
    pinned,
    version
  }
}

function parseArtifactDocument(value: unknown): ArtifactDocument | null {
  const summary = parseArtifactSummary(value)
  if (!summary) return null
  const row = value as Record<string, unknown>
  const content = typeof row.content === 'string' ? row.content : ''
  return { ...summary, content }
}

export function formatArtifactBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B'
  if (bytes < 1024) return `${Math.round(bytes)} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function formatArtifactTime(iso: string): string {
  if (!iso) return ''
  const ms = Date.parse(iso)
  if (!Number.isFinite(ms)) return iso.slice(0, 16)
  const elapsedSec = Math.max(0, Math.floor((Date.now() - ms) / 1000))
  if (elapsedSec < 60) return 'just now'
  const minutes = Math.floor(elapsedSec / 60)
  if (minutes < 60) return `${minutes}m ago`
  const hours = Math.floor(minutes / 60)
  if (hours < 24) return `${hours}h ago`
  const days = Math.floor(hours / 24)
  if (days < 7) return `${days}d ago`
  return iso.slice(0, 10)
}

export function resolveInitialArtifactIndex(rows: readonly ArtifactSummaryRow[], rawQuery: string | undefined): number {
  const needle = (rawQuery ?? '').trim().toLowerCase()
  if (!needle || rows.length === 0) return -1
  const exactId = rows.findIndex(row => row.id.toLowerCase() === needle)
  if (exactId >= 0) return exactId
  const exactTitle = rows.findIndex(row => row.title.toLowerCase() === needle)
  if (exactTitle >= 0) return exactTitle
  const prefixId = rows.findIndex(row => row.id.toLowerCase().startsWith(needle))
  if (prefixId >= 0) return prefixId
  const prefixTitle = rows.findIndex(row => row.title.toLowerCase().startsWith(needle))
  if (prefixTitle >= 0) return prefixTitle
  return rows.findIndex(row => row.title.toLowerCase().includes(needle) || row.id.toLowerCase().includes(needle))
}

export function ArtifactOverlay({ copyFn, initialQuery, t }: ArtifactOverlayProps) {
  const gateway = useOptionalGateway()
  const sid = useStore($uiSessionId)
  const terminal = useTerminalDimensions()
  const fullWidth = Math.max(20, Math.floor(terminal.width))
  const fullHeight = Math.max(10, Math.floor(terminal.height))
  const padX = fullWidth >= 60 ? 2 : 1
  const innerWidth = Math.max(16, fullWidth - padX * 2)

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
  const initialAppliedRef = useRef(false)
  const aliveRef = useRef(true)
  const scrollRef = useRef<ScrollBoxRenderable | null>(null)

  useEffect(() => {
    aliveRef.current = true
    return () => {
      aliveRef.current = false
    }
  }, [])

  const updateQuery = (update: string | ((prev: string) => string)) => {
    const next = typeof update === 'function' ? update(queryRef.current) : update
    queryRef.current = next
    setQuery(next)
  }

  useEffect(() => {
    let current = true
    setLoadingList(true)
    setError('')
    if (!gateway) {
      setArtifacts([])
      setSelectedId('')
      setError('Connect to a daemon to inspect session artifacts.')
      setLoadingList(false)
      return
    }
    const params = sid ? { session_id: sid } : {}
    void gateway
      .rpc<ArtifactsListReply>('artifacts.list', params)
      .then(result => {
        if (!current) return
        if (!result?.ok || !Array.isArray(result.artifacts)) {
          throw new Error(result?.error || 'Could not load artifacts.')
        }
        const parsed = result.artifacts
          .map(parseArtifactSummary)
          .filter((item): item is ArtifactSummaryRow => item !== null)
        setArtifacts(parsed)
        setSelectedId(previous => {
          if (!initialAppliedRef.current && initialQuery?.trim()) {
            initialAppliedRef.current = true
            const matched = resolveInitialArtifactIndex(parsed, initialQuery)
            if (matched >= 0) return parsed[matched]!.id
            updateQuery(initialQuery.trim())
            return parsed[0]?.id ?? ''
          }
          if (previous && parsed.some(row => row.id === previous)) return previous
          return parsed[0]?.id ?? ''
        })
      })
      .catch(failure => {
        if (current) {
          setError(failure instanceof Error ? failure.message : String(failure))
          setArtifacts([])
          setSelectedId('')
        }
      })
      .finally(() => {
        if (current) setLoadingList(false)
      })
    return () => {
      current = false
    }
  }, [gateway, sid, refresh, initialQuery])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return artifacts
    return artifacts.filter(
      row =>
        row.title.toLowerCase().includes(needle) ||
        row.id.toLowerCase().includes(needle) ||
        row.kind.toLowerCase().includes(needle) ||
        (row.language?.toLowerCase().includes(needle) ?? false)
    )
  }, [artifacts, query])

  const selectedIndex = useMemo(() => {
    if (!filtered.length) return -1
    const idx = filtered.findIndex(row => row.id === selectedId)
    return idx >= 0 ? idx : 0
  }, [filtered, selectedId])

  const activeSummary = selectedIndex >= 0 ? filtered[selectedIndex] : undefined
  const activeId = activeSummary?.id ?? ''
  const scrollAcceleration = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])

  useEffect(() => {
    let current = true
    scrollRef.current?.scrollTo(0)
    setDoc(null)
    setDocError('')
    if (!gateway || !activeId) {
      setLoadingDoc(false)
      return
    }
    setLoadingDoc(true)
    const params = { ...(sid ? { session_id: sid } : {}), id: activeId }
    void gateway
      .rpc<ArtifactReadReply>('artifacts.read', params)
      .then(result => {
        if (!current) return
        if (!result?.ok) throw new Error(result?.error || 'Could not read artifact.')
        const parsed = parseArtifactDocument(result.artifact)
        if (!parsed) throw new Error('Invalid artifact payload.')
        setDoc(parsed)
      })
      .catch(failure => {
        if (current) setDocError(failure instanceof Error ? failure.message : String(failure))
      })
      .finally(() => {
        if (current) setLoadingDoc(false)
      })
    return () => {
      current = false
    }
  }, [gateway, sid, activeId, refresh])

  const copyActive = () => {
    if (!doc) return
    void (copyFn ?? copyTextToClipboard)(doc.content)
      .then(outcome => {
        if (aliveRef.current) setNotice(`${formatCopyOutcome(outcome)} · ${doc.title}`)
      })
      .catch(failure => {
        if (aliveRef.current) setNotice(`Copy failed: ${failure instanceof Error ? failure.message : String(failure)}`)
      })
  }

  const togglePin = () => {
    if (!gateway || !activeSummary) return
    const nextPinned = !activeSummary.pinned
    const params = { ...(sid ? { session_id: sid } : {}), id: activeSummary.id, pinned: nextPinned }
    void gateway
      .rpc<ArtifactReadReply>('artifacts.pin', params)
      .then(result => {
        if (!aliveRef.current) return
        if (!result?.ok) throw new Error(result?.error || 'Could not update pin state.')
        setNotice(nextPinned ? `Pinned ${activeSummary.title}` : `Unpinned ${activeSummary.title}`)
        setRefresh(value => value + 1)
      })
      .catch(failure => {
        if (aliveRef.current) setNotice(failure instanceof Error ? failure.message : String(failure))
      })
  }

  useKeyboard(key => {
    if (key.eventType === 'release') return
    const name = key.name?.toLowerCase() ?? ''
    const seq = key.sequence ?? ''

    if (name === 'escape') {
      key.preventDefault()
      key.stopPropagation()
      if (queryRef.current) {
        updateQuery('')
        setNotice('')
      } else {
        patchOverlayState({ artifacts: false })
      }
      return
    }
    if (name === 'up' || name === 'down') {
      key.preventDefault()
      key.stopPropagation()
      if (!filtered.length) return
      const nextIdx = Math.max(0, Math.min(filtered.length - 1, selectedIndex + (name === 'up' ? -1 : 1)))
      const next = filtered[nextIdx]
      if (next) {
        setSelectedId(next.id)
        setNotice('')
      }
      return
    }
    if (isPageUpKey(key) || isPageDownKey(key)) {
      key.preventDefault()
      key.stopPropagation()
      scrollRef.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(4, fullHeight - 12))
      return
    }
    if (name === 'home') {
      key.preventDefault()
      key.stopPropagation()
      scrollRef.current?.scrollTo(0)
      return
    }
    if (name === 'end') {
      key.preventDefault()
      key.stopPropagation()
      scrollRef.current?.scrollTo(Number.MAX_SAFE_INTEGER)
      return
    }
    if (key.ctrl && name === 'r') {
      key.preventDefault()
      key.stopPropagation()
      setNotice('')
      setRefresh(value => value + 1)
      return
    }
    if (key.ctrl && name === 'u') {
      key.preventDefault()
      key.stopPropagation()
      updateQuery('')
      setNotice('')
      return
    }
    if ((key.ctrl && name === 'y') || (!queryRef.current && !key.ctrl && !key.meta && !key.super && name === 'c')) {
      key.preventDefault()
      key.stopPropagation()
      copyActive()
      return
    }
    if ((key.ctrl && name === 'p') || (!queryRef.current && !key.ctrl && !key.meta && !key.super && name === 'p')) {
      key.preventDefault()
      key.stopPropagation()
      togglePin()
      return
    }
    if (name === 'backspace' || name === 'delete') {
      key.preventDefault()
      key.stopPropagation()
      updateQuery(prev => Array.from(prev).slice(0, -1).join(''))
      return
    }
    if (!key.ctrl && !key.meta && !key.super && seq && !/[\x00-\x1f\x7f]/u.test(seq)) {
      key.preventDefault()
      key.stopPropagation()
      updateQuery(prev => prev + seq)
      setNotice('')
    }
  })

  usePaste(event => {
    event.preventDefault()
    event.stopPropagation()
    const text = decodePaste(event.bytes).replace(/[\r\n]+/g, ' ')
    if (text) {
      updateQuery(prev => prev + text)
      setNotice('')
    }
  })

  const wide = innerWidth >= 88
  const leftWidth = wide ? Math.max(30, Math.min(48, Math.floor(innerWidth * 0.34))) : innerWidth
  const leftInnerCols = Math.max(12, leftWidth - (wide ? 2 : 0))
  const listOverhead = (fullHeight >= 26 ? 11 : fullHeight >= 20 ? 9 : 6) + (error || notice ? 1 : 0)
  const visibleCount = wide ? Math.max(2, Math.floor((fullHeight - listOverhead) / 2)) : Math.max(1, Math.min(3, fullHeight - 10))
  const listStart = Math.max(0, selectedIndex - visibleCount + 1)

  const keyboardHints: KeyboardHint[] = [
    { key: '↑/↓', label: 'Select' },
    { key: PAGE_KEY_HINT.replace(' page', ''), label: 'Page' },
    ...(doc ? [{ key: query ? 'Ctrl+Y' : 'c', label: 'Copy' }] : []),
    ...(activeSummary ? [{ key: query ? 'Ctrl+P' : 'p', label: activeSummary.pinned ? 'Unpin' : 'Pin' }] : []),
    { key: 'Ctrl+R', label: 'Refresh' },
    { key: 'Esc', label: query ? 'clear' : 'close' }
  ]

  const contentLines = useMemo(() => {
    if (!doc || doc.kind === 'markdown') return []
    return doc.content.replace(/\r\n/g, '\n').split('\n')
  }, [doc])

  return (
    <FullScreenCanvasShell
      keyboardHints={keyboardHints}
      subtitle="Reports, plans, and goal logs saved for this session."
      t={t}
      title="Artifacts"
      titleMeta={artifacts.length ? `${filtered.length}/${artifacts.length} saved` : undefined}
    >
      <InlineSearchRow
        padX={0}
        placeholder="Type to filter artifacts..."
        t={t}
        value={query}
        width={innerWidth}
      />

      {error ? (
        <Text color={t.color.warn} wrap="wrap">
          {`${error} · Ctrl+R retry`}
        </Text>
      ) : null}
      {notice ? (
        <Text color={t.color.accent} wrap="truncate-end">
          {notice}
        </Text>
      ) : null}

      {loadingList ? (
        <Box flexGrow={1} marginTop={1}>
          <Text color={t.ds.secondary}>Loading artifacts…</Text>
        </Box>
      ) : artifacts.length === 0 ? (
        <DialogEmpty
          description="Reports, plans, and goal logs saved with ArtifactTool appear here."
          symbol="◇"
          t={t}
          title="No artifacts in this session yet."
        />
      ) : (
        <Box flexDirection={wide ? 'row' : 'column'} flexGrow={1} marginTop={fullHeight >= 24 ? 1 : 0} minHeight={0} width="100%">
          <Box
            flexDirection="column"
            flexShrink={0}
            overflow="hidden"
            paddingRight={wide ? 2 : 0}
            width={wide ? leftWidth : '100%'}
          >
            {filtered.length === 0 ? (
              <Text color={t.ds.secondary}>No matching artifacts.</Text>
            ) : (
              filtered.slice(listStart, listStart + visibleCount).map((row, offset) => {
                const isSelected = listStart + offset === selectedIndex
                const pinPrefix = row.pinned ? '★ ' : ''
                const titleCols = Math.max(8, leftInnerCols - 2 - pinPrefix.length)
                const updated = formatArtifactTime(row.updated_at)
                const subline = [
                  row.language ? `${row.kind} · ${row.language}` : row.kind,
                  formatArtifactBytes(row.size),
                  updated
                ]
                  .filter(Boolean)
                  .join(' · ')

                return (
                  <Box
                    flexDirection="column"
                    flexShrink={0}
                    key={row.id}
                    onMouseDown={() => {
                      setSelectedId(row.id)
                      setNotice('')
                    }}
                    width="100%"
                  >
                    <Text wrap="truncate-end">
                      <Span bold={isSelected} color={isSelected ? t.color.accent : t.ds.meta}>
                        {isSelected ? '> ' : '  '}
                      </Span>
                      {row.pinned ? <Span color={t.color.accent}>{'★ '}</Span> : null}
                      <Span bold={isSelected} color={isSelected ? t.ds.strong : t.color.text}>
                        {truncateEnd(row.title, titleCols)}
                      </Span>
                    </Text>
                    {wide ? (
                      <Text color={t.ds.meta} wrap="truncate-end">
                        {`  ${truncateEnd(subline, Math.max(8, leftInnerCols - 2))}`}
                      </Text>
                    ) : null}
                  </Box>
                )
              })
            )}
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
            <scrollbox
              contentOptions={{ flexDirection: 'column' }}
              flexGrow={1}
              minHeight={0}
              ref={scrollRef}
              scrollAcceleration={scrollAcceleration}
              verticalScrollbarOptions={{ visible: false }}
            >
              {activeSummary ? (
                <>
                  <Text bold color={t.color.accent} wrap="wrap">
                    {`${activeSummary.pinned ? '★ ' : ''}${activeSummary.title}`}
                  </Text>
                  <Text color={t.ds.meta} wrap="wrap">
                    {[
                      activeSummary.language ? `${activeSummary.kind} (${activeSummary.language})` : activeSummary.kind,
                      `v${activeSummary.version}`,
                      formatArtifactBytes(activeSummary.size),
                      formatArtifactTime(activeSummary.updated_at),
                      activeSummary.id
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </Text>
                  {loadingDoc ? (
                    <Box marginTop={1}>
                      <Text color={t.ds.secondary}>Loading artifact…</Text>
                    </Box>
                  ) : docError ? (
                    <Box marginTop={1}>
                      <Text color={t.color.warn} wrap="wrap">
                        {docError}
                      </Text>
                    </Box>
                  ) : doc ? (
                    doc.kind === 'markdown' ? (
                      <StyledMarkdownDoc content={doc.content} t={t} />
                    ) : (
                      <Box flexDirection="column" flexShrink={0} marginTop={1} width="100%">
                        {contentLines.map((line, lineIdx) => (
                          <Text color={t.color.text} key={`line-${lineIdx}`} wrap="wrap">
                            {doc.kind === 'code' && wide ? (
                              <>
                                <Span color={t.ds.meta}>{`${String(lineIdx + 1).padStart(4)}  `}</Span>
                                {line}
                              </>
                            ) : (
                              line || ' '
                            )}
                          </Text>
                        ))}
                      </Box>
                    )
                  ) : null}
                </>
              ) : (
                <Text color={t.ds.secondary}>Select an artifact to inspect.</Text>
              )}
            </scrollbox>
          </Box>
        </Box>
      )}
    </FullScreenCanvasShell>
  )
}
