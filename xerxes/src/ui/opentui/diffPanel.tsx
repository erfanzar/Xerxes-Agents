// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { CliRenderEvents, MacOSScrollAccel, RGBA, type CliRenderer, type ScrollBoxRenderable } from '@opentui/core'
import { useStore } from '@nanostores/react'
import { useKeyboard, useRenderer, useTerminalDimensions } from '@opentui/react'
import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { isPlainObject } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { $panelWidthDelta, adjustPanelWidth, PANEL_WIDTH_STEP } from '../app/panelSizeStore.js'
import { $uiState } from '../app/uiStore.js'
import { clipPath, GLYPH } from '../domain/nocturne.js'
import { shortCwd } from '../domain/paths.js'
import { fileIndexFollowingRow, indexDiffFiles } from '../lib/diffFiles.js'
import { collectGitDiff, type DiffLine, type GitDiffResult } from '../lib/gitDiff.js'
import { isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { intraLineWordRanges, type WordRange } from '../lib/wordDiff.js'
import { workspaceFileDiff } from '../lib/workspaceDiffPreview.js'
import { NOCTURNE_DARK, NOCTURNE_LIGHT, type Theme } from '../theme.js'
import { TopIdentityBar } from './appChrome.js'
import { SectionRuleHeader } from './immortalSprites.js'
import { GroupCaption } from './nocturne.js'
import { Box, Span, Text } from './primitives.js'
import { BrailleSpinner, ShimmerText } from './shimmerText.js'

export interface KeyboardHintItem { readonly action: string; readonly key: string }
type KeyEvent = Parameters<Parameters<typeof useKeyboard>[0]>[0]
const RGB_FN = /^rgb\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*\)$/i
const ANSI_IDX = /^ansi256\((\d+)\)$/i
const FILE_PANE_WIDTH = 36, FILE_PANE_MIN_W = 104, GUTTER_WIDTH = 6, DIFF_HEADER_ROWS = 1, SCROLL_FOLLOW_MS = 200
const baseName = (path: string) => path.split('/').at(-1) || path
const lineNum = (v: number | undefined) => (v === undefined ? ' '.repeat(GUTTER_WIDTH) : String(v).padStart(GUTTER_WIDTH))

export const consumeKey = (event: { preventDefault(): void; stopPropagation(): void }) => {
  event.preventDefault(); event.stopPropagation()
}

export const isPanelResizeKey = (event: KeyEvent): boolean =>
  (event.name === 'left' || event.name === 'right') && event.shift === true && (event.super === true || event.ctrl === true || event.meta === true)

export function solidCanvasBg(t: Theme): string {
  if (t.ds.screen && t.ds.screen !== 'transparent') return t.ds.screen
  const m = /^#?([0-9a-f]{6})$/i.exec(t.color.overlayBg.trim())
  if (m) {
    const v = Number.parseInt(m[1]!, 16)
    if ((0.2126 * ((v >> 16) & 0xff) + 0.7152 * ((v >> 8) & 0xff) + 0.0722 * (v & 0xff)) / 255 >= 0.6) return NOCTURNE_LIGHT.screen
  }
  return NOCTURNE_DARK.screen
}

export function useOverlayChrome(t: Theme, cwd?: string, minHeight = 12) {
  const { height, width } = useTerminalDimensions()
  const uiState = useStore($uiState)
  const fullWidth = Math.max(20, Math.floor(width)), fullHeight = Math.max(minHeight, Math.floor(height))
  const rawCwd = cwd?.trim() || uiState.info?.cwd?.trim() || process.cwd()
  return {
    canvasBg: solidCanvasBg(t),
    cwdLabel: shortCwd(rawCwd, Math.max(24, Math.min(160, fullWidth - 16))),
    fullHeight, fullWidth, innerWidth: Math.max(16, fullWidth - 4), showIdentityBar: fullHeight >= 20, terminalHeight: height, terminalWidth: width
  }
}

export function KeyboardHintFooter({ optional = [], pinned, t, width }: { optional?: readonly KeyboardHintItem[]; pinned: readonly KeyboardHintItem[]; t: Theme; width: number }) {
  const showPrefix = width >= 46, prefix = showPrefix ? 'Keyboard: ' : '', kept = [...optional]
  const plain = (items: readonly KeyboardHintItem[]) => prefix + items.map(i => (i.action ? `${i.key} ${i.action}` : i.key)).join('  ')
  while (kept.length > 0 && Bun.stringWidth(plain([...kept, ...pinned])) > width) kept.shift()
  const all = [...kept, ...pinned]
  return (
    <Box flexShrink={0} width="100%">
      <Text wrap="truncate-end">
        {showPrefix ? <Span bold color={t.ds.title}>{prefix}</Span> : null}
        {all.map((item, idx) => (
          <Span key={`${item.key}:${item.action}:${idx}`}>
            {idx > 0 ? '  ' : ''}<Span bold color={t.ds.title}>{item.key}</Span>
            {item.action ? <Span color={t.ds.meta}>{` ${item.action}`}</Span> : null}
          </Span>
        ))}
      </Text>
    </Box>
  )
}

export const toRenderableColor = (color: string): RGBA | string => {
  const fn = RGB_FN.exec(color.trim())
  if (fn) return RGBA.fromInts(Number(fn[1]), Number(fn[2]), Number(fn[3]))
  const idx = ANSI_IDX.exec(color.trim())
  return idx ? RGBA.fromIndex(Number(idx[1])) : color
}

export function DiffPanelHotkey({ disabled, open, onToggle }: { disabled: boolean; open: boolean; onToggle: (open: boolean) => void }) {
  useKeyboard(e => { if (!disabled && e.name === 'f7') { consumeKey(e); onToggle(!open) } })
  return null
}

function seekAfterLayout(renderer: CliRenderer, box: ScrollBoxRenderable, row: number, onSettled: () => void = () => {}): () => void {
  box.scrollTo(row)
  if (box.scrollTop === row) { onSettled(); return () => {} }
  const settle = () => { renderer.off(CliRenderEvents.FRAME, settle); if (!box.isDestroyed) box.scrollTo(row); onSettled() }
  renderer.on(CliRenderEvents.FRAME, settle)
  return () => renderer.off(CliRenderEvents.FRAME, settle)
}

export const DiffRow = memo(function DiffRow({ line, t, words }: { line: DiffLine; t: Theme; words?: WordRange }) {
  if (line.kind === 'file') return <Box backgroundColor={t.ds.diffFoldBg} flexDirection="row" paddingX={1}><Text wrap="truncate-end"><Span color={t.color.accent}>{`${GLYPH.expanded} `}</Span><Span color={t.ds.title}>{line.text}</Span></Text></Box>
  if (line.kind === 'hunk') return <Box backgroundColor={t.ds.diffHunkBg} flexDirection="row"><Text color={t.ds.separator}>{' '.repeat((GUTTER_WIDTH + 1) * 2)}</Text><Text color={t.color.diffHunk} wrap="truncate-end">  {line.text}</Text></Box>
  if (line.kind === 'meta') return <Text color={t.ds.caption} italic wrap="truncate-end">  {line.text}</Text>
  const added = line.kind === 'add', removed = line.kind === 'del', code = line.text.slice(1) || ' '
  const marker = added ? '+' : removed ? '−' : ' '
  const markerColor = added ? t.ds.done : removed ? t.ds.failed : t.ds.separator
  const bg = added ? t.color.diffAddedBg : removed ? t.color.diffRemovedBg : undefined
  const hl = words && (added || removed) ? { bg: added ? t.color.diffAddedWordBg : t.color.diffRemovedWordBg, fg: toRenderableColor(added ? t.color.diffAddedWord : t.color.diffRemovedWord), start: Math.min(words.start, code.length), end: Math.min(words.end, code.length) } : null
  return (
    <Box backgroundColor={bg} flexDirection="row">
      <Text color={t.ds.separator}>{lineNum(line.oldLine)} </Text>
      <Text color={t.ds.separator}>{lineNum(line.newLine)} </Text>
      <Text color={added || removed ? t.ds.prose : t.ds.diffContext} wrap="truncate-end">
        <Span bold={added || removed} color={markerColor}>{marker} </Span>
        {hl ? <>{code.slice(0, hl.start)}<span bg={hl.bg} fg={hl.fg}>{code.slice(hl.start, hl.end)}</span>{code.slice(hl.end)}</> : code}
      </Text>
    </Box>
  )
})

const DIFF_KINDS = new Set(['ok', 'clean', 'error'])
const FOOTER_OPTIONAL: readonly KeyboardHintItem[] = [
  { key: '⇧⌘/⌃←/→', action: 'Resize' }, { key: 'R', action: 'Refresh' }, { key: '⌃b/⌃f', action: 'page' },
  { key: '←→', action: 'code' }, { key: '[ ]', action: 'files' }, { key: '↑↓', action: 'scroll' }
]

export function DiffPanelOverlay({ cwd, onClose, t }: { cwd?: string | undefined; onClose: () => void; t: Theme }) {
  const gateway = useOptionalGateway(), renderer = useRenderer()
  const scrollRef = useRef<ScrollBoxRenderable | null>(null), indexScrollRef = useRef<ScrollBoxRenderable | null>(null)
  const overviewScroll = useRef(0), generation = useRef(0), untrackedLimit = useRef(50), seeking = useRef(false)
  const scrollAcceleration = useMemo(() => new MacOSScrollAccel({ A: 0.75, maxMultiplier: 5, tau: 3.2 }), [])
  const [result, setResult] = useState<GitDiffResult | null>(null), [allResult, setAllResult] = useState<GitDiffResult | null>(null)
  const [detailPath, setDetailPath] = useState(''), [loading, setLoading] = useState(true)
  const [fileIdx, setFileIdx] = useState(0), [listingError, setListingError] = useState(''), [seek, setSeek] = useState<{ row: number } | null>(null)
  const widthDelta = useStore($panelWidthDelta)
  const { canvasBg, cwdLabel, fullHeight, innerWidth, showIdentityBar } = useOverlayChrome(t, cwd, 12)

  const reload = useCallback((path?: string, untracked = false) => {
    setDetailPath(path ?? ''); const gen = ++generation.current; setLoading(true)
    const req = gateway
      ? (path ? workspaceFileDiff((m, p) => gateway.rpc(m, p), path, untracked) : gateway.rpc('workspace.diff', { untracked_limit: untrackedLimit.current }))
        .then(v => { if (!isPlainObject(v) || !DIFF_KINDS.has(String(v.kind))) throw new Error('Invalid workspace diff response'); return v as unknown as GitDiffResult })
      : collectGitDiff({ cwd: cwd ?? '', includeUntracked: true, maxUntracked: untrackedLimit.current, ...(path ? { path } : {}) })
    void req.then(next => {
      if (generation.current !== gen) return
      setResult(next); if (!path) setAllResult(next); else scrollRef.current?.scrollTo(0); setLoading(false)
    }).catch((err: unknown) => {
      if (generation.current === gen) { setResult({ kind: 'error', message: err instanceof Error ? err.message : String(err) }); setLoading(false) }
    })
  }, [cwd, gateway])

  useEffect(() => { reload(); return () => { generation.current += 1 } }, [reload])
  useEffect(() => {
    const box = scrollRef.current
    if (!seek || !box) return undefined
    seeking.current = true
    const cancel = seekAfterLayout(renderer, box, seek.row, () => { seeking.current = false })
    return () => { seeking.current = false; cancel() }
  }, [renderer, seek])
  const seekTo = (row: number) => { seeking.current = true; setSeek({ row }) }

  const diff = result?.kind === 'ok' ? result.diff : null
  const overview = allResult?.kind === 'ok' ? allResult.diff : diff
  const files = useMemo(() => {
    const indexed = overview ? indexDiffFiles(overview.lines) : []
    for (const name of overview?.untracked ?? []) if (!indexed.some(f => f.name === name)) indexed.push({ name, line: -1, insertions: 0, deletions: 0 })
    return indexed
  }, [overview])

  const openFile = (index: number) => {
    const file = files[index]; if (!file) return
    if (!overview?.truncated && file.line >= 0) {
      setFileIdx(index)
      if (detailPath) { generation.current += 1; setDetailPath(''); setResult(allResult); setLoading(false) }
      seekTo(file.line + DIFF_HEADER_ROWS); return
    }
    if (!detailPath) overviewScroll.current = scrollRef.current?.scrollTop ?? 0
    setFileIdx(index); reload(file.name, overview?.untracked.includes(file.name) ?? false)
  }
  const returnToOverview = () => { generation.current += 1; setDetailPath(''); setResult(allResult); setLoading(false); seekTo(overviewScroll.current) }
  const loadMoreUntracked = () => {
    if (loading || listingError) return
    if (untrackedLimit.current >= 10000) { setListingError('New-file lists are limited to 10,000 entries.'); return }
    untrackedLimit.current = Math.min(10000, untrackedLimit.current + 100); reload()
  }

  const syncSelectionFromScroll = useCallback(() => {
    const box = scrollRef.current
    if (detailPath || seeking.current || !box || files.length === 0) return
    setFileIdx(prev => fileIndexFollowingRow(files, Math.max(0, Math.floor(box.scrollTop) - DIFF_HEADER_ROWS), prev))
  }, [files, detailPath])

  useKeyboard(e => {
    const page = 10
    if (isPanelResizeKey(e)) { consumeKey(e); adjustPanelWidth(e.name === 'right' ? PANEL_WIDTH_STEP : -PANEL_WIDTH_STEP) }
    else if (e.name === 'escape' || e.name === 'f7' || e.sequence === 'q') { consumeKey(e); onClose() }
    else if (e.name === 'backspace' && detailPath) { consumeKey(e); returnToOverview() }
    else if (e.sequence === 'm' && overview?.untrackedTruncated) { consumeKey(e); loadMoreUntracked() }
    else if (e.sequence === 'r') { consumeKey(e); reload(detailPath || undefined, overview?.untracked.includes(detailPath) ?? false) }
    else if (e.name === 'left' || e.name === 'right') { consumeKey(e); scrollRef.current?.scrollBy({ x: e.name === 'right' ? 12 : -12, y: 0 }) }
    else if (e.sequence === ']' || e.sequence === '[') { consumeKey(e); if (files.length) openFile(Math.max(0, Math.min(files.length - 1, fileIdx + (e.sequence === ']' ? 1 : -1)))) }
    else if (e.name === 'up' || e.name === 'down' || isPageUpKey(e) || isPageDownKey(e)) {
      consumeKey(e); scrollRef.current?.scrollBy(e.name === 'up' ? -1 : e.name === 'down' ? 1 : isPageUpKey(e) ? -page : page); syncSelectionFromScroll()
    } else if (e.name === 'home' || e.name === 'end') {
      consumeKey(e); scrollRef.current?.scrollTo(e.name === 'home' ? 0 : Number.MAX_SAFE_INTEGER); syncSelectionFromScroll()
    }
  })

  const wordRanges = useMemo(() => (diff ? intraLineWordRanges(diff.lines) : new Map<number, WordRange>()), [diff])
  const showFilePane = files.length > 1 && innerWidth >= FILE_PANE_MIN_W
  const filePaneWidth = Math.max(24, Math.min(52, FILE_PANE_WIDTH + Math.trunc(widthDelta / 2)))
  useEffect(() => {
    const box = indexScrollRef.current
    return box ? seekAfterLayout(renderer, box, Math.max(0, fileIdx - 3)) : undefined
  }, [fileIdx, files.length, renderer, showFilePane])
  useEffect(() => { syncSelectionFromScroll() }, [syncSelectionFromScroll])
  useEffect(() => {
    if (!showFilePane) return undefined
    const timer = setInterval(syncSelectionFromScroll, SCROLL_FOLLOW_MS); timer.unref?.(); return () => clearInterval(timer)
  }, [showFilePane, syncSelectionFromScroll])

  const codeWidth = Math.max(innerWidth - (showFilePane ? filePaneWidth + 2 : 0) - 2, ...(diff?.lines ?? []).map(l => Bun.stringWidth(l.text) + (GUTTER_WIDTH + 1) * 2 + 4))
  const location = cwd?.trim() ? shortCwd(cwd.trim(), 48) : 'current workspace'

  return (
    <box backgroundColor={canvasBg} flexDirection="column" height="100%" left={0} position="absolute" top={0} width="100%" zIndex={185}>
      {showIdentityBar ? <TopIdentityBar cwdLabel={cwdLabel} t={t} /> : null}
      <Box flexDirection="column" flexGrow={1} flexShrink={1} minHeight={0} overflow="hidden" paddingBottom={fullHeight >= 24 ? 1 : 0} paddingX={2} paddingTop={fullHeight >= 24 ? 1 : 0} width="100%">
        <Box {...(fullHeight > 14 ? { borderColor: t.ds.hairline, borderSides: ['bottom' as const] } : {})} flexDirection="row" flexShrink={0} justifyContent="space-between" width="100%">
          <Box flexDirection="row" flexShrink={1} minWidth={0} overflow="hidden">
            <Text wrap="truncate-end"><Span bold color={t.color.text}>Working changes</Span><Span color={t.ds.caption}> vs </Span><Span color={t.ds.secondary}>HEAD</Span><Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span><Span color={t.ds.meta}>{location}</Span></Text>
          </Box>
          <Box flexShrink={0}>
            <Text wrap="truncate-end">
              {diff ? <><Span color={t.ds.done}>{`+${diff.insertions}`}</Span><Span color={t.ds.failed}>{` −${diff.deletions}`}</Span><Span color={t.ds.separator}>{`  ${GLYPH.separator} `}</Span><Span color={t.ds.meta}>{`${diff.files} file${diff.files === 1 ? '' : 's'}${diff.truncated ? ' · truncated' : ''}`}</Span></> : null}
            </Text>
          </Box>
        </Box>
        {detailPath ? <Box onClick={returnToOverview}><Text color={t.color.accent}>← All changes (Backspace)</Text><Text color={t.color.muted}>  {detailPath}</Text></Box> : null}
        <Box flexDirection="row" flexGrow={1} flexShrink={1} minHeight={0} marginTop={fullHeight > 18 ? 1 : 0}>
          {showFilePane ? (
            <Box flexDirection="column" flexShrink={0} height="100%" minHeight={0} marginRight={2} overflow="hidden" width={filePaneWidth}>
              <GroupCaption count={files.length} label="FILE INDEX" t={t} width={filePaneWidth} />
              <scrollbox key={files.length} ref={indexScrollRef} scrollAcceleration={scrollAcceleration} flexGrow={1} flexShrink={1} minHeight={0} scrollY scrollX={false}>
                <Box flexDirection="column" flexShrink={0} height={files.length}>
                  {files.map((file, i) => (
                    <Box key={file.name} flexShrink={0} backgroundColor={i === fileIdx ? t.ds.selected : undefined} flexDirection="row" onClick={() => openFile(i)}>
                      <Box flexGrow={1} minWidth={0} overflow="hidden">
                        <Text wrap="truncate-end">
                          <Span color={i === fileIdx ? t.color.accent : t.ds.separator}>{i === fileIdx ? '> ' : '  '}</Span>
                          <Span bold={i === fileIdx} color={i === fileIdx ? t.color.accent : t.ds.secondary}>{clipPath(baseName(file.name), filePaneWidth - 10)}</Span>
                        </Text>
                      </Box>
                      <Box flexShrink={0}>
                        {file.insertions > 0 ? <text fg={toRenderableColor(t.ds.done)}>{` +${file.insertions}`}</text> : null}
                        {file.deletions > 0 ? <text fg={toRenderableColor(t.ds.failed)}>{` −${file.deletions}`}</text> : null}
                      </Box>
                    </Box>
                  ))}
                </Box>
              </scrollbox>
            </Box>
          ) : null}
          <scrollbox ref={scrollRef} scrollAcceleration={scrollAcceleration} scrollX style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} viewportCulling>
            <Box flexDirection="column" width={codeWidth}>
              {loading ? <Text wrap="truncate-end"><BrailleSpinner active t={t} /><ShimmerText active t={t} text="Refreshing worktree changes…" /></Text> : null}
              {!loading && result?.kind === 'clean' ? <Text color={t.color.muted}>working tree clean — nothing removed or replaced</Text> : null}
              {!loading && result?.kind === 'error' ? <Text color={t.color.warn}>{result.message}</Text> : null}
              {diff && diff.lines.length > 0 ? <Box backgroundColor={t.color.overlayBg} flexDirection="row"><Text color={t.ds.caption}>{'OLD'.padStart(GUTTER_WIDTH)} {'NEW'.padStart(GUTTER_WIDTH)}  CODE</Text></Box> : null}
              {diff ? diff.lines.map((line, i) => { const w = wordRanges.get(i); return <DiffRow key={i} line={line} t={t} {...(w ? { words: w } : {})} /> }) : null}
              {diff && diff.untracked.length > 0 ? (
                <Box flexDirection="column" marginTop={1}>
                  <SectionRuleHeader label="UNTRACKED FILES" meta={`${diff.untracked.length}${diff.untrackedTruncated ? '+' : ''}`} t={t} width={Math.min(innerWidth, codeWidth)} />
                  {diff.untracked.map(name => <Box key={name} onClick={() => { const idx = files.findIndex(f => f.name === name); if (idx >= 0) openFile(idx) }}><Text color={t.color.accent} wrap="truncate-end">{'  U  '}{name}</Text></Box>)}
                </Box>
              ) : null}
            </Box>
          </scrollbox>
        </Box>
        {overview?.untrackedTruncated ? <Box flexShrink={0} onClick={loadMoreUntracked}><Text color={t.color.accent}>{listingError || 'Press M to load more untracked files (requires current workspace runtime)'}</Text></Box> : null}
        <Box {...(fullHeight > 14 ? { borderColor: t.ds.hairline, borderSides: ['top' as const] } : {})} flexDirection="row" flexShrink={0} marginTop={fullHeight > 16 ? 1 : 0} width="100%">
          <KeyboardHintFooter optional={FOOTER_OPTIONAL} pinned={detailPath ? [{ key: 'Backspace', action: 'back' }, { key: 'Esc', action: 'close' }] : [{ key: 'Esc', action: 'close' }]} t={t} width={innerWidth} />
        </Box>
      </Box>
    </box>
  )
}
