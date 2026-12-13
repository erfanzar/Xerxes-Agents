// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiSessionId } from '../app/uiStore.js'
import { parseUnifiedDiff } from '../lib/gitDiff.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { DiffRow } from './diffPanel.js'
import { consumeKey, SplitPane, StatusMessage, stepIndex, useAliveRef } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'

interface Snapshot { id: string; label: string; created_at: string; session_id?: string; turn_index?: number }
interface Preview { id: string; revision: string; diff: string; truncated: boolean; path?: string; action?: 'restore' | 'remove' }
const record = (v: unknown): Record<string, unknown> => {
  if (!v || typeof v !== 'object' || Array.isArray(v)) throw new Error('Invalid snapshot response')
  const r = v as Record<string, unknown>; if (r.ok === false) throw new Error(typeof r.error === 'string' ? r.error : 'Snapshot request failed'); return r
}
export function SnapshotOverlay({ t }: { t: Theme }) {
  const rpc = useOptionalGateway()?.rpc, sid = useStore($uiSessionId), terminal = useTerminalDimensions()
  const size = overlayPanelSize(terminal, { maxWidth: 220, minWidth: 32 }), sidParam = sid ? { session_id: sid } : {}
  const [list, setList] = useState<{ rows: Snapshot[]; recovery: Array<{ backupId: string; phase: string }>; loading: boolean }>({ rows: [], recovery: [], loading: true })
  const [selected, setSelected] = useState(''), [files, setFiles] = useState<string[]>([]), [filePath, setFilePath] = useState<string | undefined>()
  const [preview, setPreview] = useState<Preview | null>(null), [refresh, setRefresh] = useState(0)
  const [error, setError] = useState(''), [notice, setNotice] = useState(''), [confirm, setConfirm] = useState(false), [applying, setApplying] = useState(false), [focusDiff, setFocusDiff] = useState(false)
  const busy = useRef(false), alive = useAliveRef(), scroll = useRef<ScrollBoxRenderable | null>(null), { rows, recovery, loading } = list
  useEffect(() => {
    let cancelled = false
    setList({ rows: [], recovery: [], loading: true }); setError(''); setSelected(''); setFilePath(undefined); setFiles([]); setPreview(null); setConfirm(false)
    if (!rpc) { setError('Daemon unavailable'); setList(s => ({ ...s, loading: false })); return }
    void rpc('snapshot.list', sidParam).then(v => {
      if (cancelled) return
      const data = record(v); if (!Array.isArray(data.snapshots)) throw new Error('Invalid snapshot list')
      if (data.restore_attempts !== undefined && !Array.isArray(data.restore_attempts)) throw new Error('Invalid restore recovery history')
      const rec = ((data.restore_attempts ?? []) as unknown[]).map(x => { const r = record(x); if (typeof r.backupId !== 'string' || typeof r.phase !== 'string') throw new Error('Invalid restore recovery record'); return { backupId: r.backupId, phase: r.phase } }).filter(r => r.phase === 'prepared' || r.phase === 'failed')
      const next = data.snapshots.map(x => { const r = record(x); if (typeof r.id !== 'string' || typeof r.label !== 'string' || typeof r.created_at !== 'string') throw new Error('Invalid snapshot record'); return { id: r.id, label: r.label, created_at: r.created_at, ...(typeof r.session_id === 'string' ? { session_id: r.session_id } : {}), ...(typeof r.turn_index === 'number' ? { turn_index: r.turn_index } : {}) } }).reverse()
      setList({ rows: next, recovery: rec, loading: false }); setSelected(next[0]?.id ?? '')
    }).catch(e => { if (!cancelled) { setError(String(e)); setList(s => ({ ...s, loading: false })) } })
    return () => { cancelled = true }
  }, [rpc, sid, refresh])
  useEffect(() => {
    let cancelled = false; setPreview(null); setConfirm(false); setError('')
    if (!rpc || !selected) return
    void rpc('snapshot.preview', { snapshot_id: selected, ...(filePath === undefined ? {} : { path: filePath }), ...sidParam }).then(v => {
      if (cancelled) return
      const d = record(v)
      if (d.snapshot_id !== selected || typeof d.revision !== 'string' || !/^[a-f0-9]{64}$/.test(d.revision) || typeof d.diff !== 'string') throw new Error('Invalid snapshot preview')
      if (d.files !== undefined && (!Array.isArray(d.files) || !d.files.every(p => typeof p === 'string'))) throw new Error('Invalid snapshot file list')
      if (filePath !== undefined && d.action !== 'restore' && d.action !== 'remove') throw new Error('Invalid file restore action')
      setFiles((d.files ?? []) as string[]); setPreview({ ...(filePath === undefined ? {} : { path: filePath, action: d.action as 'restore' | 'remove' }), id: selected, revision: d.revision, diff: d.diff, truncated: d.truncated === true }); scroll.current?.scrollTo(0)
    }).catch(e => { if (!cancelled) setError(String(e)) })
    return () => { cancelled = true }
  }, [rpc, sid, selected, refresh, filePath])
  const apply = () => {
    if (!rpc || !confirm || !preview || preview.id !== selected || preview.path !== filePath || busy.current) return
    busy.current = true; setApplying(true); setConfirm(false)
    const req = preview.path === undefined ? rpc('slash.exec', { command: `rollback apply ${preview.id} ${preview.revision}`, ...sidParam }) : rpc('snapshot.restoreFile', { snapshot_id: preview.id, path: preview.path, revision: preview.revision, ...sidParam })
    void req.then(v => { if (record(v).ok !== true) throw new Error('Invalid restore response; refresh to inspect current files'); if (alive.current) { setNotice('Files restored. Conversation unchanged.'); setRefresh(n => n + 1) } })
      .catch(e => { if (alive.current) { setError(String(e)); setPreview(null) } }).finally(() => { busy.current = false; if (alive.current) setApplying(false) })
  }
  useKeyboard(key => {
    const n = key.name, paging = isPageUpKey(key) || isPageDownKey(key)
    if (key.eventType === 'release' || (!paging && !['escape', 'y', 'b', 'r', 'a', 'f', 'tab', 'up', 'down', 'left', 'right', 'home', 'end'].includes(n))) return
    consumeKey(key); if (busy.current) return
    if (n === 'escape') { if (confirm) setConfirm(false); else patchOverlayState({ snapshots: false }); return }
    if (confirm) { if (n === 'y') apply(); return }
    if (paging) scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, size.height - 8))
    else if (n === 'home' || n === 'end') { if (focusDiff) scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER); else { setFilePath(undefined); setSelected(rows.at(n === 'home' ? 0 : -1)?.id ?? '') } }
    else if (n === 'b' && recovery.length) { setFilePath(undefined); setSelected(recovery[0]!.backupId) }
    else if (n === 'r') setRefresh(v => v + 1)
    else if (n === 'a' && preview?.id === selected && preview.path === filePath) setConfirm(true)
    else if (n === 'f' && files.length) setFilePath(p => files[files.indexOf(p ?? '') + 1])
    else if (n === 'tab') setFocusDiff(v => !v)
    else if (n === 'up' || n === 'down') { const s = n === 'down' ? 1 : -1; if (focusDiff) scroll.current?.scrollBy(s); else { setFilePath(undefined); setSelected(id => rows[stepIndex(rows.findIndex(r => r.id === id), s, rows.length)]?.id ?? '') } }
    else if (n === 'left' || n === 'right') scroll.current?.scrollBy({ x: n === 'right' ? 12 : -12, y: 0 })
  })
  const parsed = useMemo(() => parseUnifiedDiff(preview?.diff ?? ''), [preview]), wide = size.width >= 100
  const count = wide ? Math.max(1, Math.floor((size.height - 7) / 2)) : 1, start = Math.max(0, rows.findIndex(r => r.id === selected) - count + 1)
  const codeWidth = Math.max(1, size.width - (wide ? 46 : 8), ...parsed.lines.map(l => Bun.stringWidth(l.text) + 18)), footerWidth = Math.max(12, terminal.width - (terminal.width >= 60 ? 4 : 2))
  const hints: KeyboardHint[] = [{ key: focusDiff ? 'Diff: ↑↓' : 'List: ↑↓', label: focusDiff ? 'scroll' : 'select' }, { key: 'Tab', label: focusDiff ? 'list' : 'diff' }, { key: 'F', label: 'file' }, { key: 'A', label: 'restore' }, { key: 'R', label: 'refresh' }, ...(focusDiff ? [{ key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }] : []), { key: 'Esc', label: 'close' }]
  return (
    <FullScreenCanvasShell footer={<Box flexDirection="column" flexShrink={0} width="100%"><Text color={t.ds.meta} wrap="truncate-end">Ignored uncaptured files excluded.</Text>{confirm ? <Box flexDirection="column"><Text color={t.color.warn} wrap="wrap">{preview?.path === undefined ? 'Restore all captured files?' : `${preview.action === 'remove' ? 'Remove' : 'Restore'} ${preview.path}?`} Backup is saved first.</Text><Text bold color={t.color.accent}>Y restore · Esc back</Text></Box> : applying ? <Text color={t.ds.secondary}>Restoring…</Text> : <KeyboardFooter hints={hints} padX={0} t={t} width={footerWidth} />}</Box>} subtitle="Browse saved file states and preview a restore." t={t} title={<>Snapshot timeline · {rows.length}</>} titleMeta="Workspace files · conversation unchanged">
      <StatusMessage t={t} text={error} tone="warn" truncate />{recovery.length ? <Text color={t.color.warn} wrap="truncate-end">{recovery.length} unfinished restore(s) · B backup</Text> : null}{notice ? <Text color={t.color.accent} wrap="truncate-end">{notice}</Text> : null}
      {!rows.length ? <DialogEmpty action="Use /snapshot to capture one." description="Save a file state you can return to." symbol="▣" t={t} title={loading ? 'Loading…' : 'No snapshots.'} /> : <SplitPane left={rows.slice(start, start + count).map(row => <Box flexDirection="column" flexShrink={0} key={row.id} onMouseDown={() => { if (!busy.current && !confirm) { setSelected(row.id); setFilePath(undefined); setFocusDiff(false) } }}><Text bold={row.id === selected} color={row.id === selected ? t.ds.strong : t.color.text} wrap="truncate-end">{row.id === selected ? '> ' : '  '}{row.label || 'Snapshot'}</Text><Text color={t.ds.secondary} wrap="truncate-end">{`  ${row.turn_index === undefined ? 'Manual' : `Before turn ${row.turn_index}`} · ${row.created_at}${row.session_id ? ` · ${row.session_id}` : ''}`}</Text></Box>)} leftHeight={2} leftWidth={38} right={<><Text color={t.color.accent} wrap="truncate-end">{focusDiff ? '> ' : ''}{filePath === undefined ? `All changed files (${files.length})` : `${preview?.action === 'remove' ? 'Remove' : 'Restore'}: ${filePath}`}{preview?.truncated ? ' · truncated' : ''}</Text><scrollbox flexGrow={1} minHeight={0} ref={scroll} scrollX scrollY><Box flexDirection="column" width={codeWidth}>{parsed.lines.map((l, i) => <DiffRow key={i} line={l} t={t} />)}</Box>{!preview ? <Text color={t.ds.secondary}>{selected && !error ? 'Loading preview…' : 'Select a snapshot'}</Text> : !preview.diff ? <Text color={t.ds.secondary}>No captured-file changes.</Text> : null}</scrollbox></>} t={t} wide={wide} />}
    </FullScreenCanvasShell>
  )
}
