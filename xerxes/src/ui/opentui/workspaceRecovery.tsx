// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard } from '@opentui/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { PAGE_KEY_HINT, isPageDownKey, isPageUpKey } from '../lib/pageKeys.js'
import { inspectWorkspaceIntegration, listWorkspaceIntegrations, recoverWorkspaceIntegration, type WorkspaceIntegration } from '../lib/workspaces.js'
import type { Theme } from '../theme.js'
import { FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { StatusMessage, consumeKey, stepIndex, useAliveRef } from './overlayKit.js'
import { Box, Text } from './primitives.js'
const HINTS: readonly KeyboardHint[] = [{ key: '↑/↓', label: 'select' }, { key: 'N/P', label: 'pages' }, { key: 'R', label: 'refresh' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: 'back' }]
const RECOVERABLE = new Set(['preparing', 'prepared', 'needs-recovery', 'applied', 'rolled-back', 'abandoned']), LOCK_ONLY = new Set(['applied', 'rolled-back', 'abandoned'])
export function WorkspaceRecovery({ t, width, height, close }: { t: Theme; width: number; height: number; close: () => void }) {
  const gateway = useOptionalGateway(), body = useRef<ScrollBoxRenderable | null>(null), busy = useRef(false), mounted = useAliveRef()
  const [rows, setRows] = useState<WorkspaceIntegration[]>([]), [selected, setSelected] = useState(0), [cursor, setCursor] = useState<string | undefined>(), [pages, setPages] = useState<Array<string | undefined>>([]), [next, setNext] = useState<string | undefined>(), [refresh, setRefresh] = useState(0)
  const [message, setMessage] = useState(''), [loading, setLoading] = useState(true), [confirm, setConfirm] = useState(false), [files, setFiles] = useState<Awaited<ReturnType<typeof inspectWorkspaceIntegration>>>([]), [inspection, setInspection] = useState('')
  useEffect(() => {
    let cur = true; setLoading(true); setRows([]); setSelected(0); setConfirm(false)
    if (!gateway) { setMessage('Connect to a daemon first.'); setLoading(false); return }
    void listWorkspaceIntegrations(gateway.rpc, cursor).then(p => { if (cur) { setRows(p.records); setNext(p.next) } }).catch(e => { if (cur) setMessage(String(e)) }).finally(() => { if (cur) setLoading(false) })
    return () => { cur = false }
  }, [gateway, cursor, refresh])
  const row = rows[selected], recoverable = Boolean(row && !row.error && RECOVERABLE.has(row.status)), lockOnly = Boolean(row && LOCK_ONLY.has(row.status))
  useEffect(() => {
    let cur = true; setFiles([]); setInspection('Checking affected files…'); if (!row || !gateway) return
    void inspectWorkspaceIntegration(gateway.rpc, row.id).then(v => { if (cur) { setFiles(v); setInspection(v.length ? 'Check-time preview; recovery rechecks files.' : 'No file restoration required.') } }).catch(e => { if (cur) setInspection(String(e)) })
    return () => { cur = false }
  }, [gateway, row])
  useEffect(() => { const tm = setTimeout(() => { if (confirm || !row) body.current?.scrollTo(0); else body.current?.scrollChildIntoView(`recovery-${selected}`) }, 0); return () => clearTimeout(tm) }, [row, selected, confirm])
  const recover = () => {
    if (!gateway || !row || !confirm || !recoverable || busy.current) return
    busy.current = true; setConfirm(false); setMessage(lockOnly ? 'Checking leftover lock…' : 'Recovering original files…')
    void recoverWorkspaceIntegration(gateway.rpc, row.id).then(r => { if (mounted.current) setMessage(r) }).catch(e => { if (mounted.current) setMessage(String(e)) }).finally(() => { busy.current = false; if (mounted.current) setRefresh(v => v + 1) })
  }
  useKeyboard(k => {
    if (k.eventType === 'release') return; consumeKey(k); if (busy.current) return
    if (isPageDownKey(k) || isPageUpKey(k)) { body.current?.scrollBy((isPageDownKey(k) ? 1 : -1) * Math.max(1, height - 9)); return }
    if (confirm) { if (k.name === 'up' || k.name === 'down') body.current?.scrollBy(k.name === 'up' ? -1 : 1); else if (k.name === 'y') recover(); else if (k.name === 'escape' || k.name === 'n') setConfirm(false); return }
    if (k.name === 'escape' || k.name === 'i') close()
    else if (k.name === 'r') { setMessage(''); setRefresh(v => v + 1) }
    else if (k.name === 'up' || k.name === 'down') setSelected(v => stepIndex(v, k.name === 'down' ? 1 : -1, rows.length))
    else if (k.name === 'n' && next && !loading) { setPages(v => [...v, cursor]); setCursor(next) }
    else if (k.name === 'p' && pages.length && !loading) { setCursor(pages.at(-1)); setPages(v => v.slice(0, -1)) }
    else if (k.name === 'b' && recoverable) setConfirm(true)
  })
  const footer = confirm
    ? <Box><Box onMouseDown={recover}><Text bold color={t.color.accent}>Y confirm</Text></Box><Text color={t.ds.secondary}> · </Text><Box onMouseDown={() => setConfirm(false)}><Text color={t.ds.secondary}>Esc back</Text></Box><Text color={t.ds.secondary}> · ↑↓ scroll</Text></Box>
    : <Box flexDirection="column" flexShrink={0} width="100%">{recoverable ? <Box onMouseDown={() => { if (!busy.current) setConfirm(true) }}><Text bold color={t.color.accent}>{row!.status === 'preparing' ? 'B · Abandon preparation' : lockOnly ? 'B · Release leftover lock' : 'B · Restore original files'}</Text></Box> : null}<KeyboardFooter hints={HINTS} padX={0} t={t} width={Math.max(12, width - 4)} /></Box>
  return <FullScreenCanvasShell footer={footer} t={t} title={<>Integration recovery · Page {pages.length + 1}</>}><scrollbox contentOptions={{ flexDirection: 'column' }} flexGrow={1} flexShrink={1} key={confirm ? 'confirm' : 'browse'} minHeight={0} ref={body} scrollX={false}>
    <Text color={confirm ? t.color.warn : t.ds.secondary} wrap="wrap">{confirm ? (row?.status === 'preparing' ? 'Abandon incomplete preparation? Destination files stay unchanged.' : lockOnly ? 'Release a leftover lock? Current files will be preserved.' : 'Restore original files? Newer edits will be preserved.') : 'Restore interrupted applies. Completed applies cannot be undone here.'}</Text>
    <StatusMessage t={t} text={message} tone="warn" />
    {confirm && row ? <Text color={t.color.text} wrap="wrap">{row.id} · {row.destination}</Text> : <Box flexDirection="column" flexShrink={0}>{rows.map((item, i) => <Box flexDirection="column" flexShrink={0} id={`recovery-${i}`} key={item.id} onMouseDown={() => { if (!busy.current) setSelected(i) }}><Text bold={selected === i} color={selected === i ? t.ds.strong : t.color.text} wrap="truncate-end">{selected === i ? '> ' : '  '}{item.status} · {item.id}</Text><Text color={t.ds.secondary} wrap="truncate-end">  {item.error || `${item.paths.length} affected paths · ${item.destination}`}</Text></Box>)}{!rows.length ? <Text color={t.ds.secondary}>{loading ? 'Loading integrations…' : 'No integration records.'}</Text> : null}</Box>}
    {row ? <><Text color={t.ds.secondary} wrap="wrap">Backup: {row.backupPath}</Text><Text color={t.ds.secondary} wrap="wrap">{inspection}</Text></> : null}
    {files.map(f => <Text color={f.action === 'conflict' ? t.color.warn : t.color.text} key={f.path} wrap="wrap">{f.action} · {f.path} · {f.reason}</Text>)}
    {row?.error ? <Text color={t.color.warn} wrap="wrap">{row.error}</Text> : null}
  </scrollbox></FullScreenCanvasShell>
}
