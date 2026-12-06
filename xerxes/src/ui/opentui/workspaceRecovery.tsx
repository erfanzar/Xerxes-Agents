// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { listWorkspaceIntegrations, inspectWorkspaceIntegration, recoverWorkspaceIntegration, type WorkspaceIntegration } from '../lib/workspaces.js'
import type { Theme } from '../theme.js'
import { Box, Text } from './primitives.js'
import { FullScreenCanvasShell, KeyboardFooter, type KeyboardHint } from './dialogChrome.js'
import { isPageUpKey, isPageDownKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'

export function WorkspaceRecovery({ t, width, height, close }: { t: Theme; width: number; height: number; close: () => void }) {
  const gateway = useOptionalGateway()
  const [rows, setRows] = useState<WorkspaceIntegration[]>([])
  const [selected, setSelected] = useState(0)
  const [cursor, setCursor] = useState<string | undefined>()
  const [pages, setPages] = useState<Array<string | undefined>>([])
  const [next, setNext] = useState<string | undefined>()
  const [refresh, setRefresh] = useState(0)
  const [message, setMessage] = useState('')
  const [loading, setLoading] = useState(true)
  const [confirm, setConfirm] = useState(false)
  const [files, setFiles] = useState<Awaited<ReturnType<typeof inspectWorkspaceIntegration>>>([])
  const [inspection, setInspection] = useState('')
  const body = useRef<ScrollBoxRenderable | null>(null)
  const busy = useRef(false)
  const mounted = useRef(true)
  useEffect(() => { mounted.current = true; return () => { mounted.current = false } }, [])
  useEffect(() => {
    let current = true
    setLoading(true); setRows([]); setSelected(0); setConfirm(false)
    if (!gateway) { setMessage('Connect to a daemon first.'); setLoading(false); return }
    void listWorkspaceIntegrations(gateway.rpc, cursor).then(page => { if (current) { setRows(page.records); setNext(page.next) } })
      .catch(error => { if (current) setMessage(String(error)) })
      .finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [gateway, cursor, refresh])
  const row = rows[selected]
  useEffect(() => {
    let current = true
    setFiles([]); setInspection('Checking affected files…')
    if (!row || !gateway) return
    void inspectWorkspaceIntegration(gateway.rpc, row.id).then(value => { if (current) { setFiles(value); setInspection(value.length ? 'Check-time preview; recovery rechecks files.' : 'No file restoration required.') } })
      .catch(error => { if (current) setInspection(String(error)) })
    return () => { current = false }
  }, [gateway, row])
  useEffect(() => {
    const timer = setTimeout(() => {
      if (confirm || !row) body.current?.scrollTo(0)
      else body.current?.scrollChildIntoView(`recovery-${selected}`)
    }, 0)
    return () => clearTimeout(timer)
  }, [row, selected, confirm])
  const recoverable = row && !row.error && ['preparing', 'prepared', 'needs-recovery', 'applied', 'rolled-back', 'abandoned'].includes(row.status)
  const lockOnly = row && ['applied', 'rolled-back', 'abandoned'].includes(row.status)
  const recover = () => {
    if (!gateway || !row || !confirm || !recoverable || busy.current) return
    busy.current = true; setConfirm(false); setMessage(lockOnly ? 'Checking leftover lock…' : 'Recovering original files…')
    void recoverWorkspaceIntegration(gateway.rpc, row.id).then(result => { if (mounted.current) setMessage(result) })
      .catch(error => { if (mounted.current) setMessage(String(error)) })
      .finally(() => { busy.current = false; if (mounted.current) setRefresh(value => value + 1) })
  }
  useKeyboard(key => {
    if (key.eventType === 'release') return
    key.preventDefault(); key.stopPropagation()
    if (busy.current) return
    if (isPageDownKey(key) || isPageUpKey(key)) { body.current?.scrollBy((isPageDownKey(key) ? 1 : -1) * Math.max(1, height - 9)); return }
    if (confirm && (key.name === 'up' || key.name === 'down')) { body.current?.scrollBy(key.name === 'up' ? -1 : 1); return }
    if (confirm) { if (key.name === 'y') recover(); else if (key.name === 'escape' || key.name === 'n') setConfirm(false); return }
    if (key.name === 'escape' || key.name === 'i') { close(); return }
    if (key.name === 'r') { setMessage(''); setRefresh(value => value + 1) }
    if (key.name === 'up' || key.name === 'down') setSelected(value => Math.max(0, Math.min(rows.length - 1, value + (key.name === 'down' ? 1 : -1))))
    if (key.name === 'n' && next && !loading) { setPages(value => [...value, cursor]); setCursor(next) }
    if (key.name === 'p' && pages.length && !loading) { setCursor(pages.at(-1)); setPages(value => value.slice(0, -1)) }
    if (key.name === 'b' && recoverable) setConfirm(true)
  })
  const recoveryHints: KeyboardHint[] = [
    { key: '↑/↓', label: 'select' },
    { key: 'N/P', label: 'pages' },
    { key: 'R', label: 'refresh' },
    { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' },
    { key: 'Esc', label: 'back' }
  ]
  return (
    <FullScreenCanvasShell
      footer={
        confirm ? (
          <Box>
            <Box onMouseDown={recover}><Text bold color={t.color.accent}>Y confirm</Text></Box>
            <Text color={t.ds.secondary}> · </Text>
            <Box onMouseDown={() => setConfirm(false)}><Text color={t.ds.secondary}>Esc back</Text></Box>
            <Text color={t.ds.secondary}> · ↑↓ scroll</Text>
          </Box>
        ) : (
          <Box flexDirection="column" flexShrink={0} width="100%">
            {recoverable ? <Box onMouseDown={() => { if (!busy.current) setConfirm(true) }}><Text bold color={t.color.accent}>{row.status === 'preparing' ? 'B · Abandon preparation' : lockOnly ? 'B · Release leftover lock' : 'B · Restore original files'}</Text></Box> : null}
            <KeyboardFooter hints={recoveryHints} padX={0} t={t} width={Math.max(12, width - 4)} />
          </Box>
        )
      }
      t={t}
      title={<>Integration recovery · Page {pages.length + 1}</>}
    >
      <scrollbox key={confirm ? 'confirm' : 'browse'} ref={body} flexGrow={1} flexShrink={1} minHeight={0} scrollX={false} contentOptions={{ flexDirection: 'column' }}>
        {confirm ? <Text color={t.color.warn} wrap="wrap">{row?.status === 'preparing' ? 'Abandon incomplete preparation? Destination files stay unchanged.' : lockOnly ? 'Release a leftover lock? Current files will be preserved.' : 'Restore original files? Newer edits will be preserved.'}</Text> : <Text color={t.ds.secondary} wrap="wrap">Restore interrupted applies. Completed applies cannot be undone here.</Text>}
        {message ? <Text color={t.color.warn} wrap="wrap">{message}</Text> : null}
        {confirm && row ? <Text color={t.color.text} wrap="wrap">{row.id} · {row.destination}</Text> : <Box flexShrink={0} flexDirection="column">
          {rows.map((item, offset) => <Box id={`recovery-${offset}`} key={item.id} flexShrink={0} flexDirection="column" onMouseDown={() => { if (!busy.current) setSelected(offset) }}>
            <Text bold={selected === offset} color={selected === offset ? t.ds.strong : t.color.text} wrap="truncate-end">{selected === offset ? '> ' : '  '}{item.status} · {item.id}</Text>
            <Text color={t.ds.secondary} wrap="truncate-end">  {item.error || `${item.paths.length} affected paths · ${item.destination}`}</Text>
          </Box>)}
          {!rows.length ? <Text color={t.ds.secondary}>{loading ? 'Loading integrations…' : 'No integration records.'}</Text> : null}
        </Box>}
        {row ? <Text color={t.ds.secondary} wrap="wrap">Backup: {row.backupPath}</Text> : null}
        {row ? <Text color={t.ds.secondary} wrap="wrap">{inspection}</Text> : null}
        {files.map(file => <Text key={file.path} color={file.action === 'conflict' ? t.color.warn : t.color.text} wrap="wrap">{file.action} · {file.path} · {file.reason}</Text>)}
        {row?.error ? <Text color={t.color.warn} wrap="wrap">{row.error}</Text> : null}
      </scrollbox>
    </FullScreenCanvasShell>
  )
}
