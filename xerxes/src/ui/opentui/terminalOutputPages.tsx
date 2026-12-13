// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { intNum, isPlainObject } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { ESC_BACK_HINT } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogFooter, DialogHeader } from './dialogChrome.js'
import { Box, Text } from './primitives.js'

type Cursor = { streamId: string; offset: number }
type Page = { text: string; cursor: Cursor; droppedChars: number; hasMore: boolean; running: boolean }

function parsePage(value: unknown): Page {
  const droppedChars = isPlainObject(value) ? intNum(value.droppedChars) : undefined
  const c = isPlainObject(value) && isPlainObject(value.cursor) ? value.cursor : null
  const offset = c ? intNum(c.offset) : undefined
  if (!isPlainObject(value) || typeof value.text !== 'string' || typeof value.hasMore !== 'boolean' || typeof value.running !== 'boolean' || droppedChars === undefined || !c || typeof c.streamId !== 'string' || offset === undefined) throw new Error('Invalid output page')
  return { text: value.text, hasMore: value.hasMore, running: value.running, droppedChars, cursor: { streamId: c.streamId, offset } }
}

export function TerminalOutputPages({ t, terminalId, onClose }: { t: Theme; terminalId: string; onClose: () => void }) {
  const gateway = useOptionalGateway()
  const [page, setPage] = useState<Page | null>(null), [cursors, setCursors] = useState<Array<Cursor | undefined>>([undefined])
  const [error, setError] = useState(''), [loading, setLoading] = useState(false)
  const epoch = useRef(0), busy = useRef(false), scroll = useRef<ScrollBoxRenderable | null>(null), retry = useRef<Array<Cursor | undefined> | null>(null)
  const lines = (page?.text || (page ? 'No output in this page.' : '')).split('\n')
  const outputWidth = Math.max(1, ...lines.map(l => Bun.stringWidth(l)))
  const load = async (next: Array<Cursor | undefined>) => {
    if (!gateway || busy.current) return
    busy.current = true; setLoading(true); setError(''); retry.current = next
    const req = ++epoch.current, cursor = next.at(-1)
    try {
      const res = await gateway.rpc('terminal.output', { terminal_id: terminalId, max_output_chars: 8000, ...(cursor ? { cursor } : {}) })
      if (req !== epoch.current) return
      if (res?.ok !== true) throw new Error(String(res?.error ?? 'Output is unavailable'))
      setPage(parsePage(res.page)); setCursors(next); retry.current = null
      if (next.length !== cursors.length) scroll.current?.scrollTo(0)
    } catch (e) { if (req === epoch.current) setError(String(e)) }
    finally { if (req === epoch.current) { busy.current = false; setLoading(false) } }
  }
  useEffect(() => {
    busy.current = false; setPage(null); setCursors([undefined]); retry.current = null
    if (gateway) void load([undefined]); else setError('Connect to a daemon to read output.')
    return () => { epoch.current++ }
  }, [gateway, terminalId])
  useKeyboard(key => {
    if (key.eventType === 'release') return
    key.preventDefault(); key.stopPropagation()
    const n = key.name
    if (n === 'escape' || (n === 'b' && !key.ctrl)) onClose()
    else if (n === 'r') void load(retry.current ?? cursors)
    else if (n === 'n' && page && (page.hasMore || page.running)) void load([...cursors, page.cursor])
    else if (n === 'p' && cursors.length > 1) void load(cursors.slice(0, -1))
    else if (n === 'home' || n === 'end') scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else if (n === 'up' || n === 'down') scroll.current?.scrollBy(n === 'up' ? -1 : 1)
    else if (n === 'left' || n === 'right') scroll.current?.scrollBy({ x: n === 'left' ? -12 : 12, y: 0 })
    else if (isPageUpKey(key) || isPageDownKey(key)) scroll.current?.scrollBy(isPageUpKey(key) ? -8 : 8)
  })
  return (
    <Box flexGrow={1} minHeight={0} flexDirection="column">
      <DialogHeader t={t} title={`Output · ${terminalId} · Page ${cursors.length}`} subtitle="Browse retained output without consuming it." />
      {loading && !error ? <Text color={t.ds.secondary}>Reading output…</Text> : null}
      {error ? <Text color={t.color.warn} wrap="wrap">{error} · R retry</Text> : null}
      {page?.droppedChars ? <Text color={t.color.warn} wrap="wrap">{page.droppedChars} earlier characters were dropped by retention.</Text> : null}
      <scrollbox ref={scroll} scrollX viewportCulling style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }}><Box flexDirection="column" width={outputWidth} flexShrink={0}>{lines.map((line, i) => <Text key={i} color={t.color.text} wrap="truncate-end">{line || ' '}</Text>)}</Box></scrollbox>
      {page && !loading && !error ? <Text color={t.ds.secondary}>{page.running ? 'Still running · N read more' : page.hasMore ? 'More retained output · N next' : 'End of retained output'}</Text> : null}
      <DialogFooter t={t}><Text color={t.ds.secondary}>N/P pages · R retry · {ESC_BACK_HINT}</Text><Text color={t.ds.secondary}>{PAGE_KEY_HINT} · ←→ pan</Text></DialogFooter>
    </Box>
  )
}
