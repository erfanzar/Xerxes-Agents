// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { ESC_BACK_HINT } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { readRunEvents, type RunEventPage } from '../lib/runEvents.js'
import type { Theme } from '../theme.js'
import { DialogEmpty, DialogFooter, DialogHeader } from './dialogChrome.js'
import { Box, Text } from './primitives.js'

export function RunEvents({ t, runId, title, scope, onClose }: { t: Theme; runId: string; title: string; scope: 'session' | 'workspace'; onClose: () => void }) {
  const gateway = useOptionalGateway(), terminal = useTerminalDimensions()
  const [page, setPage] = useState<RunEventPage | null>(null), [cursors, setCursors] = useState<number[]>([0])
  const [loading, setLoading] = useState(false), [error, setError] = useState('')
  const scroll = useRef<ScrollBoxRenderable | null>(null), gen = useRef(0), busy = useRef(false), retry = useRef<number[] | null>(null)
  const load = async (next: number[]) => {
    if (!gateway || busy.current) return
    const req = ++gen.current; busy.current = true; setLoading(true); setError(''); retry.current = next
    try {
      const result = await readRunEvents(gateway.rpc, runId, scope, next.at(-1)!)
      if (req !== gen.current) return
      const changed = next.at(-1) !== cursors.at(-1)
      setPage(result); setCursors(next); retry.current = null
      if (changed) scroll.current?.scrollTo(0)
    } catch (e) { if (req === gen.current) setError(String(e)) }
    finally { if (req === gen.current) { busy.current = false; setLoading(false) } }
  }
  useEffect(() => {
    busy.current = false; retry.current = null; setPage(null); setCursors([0])
    if (!gateway) setError('Connect to a daemon to read run events.'); else void load([0])
    return () => { gen.current++ }
  }, [gateway, runId, scope])
  const next = () => { if (page?.hasMore) void load([...cursors, page.nextCursor]) }
  const prev = () => { if (cursors.length > 1) void load(cursors.slice(0, -1)) }
  useKeyboard(key => {
    if (key.eventType === 'release') return
    key.preventDefault(); key.stopPropagation()
    const n = key.name
    if (n === 'escape' || (n === 'b' && !key.ctrl)) onClose()
    else if (n === 'n') next()
    else if (n === 'p') prev()
    else if (n === 'r') void load(retry.current ?? cursors)
    else if (n === 'home' || n === 'end') scroll.current?.scrollTo(n === 'home' ? 0 : Number.MAX_SAFE_INTEGER)
    else if (n === 'up' || n === 'down') scroll.current?.scrollBy(n === 'up' ? -1 : 1)
    else if (isPageUpKey(key) || isPageDownKey(key)) scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, terminal.height - 10))
  })
  return (
    <Box flexDirection="column" flexGrow={1} minHeight={0}>
      <DialogHeader t={t} title={`Events · Page ${cursors.length}`} subtitle={title} essential />
      <Text color={t.ds.secondary} wrap="wrap">Saved evidence · {scope} scope · reading does not acknowledge this run</Text>
      {loading && !error ? <Text color={t.ds.secondary}>Loading events…</Text> : null}
      {error ? <Text color={t.color.warn} wrap="wrap">{error} · R retry</Text> : null}
      <scrollbox ref={scroll} style={{ flexGrow: 1, flexShrink: 1, minHeight: 0 }} contentOptions={{ flexDirection: 'column' }}>
        {page?.events.map(ev => <Box key={ev.sequence} flexDirection="column" flexShrink={0} marginBottom={1}><Text color={t.color.accent} wrap="wrap">Event {ev.sequence} · {new Date(ev.at).toLocaleString()}</Text><Text color={t.color.text} wrap="wrap">{ev.text || '(empty event)'}</Text></Box>)}
        {page && !error && !loading && !page.events.length ? <DialogEmpty t={t} title="No saved events." description="This run may have output without a separate event history." symbol="≡" /> : null}
      </scrollbox>
      {page && !error && !loading ? <Box flexDirection="row" gap={2} flexShrink={0}><Box onMouseDown={prev}><Text color={cursors.length > 1 ? t.color.accent : t.ds.secondary}>P Previous</Text></Box><Box onMouseDown={next}><Text color={page.hasMore ? t.color.accent : t.ds.secondary}>{page.hasMore ? 'N Next' : 'End of saved events'}</Text></Box></Box> : null}
      <DialogFooter t={t}><Text color={t.ds.secondary} wrap="wrap">R refresh · {ESC_BACK_HINT}</Text><Text color={t.ds.secondary}>↑↓ scroll · {PAGE_KEY_HINT}</Text></DialogFooter>
    </Box>
  )
}
