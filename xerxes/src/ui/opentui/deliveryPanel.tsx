// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { useKeyboard } from '@opentui/react'
import type { ScrollBoxRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { isPlainObject } from '../../client/wireSchema.js'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { ESC_BACK_HINT, isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import type { Theme } from '../theme.js'
import { DialogFooter, DialogHeader } from './dialogChrome.js'
import { Box, Text } from './primitives.js'

type Delivery = { id: string; platform: string; recipient: string; state: string; attempts: number; content?: string; error?: string | null }
const STATES = new Set(['pending', 'sending', 'sent', 'uncertain'])
const parse = (value: unknown): Delivery => {
  if (!isPlainObject(value)) throw new Error('Invalid delivery response')
  if (typeof value.id !== 'string' || typeof value.platform !== 'string' || typeof value.recipient !== 'string' || typeof value.attempts !== 'number' || !Number.isSafeInteger(value.attempts) || typeof value.state !== 'string' || !STATES.has(value.state)) throw new Error('Invalid delivery record')
  return { id: value.id, platform: value.platform, recipient: value.recipient, state: value.state, attempts: value.attempts, content: typeof value.content === 'string' ? value.content : '', error: typeof value.error === 'string' ? value.error : null }
}

export function DeliveryPanel({ t, scheduleId, onClose }: { t: Theme; scheduleId: string; onClose: () => void }) {
  const gateway = useOptionalGateway()
  const [rows, setRows] = useState<Delivery[]>([]), [selected, setSelected] = useState(''), [detail, setDetail] = useState<Delivery | null>(null)
  const [refresh, setRefresh] = useState(0), [loading, setLoading] = useState(true), [busy, setBusy] = useState(false)
  const [listError, setListError] = useState(''), [detailError, setDetailError] = useState(''), [actionError, setActionError] = useState('')
  const [confirm, setConfirm] = useState<'sent' | 'retry' | null>(null)
  const pending = useRef(false), alive = useRef(true), scroll = useRef<ScrollBoxRenderable | null>(null)
  const error = listError || detailError || actionError
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  useEffect(() => {
    let current = true; setLoading(Boolean(gateway)); setListError(gateway ? '' : 'Connect to a daemon to see deliveries.')
    if (gateway) void gateway.rpc<{ ok: boolean; deliveries?: unknown; error?: string }>('schedule.deliveries', { schedule_id: scheduleId }).then(res => {
      if (!res?.ok || !Array.isArray(res.deliveries)) throw new Error(res?.error || 'Deliveries unavailable')
      const values = res.deliveries.map(parse)
      if (current) { setRows(values); setSelected(id => values.some(r => r.id === id) ? id : values[0]?.id ?? '') }
    }).catch(e => { if (current) setListError(String(e)) }).finally(() => { if (current) setLoading(false) })
    return () => { current = false }
  }, [gateway, scheduleId, refresh])
  useEffect(() => {
    let current = true; setDetail(null); setDetailError(''); setConfirm(null); scroll.current?.scrollTo(0)
    if (gateway && selected) void gateway.rpc<{ ok: boolean; delivery?: unknown; error?: string }>('schedule.delivery.inspect', { schedule_id: scheduleId, delivery_id: selected }).then(res => {
      if (!res?.ok) throw new Error(res?.error || 'Delivery unavailable')
      const val = parse(res.delivery); if (val.id !== selected) throw new Error('Delivery identity changed')
      if (current) setDetail(val)
    }).catch(e => { if (current) setDetailError(String(e)) })
    return () => { current = false }
  }, [gateway, scheduleId, selected, refresh])
  const submit = (decision?: 'sent' | 'retry') => {
    if (!gateway || !detail || pending.current) return
    pending.current = true; setBusy(true); setConfirm(null); setActionError('')
    void gateway.rpc<{ ok: boolean; error?: string }>(decision ? 'schedule.delivery.resolve' : 'schedule.delivery.send', { schedule_id: scheduleId, delivery_id: detail.id, ...(decision ? { decision, attempts: detail.attempts } : {}) })
      .then(res => { if (!res?.ok) throw new Error(res?.error || 'Delivery action failed') })
      .catch(e => { if (alive.current) setActionError(String(e)) })
      .finally(() => { pending.current = false; if (alive.current) { setBusy(false); setRefresh(v => v + 1) } })
  }
  useKeyboard(key => {
    const page = isPageUpKey(key) || isPageDownKey(key)
    if (key.eventType === 'release' || (!page && !isAcceptKey(key) && !['escape', 'up', 'down', 's', 'a', 't', 'r'].includes(key.name))) return
    key.preventDefault(); key.stopPropagation()
    if (key.name === 'escape') { confirm ? setConfirm(null) : onClose(); return }
    if (busy) return
    if (confirm) { if (isAcceptKey(key)) submit(confirm); return }
    if (key.name === 's' && detail?.state === 'pending') submit()
    else if ((key.name === 'a' || key.name === 't') && detail?.state === 'uncertain') setConfirm(key.name === 'a' ? 'sent' : 'retry')
    else if (key.name === 'r') { setActionError(''); setRefresh(v => v + 1) }
    else if (key.name === 'up' || key.name === 'down') setSelected(rows[Math.max(0, Math.min(rows.length - 1, rows.findIndex(r => r.id === selected) + (key.name === 'up' ? -1 : 1)))]?.id ?? '')
    else if (page) scroll.current?.scrollBy(isPageUpKey(key) ? -10 : 10)
  })
  return (
    <Box flexDirection="column" flexGrow={1} minHeight={0}>
      <DialogHeader t={t} title={<>Deliveries · {scheduleId} · {Math.max(0, rows.findIndex(r => r.id === selected) + 1)}/{rows.length}</>} />
      {error ? <Text color={t.color.warn} wrap="wrap">{error}</Text> : null}
      <scrollbox ref={scroll} style={{ flexGrow: 1, minHeight: 0 }} contentOptions={{ flexDirection: 'column' }}>
        {detail ? <><Text wrap="wrap">{detail.platform} → {detail.recipient || '(default destination)'}</Text><Text wrap="wrap">{detail.state} · {detail.attempts} attempts</Text>{detail.error ? <Text color={t.color.warn} wrap="wrap">{detail.error}</Text> : null}<Text wrap="wrap">{detail.content}</Text></>
          : listError || detailError ? null : <Text>{loading ? 'Loading deliveries…' : selected ? 'Loading delivery…' : 'No deliveries for this schedule'}</Text>}
      </scrollbox>
      {confirm ? <Text color={t.color.warn} wrap="wrap">{confirm === 'sent' ? 'Confirm you verified this reached the destination.' : 'Allow retry after checking the destination. A duplicate message is possible.'} Enter confirms · {ESC_BACK_HINT}</Text> : <>
        {detail ? <Text color={t.ds.secondary}>{busy ? 'Working…' : detail.state === 'pending' ? 'S send saved output' : detail.state === 'uncertain' ? 'A mark sent · T allow retry' : 'No delivery action available'}</Text> : null}
        <DialogFooter t={t}><Text color={t.ds.secondary}>↑↓ select · R refresh · {ESC_BACK_HINT}</Text><Text color={t.ds.secondary}>{PAGE_KEY_HINT}</Text></DialogFooter>
      </>}
    </Box>
  )
}
