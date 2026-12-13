// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { TextareaRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { createMonitor, listMonitorWebhooks } from '../lib/monitors.js'
import { listTerminals, type TerminalSummary } from '../lib/terminals.js'
import type { Theme } from '../theme.js'
import { FormOverlay, cycleList, stepIndex, useAliveRef } from './overlayKit.js'
import { Text } from './primitives.js'
const KINDS = ['terminal', 'file', 'websocket', 'webhook'] as const
const VISIBLE = { terminal: [0, 1, 2, 3, 4, 5, 6, 7, 8], file: [0, 9, 3, 4, 5, 6, 8], websocket: [0, 10, 2, 3, 4, 5, 6, 8], webhook: [0, 11, 2, 3, 4, 5, 6, 8] } as const
const LABELS = ['Source', 'Terminal', 'Match', 'Duration seconds', 'Automatic reactions', 'Max reactions', 'Reaction timeout seconds', 'Trigger', 'Lifetime token threshold', 'File path', 'Websocket URL', 'Webhook name'] as const
const SOURCE_LABELS = { terminal: 'Terminal output', file: 'File changes', websocket: 'Websocket server push', webhook: 'Configured webhook' } as const
const HELP = {
  file: 'File watches report metadata changes only; rapid changes may coalesce. Contents are never read.',
  websocket: 'Websocket watches receive text-only server push. Duplicates are suppressed; reconnects may create observation gaps. URL credentials and query strings are unsupported.',
  webhook: 'Webhook watches use a configured host source. Payloads are text-only; delivery gaps may occur during reconnects.',
  terminal: 'Reactions share the session model. Token thresholds block new calls; in-flight calls may overshoot. Unknown usage blocks further reactions.',
} as const
const intIn = (n: number, lo: number, hi = Infinity) => Number.isSafeInteger(n) && n >= lo && n <= hi
export function MonitorCreate({ t, onClose, onCreated }: { t: Theme; onClose: () => void; onCreated: (id: string) => void }) {
  const gateway = useOptionalGateway(), alive = useAliveRef(), input = useRef<TextareaRenderable | null>(null)
  const [terminals, setTerminals] = useState<TerminalSummary[]>([]), [termIdx, setTermIdx] = useState(0), [field, setField] = useState(0)
  const [values, setValues] = useState(['terminal', '', '', '3600', '', '3', '', '', '', '', '', ''])
  const [sourceKind, setSourceKind] = useState<(typeof KINDS)[number]>('terminal'), [webhooks, setWebhooks] = useState<string[]>([]), [hookIdx, setHookIdx] = useState(0)
  const [completion, setCompletion] = useState(false), [react, setReact] = useState(false), [error, setError] = useState(''), [busy, setBusy] = useState(false)
  const snapshot = JSON.stringify([values.slice(0, 11), sourceKind, termIdx, hookIdx, completion, react]), original = useRef(snapshot)
  const editable = [2, 3, 5, 6, 8, 9, 10].includes(field), visibleFields = VISIBLE[sourceKind]
  useEffect(() => { if (gateway) void listTerminals(gateway.rpc).then(r => { if (alive.current) setTerminals(r) }).catch(e => { if (alive.current) setError(String(e)) }) }, [gateway])
  useEffect(() => {
    if (sourceKind !== 'webhook' || !gateway) return
    let cur = true; setWebhooks([]); setHookIdx(0)
    void listMonitorWebhooks(gateway.rpc).then(names => { if (!cur) return; setWebhooks(names); setValues(p => p.map((v, i) => i === 11 ? names[0] ?? '' : v)) }).catch(e => { if (cur) setError(String(e)) })
    return () => { cur = false }
  }, [gateway, sourceKind])
  useEffect(() => { if (editable) input.current?.setText(values[field] ?? '') }, [field, editable])
  const submit = () => {
    if (!gateway || busy) return
    const src = terminals[termIdx], fail = (i: number, m: string) => { setField(i); setError(m) }
    if (sourceKind === 'terminal' && !src) return fail(1, 'Start a terminal command first.')
    if (sourceKind === 'file' && !values[9]?.trim()) return fail(9, 'Enter a file path.')
    if (sourceKind === 'websocket' && !values[10]?.trim()) return fail(10, 'Enter a websocket URL.')
    if (sourceKind === 'webhook' && !webhooks[hookIdx]) return fail(11, 'No configured webhook sources are available.')
    if (sourceKind !== 'file' && !(sourceKind === 'terminal' && completion) && !values[2]?.trim()) return fail(2, 'Enter a literal match.')
    const duration = Number(values[3]), attempts = Number(values[5]), timeout = values[6]?.trim() ? Number(values[6]) : undefined, tokens = values[8]?.trim() ? Number(values[8]) : undefined
    if (!intIn(duration, 1, 86400)) return fail(3, 'Duration must be 1–86400 whole seconds.')
    if (!intIn(attempts, 1, 10)) return fail(5, 'Max reactions must be a whole number from 1 to 10.')
    if (timeout !== undefined && !intIn(timeout, 1, 86400)) return fail(6, 'Reaction timeout must be blank or 1–86400 whole seconds.')
    if (tokens !== undefined && (!react || !intIn(tokens, 1))) return fail(8, 'Token threshold requires automatic reactions and a positive whole number.')
    setBusy(true); setError('')
    const target = sourceKind === 'file' ? { source_kind: 'file' as const, file_path: values[9]!.trim(), trigger: 'change' as const } : sourceKind === 'websocket' ? { source_kind: 'websocket' as const, websocket_url: values[10]!.trim(), trigger: 'output' as const, match: values[2]!.trim() } : sourceKind === 'webhook' ? { source_kind: 'webhook' as const, webhook_name: webhooks[hookIdx]!, trigger: 'output' as const, match: values[2]!.trim() } : { terminal_id: src!.id, trigger: completion ? 'completion' as const : 'output' as const, match: values[2]!.trim() }
    void createMonitor(gateway.rpc, { ...target, duration_seconds: duration, react, max_reactions: attempts, ...(timeout === undefined ? {} : { reaction_timeout_seconds: timeout }), ...(tokens === undefined ? {} : { max_total_tokens: tokens }) }).then(w => { if (alive.current) onCreated(w.id) }).catch(e => { if (alive.current) setError(String(e)) }).finally(() => { if (alive.current) setBusy(false) })
  }
  const shown = [SOURCE_LABELS[sourceKind], terminals[termIdx]?.label ?? 'No terminals', sourceKind === 'terminal' && completion ? '(unused for completion)' : values[2] || '(required)', values[3]!, react ? 'Enabled' : 'Notifications only', values[5]!, values[6] || 'until the watch ends', sourceKind === 'terminal' && completion ? 'Command completion' : sourceKind === 'file' ? 'Metadata changes' : 'Output match', values[8] || 'unlimited', values[9] || '(required)', values[10] || '(required)', webhooks[hookIdx] || (sourceKind === 'webhook' ? '(no configured webhooks)' : '(required)')]
  return <FormOverlay busy={busy ? 'Creating…' : ''} dirty={snapshot !== original.current} editable={editable} error={error} editor={editable ? <textarea focused={!busy} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} key={field} maxHeight={2} minHeight={1} onContentChange={() => { const text = input.current?.plainText ?? ''; setValues(p => p.map((v, i) => i === field ? text : v)) }} ref={input} /> : null} fields={visibleFields.map(id => ({ id, label: LABELS[id]!, value: shown[id]!, group: [0, 1, 2, 9, 10, 11].includes(id) ? 'SOURCE & MATCH' : 'REACTIONS & LIMITS' }))} help={<Text color={t.ds.secondary} wrap="wrap">{HELP[sourceKind]}</Text>} onClose={onClose} onCycleChoice={(id, d) => { if (id === 7) setCompletion(v => !v); else if (id === 4) setReact(v => !v); else if (id === 1) setTermIdx(v => stepIndex(v, d, terminals.length, true)); else if (id === 11) setHookIdx(v => stepIndex(v, d, webhooks.length, true)); else if (id === 0) setSourceKind(v => cycleList(KINDS, v, d)!) }} onSelect={setField} onSubmit={submit} selected={field} submitHint="Enter create" subtitle="Choose a source, then decide when and how to react." t={t} title="New monitor" visibleIds={visibleFields} />
}
