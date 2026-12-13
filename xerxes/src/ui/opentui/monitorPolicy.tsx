// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { TextareaRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import type { MonitorView } from '../lib/monitors.js'
import type { Theme } from '../theme.js'
import { FormOverlay, useAliveRef } from './overlayKit.js'
import { Text } from './primitives.js'
const LABELS = ['Lifetime attempts', 'Timeout seconds', 'Lifetime token threshold'] as const
const IDS = [0, 1, 2] as const
const intIn = (n: number, lo: number, hi = Infinity) => Number.isSafeInteger(n) && n >= lo && n <= hi
export function MonitorPolicy({ t, monitor, onClose, onSaved }: { t: Theme; monitor: MonitorView; onClose: () => void; onSaved: () => void }) {
  const gateway = useOptionalGateway(), policy = monitor.policy!, pending = useRef(false), alive = useAliveRef(), input = useRef<TextareaRenderable | null>(null)
  const [values, setValues] = useState([String(policy.maxReactions), String(policy.maxDurationMs / 1000), policy.maxTotalTokens == null ? '' : String(policy.maxTotalTokens)])
  const [field, setField] = useState(0), [error, setError] = useState(''), [busy, setBusy] = useState(false), original = useRef(values)
  useEffect(() => { input.current?.setText(values[field]!) }, [field])
  const save = () => {
    if (!gateway || pending.current) return
    const [a, s, tok] = [Number(values[0]), Number(values[1]), values[2]!.trim() ? Number(values[2]) : null], fail = (i: number, m: string) => { setField(i); setError(m) }
    if (!intIn(a, 1, 10)) return fail(0, 'Lifetime attempts must be a whole number from 1 to 10.')
    if (!intIn(s, 1, 86400)) return fail(1, 'Timeout must be 1–86400 whole seconds.')
    if (tok !== null && !intIn(tok, 1)) return fail(2, 'Lifetime token threshold must be blank or a positive whole number.')
    pending.current = true; setBusy(true); setError('')
    void gateway.rpc<{ ok: boolean; error?: string }>('monitor.update', { monitor_id: monitor.id, revision: policy.revision, max_reactions: a, reaction_timeout_seconds: s, max_total_tokens: tok })
      .then(r => { if (!r?.ok) throw new Error(r?.error || 'Could not update policy'); if (alive.current) onSaved() })
      .catch(e => { if (alive.current) setError(String(e)) }).finally(() => { pending.current = false; if (alive.current) setBusy(false) })
  }
  return <FormOverlay busy={busy ? 'Saving…' : ''} dirty={values.some((v, i) => v !== original.current[i])} editable error={error} editor={<textarea focused={!busy} key={field} maxHeight={2} minHeight={1} onContentChange={() => { const v = input.current?.plainText ?? ''; setValues(p => p.map((x, i) => i === field ? v : x)) }} ref={input} />} fields={LABELS.map((label, id) => ({ id, label, value: values[id] || 'unlimited', group: 'REACTION POLICY' }))} help={<Text wrap="wrap">Usage history is retained. Saving may start pending reactions. In-flight calls may overshoot token thresholds.</Text>} onClose={onClose} onSelect={setField} onSubmit={save} selected={field} submitHint="Enter save" subtitle="Adjust reaction limits for this monitor." t={t} title={`Reaction policy · ${monitor.match}`} visibleIds={IDS} />
}
