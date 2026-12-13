// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { TextareaRenderable } from '@opentui/core'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { scheduleDescription, type ScheduleTemplate } from '../lib/scheduleTemplates.js'
import type { Theme } from '../theme.js'
import { FormOverlay, consumeKey, stepIndex, useAliveRef } from './overlayKit.js'
import { Text } from './primitives.js'
export interface ScheduleDraft { max_total_tokens?: number | null; stop_condition?: string | null; target_session_id?: string | null; expires_at?: string | null; max_runs?: number | null; runs_started?: number; max_model_calls?: number | null; deliver?: string; recipient?: string; missed_run_policy?: 'coalesce' | 'skip'; misfire_grace_seconds?: number; timezone?: string; id: string; revision: string; prompt: string; schedule: string; paused: boolean; next_run_at?: string; timeout_seconds?: number | null; max_retries?: number | null; interval_seconds?: number | null }
type TextKey = 'prompt' | 'interval' | 'cron' | 'timezone' | 'at' | 'timeout' | 'retries' | 'grace' | 'deliver' | 'recipient' | 'modelCalls' | 'maxRuns' | 'expiresAt' | 'stopCondition' | 'totalTokens'
const ALL_IDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] as const
const TEXT_KEYS: Partial<Record<number, TextKey>> = { 0: 'prompt', 4: 'timeout', 5: 'retries', 6: 'timezone', 8: 'grace', 9: 'deliver', 10: 'recipient', 11: 'modelCalls', 12: 'maxRuns', 13: 'expiresAt', 15: 'stopCondition', 16: 'totalTokens' }
const intIn = (n: number, lo: number, hi = Infinity) => Number.isSafeInteger(n) && n >= lo && n <= hi
export function ScheduleForm({ t, initial, onClose, onSaved, followup = false, template }: { t: Theme; template?: ScheduleTemplate; followup?: boolean; initial?: ScheduleDraft; onClose: () => void; onSaved: (id: string) => void }) {
  const gateway = useOptionalGateway(), pending = useRef(false), alive = useAliveRef(), input = useRef<TextareaRenderable | null>(null)
  const [field, setField] = useState(0), [error, setError] = useState(''), [busy, setBusy] = useState(false), [preview, setPreview] = useState('Checking next run…')
  const [destinations, setDestinations] = useState<{ name: string; enabled: boolean }[]>([]), [destErr, setDestErr] = useState('')
  const [s, setS] = useState(() => ({
    prompt: initial?.prompt ?? template?.prompt ?? '', timing: (initial?.interval_seconds != null || (!initial && followup && !template)) ? 2 : initial && !initial.schedule ? 1 : 0,
    interval: String(initial?.interval_seconds ?? (followup ? 600 : 3600)), cron: initial?.schedule || template?.schedule || '0 9 * * *', timezone: initial?.timezone ?? 'UTC', at: initial?.next_run_at ?? '', paused: initial?.paused ?? true,
    timeout: String(initial?.timeout_seconds ?? 300), retries: String(initial?.max_retries ?? 3), missedPolicy: (initial?.missed_run_policy ?? 'coalesce') as 'coalesce' | 'skip', grace: String(initial?.misfire_grace_seconds ?? 300),
    deliver: initial?.deliver ?? 'none', recipient: initial?.recipient ?? '', modelCalls: String(initial?.max_model_calls ?? ''), maxRuns: initial?.max_runs == null ? (!initial && followup ? '10' : '') : String(initial.max_runs),
    expiresAt: initial?.expires_at ?? (!initial && followup ? new Date(Date.now() + 86400000).toISOString() : ''), target: initial?.target_session_id || (!initial && followup) ? 'session' : 'independent', stopCondition: initial?.stop_condition ?? '', totalTokens: String(initial?.max_total_tokens ?? ''),
  }))
  const snapshot = JSON.stringify(s), original = useRef(snapshot), once = s.timing === 1, intervalMode = s.timing === 2
  const textKey: TextKey | undefined = field === 2 ? (['cron', 'at', 'interval'] as const)[s.timing] : TEXT_KEYS[field]
  useEffect(() => {
    let cancelled = false; if (field !== 9 || !gateway) return; setDestErr('Loading configured channels…')
    void gateway.rpc<{ ok: boolean; destinations?: { name: string; enabled: boolean }[]; error?: string }>('schedule.options', {}).then(r => { if (cancelled) return; if (!r?.ok || !Array.isArray(r.destinations)) throw new Error(r?.error || 'Could not load delivery channels'); setDestinations(r.destinations); setDestErr('') }).catch(e => { if (!cancelled) setDestErr(String(e)) })
    return () => { cancelled = true }
  }, [field, gateway])
  useEffect(() => {
    let cancelled = false; setPreview('Checking next run…')
    const timer = setTimeout(() => {
      if (!gateway) { setPreview('Next run unavailable: disconnected'); return }
      void gateway.rpc<{ ok: boolean; next_run_at?: string; error?: string }>('schedule.preview', { timezone: s.timezone, ...(intervalMode ? { interval_seconds: Number(s.interval) } : once ? { at: s.at } : { schedule: s.cron }) })
        .then(r => { if (cancelled) return; if (!r?.ok || !r.next_run_at) throw new Error(r?.error || 'Preview unavailable'); setPreview(`Next eligible run (UTC):\n${r.next_run_at}`) }).catch(e => { if (!cancelled) setPreview(`Next run: ${String(e)}`) })
    }, 250)
    return () => { cancelled = true; clearTimeout(timer) }
  }, [gateway, s.timezone, intervalMode, once, s.interval, s.at, s.cron])
  useEffect(() => { if (textKey) input.current?.setText(s[textKey]) }, [field, textKey])
  const save = () => {
    if (!gateway || pending.current) return
    const fail = (i: number, m: string) => { setField(i); setError(m) }
    if (!s.prompt.trim()) return fail(0, 'Enter a prompt.')
    if (!intIn(Number(s.timeout), 1, 3600)) return fail(4, 'Timeout must be 1–3600 whole seconds.')
    if (!intIn(Number(s.retries), 0, 10)) return fail(5, 'Retries must be a whole number from 0 to 10.')
    for (const [i, v, l] of [[11, s.modelCalls, 'Model calls per run'], [12, s.maxRuns, 'Lifetime attempts']] as const) { const cap = v.trim(); if (cap && (!/^\d+$/.test(cap) || Number(cap) < 1 || Number(cap) > 10000)) return fail(i, `${l} must be blank or a whole number from 1 to 10000.`) }
    if (s.totalTokens.trim() && !intIn(Number(s.totalTokens), 1)) return fail(16, 'Lifetime token threshold must be a positive whole number.')
    pending.current = true; setBusy(true); setError('')
    void gateway.rpc<{ ok: boolean; error?: string; job?: { id?: string } }>(initial ? 'schedule.update' : 'schedule.create', {
      ...(initial ? { schedule_id: initial.id, revision: initial.revision } : {}),
      ...(s.totalTokens.trim() || initial?.max_total_tokens != null ? { max_total_tokens: s.totalTokens.trim() ? Number(s.totalTokens) : null } : {}),
      prompt: s.prompt, paused: s.paused, timezone: s.timezone, deliver: s.deliver, recipient: s.recipient, target: s.target,
      ...(s.stopCondition.trim() || initial?.stop_condition ? { stop_condition: s.stopCondition.trim() || null } : {}),
      expires_at: s.expiresAt.trim() || null, max_runs: s.maxRuns.trim() ? Number(s.maxRuns) : null, max_model_calls: s.modelCalls.trim() ? Number(s.modelCalls) : null,
      missed_run_policy: s.missedPolicy, misfire_grace_seconds: Number(s.grace), timeout_seconds: Number(s.timeout), max_retries: Number(s.retries),
      ...(intervalMode ? { interval_seconds: Number(s.interval) } : once ? { at: s.at } : { schedule: s.cron }),
    }).then(r => { if (!r?.ok || typeof r.job?.id !== 'string') throw new Error(r?.error || 'Schedule could not be saved'); if (alive.current) onSaved(r.job.id) }).catch(e => { if (alive.current) setError(String(e)) }).finally(() => { pending.current = false; if (alive.current) setBusy(false) })
  }
  const labels = ['Prompt', 'Timing', intervalMode ? 'Interval seconds' : once ? 'ISO time with timezone' : 'Cron', 'State', 'Timeout seconds', 'One-shot retries', 'Recurring timezone', 'Missed runs', 'Lateness allowance seconds', 'Delivery channel', 'Recipient or room ID', 'Model calls per run', 'Lifetime attempts', 'Expires at', 'Run in', 'Stop condition', 'Lifetime token threshold']
  const values = [s.prompt || '(required)', intervalMode ? 'Interval' : once ? 'One-shot' : 'Recurring', intervalMode ? s.interval : once ? s.at || '(required)' : s.cron, s.paused ? 'Paused' : 'Enabled', s.timeout, s.retries, s.timezone, s.missedPolicy === 'skip' ? 'Skip overdue occurrences' : 'Run once after returning', s.grace, s.deliver, s.recipient || '(none)', s.modelCalls || 'unlimited', s.maxRuns || 'unlimited', s.expiresAt || 'none', s.target === 'session' ? 'This conversation (attempt limit and expiry required)' : 'Independent scheduled session', s.stopCondition || 'none', s.totalTokens || 'unlimited']
  const desc = scheduleDescription(s.cron, s.timezone, intervalMode ? Number(s.interval) : undefined, once ? s.at : undefined)
  return <FormOverlay busy={busy ? 'Saving…' : ''} compactHelp={field === 9 ? <Text color={t.ds.meta} wrap="wrap">↑/↓ {destinations.map(v => v.name).join(' · ') || destErr || 'none'}</Text> : <Text color={t.ds.meta} wrap="wrap">{desc}</Text>} compactPreview={preview.replace(/\s+/g, ' ')} dirty={original.current !== snapshot} editable={textKey !== undefined} error={error}
    editor={textKey ? <textarea focused={!busy} focusedBackgroundColor={t.color.overlayBg} focusedTextColor={t.color.text} key={field} maxHeight={3} minHeight={field === 0 ? 3 : 1} onContentChange={() => { const v = input.current?.plainText ?? ''; setS(c => ({ ...c, [textKey]: v })) }} placeholder={field === 0 ? 'Describe the task to run…' : 'Enter a value…'} ref={input} /> : null}
    fields={labels.map((label, id) => ({ id, label, value: values[id]!, group: id < 4 ? '01  TASK & TIMING' : id < 9 ? '02  EXECUTION' : id < 11 ? '03  DELIVERY' : '04  BUDGET & LIFETIME' }))}
    help={<>{field === 9 ? <Text color={t.ds.secondary} wrap="wrap">↑/↓ choose: {destinations.map(v => `${v.name}${v.enabled ? '' : ' (disabled)'}`).join(' · ') || 'none'}. {destErr}</Text> : null}{field === 16 ? <Text color={t.ds.secondary} wrap="wrap">Blocks new calls at measured usage across all attempts. In-flight calls may overshoot. Unknown historical usage blocks execution.</Text> : null}{field === 15 ? <Text color={t.ds.secondary} wrap="wrap">Session follow-ups only. The model checks this condition and records its evidence before stopping future wakes.</Text> : null}<Text color={t.ds.secondary} wrap="wrap">{field === 0 ? 'Describe what the agent should do each time this job runs.' : field === 2 ? (intervalMode ? 'Seconds between runs.' : once ? 'Use an ISO timestamp with timezone.' : 'Five cron fields: minute hour day month weekday. 0 9 * * * runs daily at 09:00.') : 'Changes take effect when you save.'}</Text></>}
    onClose={onClose} onCycleChoice={(id, d) => setS(c => id === 14 ? { ...c, target: c.target === 'session' ? 'independent' : 'session' } : id === 1 ? { ...c, timing: stepIndex(c.timing, d, 3, true) } : id === 7 ? { ...c, missedPolicy: c.missedPolicy === 'skip' ? 'coalesce' : 'skip' } : id === 3 ? { ...c, paused: !c.paused } : c)}
    onExtraKey={k => {
      if (field === 9 && (k.name === 'up' || k.name === 'down')) { consumeKey(k); const avail = destinations.filter(v => v.enabled); if (!avail.length) return true; const idx = avail.findIndex(v => v.name === s.deliver); const next = avail[((idx < 0 && k.name === 'up' ? 0 : idx) + (k.name === 'up' ? avail.length - 1 : 1)) % avail.length]!; setS(c => ({ ...c, deliver: next.name, ...(next.name === 'none' ? { recipient: '' } : {}) })); input.current?.setText(next.name); return true }
      if (k.ctrl && k.name === 's') { consumeKey(k); save(); return true }; return field === 0 && isAcceptKey(k)
    }}
    onSelect={setField} onSubmit={save} selected={field} submitHint={field === 0 ? 'Ctrl+S save' : 'Enter save'} subtitle="Choose the work, timing and limits. New jobs start paused."
    summary={<><Text color={s.paused ? t.color.warn : t.color.accent} wrap="wrap">{s.paused ? 'Paused · enable when ready' : 'Enabled · runs on schedule'}</Text><Text color={t.color.text} wrap="wrap">{desc}</Text><Text color={t.ds.secondary} wrap="wrap">{preview}</Text><Text color={t.ds.meta} wrap="wrap">Attempts used: {initial?.runs_started ?? 0} · retries and manual runs count</Text><Text color={t.ds.meta} wrap="wrap">Runs never overlap. The owning daemon must be online.</Text></>}
    t={t} title={initial ? 'Edit schedule' : followup ? 'New conversation follow-up' : 'New schedule'} visibleIds={ALL_IDS} />
}
