// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import type { ScrollBoxRenderable } from '@opentui/core'
import { useKeyboard, useTerminalDimensions } from '@opentui/react'
import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'
import { useOptionalGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { $uiState } from '../app/uiStore.js'
import { isAcceptKey } from '../lib/keyHints.js'
import { isPageDownKey, isPageUpKey, PAGE_KEY_HINT } from '../lib/pageKeys.js'
import { scheduleDescription, type ScheduleTemplate } from '../lib/scheduleTemplates.js'
import { parseScheduleTokens, scheduleTokensLabel } from '../lib/scheduleTokens.js'
import type { Theme } from '../theme.js'
import { DeliveryPanel } from './deliveryPanel.js'
import { DialogEmpty, DialogSection, FullScreenCanvasShell, type KeyboardHint } from './dialogChrome.js'
import { consumeKey, SplitPane, StatusMessage, stepIndex, useAliveRef } from './overlayKit.js'
import { overlayPanelSize } from './overlayLayout.js'
import { Box, Text } from './primitives.js'
import { RunOverlay } from './runOverlay.js'
import { ScheduleForm, type ScheduleDraft } from './scheduleForm.js'
import { ScheduleTemplatePicker } from './scheduleTemplatePicker.js'
import { isPlainLetter } from './settingsFormLayout.js'

type Job = { stop_condition?: string | null; target_session_id?: string | null; expires_at?: string | null; max_runs?: number | null; runs_started?: number; max_model_calls?: number | null; deliver?: string; recipient?: string; missed_run_policy?: 'coalesce' | 'skip'; misfire_grace_seconds?: number; timezone?: string; id: string; revision?: string; interval_seconds?: number | null; timeout_seconds?: number | null; max_retries?: number | null; prompt: string; schedule: string; paused: boolean; execution_state: string; next_run_at?: string; last_run_at?: string; metadata?: Record<string, unknown>; token_budget?: unknown }
type View = null | { kind: 'templates' } | { kind: 'delivery'; id: string } | { kind: 'history'; id: string } | { kind: 'edit'; draft?: ScheduleDraft; template?: ScheduleTemplate }
const parseJobs = (v: unknown): Job[] => {
  if (!Array.isArray(v)) throw new Error('Invalid schedule list')
  return v.map(r => { if (!r || typeof r !== 'object' || typeof r.id !== 'string' || typeof r.prompt !== 'string' || typeof r.schedule !== 'string' || typeof r.paused !== 'boolean' || !['idle', 'running', 'cancelling'].includes(r.execution_state)) throw new Error('Invalid schedule record'); parseScheduleTokens(r.token_budget); return r as Job })
}
export function scheduleUsageLabel(value: unknown): string {
  const u = value && typeof value === 'object' ? value as Record<string, unknown> : null
  return u && [u.input_tokens, u.output_tokens].every(n => typeof n === 'number' && Number.isSafeInteger(n) && n >= 0) ? `Last attempt tokens: ${u.input_tokens} input · ${u.output_tokens} output${u.complete === true ? '' : ' · partial; some usage unavailable'}` : 'Last attempt tokens: unavailable'
}
export function ScheduleOverlay({ t, followupsOnly = false }: { t: Theme; followupsOnly?: boolean }) {
  const gateway = useOptionalGateway(), sid = useStore($uiState).sid, terminal = useTerminalDimensions()
  const [view, setView] = useState<View>(null), [jobs, setJobs] = useState<Job[]>([]), [selected, setSelected] = useState(''), [error, setError] = useState(''), [refresh, setRefresh] = useState(0)
  const [confirm, setConfirm] = useState<{ id: string; action: 'resume' | 'cancel' | 'run' } | null>(null)
  const size = overlayPanelSize(terminal, { maxWidth: view?.kind === 'edit' ? 132 : 124, maxHeight: 40, minWidth: 32, ...(view?.kind === 'edit' ? { desiredHeight: 38 } : {}) })
  const alive = useAliveRef(), pending = useRef(new Set<string>()), resumeCheck = useRef<symbol | null>(null), scroll = useRef<ScrollBoxRenderable | null>(null)
  const scopeParams = followupsOnly ? { scope: 'session', ...(sid ? { owner_session_id: sid } : {}) } : {}
  useEffect(() => () => { resumeCheck.current = null }, [selected, gateway, sid, followupsOnly, view])
  useEffect(() => { setJobs([]); setSelected(''); setError('') }, [sid, followupsOnly])
  const fetchJobs = async () => { if (!gateway) throw new Error('Connect to a daemon to manage schedules.'); const res = await gateway.rpc<{ ok: boolean; jobs?: unknown; error?: string }>('schedule.list', scopeParams); if (!res?.ok) throw new Error(res?.error || 'Schedules unavailable'); return parseJobs(res.jobs) }
  useEffect(() => {
    let cur = true, timer: ReturnType<typeof setTimeout> | undefined
    const load = async () => { try { const rows = await fetchJobs(); if (cur) { setError(''); setJobs(rows); setSelected(id => (rows.some(r => r.id === id) ? id : rows[0]?.id ?? '')) } } catch (e) { if (cur) setError(String(e)) } finally { if (cur) timer = setTimeout(() => { void load() }, 2000) } }
    void load(); return () => { cur = false; if (timer) clearTimeout(timer) }
  }, [gateway, refresh, followupsOnly, sid])
  const job = jobs.find(r => r.id === selected)
  const action = (name: 'pause' | 'resume' | 'run' | 'cancel') => {
    const key = job ? `${job.id}:${name}` : ''; if (!gateway || !job || pending.current.has(key)) return
    pending.current.add(key); void gateway.rpc<{ ok: boolean; error?: string }>(`schedule.${name}`, { schedule_id: job.id, ...scopeParams }).then(res => { if (!res?.ok) throw new Error(res?.error || 'Schedule action failed'); if (alive.current) setRefresh(v => v + 1) }).catch(e => { if (alive.current) setError(String(e)) }).finally(() => { pending.current.delete(key) })
  }
  const checkResume = async (id: string) => {
    if (resumeCheck.current || pending.current.has(`${id}:resume`)) return
    const ticket = Symbol(); resumeCheck.current = ticket
    try {
      const fresh = (await fetchJobs()).find(r => r.id === id)
      if (resumeCheck.current !== ticket) return
      if (!fresh?.paused) setRefresh(v => v + 1); else if (fresh.metadata?.execution_recovery_required === true) setConfirm({ id, action: 'resume' }); else action('resume')
    } catch (e) { if (resumeCheck.current === ticket) setError(String(e)) } finally { if (resumeCheck.current === ticket) resumeCheck.current = null }
  }
  useKeyboard(key => {
    if (key.eventType === 'release' || view) return
    if (confirm) { consumeKey(key); if (isPlainLetter(key, 'y') || isAcceptKey(key)) { if (confirm.id === job?.id) action(confirm.action); setConfirm(null) } else if (key.name === 'n' || key.name === 'escape') setConfirm(null); return }
    if (isPageUpKey(key) || isPageDownKey(key)) { consumeKey(key); scroll.current?.scrollBy((isPageUpKey(key) ? -1 : 1) * Math.max(1, size.height - 10)); return }
    const n = key.name; if (!['b', 'd', 'h', 'n', 'e', 'escape', 'up', 'down', 'p', 'r', 'x', 'g'].includes(n)) return
    consumeKey(key); if (n !== 'p') resumeCheck.current = null
    if (n === 'escape') patchOverlayState({ schedules: false, loops: false })
    else if (n === 'd' && job) setView({ kind: 'delivery', id: job.id })
    else if (n === 'h' && job) setView({ kind: 'history', id: job.id })
    else if (n === 'b') setView({ kind: 'templates' })
    else if (n === 'n') setView({ kind: 'edit' })
    else if (n === 'e' && job?.revision) setView({ kind: 'edit', draft: { ...job, revision: job.revision } })
    else if (isPlainLetter(key, 'p') && job) { if (job.paused) void checkResume(job.id); else action('pause') }
    else if (n === 'x' && job && (job.execution_state === 'running' || pending.current.has(`${job.id}:run`))) setConfirm({ id: job.id, action: 'cancel' })
    else if (n === 'g' && job) setConfirm({ id: job.id, action: 'run' })
    else if (n === 'r') { setError(''); setRefresh(v => v + 1) }
    else if (n === 'up' || n === 'down') { setSelected(jobs[stepIndex(jobs.findIndex(r => r.id === selected), n === 'up' ? -1 : 1, jobs.length)]?.id ?? ''); scroll.current?.scrollTo(0) }
  })
  if (view?.kind === 'history') return <RunOverlay onClose={() => setView(null)} scheduleId={view.id} t={t} />
  if (view) return <FullScreenCanvasShell t={t}>{view.kind === 'templates' ? <ScheduleTemplatePicker onClose={() => setView(null)} onSelect={template => setView({ kind: 'edit', template })} t={t} /> : view.kind === 'delivery' ? <DeliveryPanel onClose={() => { setView(null); setRefresh(v => v + 1) }} scheduleId={view.id} t={t} /> : <ScheduleForm followup={followupsOnly} {...(view.draft ? { initial: view.draft } : {})} onClose={() => setView(null)} onSaved={id => { setView(null); setSelected(id); setRefresh(v => v + 1) }} t={t} {...(view.template ? { template: view.template } : {})} />}</FullScreenCanvasShell>
  const wide = size.width >= 100, count = wide ? Math.max(1, size.height - 14) : 3, start = Math.max(0, jobs.findIndex(r => r.id === selected) - count + 1), m = job?.metadata
  const hints: KeyboardHint[] = jobs.length ? [{ key: 'P', label: 'pause/resume' }, { key: 'G', label: 'run' }, { key: 'X', label: 'cancel' }, { key: 'N', label: 'new' }, { key: 'E', label: 'edit' }, { key: 'H', label: 'history' }, { key: 'D', label: size.width >= 65 ? 'deliveries' : 'delivery' }, { key: '↑/↓', label: 'select' }, { key: PAGE_KEY_HINT.replace(' page', ''), label: 'page' }, { key: 'Esc', label: 'close' }] : [{ key: 'N', label: 'new' }, { key: 'R', label: 'refresh' }, { key: 'Esc', label: 'close' }]
  return (
    <FullScreenCanvasShell {...(confirm ? { footer: <Text color={t.color.warn} wrap="wrap">{`${confirm.action === 'resume' ? 'A one-shot may execute again. Resume' : confirm.action === 'run' ? 'Run now:' : 'Cancel active run:'} ${confirm.id}? Y/Enter confirm · N/Esc back`}</Text> } : { keyboardHints: hints })} subtitle="Set a rhythm for your work. Review results when you return." t={t} title={followupsOnly ? 'Follow-ups · this conversation' : 'Schedules · current workspace'} {...(jobs.length ? { titleMeta: `${jobs.length} scheduled` } : {})}>
      <Box onMouseDown={() => setView({ kind: 'templates' })}><Text color={t.color.accent}>B  Browse templates · briefings, reviews and test reports</Text></Box>
      <StatusMessage t={t} text={error} tone="warn" />
      {!jobs.length ? <DialogEmpty action="+ N  Create schedule" description="Schedule a task and return to its results." onAction={() => setView({ kind: 'edit' })} symbol="◷" t={t} title={followupsOnly ? 'No conversation follow-ups.' : 'No workspace schedules.'} /> : (
        <SplitPane left={jobs.slice(start, start + count).map(r => <Box flexShrink={0} key={r.id} onMouseDown={() => setSelected(r.id)}><Text bold={r.id === selected} color={r.id === selected ? t.ds.strong : t.color.text} wrap="truncate-end">{r.id === selected ? '> ' : '  '}{r.paused ? 'Ⅱ ' : '● '}{r.prompt}</Text></Box>)} leftHeight="auto" leftWidth="35%" right={<scrollbox contentOptions={{ flexDirection: 'column' }} ref={scroll} style={{ flexGrow: 1, minHeight: 0 }}>{job ? <Box flexDirection="column" flexShrink={0}>
          {typeof m?.last_error === 'string' ? <Text color={t.color.warn} wrap="wrap">{m.last_error}</Text> : null}
          {m?.execution_recovery_required === true ? <Text color={t.color.warn} wrap="wrap">Review run output before resuming. Resume acknowledges possible prior effects; a one-shot may execute again.</Text> : null}
          {m?.delivery_state === 'failed' ? <><Text color={t.color.warn} wrap="wrap">Output delivery failed: {String(m.delivery_error ?? 'Unknown delivery error')}</Text>{typeof m.delivery_archive === 'string' ? <Text color={t.ds.secondary} wrap="wrap">Archived: {m.delivery_archive}</Text> : null}</> : null}
          <DialogSection t={t}>TASK</DialogSection><Text bold wrap="wrap">{job.prompt}</Text><Text wrap="wrap">{job.paused ? 'Paused' : 'Enabled'} · {job.execution_state}</Text>
          <DialogSection t={t}>TIMING</DialogSection><Text wrap="wrap">{`Schedule: ${job.interval_seconds != null ? scheduleDescription('', '', job.interval_seconds) : job.schedule ? scheduleDescription(job.schedule, job.timezone ?? 'UTC') : 'One-shot'}\nNext: ${job.next_run_at || 'Not scheduled'}\nMissed runs: ${job.missed_run_policy ?? 'coalesce'} · Allowance: ${job.misfire_grace_seconds ?? 300}s · Overlap: forbidden`}</Text>{m?.last_missed_run ? <Text color={t.color.warn} wrap="wrap">An overdue occurrence was skipped. Review timing before resuming a one-shot.</Text> : null}
          <DialogSection t={t}>DELIVERY</DialogSection><Text wrap="wrap">{[`Delivery: ${job.deliver && job.deliver !== 'none' && job.deliver !== 'workspace' ? `${job.deliver} → ${job.recipient || 'recipient missing'}` : 'Archive only'}`, `Target: ${job.target_session_id ? 'Conversation ' + job.target_session_id : 'Independent'}`, ...(job.stop_condition ? [`Stop when: ${job.stop_condition}`] : [])].join('\n')}</Text>{m?.followup_completion ? <Text color={t.color.ok} wrap="wrap">Condition reported met by model. Future wakes stopped; explicit resume rearms.</Text> : null}{Array.isArray(m?.followup_completions) ? m.followup_completions.slice(-3).map((item, i) => { const v = item && typeof item === 'object' ? item as Record<string, unknown> : {}; return typeof v.evidence === 'string' ? <Text key={i} wrap="wrap">Model report ({String(v.at ?? '')}): {v.evidence}</Text> : null }) : null}
          <DialogSection t={t}>LIMITS & USAGE</DialogSection><Text wrap="wrap">{`Expiry: ${job.expires_at ?? 'none'} (new attempts only)\nLifetime attempts: ${job.runs_started ?? 0} / ${job.max_runs ?? 'unlimited'}\nModel calls per run: ${job.max_model_calls ?? 'unlimited'}\n${scheduleUsageLabel(m?.token_usage)}\n${scheduleTokensLabel(parseScheduleTokens(job.token_budget))}\nToken threshold blocks new calls; in-flight calls may overshoot.`}</Text>
          <DialogSection t={t}>LAST RUN</DialogSection><Text wrap="wrap">{`Last: ${job.last_run_at || 'Never'}\nTimeout: ${job.timeout_seconds == null ? 'daemon default' : `${job.timeout_seconds}s`} · One-shot retries: ${job.max_retries ?? 'daemon default'}`}</Text><Text color={t.ds.secondary} wrap="wrap">Pause stops future runs. Cancel requests cleanup of the active run.</Text>
        </Box> : <Text color={t.ds.secondary} wrap="wrap">Press N to create a job. Jobs run while the owning daemon is online.</Text>}</scrollbox>} t={t} wide={wide} />
      )}
    </FullScreenCanvasShell>
  )
}
