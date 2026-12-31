// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useState, type ReactElement } from 'react'
import { desktopCall, desktopError, type RpcRecord } from './desktopRpc.js'
import { SettingsRow, SettingsSection, useDesktopRequest } from './panelPrimitives.js'
import type { Snapshot } from './store.js'

export const SAMPLING_FIELDS = [
  { key: 'temperature', label: 'Temperature', note: 'Higher is more varied, lower is more predictable and faster with MTP. 0 to 2.', max: 2 },
  { key: 'top_p', label: 'Top P', note: 'Picks from the likeliest words that add up to this share. 0 to 1; 1 is off.', max: 1 },
  { key: 'top_k', label: 'Top K', note: 'Picks from this many of the likeliest words. 0 is off.', max: 100_000 },
  { key: 'min_p', label: 'Min P', note: 'Drops words far less likely than the best one. 0 to 1; 0 is off.', max: 1 },
] as const
export type SamplingKey = typeof SAMPLING_FIELDS[number]['key']
type Values = Readonly<Partial<Record<SamplingKey, number>>>
export type SamplingDraft = Readonly<Record<SamplingKey, string>>
export interface SamplingState { readonly values: Values; readonly defaults: Values; readonly profile: string }

const valuesOf = (value: unknown): Values => {
  if (!value || typeof value !== 'object') return {}
  const rec = value as RpcRecord
  return Object.fromEntries(SAMPLING_FIELDS.flatMap(({ key }) => { const v = rec[key]; return typeof v === 'number' && Number.isFinite(v) ? [[key, v]] : [] }))
}
/** An older runtime sends no defaults; its fields then read "Provider default". */
export const samplingStateOf = (reply: RpcRecord): SamplingState =>
  ({ values: valuesOf(reply.sampling), defaults: valuesOf(reply.defaults), profile: typeof reply.profile === 'string' ? reply.profile : '' })
export const samplingDraftOf = ({ values, defaults }: SamplingState): SamplingDraft =>
  Object.fromEntries(SAMPLING_FIELDS.map(({ key }) => [key, String(values[key] ?? defaults[key] ?? '')])) as Record<SamplingKey, string>

/** A text field, not a number one: that shows 0,95 beside 0.6 in some regions, and reads a typing mistake as empty. */
const typed = (value: string): string => value.trim().replace(',', '.')

/** One command per changed field. Empty, or the default itself, clears the saved value so later defaults still apply. */
export function samplingCommands(draft: SamplingDraft, state: SamplingState): string[] {
  const before = samplingDraftOf(state)
  return SAMPLING_FIELDS.flatMap(({ key }) => {
    const text = typed(draft[key]), value = Number(text)
    if (text === before[key] || (text && before[key] && value === Number(before[key]))) return []
    return [`/sampling ${key} ${!text || value === state.defaults[key] ? 'default' : String(value)}`]
  })
}
export function samplingProblem(draft: SamplingDraft): { key: SamplingKey; message: string } | undefined {
  for (const { key, label, max } of SAMPLING_FIELDS) {
    const text = typed(draft[key]), value = Number(text)
    if (text && (!Number.isFinite(value) || value < 0 || value > max || (key === 'top_k' && !Number.isInteger(value)))) {
      return { key, message: `${label} must be ${key === 'top_k' ? 'a whole number' : 'a number'} from 0 to ${max.toLocaleString('en-US')}.` }
    }
  }
  return undefined
}

const defaultText = (key: SamplingKey, value: number | undefined): string =>
  value === undefined ? 'Provider default' : `Default ${key === 'min_p' && value === 0 ? 'off' : value}`

export function SamplingFields({ state, draft, disabled, problem, onChange }: {
  state: SamplingState; draft: SamplingDraft; disabled: boolean; problem?: SamplingKey | undefined; onChange: (key: SamplingKey, value: string) => void
}): ReactElement {
  const id = useId()
  return <div className="rowlist settings-group">{SAMPLING_FIELDS.map(({ key, label, note }) =>
    <SettingsRow key={key} className="settings-row-control" title={<label htmlFor={`${id}-${key}`}>{label}</label>}
      subtitle={<span id={`${id}-${key}-note`}>{note} {defaultText(key, state.defaults[key])}.</span>}
      control={<input id={`${id}-${key}`} className="input sampling-input" inputMode="decimal" autoComplete="off" value={draft[key]}
        placeholder={state.defaults[key] === undefined ? 'Default' : String(state.defaults[key])} disabled={disabled}
        aria-describedby={`${id}-${key}-note`} aria-invalid={problem === key || undefined} onChange={e => onChange(key, e.target.value)} />} />)}</div>
}

export function SamplingSetting({ snap }: { snap: Snapshot }): ReactElement | null {
  const online = snap.connection === 'online', external = Boolean(snap.acpBinding?.connected && snap.acpBinding.transport !== 'native')
  const [state, setState] = useState<SamplingState | null>(null), [draft, setDraft] = useState<SamplingDraft | null>(null), [note, setNote] = useState('')
  const request = useDesktopRequest(snap.sessionKey), active = snap.providers.find(p => p.active)?.name
  const show = (reply: RpcRecord) => { const next = samplingStateOf(reply); setState(next); setDraft(samplingDraftOf(next)) }

  useEffect(() => {
    if (!online || external) return
    let live = true
    setNote('')
    void desktopCall(window.xerxes, snap.sessionKey, 'slash', { command: '/sampling', quiet: true })
      .then(reply => { if (live) show(reply) }).catch(err => { if (live) request.setError(desktopError(err)) })
    return () => { live = false }
  }, [snap.sessionKey, snap.model, active, online, external])

  if (external) return null
  const problem = draft ? samplingProblem(draft) : undefined, changes = draft && state ? samplingCommands(draft, state) : []
  const custom = state ? SAMPLING_FIELDS.filter(({ key }) => state.values[key] !== undefined && state.values[key] !== state.defaults[key]) : []
  const run = (commands: readonly string[], done: string) => void request.run(async () => {
    setNote('')
    try { for (const command of commands) await request.call('slash', { command, quiet: true }) }
    finally {
      // Also after a failure: an earlier field may already be saved.
      const reply = await request.call('slash', { command: '/sampling', quiet: true })
      if (request.alive.current) show(reply)
    }
    if (request.alive.current) setNote(done)
  })
  return <SettingsSection title="Sampling" description={<>How the model picks its words{state?.profile ? <>, for the <strong>{state.profile}</strong> profile</> : null}. Changes start with the next message. Models on your own machine or network use the defaults shown; a hosted service keeps its own unless you set a value, and may refuse one it does not support.</>}>
    {state && draft && <form noValidate onSubmit={e => { e.preventDefault(); if (!problem && changes.length) run(changes, 'Saved. Used from the next message.') }}>
      <SamplingFields state={state} draft={draft} disabled={!online || request.busy} problem={problem?.key} onChange={(key, value) => { setNote(''); setDraft({ ...draft, [key]: value }) }} />
      <div className="settings-actions">
        <button type="submit" className="btn btn--primary" disabled={!online || request.busy || !!problem || !changes.length}>{request.busy ? 'Saving…' : 'Save'}</button>
        <button type="button" className="btn" disabled={!online || request.busy || !custom.length} onClick={() => run(custom.map(({ key }) => `/sampling ${key} default`), 'Defaults restored.')}>Restore defaults</button>
      </div>
    </form>}
    {!state && !request.error && <p className="row__s" role="status">{online ? 'Loading…' : 'Connect to the runtime to change sampling.'}</p>}
    {(problem || request.error) && <p className="studio-error" role="alert">{problem?.message ?? request.error}</p>}
    {note && !problem && !request.error && <p className="row__s" role="status">{note}</p>}
  </SettingsSection>
}
