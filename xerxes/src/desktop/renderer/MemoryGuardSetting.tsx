// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useId, useRef, useState, type ReactElement } from 'react'
import { desktopCall, desktopError, type RpcRecord } from './desktopRpc.js'
import { SettingsRow } from './panelPrimitives.js'
import type { Snapshot } from './store.js'

interface GuardState { readonly supported: boolean; readonly limitMb: number | null; readonly effectiveMb: number; readonly defaultMb: number; readonly totalMb: number; readonly environmentOverride: boolean }
const gb = (mb: number) => Math.round((mb / 1024) * 10) / 10

export function guardStateOf(result: RpcRecord): GuardState {
  const num = (v: unknown) => typeof v === 'number' && Number.isFinite(v) ? v : 0
  return { supported: result.supported === true, limitMb: typeof result.limit_mb === 'number' ? result.limit_mb : null, effectiveMb: num(result.effective_mb), defaultMb: num(result.default_mb), totalMb: num(result.total_mb), environmentOverride: result.environment_override === true }
}

export function isMemoryGuardDraftUnchanged(draft: string, effectiveMb: number): boolean {
  const trimmed = draft.trim(), value = Number(trimmed)
  return Boolean(trimmed) && Number.isFinite(value) && (Math.abs(value - gb(effectiveMb)) < 1e-6 || Math.abs(value * 1024 - effectiveMb) < 1e-6 || Math.round(value * 1024) === effectiveMb)
}

export function MemoryGuardSetting({ snap }: { snap: Snapshot }): ReactElement | null {
  const [state, setState] = useState<GuardState | null>(null), [draft, setDraft] = useState(''), [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<{ kind: 'error' | 'saved'; text: string } | null>(null)
  const fieldId = useId(), msgId = `${fieldId}-msg`, inFlight = useRef(false), online = snap.connection === 'online'
  const sync = (next: GuardState) => { setState(next); setDraft(String(gb(next.effectiveMb || next.defaultMb))) }

  useEffect(() => {
    if (!online) return
    let live = true
    void desktopCall(window.xerxes, snap.sessionKey, 'memory_guard.get').then(r => { if (live) sync(guardStateOf(r)) }).catch(() => {})
    return () => { live = false }
  }, [snap.sessionKey, online])

  if (!state) return null
  const on = state.effectiveMb > 0
  const locked = busy || !online
  const unchanged = isMemoryGuardDraftUnchanged(draft, state.effectiveMb)
  const save = async (limitMb: number | null) => {
    if (inFlight.current || !online) return
    inFlight.current = true; setBusy(true); setMessage(null)
    try {
      const next = guardStateOf(await desktopCall(window.xerxes, snap.sessionKey, 'memory_guard.save', { limit_mb: limitMb }))
      sync(next)
      setMessage({ kind: 'saved', text: next.effectiveMb > 0 ? `Saved. Commands are stopped past ${gb(next.effectiveMb)} GB.` : 'Saved. The memory guard is off.' })
    } catch (e) { setMessage({ kind: 'error', text: desktopError(e) }) }
    finally { inFlight.current = false; setBusy(false) }
  }
  const applyDraft = () => {
    if (locked || unchanged) return
    const value = Number(draft)
    if (!Number.isFinite(value) || value <= 0) { setMessage({ kind: 'error', text: 'Enter a limit in GB above 0, or turn the guard off.' }); return }
    void save(Math.round(value * 1024))
  }
  const subtitle = (!state.supported ? 'Not available on this computer.'
    : on ? `Stops an agent command, with everything it started, once it uses more than ${gb(state.effectiveMb)} GB${state.limitMb === null ? ` (half of this computer's ${gb(state.totalMb)} GB)` : ''}. The agent is told why.`
      : 'Off: an agent command can use as much memory as it wants.')
    + (state.environmentOverride ? ' Set by XERXES_COMMAND_MEMORY_LIMIT_MB, which overrides this setting.' : '')

  return <>
    <SettingsRow title="Memory guard" subtitle={subtitle} control={<button type="button" className={`switch${on ? ' is-on' : ''}`} role="switch" aria-checked={on} aria-label="Memory guard" aria-busy={busy} disabled={!state.supported || locked || state.environmentOverride} onClick={() => void save(on ? 0 : null)} />} />
    {on && state.supported && !state.environmentOverride && <form className="row memguard" onSubmit={e => { e.preventDefault(); applyDraft() }}>
      <label htmlFor={fieldId} className="memguard__field"><span>Limit per command</span><input id={fieldId} type="number" inputMode="decimal" min={0.5} step={0.5} value={draft} disabled={locked} aria-invalid={message?.kind === 'error' ? true : undefined} {...(message ? { 'aria-describedby': msgId } : {})} onChange={e => { setDraft(e.target.value); setMessage(null) }} aria-label="Memory limit in GB" /><span>GB</span></label>
      <button type="submit" className="btn" disabled={locked || !draft.trim() || unchanged}>{busy ? 'Saving…' : 'Save'}</button>
      {state.limitMb !== null && <button type="button" className="btn btn--ghost" disabled={locked} onClick={() => void save(null)}>Use default ({gb(state.defaultMb)} GB)</button>}
    </form>}
    {message && <p id={msgId} className={message.kind === 'error' ? 'studio-error' : 'row__s'} role={message.kind === 'error' ? 'alert' : 'status'}>{message.text}</p>}
  </>
}
