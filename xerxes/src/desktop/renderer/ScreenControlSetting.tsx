// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useState, type ReactElement } from 'react'
import { isPlainObject } from '../../client/wireSchema.js'
import type { LocalDaemonBridge } from './localSuperagentClient.js'

export interface ScreenControlState { readonly enabled: boolean; readonly available: boolean }

export function parseScreenControl(raw: unknown): ScreenControlState | undefined {
  if (!isPlainObject(raw) || raw.ok !== true || !isPlainObject(raw.computer_use)) return undefined
  const c = raw.computer_use
  return typeof c.enabled === 'boolean' && typeof c.available === 'boolean' ? { enabled: c.enabled, available: c.available } : undefined
}

/** Presentational switch; the owner proof is minted by the Desktop main process, never here. */
export function ScreenControlView({ state, busy, error, onChange }: {
  readonly state: ScreenControlState | undefined; readonly busy: boolean; readonly error?: string | undefined; readonly onChange: (enabled: boolean) => void
}): ReactElement {
  const on = state?.enabled === true
  return <section className="screen-control" aria-label="XERXES screen control">
    <h3>Screen control</h3>
    <p>You confirm every step. XERXES can read accessibility text, which stays in chat. Click, type and scroll are limited to verified controls in Notes and TextEdit. Global keys and shortcuts are disabled</p>
    <p>macOS Screen Recording and Accessibility are granted only by you in System Settings. Xerxes never changes them</p>
    <div className="screen-control__row">
      <span role="status">{state === undefined ? 'Unavailable in this runtime' : on ? 'On. Turn off to stop and cancel pending steps' : state.available ? 'Off' : 'Off. Native computer use is not available on this Mac'}</span>
      <button type="button" className={on ? 'btn' : 'btn btn--solid'} disabled={busy || state === undefined || (!on && !state.available)} aria-pressed={on} onClick={() => onChange(!on)}>{on ? 'Turn off' : 'Turn on'}</button>
    </div>
    {error && <p role="alert" className="studio-error">{error}</p>}
  </section>
}

export function ScreenControlSetting({ bridge }: { readonly bridge: LocalDaemonBridge }): ReactElement {
  const [state, setState] = useState<ScreenControlState>()
  const [busy, setBusy] = useState(false), [error, setError] = useState<string>()
  useEffect(() => {
    let live = true
    void bridge.call('superagent.computer_use', {}).then(r => { if (live) setState(parseScreenControl(r)) }).catch(() => { if (live) setState(undefined) })
    const off = bridge.onEvent(e => { if (e.type === 'superagent_event' && e.payload.kind === 'computer_use') { const s = parseScreenControl({ ok: true, computer_use: e.payload.computer_use }); if (s) setState(s) } })
    return () => { live = false; off() }
  }, [bridge])
  const change = useCallback((enabled: boolean) => {
    setBusy(true); setError(undefined)
    void bridge.call('superagent.computer_use', { enabled }).then(r => {
      const s = parseScreenControl(r)
      if (s) setState(s); else setError(isPlainObject(r) && typeof r.error === 'string' ? r.error.slice(0, 200) : 'Could not change screen control')
    }).catch(e => setError(e instanceof Error ? e.message.slice(0, 200) : 'Could not change screen control')).finally(() => setBusy(false))
  }, [bridge])
  return <ScreenControlView state={state} busy={busy} error={error} onChange={change} />
}
