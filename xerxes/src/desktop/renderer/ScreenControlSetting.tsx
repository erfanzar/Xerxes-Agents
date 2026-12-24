// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useState, type ReactElement } from 'react'
import { isPlainObject } from '../../client/wireSchema.js'
import type { LocalDaemonBridge } from './localSuperagentClient.js'

export interface ScreenControlState { readonly enabled: boolean; readonly available: boolean; readonly autonomous: boolean }

export function parseScreenControl(raw: unknown): ScreenControlState | undefined {
  if (!isPlainObject(raw) || raw.ok !== true || !isPlainObject(raw.computer_use)) return undefined
  const c = raw.computer_use
  // Autonomy only counts while screen control is on. An older daemon omits it, which means off.
  return typeof c.enabled === 'boolean' && typeof c.available === 'boolean' ? { enabled: c.enabled, available: c.available, autonomous: c.enabled && c.autonomous === true } : undefined
}

type ScreenControlChange = { readonly enabled: boolean } | { readonly autonomous: boolean }

/** Live state shared by both owner switches. The owner proof is minted by the Desktop main process, never here. */
function useScreenControl(bridge: LocalDaemonBridge) {
  const [state, setState] = useState<ScreenControlState>()
  const [busy, setBusy] = useState(false), [error, setError] = useState<string>()
  useEffect(() => {
    let live = true
    void bridge.call('superagent.computer_use', {}).then(r => { if (live) setState(parseScreenControl(r)) }).catch(() => { if (live) setState(undefined) })
    const off = bridge.onEvent(e => { if (e.type === 'superagent_event' && e.payload.kind === 'computer_use') { const s = parseScreenControl({ ok: true, computer_use: e.payload.computer_use }); if (s) setState(s) } })
    return () => { live = false; off() }
  }, [bridge])
  const change = useCallback((params: ScreenControlChange) => {
    setBusy(true); setError(undefined)
    void bridge.call('superagent.computer_use', { ...params }).then(r => {
      const s = parseScreenControl(r)
      if (s) setState(s); else setError(isPlainObject(r) && typeof r.error === 'string' ? r.error.slice(0, 200) : 'Could not change screen control')
    }).catch(e => setError(e instanceof Error ? e.message.slice(0, 200) : 'Could not change screen control')).finally(() => setBusy(false))
  }, [bridge])
  return { state, busy, error, change }
}

/** Presentational switch; the owner proof is minted by the Desktop main process, never here. */
export function ScreenControlView({ state, busy, error, onChange }: {
  readonly state: ScreenControlState | undefined; readonly busy: boolean; readonly error?: string | undefined; readonly onChange: (enabled: boolean) => void
}): ReactElement {
  const on = state?.enabled === true
  return <section className="screen-control" aria-label="Superagent screen control">
    <h3>Screen control</h3>
    <p>Screen control lets native agents and subagents take screenshots, click and type. They work in the background when possible and can bring the target window to the foreground when needed</p>
    <p>Confirm each step unless Autonomous computer control is on</p>
    <p>In your private chat, Superagent reads accessibility labels only. Click, type and scroll are limited to verified controls in Notes and TextEdit. Global keys and shortcuts are disabled there</p>
    <p>macOS Screen Recording and Accessibility are granted only by you in System Settings. Xerxes never changes them</p>
    <div className="screen-control__row">
      <span role="status">{state === undefined ? 'Unavailable in this runtime' : on ? 'On. Turn off to stop and cancel pending steps' : state.available ? 'Off' : 'Off. Native computer use is not available on this Mac'}</span>
      <button type="button" className={on ? 'btn' : 'btn btn--solid'} disabled={busy || state === undefined || (!on && !state.available)} aria-pressed={on} onClick={() => onChange(!on)}>{on ? 'Turn off' : 'Turn on'}</button>
    </div>
    {error && <p role="alert" className="studio-error">{error}</p>}
  </section>
}

export const AUTONOMOUS_COMPUTER_CONTROL_NOTE = 'Eligible local native agents can capture the screen, send input and bring a window to the foreground without asking each time. Stricter permission rules still apply. Superagent can skip Confirm only for your own typed or spoken requests in your private chat'
export const AUTONOMOUS_COMPUTER_CONTROL_STILL_ASKS = 'Push, publish, delete, spending, credentials, permission changes, goal completion, external writes and app updates still need your Confirm'

/** Owner switch for Autonomous computer control. Only usable while screen control is on. */
export function AutonomousComputerControlView({ state, busy, error, onChange }: {
  readonly state: ScreenControlState | undefined; readonly busy: boolean; readonly error?: string | undefined; readonly onChange: (autonomous: boolean) => void
}): ReactElement {
  const on = state?.autonomous === true, screenOn = state?.enabled === true
  return <section className="screen-control" aria-label="Autonomous computer control">
    <div className="screen-control__row">
      <h3>Autonomous computer control</h3>
      <button type="button" className={`switch${on ? ' is-on' : ''}`} role="switch" aria-checked={on} aria-label={on ? 'Turn off autonomous computer control' : 'Turn on autonomous computer control'} disabled={busy || !screenOn} onClick={() => onChange(!on)} />
    </div>
    <p>{AUTONOMOUS_COMPUTER_CONTROL_NOTE}</p>
    <p>{AUTONOMOUS_COMPUTER_CONTROL_STILL_ASKS}</p>
    <p role="status">{state === undefined ? 'Unavailable in this runtime' : !screenOn ? 'Off. Turn on screen control in Safety first' : on ? 'On. Steps from your private requests run without a Confirm card' : 'Off. Each step asks for Confirm'}</p>
    {error && <p role="alert" className="studio-error">{error}</p>}
  </section>
}

export function ScreenControlSetting({ bridge }: { readonly bridge: LocalDaemonBridge }): ReactElement {
  const { state, busy, error, change } = useScreenControl(bridge)
  return <ScreenControlView state={state} busy={busy} error={error} onChange={enabled => change({ enabled })} />
}

export function AutonomousComputerControlSetting({ bridge }: { readonly bridge: LocalDaemonBridge }): ReactElement {
  const { state, busy, error, change } = useScreenControl(bridge)
  return <AutonomousComputerControlView state={state} busy={busy} error={error} onChange={autonomous => change({ autonomous })} />
}
