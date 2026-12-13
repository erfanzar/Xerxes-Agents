// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { asHubHealthState, hubNoticeKind, type HubHealthAction, type HubHealthState, type HubNoticeKind } from '../hubHealthShared.js'
import { isVscodeHost } from './host.js'
import { store } from './store.js'

export interface HubHealthApi {
  call(action: HubHealthAction, params?: Record<string, unknown>): Promise<unknown>
  onState(handler: (state: HubHealthState) => void): () => void
}

export function windowHubHealthApi(): HubHealthApi | undefined {
  if (typeof window === 'undefined' || isVscodeHost()) return undefined
  const bridge = window.xerxes
  if (!bridge?.hubHealth || !bridge.onHubHealth) return undefined
  const call = bridge.hubHealth.bind(bridge), on = bridge.onHubHealth.bind(bridge)
  return { call: (action, params) => call(action, params ?? {}), onState: handler => on(handler) }
}

export function hubHealthStateOf(raw: unknown): HubHealthState | undefined {
  if (!raw || typeof raw !== 'object' || (raw as { ok?: unknown }).ok !== true) return undefined
  return asHubHealthState((raw as { state?: unknown }).state)
}

export interface HubHealthNoticeProps {
  readonly state: HubHealthState | undefined; readonly hidden: boolean; readonly checking: boolean
  readonly onSettings: () => void; readonly onRecheck: () => void; readonly onLater: () => void; readonly onDismiss: (kind: HubNoticeKind) => void
}

export function HubHealthNoticeView({ state, hidden, checking, onSettings, onRecheck, onLater, onDismiss }: HubHealthNoticeProps): ReactElement | null {
  if (!state || hidden) return null
  const kind = hubNoticeKind(state)
  if (kind === null || kind === 'not_configured') return null
  const body = `${state.origin ?? state.target ?? 'The saved Hub'} did not answer${state.detail ? ` (${state.detail})` : ''}. The phone app, XERXES and Hub relays are offline until it is back. Your workspaces keep running.`
  return (
    <div className="macperm-notice hub-notice" role="status" aria-live="polite" data-kind={kind}>
      <div className="macperm-notice__text">
        <strong>The Hub is not reachable.</strong><span>{body}</span>
        {state.target && <span className="hub-notice__target">Hub host: <code>{state.target}</code>{state.checked_at && Number.isFinite(Date.parse(state.checked_at)) ? ` · checked ${new Date(state.checked_at).toLocaleTimeString()}` : ''}</span>}
      </div>
      <div className="macperm-notice__actions">
        <button type="button" className="btn btn--solid" onClick={onSettings}>Hub settings</button>
        <button type="button" className="btn" disabled={checking} onClick={onRecheck}>{checking ? 'Checking…' : 'Re-check'}</button>
        <button type="button" className="btn btn--ghost" onClick={onLater}>Not now</button>
        <button type="button" className="btn btn--ghost" onClick={() => onDismiss(kind)}>Don&apos;t remind me</button>
      </div>
    </div>
  )
}

export function HubHealthNotice(): ReactElement | null {
  const [api] = useState(windowHubHealthApi)
  const [state, setState] = useState<HubHealthState | undefined>(), [hidden, setHidden] = useState(false), [checking, setChecking] = useState(false)
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  const run = useCallback(async (action: HubHealthAction, params?: Record<string, unknown>): Promise<void> => {
    if (!api) return
    try { const next = hubHealthStateOf(await api.call(action, params)); if (next && alive.current) setState(next) } catch { /* advisory */ }
  }, [api])
  useEffect(() => {
    if (!api) return
    const stop = api.onState(next => { if (!alive.current) return; setState(next); if (next.kind === 'online') setHidden(false) })
    void run('status')
    return stop
  }, [api, run])
  if (!api) return null
  return (
    <HubHealthNoticeView state={state} hidden={hidden} checking={checking} onSettings={() => store.openSettings('hub')}
      onRecheck={() => { setChecking(true); void run('recheck').finally(() => { if (alive.current) setChecking(false) }) }}
      onLater={() => setHidden(true)} onDismiss={kind => { void run('dismiss', { kind }) }} />
  )
}
