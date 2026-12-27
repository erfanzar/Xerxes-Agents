// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { SUPERAGENT_IN_APP } from '../superagentSwitch.js'
import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { asMacPermissionsState, MAC_NOTICE_PERMISSIONS, type MacPermissionAction, type MacPermissionId, type MacPermissionItem, type MacPermissionStatus, type MacPermissionsState } from '../macPermissionsShared.js'
import { isVscodeHost } from './host.js'
import { SettingsSection, SettingsSwitchRow, useAliveRef } from './panelPrimitives.js'

export interface MacPermissionsApi { call(action: MacPermissionAction, params?: Record<string, unknown>): Promise<unknown>; onState(handler: (state: MacPermissionsState) => void): () => void }
export interface MacPermissionsViewProps {
  /** Screen control is turned on in Superagent, so its two permissions are listed only with it. */
  readonly screenControl?: boolean
  readonly available: boolean; readonly state: MacPermissionsState | undefined; readonly busy: MacPermissionId | 'recheck' | null; readonly error?: string | undefined
  readonly onOpen: (id: MacPermissionId) => void; readonly onRequest: (id: MacPermissionId) => void; readonly onRecheck: () => void; readonly onRemind: (remind: boolean) => void; readonly onRelaunch: () => void
}
type CallOutcome = { readonly ok: true; readonly state: MacPermissionsState; readonly openedSettings: boolean } | { readonly ok: false; readonly message: string }

const STATUS_TEXT: Record<MacPermissionStatus, string> = { granted: 'On', denied: 'Off', not_determined: 'Not asked yet', unknown: "Can't be checked", not_applicable: 'Not applicable' }

export function windowMacPermissionsApi(): MacPermissionsApi | undefined {
  if (typeof window === 'undefined' || isVscodeHost()) return undefined
  const b = window.xerxes
  if (!b?.macPermissions || !b.onMacPermissions) return undefined
  const call = b.macPermissions.bind(b), on = b.onMacPermissions.bind(b)
  return { call: (action, params) => call(action, params ?? {}), onState: h => on(h) }
}

export async function macPermissionsCall(api: MacPermissionsApi, action: MacPermissionAction, params?: Record<string, unknown>): Promise<CallOutcome> {
  try {
    const raw = await api.call(action, params) as { ok?: unknown; state?: unknown; opened_settings?: unknown; message?: unknown } | null
    if (raw && typeof raw === 'object' && raw.ok === true) { const state = asMacPermissionsState(raw.state); if (state) return { ok: true, state, openedSettings: raw.opened_settings === true } }
    return { ok: false, message: raw && typeof raw === 'object' && typeof raw.message === 'string' ? raw.message : 'The permissions check returned an unexpected answer.' }
  } catch (err) { return { ok: false, message: err instanceof Error ? err.message : String(err) } }
}

const forDriver = (item: MacPermissionItem): boolean => MAC_NOTICE_PERMISSIONS.includes(item.id)

/** One status and one action per row: ask while macOS still allows it, otherwise open the matching pane. */
function PermissionRow({ item, owner, busy, onOpen, onRequest }: { readonly item: MacPermissionItem; readonly owner: string } & Pick<MacPermissionsViewProps, 'busy' | 'onOpen' | 'onRequest'>): ReactElement {
  const ask = forDriver(item) ? 'Set up' : 'Allow', name = `${item.label} for ${owner}`
  return <div className="row macperm-row" data-permission={item.id}>
    <div className="row__main"><div className="row__t">{item.label}</div><div className="row__s">{item.required_for}</div>{item.detail && <div className="row__s macperm-detail">{item.detail}</div>}</div>
    <div className="macperm-actions">
      <span className={`macperm-status macperm-status--${item.status}`}>{STATUS_TEXT[item.status]}</span>
      {item.can_request
        ? <button type="button" className="btn" aria-label={`${ask} ${name}`} disabled={busy !== null} onClick={() => onRequest(item.id)}>{ask}</button>
        : <button type="button" className="btn btn--ghost" aria-label={`Open Settings, ${name}`} disabled={busy !== null} onClick={() => onOpen(item.id)}>Open Settings</button>}
    </div>
  </div>
}

export function MacPermissionsView(props: MacPermissionsViewProps): ReactElement {
  const { available, state, busy, error, onOpen, onRequest, screenControl = SUPERAGENT_IN_APP } = props, [confirmRelaunch, setConfirmRelaunch] = useState(false)
  const rows = (items: readonly MacPermissionItem[], owner: string): ReactElement[] => items.map(item => <PermissionRow key={item.id} item={item} owner={owner} busy={busy} onOpen={onOpen} onRequest={onRequest} />)
  return <section aria-labelledby="macperm-title">
    <h2 className="modal__title" id="macperm-title">macOS permissions</h2>
    {!available ? <p role="status" className="notice">macOS permissions are only checked in the Xerxes desktop app.</p>
      : !state ? <>{error ? <p role="alert" className="studio-error">{error}</p> : <p role="status">Checking permissions…</p>}{error && <button type="button" className="btn" disabled={busy !== null} onClick={props.onRecheck}>{busy === 'recheck' ? 'Checking…' : 'Retry'}</button>}</>
      : state.platform !== 'darwin' ? <p role="status" className="notice">These permissions only exist on macOS; nothing to turn on here.</p>
      : <>
        {error && <p role="alert" className="studio-error">{error}</p>}
        {screenControl && <SettingsSection title="Screen control" description="Agents see and control apps through Cua Driver. These two apply in Desktop, VS Code and the terminal.">
          <div className="rowlist">
            {rows(state.items.filter(forDriver), 'Cua Driver')}
            <SettingsSwitchRow title="Show setup when Xerxes starts" description="Opens the setup window until both are on" checked={!state.dismissed} disabled={busy !== null} onChange={props.onRemind} />
          </div>
        </SettingsSection>}
        <SettingsSection title={state.app_label} description="Used by this app only.">
          <div className="rowlist">{rows(state.items.filter(item => !forDriver(item)), state.app_label)}</div>
          <div className="macperm-footer">
            <button type="button" className="btn btn--ghost" disabled={busy !== null} onClick={props.onRecheck}>{busy === 'recheck' ? 'Checking…' : 'Re-check'}</button>
            {confirmRelaunch ? <><button type="button" className="btn btn--danger" disabled={busy !== null} onClick={() => { setConfirmRelaunch(false); props.onRelaunch() }}>Confirm relaunch</button><button type="button" className="btn btn--ghost" onClick={() => setConfirmRelaunch(false)}>Cancel</button></>
              : <button type="button" className="btn btn--ghost" disabled={busy !== null} onClick={() => setConfirmRelaunch(true)}>Relaunch {state.app_label}</button>}
            {Number.isFinite(Date.parse(state.checked_at)) && <span className="macperm-note">Checked at {new Date(state.checked_at).toLocaleTimeString()}</span>}
          </div>
        </SettingsSection>
      </>}
  </section>
}

export function MacPermissionsCard(): ReactElement {
  const [api] = useState(windowMacPermissionsApi), [state, setState] = useState<MacPermissionsState | undefined>(undefined)
  const [busy, setBusy] = useState<MacPermissionId | 'recheck' | null>(null), [error, setError] = useState<string | undefined>(undefined)
  const alive = useAliveRef(), pending = useRef(false)
  const run = useCallback(async (action: MacPermissionAction, params?: Record<string, unknown>, mark?: MacPermissionId): Promise<void> => {
    if (api === undefined || pending.current) return
    pending.current = true; setBusy(mark ?? 'recheck'); setError(undefined)
    const res = await macPermissionsCall(api, action, params); pending.current = false
    if (!alive.current) return
    setBusy(null); if (res.ok) setState(res.state); else setError(res.message)
  }, [api, alive])
  useEffect(() => { if (api === undefined) return undefined; const stop = api.onState(next => { if (alive.current) setState(next) }); void run('status'); return stop }, [api, alive, run])
  return <MacPermissionsView available={api !== undefined} state={state} busy={busy} error={error} onOpen={id => { void run('open', { id }, id) }} onRequest={id => { void run('request', { id }, id) }}
    onRecheck={() => { void run('status') }} onRemind={remind => { void run(remind ? 'remind' : 'dismiss') }} onRelaunch={() => { void run('relaunch') }} />
}
