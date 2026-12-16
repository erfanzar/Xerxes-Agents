// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { asMacPermissionsState, missingNoticePermissions, type MacPermissionAction, type MacPermissionId, type MacPermissionStatus, type MacPermissionsState } from '../macPermissionsShared.js'
import { isVscodeHost } from './host.js'
import { SettingsSection, SettingsSwitchRow, useAliveRef } from './panelPrimitives.js'
import { store } from './store.js'

export interface MacPermissionsApi { call(action: MacPermissionAction, params?: Record<string, unknown>): Promise<unknown>; onState(handler: (state: MacPermissionsState) => void): () => void }
export interface MacPermissionsViewProps {
  readonly available: boolean; readonly state: MacPermissionsState | undefined; readonly busy: MacPermissionId | 'recheck' | null; readonly error?: string | undefined
  readonly onOpen: (id: MacPermissionId) => void; readonly onRequest: (id: MacPermissionId) => void; readonly onRecheck: () => void; readonly onRemind: (remind: boolean) => void; readonly onRelaunch: () => void
}
export interface MacPermissionsNoticeProps {
  readonly state: MacPermissionsState | undefined; readonly hidden: boolean; readonly busy?: MacPermissionsViewProps['busy']; readonly error?: string | undefined
  readonly onOpen: (id: MacPermissionId) => void; readonly onLater: () => void; readonly onDismiss: () => void; readonly onRelaunch: () => void; readonly onDetails: () => void
}
type CallOutcome = { readonly ok: true; readonly state: MacPermissionsState; readonly openedSettings: boolean } | { readonly ok: false; readonly message: string }

const STATUS_TEXT: Record<MacPermissionStatus, string> = { granted: 'On', denied: 'Off', not_determined: 'Not asked yet', unknown: 'Cannot be checked', not_applicable: 'Not applicable' }
const STATUS_DOT: Record<MacPermissionStatus, string> = { granted: 'dot dot--done', denied: 'dot dot--fail', not_determined: 'dot dot--needs', unknown: 'dot', not_applicable: 'dot' }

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

export const macPermissionsNoticeVisible = (state: MacPermissionsState | undefined, hidden: boolean): boolean =>
  Boolean(state && !hidden && state.platform === 'darwin' && state.notice && !state.dismissed && missingNoticePermissions(state.items).length > 0)

export function MacPermissionsView(props: MacPermissionsViewProps): ReactElement {
  const { available, state, busy, error } = props, [confirmRelaunch, setConfirmRelaunch] = useState(false)
  return <section aria-labelledby="macperm-title">
    <h2 className="modal__title" id="macperm-title">macOS permissions</h2>
    {!available ? <p role="status" className="notice">macOS permissions are only checked in the Xerxes desktop app.</p>
      : !state ? <>{error ? <p role="alert" className="studio-error">{error}</p> : <p role="status">Checking permissions…</p>}{error && <button type="button" className="btn" disabled={busy !== null} onClick={props.onRecheck}>{busy === 'recheck' ? 'Checking…' : 'Retry'}</button>}</>
      : state.platform !== 'darwin' ? <p role="status" className="notice">These permissions only exist on macOS; nothing to turn on here.</p>
      : <>
        <SettingsSection title="App permissions" description={`For computer use started here, macOS checks the permissions of ${state.app_label}.`}>
        <p className="modal__sub">If the runtime was started by the VS Code extension, VS Code needs them instead; from a terminal, that terminal app. Checking status doesn't prompt you. Choose Request to open the macOS permission dialog.</p>
        {error && <p role="alert" className="studio-error">{error}</p>}
        <div className="rowlist">{state.items.map(item => <div key={item.id} className="row macperm-row" data-permission={item.id}>
          <span className={STATUS_DOT[item.status]} aria-hidden="true" />
          <div className="row__main"><div className="row__t">{item.label} <span className={`macperm-status macperm-status--${item.status}`}>{STATUS_TEXT[item.status]}</span></div><div className="row__s">{item.required_for}</div>{item.detail && <div className="row__s macperm-detail">{item.detail}</div>}</div>
          <div className="macperm-actions">{item.can_request && <button type="button" className="btn" aria-label={`Request ${item.label} permission`} disabled={busy !== null} onClick={() => props.onRequest(item.id)}>Request</button>}<button type="button" className="btn" aria-label={`Open System Settings for ${item.label}`} disabled={busy !== null} onClick={() => props.onOpen(item.id)}>Open System Settings</button></div>
        </div>)}</div>
        {state.items.some(i => i.id === 'screen' && i.status !== 'granted' && i.status !== 'not_applicable') && <p className="macperm-note">macOS applies a new Screen Recording grant only after {state.app_label} relaunches.</p>}
        <div className="macperm-footer">
          <button type="button" className="btn btn--ghost" disabled={busy !== null} onClick={props.onRecheck}>{busy === 'recheck' ? 'Checking…' : 'Re-check'}</button>
          {confirmRelaunch ? <><button type="button" className="btn btn--danger" onClick={() => { setConfirmRelaunch(false); props.onRelaunch() }}>Confirm relaunch</button><button type="button" className="btn btn--ghost" onClick={() => setConfirmRelaunch(false)}>Cancel</button></>
            : <button type="button" className="btn btn--ghost" onClick={() => setConfirmRelaunch(true)}>Relaunch {state.app_label}</button>}
        </div>
        {Number.isFinite(Date.parse(state.checked_at)) && <p className="macperm-note">Last checked {new Date(state.checked_at).toLocaleTimeString()}. Coming back to this window from System Settings checks again.</p>}
        </SettingsSection>
        <SettingsSection title="Reminders"><div className="rowlist"><SettingsSwitchRow title="Remind me at startup" description="Show a reminder when computer use is missing a permission" checked={!state.dismissed} onChange={props.onRemind} /></div></SettingsSection>
      </>}
  </section>
}

export function MacPermissionsNoticeView(props: MacPermissionsNoticeProps): ReactElement | null {
  const { state } = props
  if (!state || !macPermissionsNoticeVisible(state, props.hidden)) return null
  const missing = missingNoticePermissions(state.items), first = missing[0]!, screen = missing.some(i => i.id === 'screen'), disabled = Boolean(props.busy)
  return <div className="macperm-notice" role="status" aria-live="polite">
    <div className="macperm-notice__text">
      <strong>Computer use needs Accessibility and Screen Recording for {state.app_label}.</strong>
      <span> {missing.map(i => i.label).join(' and ')} {missing.length > 1 ? 'are' : 'is'} off. Turn {missing.length > 1 ? 'them' : 'it'} on in System Settings › Privacy &amp; Security.{screen ? ` macOS often needs ${state.app_label} relaunched after Screen Recording is turned on.` : ''}</span>
    </div>
    {props.error && <p role="alert" className="studio-error">{props.error}</p>}
    {props.busy && <p role="status">Working…</p>}
    <div className="macperm-notice__actions">
      <button type="button" className="btn btn--solid" disabled={disabled} onClick={() => props.onOpen(first.id)}>Open settings</button>
      {missing.slice(1).map(i => <button key={i.id} type="button" className="btn" disabled={disabled} onClick={() => props.onOpen(i.id)}>Open {i.label}</button>)}
      {screen && <button type="button" className="btn" disabled={disabled} onClick={props.onRelaunch}>Relaunch now</button>}
      <button type="button" className="btn btn--ghost" onClick={props.onDetails}>Details</button>
      <button type="button" className="btn btn--ghost" onClick={props.onLater}>Not now</button>
      <button type="button" className="btn btn--ghost" disabled={disabled} onClick={props.onDismiss}>Don't remind me</button>
    </div>
  </div>
}

function useMacPermissions() {
  const [api] = useState(windowMacPermissionsApi), [state, setState] = useState<MacPermissionsState | undefined>(undefined)
  const [busy, setBusy] = useState<MacPermissionId | 'recheck' | null>(null), [error, setError] = useState<string | undefined>(undefined)
  const alive = useAliveRef(), pending = useRef(false)
  const run = useCallback(async (action: MacPermissionAction, params?: Record<string, unknown>, mark?: MacPermissionId | 'recheck'): Promise<void> => {
    if (api === undefined || pending.current) return
    pending.current = true; setBusy(mark ?? 'recheck'); setError(undefined)
    const res = await macPermissionsCall(api, action, params); pending.current = false
    if (!alive.current) return
    setBusy(null); if (res.ok) setState(res.state); else setError(res.message)
  }, [api, alive])
  useEffect(() => { if (api === undefined) return undefined; const stop = api.onState(next => { if (alive.current) setState(next) }); void run('status'); return stop }, [api, alive, run])
  return { available: api !== undefined, state, busy, error, run, onOpen: (id: MacPermissionId) => { void run('open', { id }, id) }, onRelaunch: () => { void run('relaunch') } }
}

export function MacPermissionsCard(): ReactElement {
  const { available, state, busy, error, run, onOpen, onRelaunch } = useMacPermissions()
  return <MacPermissionsView available={available} state={state} busy={busy} error={error} onOpen={onOpen} onRelaunch={onRelaunch} onRequest={id => { void run('request', { id }, id) }} onRecheck={() => { void run('status', undefined, 'recheck') }} onRemind={r => { void run(r ? 'remind' : 'dismiss') }} />
}

export function MacPermissionsNotice({ wanted }: { wanted: boolean }): ReactElement | null {
  const { available, state, busy, error, run, onOpen, onRelaunch } = useMacPermissions(), [hidden, setHidden] = useState(false)
  return available && wanted ? <MacPermissionsNoticeView state={state} hidden={hidden} busy={busy} error={error} onOpen={onOpen} onRelaunch={onRelaunch} onLater={() => setHidden(true)} onDismiss={() => { void run('dismiss') }} onDetails={() => store.openSettings('macos')} /> : null
}
