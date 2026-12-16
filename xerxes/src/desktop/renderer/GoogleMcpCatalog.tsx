// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type CSSProperties, type ReactElement } from 'react'
import { isPlainObject } from '../../client/wireSchema.js'
import { desktopError } from './desktopRpc.js'
import { isVscodeHost } from './host.js'
import { SettingsActionRow, SettingsSection } from './panelPrimitives.js'
import { isMacPlatform } from './runModeView.js'
import { store, type Snapshot } from './store.js'

type Service = 'gmail' | 'calendar'
type Connection = 'connected' | 'expired' | 'disconnected'
export interface GoogleMcpStatus {
  ok: true
  configured: boolean
  gmail: Connection
  calendar: Connection
  pending?: Service
  error?: string
}
type GoogleAction = { action: 'status' } | { action: 'configure'; client_id: string; client_secret?: string } | { action: 'signin' | 'signout'; service: Service }
const SERVICES = [
  { id: 'gmail', label: 'Gmail', description: 'Read mail and compose messages', scopes: ['gmail.readonly', 'gmail.compose'] },
  { id: 'calendar', label: 'Google Calendar', description: 'Read and manage events on your primary calendar only', scopes: ['calendar.events.owned'] },
] as const
const LOCAL_ONLY = 'Google connections are available only in the local macOS Desktop app. Remote workspaces and VS Code are not supported.'
// Override shared single-line row subtitles locally, including form labels and scopes.
const WRAPPED_TEXT: CSSProperties = { whiteSpace: 'normal', overflow: 'visible', textOverflow: 'clip', overflowWrap: 'anywhere', display: 'block', maxHeight: 'none', WebkitLineClamp: 'unset' }
const CLIENT_INPUT: CSSProperties = { display: 'block', width: '100%', minWidth: 0, boxSizing: 'border-box' }

export function googleMcpAllowed(host: { storageScope?: string; connection: string }, mac: boolean, vscode: boolean): boolean {
  return mac && !vscode && host.storageScope === '' && host.connection === 'online'
}

export function parseGoogleMcpStatus(value: unknown): GoogleMcpStatus {
  if (isPlainObject(value) && value.ok === false && typeof value.error === 'string') throw new Error(value.error)
  const connection = (state: unknown): state is Connection => state === 'connected' || state === 'expired' || state === 'disconnected'
  if (!isPlainObject(value) || value.ok !== true || typeof value.configured !== 'boolean' || !connection(value.gmail) || !connection(value.calendar) ||
    (value.pending !== undefined && value.pending !== 'gmail' && value.pending !== 'calendar') || (value.error !== undefined && typeof value.error !== 'string')) {
    throw new Error('Invalid Google connection response. Update the local runtime and refresh.')
  }
  return { ok: true, configured: value.configured, gmail: value.gmail, calendar: value.calendar,
    ...(value.pending === undefined ? {} : { pending: value.pending }), ...(value.error === undefined ? {} : { error: value.error }) }
}

function waitForPoll(signal: AbortSignal): Promise<void> {
  return new Promise(resolve => {
    if (signal.aborted) { resolve(); return }
    const finish = () => { clearTimeout(timer); signal.removeEventListener('abort', finish); resolve() }
    const timer = setTimeout(finish, 1000)
    signal.addEventListener('abort', finish, { once: true })
  })
}

/** Serial polling: no overlapping requests, no updates after this panel is dismissed. */
export async function runGoogleMcpAction(
  call: (params: GoogleAction) => Promise<unknown>, action: GoogleAction, signal: AbortSignal,
  update: (status: GoogleMcpStatus) => void, wait: (signal: AbortSignal) => Promise<void> = waitForPoll,
): Promise<void> {
  let next = action
  while (!signal.aborted) {
    const result = await call(next)
    if (signal.aborted) return
    const status = parseGoogleMcpStatus(result)
    update(status)
    if (!status.pending) return
    await wait(signal)
    next = { action: 'status' }
  }
}

interface CatalogViewProps {
  status: GoogleMcpStatus | null
  busy: boolean
  error: string
  unavailable: string
  onAction(action: GoogleAction): void
  onConfigure(form: HTMLFormElement): void
}

export function GoogleMcpCatalogView({ status, busy, error, unavailable, onAction, onConfigure }: CatalogViewProps): ReactElement {
  const disabled = busy || !!unavailable || !status || !!status.pending
  const canConfigure = status && status.gmail === 'disconnected' && status.calendar === 'disconnected' && !status.pending
  const failure = error || status?.error
  return <SettingsSection title="Google connections" description="For private local native Xerxes Desktop chats only, not external Claude Code or Codex. Tool permissions still apply.">
    <p className="modal__sub">When you sign out of one service, Google may also revoke access for the other service. Sign out of both Gmail and Google Calendar before changing the Desktop client.</p>
    {unavailable && <p role="status">{unavailable}</p>}
    {failure && <p className="studio-error" role="alert">{failure}</p>}
    {status?.pending ? <p role="status">Complete sign-in in your browser for {status.pending === 'gmail' ? 'Gmail' : 'Google Calendar'}. Xerxes opens the browser and checks for completion automatically.</p>
      : busy && <p role="status">Checking Google connections…</p>}
    {!status && !busy && !unavailable && <p role="status">Google connection status is unavailable. Refresh to retry; update the local daemon if this feature is missing.</p>}
    <div className="rowlist settings-group">
      {SERVICES.map(service => {
        const state = status?.[service.id]
        return <SettingsActionRow key={service.id} title={service.label} source="Google catalog" status={<>
            {service.description} · {state === 'connected' ? 'Connected' : state === 'expired' ? 'Expired — sign in again to restore access' : state === 'disconnected' ? 'Not connected' : 'Status unavailable'}
            <ul aria-label={`${service.label} scopes`} style={WRAPPED_TEXT}>
              {service.scopes.map(scope => <li key={scope}><code style={{ whiteSpace: 'normal', overflowWrap: 'anywhere' }}>https://www.googleapis.com/auth/{scope}</code></li>)}
            </ul>
            {status && !status.configured && <p className="row__s" style={WRAPPED_TEXT}>Save your Google Desktop client first, then sign in to enable this service</p>}
          </>} actions={<>
            {state !== 'connected' && <button type="button" className="btn btn--ghost" aria-label={status && !status.configured ? `Set client ID first for ${service.label}` : `Sign in to ${service.label}`} disabled={disabled || !status?.configured} onClick={() => onAction({ action: 'signin', service: service.id })}>{status && !status.configured ? 'Set client ID first' : state === 'expired' ? 'Sign in again' : 'Sign in'}</button>}
            {(state === 'connected' || state === 'expired') && <button type="button" className="btn btn--ghost" aria-label={`Sign out of ${service.label}`} disabled={disabled} onClick={() => onAction({ action: 'signout', service: service.id })}>Sign out</button>}
          </>} />
      })}
    </div>
    {!unavailable && status && <details key={String(status.configured)} open={!status.configured}>
      <summary>{status.configured ? 'Google setup guide and client settings' : 'One-time Google setup'}</summary>
      <form className="rowlist settings-group" onSubmit={event => { event.preventDefault(); if (!disabled && canConfigure) onConfigure(event.currentTarget) }}>
      <div className="row"><div className="row__main">
        <h4 className="row__t">{status.configured ? 'Change Google client' : 'One-time Google setup'}</h4>
        <ol className="row__s" style={WRAPPED_TEXT}>
          <li>In Google Cloud Console, select or create a project and enable the Gmail API and Google Calendar API</li>
          <li>Configure the OAuth consent screen. In Testing mode, add your Google account as a test user</li>
          <li>Create an OAuth client with application type Desktop app and enter its Client ID below</li>
        </ol>
        <p className="row__s" style={WRAPPED_TEXT}>In Testing mode, authorization expires after 7 days. Sign in again when access expires. The same Desktop client is used for both services.</p>
        {canConfigure && <>
          <label className="row__s" style={WRAPPED_TEXT}>Client ID<input className="input" style={CLIENT_INPUT} name="client_id" required autoComplete="off" spellCheck={false} disabled={disabled} /></label>
          <label className="row__s" style={WRAPPED_TEXT}>Client secret (optional)<input className="input" style={CLIENT_INPUT} name="client_secret" type="password" autoComplete="new-password" disabled={disabled} /></label>
          <button type="submit" className="btn btn--ghost" disabled={disabled}>Save Google client</button>
        </>}
      </div></div>
    </form></details>}
    {status?.configured && <p className="modal__sub">Google Desktop client configured. In Testing mode, authorization expires after 7 days; sign in again to restore access.</p>}
    <div className="settings-actions"><button type="button" className="btn btn--ghost" disabled={busy || !!unavailable} onClick={() => onAction({ action: 'status' })}>Refresh Google connections</button></div>
  </SettingsSection>
}

export function GoogleMcpCatalog({ snap }: { snap: Snapshot }): ReactElement {
  const [status, setStatus] = useState<GoogleMcpStatus | null>(null)
  const [busy, setBusy] = useState(false), [error, setError] = useState('')
  const operation = useRef<AbortController | null>(null)
  const allowed = googleMcpAllowed(snap, isMacPlatform(), isVscodeHost())
  const unavailable = !allowed ? (snap.storageScope === '' && snap.connection !== 'online' ? 'Connect to the local workspace daemon to manage Google connections.' : LOCAL_ONLY) : ''
  const run = async (action: GoogleAction): Promise<void> => {
    if (!allowed || (operation.current && !operation.current.signal.aborted)) return
    if (action.action === 'configure' && (!status || status.gmail !== 'disconnected' || status.calendar !== 'disconnected' || status.pending)) {
      setError('Sign out of both Gmail and Google Calendar before changing the Desktop client')
      return
    }
    const controller = new AbortController()
    operation.current = controller
    setBusy(true); setError('')
    const check = () => {
      const current = store.getSnapshot()
      if (!googleMcpAllowed(current, isMacPlatform(), isVscodeHost()) || current.sessionKey !== snap.sessionKey) throw new Error(LOCAL_ONLY)
    }
    try {
      await runGoogleMcpAction(async params => {
        check()
        const response = await window.xerxes.call('mcp.google', { ...params, ...(snap.sessionKey ? { session_key: snap.sessionKey } : {}) })
        check()
        return response
      }, action, controller.signal, setStatus)
    } catch (err) { if (!controller.signal.aborted) setError(desktopError(err)) }
    finally { if (!controller.signal.aborted) { operation.current = null; setBusy(false) } }
  }
  useEffect(() => {
    setStatus(null); setError(''); setBusy(false)
    if (allowed) void run({ action: 'status' })
    return () => { operation.current?.abort(); operation.current = null }
  }, [allowed, snap.sessionKey])
  return <GoogleMcpCatalogView status={status} busy={busy} error={error} unavailable={unavailable} onAction={action => { void run(action) }} onConfigure={form => {
    const data = new FormData(form), clientId = String(data.get('client_id') ?? '').trim(), secret = String(data.get('client_secret') ?? '').trim()
    if (!clientId) { setError('Enter your Google Desktop client ID'); return }
    form.reset()
    void run({ action: 'configure', client_id: clientId, ...(secret ? { client_secret: secret } : {}) })
  }} />
}
