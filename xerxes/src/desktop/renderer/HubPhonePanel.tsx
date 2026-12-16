// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useMemo, useState, type ReactElement } from 'react'
import { relativeTime } from '../../client/format.js'
import { displayOrigin, isHubConfigured, type CockpitDevice, type CockpitLocalStatus, type CockpitMachine, type CockpitPairing, type CockpitRelayStatus, type CockpitStatus, type HubMode, type PairTransport } from '../hubShared.js'
import { CopyButton } from './CopyButton.js'
import { HUB_CHANGED_EVENT, cockpitCall, windowCockpitApi } from './hubClient.js'
import { SettingsChoices, SettingsSection, SettingsSwitchRow, useAliveRef } from './panelPrimitives.js'
import { localMachineLabel } from './runModeView.js'

/** Settings → "Hub & phone". All actions run in main; QR codes render strictly as inert base64 `<img>` elements (never inline `<svg>`). */
export type LinkState = { readonly phase: 'idle' } | { readonly phase: 'running'; readonly lines: readonly string[] } | { readonly phase: 'error'; readonly message: string }
export interface MachinesView { readonly phase: 'idle' | 'loading' | 'ready' | 'error'; readonly machines: readonly CockpitMachine[]; readonly error?: string }
export interface DevicesView { readonly phase: 'idle' | 'loading' | 'ready' | 'error'; readonly devices: readonly CockpitDevice[]; readonly error?: string; readonly revokingId?: string }
export interface RelayView { readonly phase: 'idle' | 'loading' | 'ready' | 'saving' | 'error'; readonly status: CockpitRelayStatus | null; readonly error?: string; readonly notice?: string }
export type PairState =
  | { readonly phase: 'idle' } | { readonly phase: 'creating' }
  | { readonly phase: 'ready'; readonly pairing: CockpitPairing; readonly confirming: boolean; readonly error?: string }
  | { readonly phase: 'confirmed'; readonly deviceId: string } | { readonly phase: 'error'; readonly message: string }
export const EMPTY_STATUS: CockpitStatus = { target: null, origin: null, wsUrl: null, fingerprint: null, hubVersion: null, linkedMachineId: null, hasSession: false }
const HEALTH_TEXT: Readonly<Record<string, string>> = { online: 'Online', connecting: 'Connecting', stale: 'Not responding', offline: 'Offline', needs_operator: 'Needs attention' }
const DEVICE_STATUS_TEXT: Readonly<Record<string, string>> = { active: 'Active', pending: 'Pending', revoked: 'Revoked', expired: 'Expired', offline: 'Offline' }
export const healthText = (health: string): string => HEALTH_TEXT[health] ?? 'Unknown'
export function deviceStatusText(status: string): string {
  const mapped = DEVICE_STATUS_TEXT[status]
  if (mapped) return mapped
  const cleaned = status.replace(/[_-]+/g, ' ').trim()
  return cleaned ? cleaned[0]!.toUpperCase() + cleaned.slice(1) : 'Unknown'
}
export interface HubPhoneViewProps {
  readonly available: boolean; readonly status: CockpitStatus | undefined
  readonly selectedMode?: HubMode; readonly onSelectMode?: (mode: HubMode) => void
  readonly address: string; readonly onAddress: (value: string) => void
  readonly saving: boolean; readonly saveError?: string; readonly onSave: () => void; readonly onSetupLocal?: () => void; readonly onForget: () => void
  readonly localStatus?: CockpitLocalStatus | null; readonly localBusy?: boolean; readonly onLocalStart?: () => void; readonly onLocalStop?: () => void
  readonly tailscaleBusy?: boolean; readonly tailscaleNote?: string; readonly tailscaleApprovalUrl?: string; readonly onTailscaleEnable?: () => void; readonly onTailscaleDisable?: () => void
  readonly relayUrl?: string; readonly onRelayUrl?: (value: string) => void; readonly relay?: RelayView; readonly onRelayEnable?: () => void; readonly onRelayDisable?: () => void; readonly onRelayRotate?: () => void
  readonly link: LinkState; readonly onLink: () => void; readonly machines: MachinesView; readonly onRefreshMachines: () => void
  readonly syncingSsh?: boolean; readonly syncSshNote?: string; readonly onSyncSsh?: () => void
  readonly pair: PairState; readonly onPair: () => void; readonly onConfirm: (pairingId: string, code: string) => void
  readonly pairTransport?: PairTransport; readonly onPairTransport?: (transport: PairTransport) => void
  readonly deviceLabel?: string; readonly onDeviceLabel?: (value: string) => void
  readonly devices?: DevicesView; readonly onRefreshDevices?: () => void; readonly onRevokeDevice?: (deviceId: string) => void
  readonly onOpenWeb?: (origin: string) => void
}
function summarizeFleet(machines: readonly CockpitMachine[]) {
  let totalProjects = 0, onlineProjects = 0
  for (const m of machines) { totalProjects += m.projects.length; for (const p of m.projects) if (p.health === 'online') onlineProjects += 1 }
  return { totalMachines: machines.length, totalProjects, onlineProjects }
}
const formatExpiry = (iso: string): string | null => { const ms = Date.parse(iso); return Number.isFinite(ms) ? new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : null }
const emitHubChanged = (): void => { window.dispatchEvent(new Event(HUB_CHANGED_EVENT)) }

function ConfirmAction({ asking, busy, label, confirmLabel, busyLabel, btnClass = 'btn', onAsk, onCancel, onConfirm }: {
  asking: boolean; busy: boolean; label: string; confirmLabel: string; busyLabel?: string; btnClass?: string
  onAsk: () => void; onCancel: () => void; onConfirm: () => void
}): ReactElement {
  return asking ? <>
    <button type="button" className="btn btn--danger" disabled={busy} onClick={() => { onCancel(); onConfirm() }}>{busy && busyLabel ? busyLabel : confirmLabel}</button>
    <button type="button" className="btn" disabled={busy} onClick={onCancel}>Cancel</button>
  </> : <button type="button" className={btnClass} disabled={busy} onClick={onAsk}>{busy && busyLabel ? busyLabel : label}</button>
}

const hubLocations = [{ value: 'local', label: 'This computer' }, { value: 'remote', label: 'Remote server (SSH)' }] as const
const pairingTransports = [{ value: 'direct', label: 'Tailscale' }, { value: 'relay', label: 'E2EE Relay' }] as const

function MachineList({ view, onRefresh, onSyncSsh, syncingSsh, syncSshNote }: {
  readonly view: MachinesView; readonly onRefresh: () => void; readonly onSyncSsh?: () => void; readonly syncingSsh?: boolean; readonly syncSshNote?: string
}): ReactElement {
  const s = summarizeFleet(view.machines)
  return (
    <div className="hubphone__machines" aria-label="Machines on this Hub">
      <div className="hubphone__row">
        <div className="hubphone__subhead">
          <strong>Machines and projects</strong>
          {view.phase === 'ready' && s.totalMachines > 0 ? <span className="hubphone__pill">{s.totalMachines} {s.totalMachines === 1 ? 'machine' : 'machines'} · {s.onlineProjects}/{s.totalProjects} online</span> : null}
        </div>
        <div className="hubphone__actions">
          {onSyncSsh ? <button type="button" className="btn" disabled={syncingSsh === true || view.phase === 'loading'} onClick={onSyncSsh}>{syncingSsh ? 'Syncing SSH…' : 'Sync SSH hosts'}</button> : null}
          <button type="button" className="btn" disabled={view.phase === 'loading' || syncingSsh === true} onClick={onRefresh}>{view.phase === 'loading' ? 'Refreshing…' : 'Refresh'}</button>
        </div>
      </div>
      {syncSshNote ? <p role="status" className="notice">{syncSshNote}</p> : null}
      {view.error ? <p role="alert" className="action-card__error">{view.error}</p> : null}
      {view.phase === 'ready' && view.machines.length === 0 ? <p className="studio-muted">The Hub has no machines yet.</p> : null}
      <ul className="hubphone__list">
        {view.machines.map(m => {
          const onlineCount = m.projects.filter(p => p.health === 'online').length
          return (
            <li key={m.id} className="hubphone__machine-card">
              <div className="hubphone__machine-head">
                <p className="hubphone__machine">{m.label}{m.discover ? ' · all projects' : ''}</p>
                <span className="hubphone__pill">{m.projects.length === 0 ? 'Idle' : `${onlineCount}/${m.projects.length} online`}</span>
              </div>
              {m.projects.length === 0 ? <p className="studio-muted">No projects found yet. They appear as soon as a task runs there.</p> : (
                <ul className="hubphone__projects">
                  {m.projects.map(p => (
                    <li key={p.workspaceId} className="hubphone__project-row" title={p.projectDir || undefined}>
                      <span className="hubphone__project-name"><span className={`hubphone__dot hubphone__dot--${p.health}`} aria-hidden="true" /><span>{p.label}</span></span>
                      <span className={`hubphone__health hubphone__health--${p.health}`}>{healthText(p.health)}</span>
                    </li>
                  ))}
                </ul>
              )}
            </li>
          )
        })}
      </ul>
    </div>
  )
}

function DevicesList({ view, onRefresh, onRevoke }: { readonly view: DevicesView; readonly onRefresh?: () => void; readonly onRevoke?: (deviceId: string) => void }): ReactElement {
  const [confirmingId, setConfirmingId] = useState<string | null>(null)
  const active = view.devices.filter(d => d.status !== 'revoked'), now = Date.now()
  return (
    <div className="hubphone__devices" aria-label="Paired devices">
      <div className="hubphone__row">
        <div className="hubphone__subhead"><strong>Paired devices</strong>{view.phase === 'ready' ? <span className="hubphone__pill">{active.length} active</span> : null}</div>
        {onRefresh ? <button type="button" className="btn" disabled={view.phase === 'loading'} onClick={onRefresh}>{view.phase === 'loading' ? 'Refreshing…' : 'Refresh devices'}</button> : null}
      </div>
      {view.error ? <p role="alert" className="action-card__error">{view.error}</p> : null}
      {view.phase === 'ready' && active.length === 0 ? <p className="studio-muted">No paired phones or desktop sessions yet.</p> : null}
      {active.length > 0 ? (
        <ul className="hubphone__device-list">
          {active.map(d => (
            <li key={d.id} className="hubphone__device-row">
              <div className="hubphone__device-info">
                <span className="hubphone__device-title">
                  <span className={`hubphone__dot ${d.status === 'active' ? 'hubphone__dot--online' : 'hubphone__dot--connecting'}`} aria-hidden="true" />
                  <strong>{d.label}</strong><span className="hubphone__pill">{deviceStatusText(d.status)}</span>
                </span>
                <span className="studio-muted hubphone__device-meta">{d.displayName ? `${d.displayName} · ` : ''}{d.lastSeenAt ? `Last seen ${relativeTime(d.lastSeenAt, now)}` : 'Never connected yet'}</span>
              </div>
              {onRevoke ? <div className="hubphone__device-actions"><ConfirmAction asking={confirmingId === d.id} busy={view.revokingId === d.id} label="Revoke" confirmLabel="Confirm revoke" busyLabel="Revoking…" onAsk={() => setConfirmingId(d.id)} onCancel={() => setConfirmingId(null)} onConfirm={() => onRevoke(d.id)} /></div> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}

function RelayCard({ relay, relayUrl, onRelayUrl, onEnable, onDisable, onRotate }: {
  readonly relay: RelayView; readonly relayUrl: string; readonly onRelayUrl: (value: string) => void
  readonly onEnable: () => void; readonly onDisable?: () => void; readonly onRotate?: () => void
}): ReactElement {
  const [confirmRotate, setConfirmRotate] = useState(false)
  const info = relay.status, busy = relay.phase === 'saving' || relay.phase === 'loading', enabled = info?.enabled === true, dualMode = info?.dualMode === true
  const pill = dualMode ? 'Dual mode' : enabled ? 'Enabled' : relay.phase === 'loading' ? 'Checking…' : 'Off'
  return (
    <div className="hubphone__card hubphone__block" aria-label="E2EE Cloudflare Relay">
      <form className="hubphone__form" onSubmit={e => { e.preventDefault(); if (!busy && relayUrl.trim() !== '') onEnable() }}>
        <div className="field">
          <label htmlFor="hub-relay-url">Cloudflare Worker URL</label>
          <input id="hub-relay-url" aria-describedby="hub-relay-url-help" type="text" value={relayUrl} spellCheck={false} autoComplete="off" autoCapitalize="off" disabled={busy} onChange={e => onRelayUrl(e.target.value)} />
          <p id="hub-relay-url-help" className="studio-muted hubphone__hint">Example: https://xerxes-rc.example.workers.dev</p>
        </div>
        <SettingsSwitchRow title="E2EE Cloudflare Relay" description="Let phones reach this Hub from any network with end-to-end encryption"
          checked={enabled} busy={busy} disabled={enabled ? !onDisable : relayUrl.trim() === ''}
          status={relay.phase === 'saving' ? 'Applying…' : !busy && !enabled && !relayUrl.trim() ? 'Enter a Cloudflare Worker URL to turn on the relay.' : dualMode && info?.relayOrigin && info.tailscaleOrigin
            ? `Dual mode: Tailscale (${displayOrigin(info.tailscaleOrigin)}) and E2EE relay (${displayOrigin(info.relayOrigin)}) are active.`
            : `${pill}${enabled && info?.relayOrigin ? ` · ${displayOrigin(info.relayOrigin)}` : ''}`}
          onChange={next => { if (next) onEnable(); else { setConfirmRotate(false); onDisable?.() } }} />
        <div className="hubphone__row">
          <div className="hubphone__actions">
            {enabled ? <button type="submit" className="btn" disabled={busy || relayUrl.trim() === ''}>Update relay</button> : null}
            {enabled && onRotate ? <ConfirmAction asking={confirmRotate} busy={busy} label="Rotate E2EE keys" confirmLabel="Confirm rotate keys" onAsk={() => setConfirmRotate(true)} onCancel={() => setConfirmRotate(false)} onConfirm={onRotate} /> : null}
          </div>
          {enabled && info?.roomId ? <span className="studio-muted hubphone__mono">Room {info.roomId}</span> : null}
        </div>
      </form>
      <p className="studio-muted hubphone__hint">Deploy the included <code>relay/</code> worker once with <code>cd relay &amp;&amp; bunx wrangler deploy</code>. The relay only sees encrypted frames.</p>
      {relay.notice ? <p role="status" className="notice">{relay.notice}</p> : null}
      {relay.error ? <p role="alert" className="action-card__error">{relay.error}</p> : null}
    </div>
  )
}

function PairingBlock({ pairing, confirming, error, onConfirm }: {
  readonly pairing: CockpitPairing; readonly confirming: boolean; readonly error?: string; readonly onConfirm: (pairingId: string, code: string) => void
}): ReactElement {
  const expiresLabel = formatExpiry(pairing.expiresAt)
  return (
    <div className="hubphone__pair" aria-label="Pair a phone">
      <div className="hubphone__pair-stage">
        <div className="hubphone__pair-qrwrap">
          {pairing.qrDataUrl !== null
            ? <img className="hubphone__qr" src={pairing.qrDataUrl} alt="QR code for pairing the phone" width={192} height={192} />
            : <p className="studio-muted">No QR code was made. Open the link below on the phone instead.</p>}
        </div>
        <div className="hubphone__pair-details">
          <div className="hubphone__code-card"><span className="studio-muted">Comparison code</span><strong className="hubphone__code">{pairing.comparisonCode}</strong>{expiresLabel ? <span className="hubphone__pill">Expires {expiresLabel}</span> : null}</div>
          <p className="studio-muted">Open the link on the phone (or scan the QR code). If the phone shows the same code, confirm it here. The link works once and expires.</p>
          {pairing.confirmRequired
            ? <button type="button" className="btn btn--solid" disabled={confirming} onClick={() => onConfirm(pairing.pairingId, pairing.comparisonCode)}>{confirming ? 'Confirming…' : `Confirm code ${pairing.comparisonCode} matches`}</button>
            : <p role="status">No confirmation is needed. The phone is ready once it opens the link.</p>}
        </div>
      </div>
      <div className="field hubphone__link-field">
        <label htmlFor="hub-pair-link">Pairing link</label>
        <div className="hubphone__copy-row">
          <input id="hub-pair-link" type="text" readOnly value={pairing.url} spellCheck={false} onFocus={e => e.currentTarget.select()} />
          <CopyButton text={pairing.url} label="Copy link" />
        </div>
      </div>
      {error ? <p role="alert" className="action-card__error">{error}</p> : null}
    </div>
  )
}

export function HubPhoneView(props: HubPhoneViewProps): ReactElement {
  const { available, status, link, pair, machines, devices } = props
  const [confirmForget, setConfirmForget] = useState(false)
  const connected = isHubConfigured(status), savedMode: HubMode | null = connected ? (status?.mode === 'local' ? 'local' : 'remote') : null
  const activeMode: HubMode = props.selectedMode ?? savedMode ?? 'remote'
  const localRunning = props.localStatus === undefined || props.localStatus === null ? true : props.localStatus.running
  const relayStatus = props.relay?.status ?? null
  const effectiveRelayOrigin = relayStatus?.relayOrigin ?? status?.relayOrigin ?? null
  const effectiveTailscaleOrigin = relayStatus?.tailscaleOrigin ?? status?.tailscaleOrigin ?? (savedMode === 'remote' ? status?.origin ?? null : null)
  const dualMode = relayStatus?.dualMode ?? (effectiveRelayOrigin !== null && effectiveTailscaleOrigin !== null)
  const canPairPhone = savedMode === 'remote' || effectiveRelayOrigin !== null || effectiveTailscaleOrigin !== null
  const tailscaleActive = effectiveTailscaleOrigin !== null
  const machine = localMachineLabel(), machineTitle = localMachineLabel(true)
  useEffect(() => { if (!connected) setConfirmForget(false) }, [connected])

  const badgeLive = connected && (savedMode !== 'local' || localRunning)
  const badgeText = !connected ? 'Not connected' : savedMode === 'local' && !localRunning ? 'Stopped' : 'Connected'
  const phoneAccessSummary = dualMode ? 'Dual mode (Tailscale + E2EE Relay)'
    : effectiveRelayOrigin !== null ? `E2EE Relay (${displayOrigin(effectiveRelayOrigin)})`
      : effectiveTailscaleOrigin !== null ? `Tailscale (${displayOrigin(effectiveTailscaleOrigin)})` : 'Local only — add an E2EE Relay or Tailscale for phone access'
  const forgetControl = <ConfirmAction asking={confirmForget} busy={props.saving} label="Forget this Hub" confirmLabel="Confirm forget" btnClass="btn hubphone__quiet-danger" onAsk={() => setConfirmForget(true)} onCancel={() => setConfirmForget(false)} onConfirm={props.onForget} />

  return (
    <section className="hubphone" aria-labelledby="hubphone-title">
      <header className="hubphone__header">
        <div className="hubphone__title-row">
          <h2 id="hubphone-title" className="modal__title">Hub &amp; phone</h2>
          {status !== undefined ? <span className={`hubphone__status-badge ${badgeLive ? 'hubphone__status-badge--live' : ''}`}><span className={`hubphone__dot ${badgeLive ? 'hubphone__dot--online' : 'hubphone__dot--offline'}`} aria-hidden="true" />{badgeText}</span> : null}
        </div>
        <p className="modal__sub">Connect your phone to your projects. Run a Hub on {machine} or connect to a remote Hub over SSH.</p>
      </header>
      {!available ? <p role="status" className="notice">Hub &amp; phone is only available in the Xerxes desktop app.</p>
        : status === undefined ? <p role="status" aria-busy="true">Reading the saved Hub…</p> : <>
          <SettingsSection title="Hub connection" description="Choose where the Hub runs and check its connection">
          <div className="hubphone__card">
            {props.onSelectMode !== undefined || savedMode === 'local' ? (
              <div className="hubphone__mode-row">
                <div className="field"><span>Hub location</span><SettingsChoices label="Hub location" value={activeMode} disabled={props.saving || !props.onSelectMode} options={hubLocations} onChange={m => props.onSelectMode?.(m)} /></div>
                {savedMode !== null && savedMode !== activeMode ? <span className="studio-muted hubphone__hint">Currently using {savedMode === 'local' ? machine : `SSH (${status.target})`}</span> : null}
              </div>
            ) : null}
            {activeMode === 'local' ? (
              savedMode !== 'local' ? (
                <form className="hubphone__form" onSubmit={e => { e.preventDefault(); props.onSetupLocal?.() }}>
                  <p className="studio-muted hubphone__empty-note">Runs the Hub directly on {machine} — no separate server or Tailscale required. Add your Cloudflare Worker URL for end-to-end encrypted phone access from anywhere, or leave it blank to start locally first.</p>
                  <div className="field">
                    <label htmlFor="hub-local-relay-url">E2EE Cloudflare Worker URL (optional)</label>
                    <input id="hub-local-relay-url" aria-describedby="hub-local-relay-hint" type="text" value={props.relayUrl ?? ''} spellCheck={false} autoComplete="off" autoCapitalize="off" disabled={props.saving} onChange={e => props.onRelayUrl?.(e.target.value)} />
                    <p id="hub-local-relay-hint" className="studio-muted hubphone__hint">Deploy your Cloudflare Worker with <code>cd relay &amp;&amp; bunx wrangler deploy</code>, then paste its URL here. Example: https://xerxes-rc.example.workers.dev</p>
                  </div>
                  <div className="hubphone__row"><div className="hubphone__actions"><button type="submit" className="btn btn--solid" disabled={props.saving || props.onSetupLocal === undefined}>{props.saving ? 'Starting local Hub…' : 'Start local Hub'}</button></div></div>
                  {props.saveError ? <p id="hub-local-error" role="alert" className="action-card__error">{props.saveError}</p> : null}
                </form>
              ) : <>
                <SettingsSwitchRow title={`Local Hub on ${machine}`} description="Run the Hub on this computer" checked={localRunning}
                  busy={props.localBusy === true} disabled={localRunning ? !props.onLocalStop : !props.onLocalStart}
                  status={props.localBusy ? localRunning ? 'Stopping…' : 'Starting…' : localRunning ? 'Running' : 'Stopped'}
                  onChange={next => next ? props.onLocalStart?.() : props.onLocalStop?.()}
                  actions={props.onOpenWeb ? <button type="button" className="btn" onClick={() => props.onOpenWeb?.(effectiveTailscaleOrigin ?? status.origin!)}>Open Hub web app</button> : null} />
                {props.saveError ? <p id="hub-local-error" role="alert" className="action-card__error">{props.saveError}</p> : null}
                <dl className="hubphone__facts">
                  <dt>Local address</dt><dd>{displayOrigin(status.origin!)}</dd><dt>Phone access</dt><dd>{phoneAccessSummary}</dd>
                  {status.hubVersion !== null ? <><dt>Version</dt><dd>{status.hubVersion}</dd></> : null}
                  {status.fingerprint !== null ? <><dt>Key</dt><dd className="hubphone__mono">{status.fingerprint}</dd></> : null}
                </dl>
              </>
            ) : <>
              <form className="hubphone__form" onSubmit={e => { e.preventDefault(); props.onSave() }}>
                <div className="field">
                  <label htmlFor="hub-ssh-address">Hub SSH address</label>
                  <input id="hub-ssh-address" type="text" value={props.address} spellCheck={false} autoComplete="off" autoCapitalize="off" disabled={props.saving}
                    aria-invalid={props.saveError ? true : undefined} aria-describedby={props.saveError ? 'hub-ssh-hint hub-ssh-error' : 'hub-ssh-hint'} onChange={e => props.onAddress(e.target.value)} />
                  <p id="hub-ssh-hint" className="studio-muted hubphone__hint">Example: xerxes@203.0.113.10</p>
                </div>
                <div className="hubphone__row">
                  <div className="hubphone__actions">
                    <button type="submit" className={connected && savedMode === 'remote' ? 'btn' : 'btn btn--solid'} disabled={props.saving || props.address.trim() === ''}>{props.saving ? 'Checking the Hub…' : status.target === null ? 'Save and connect' : 'Save'}</button>
                  </div>
                  {connected && savedMode === 'remote' && props.onOpenWeb ? <button type="button" className="btn" onClick={() => props.onOpenWeb?.(status.origin!)}>Open Hub web app</button> : null}
                </div>
                {props.saveError ? <p id="hub-ssh-error" role="alert" className="action-card__error">{props.saveError}</p> : null}
              </form>
              {!connected || savedMode !== 'remote' ? <p className="studio-muted hubphone__empty-note">No Hub is saved on {machine} yet.</p> : (
                <dl className="hubphone__facts">
                  <dt>Web address</dt><dd>{displayOrigin(status.origin!)}</dd>
                  {effectiveRelayOrigin !== null ? <><dt>E2EE relay</dt><dd>{displayOrigin(effectiveRelayOrigin)}</dd></> : null}
                  {status.hubVersion !== null ? <><dt>Version</dt><dd>{status.hubVersion}</dd></> : null}
                  {status.fingerprint !== null ? <><dt>Key</dt><dd className="hubphone__mono">{status.fingerprint}</dd></> : null}
                </dl>
              )}
            </>}
          </div>
          </SettingsSection>
          {connected ? <>
            <SettingsSection title="Linked projects" description="Link this computer and see which projects are online">
            <div className="hubphone__card hubphone__block">
              <div className="hubphone__row">
                <div>
                  <div className="hubphone__subhead"><strong>{machineTitle}</strong><span className="hubphone__pill">{status.linkedMachineId !== null ? 'Linked' : 'Unlinked'}</span></div>
                  <p className="studio-muted">{status.linkedMachineId !== null ? `Linked to the Hub as ${status.linkedMachineId}. Every project on ${machine} is connected automatically.` : `Not linked yet. Linking connects every project on ${machine} to the Hub.`}</p>
                </div>
                <button type="button" className={status.linkedMachineId === null ? 'btn btn--solid' : 'btn'} disabled={link.phase === 'running'} onClick={props.onLink}>{link.phase === 'running' ? 'Linking…' : status.linkedMachineId !== null ? `Link ${machine} again` : `Link ${machine}`}</button>
              </div>
              {link.phase === 'running' ? <ul className="hubphone__progress" role="status" aria-label="Link progress">{link.lines.length === 0 ? <li>Starting…</li> : link.lines.map((line, i) => <li key={`${i}:${line}`}>{line}</li>)}</ul> : null}
              {link.phase === 'error' ? <p role="alert" className="action-card__error">{link.message}</p> : null}
              {status.linkedMachineId !== null || machines.machines.length > 0 || machines.error ? (
                <MachineList view={machines} onRefresh={props.onRefreshMachines} {...(savedMode === 'local' && props.onSyncSsh ? { onSyncSsh: props.onSyncSsh } : {})} {...(props.syncingSsh === undefined ? {} : { syncingSsh: props.syncingSsh })} {...(props.syncSshNote === undefined ? {} : { syncSshNote: props.syncSshNote })} />
              ) : null}
            </div>
            </SettingsSection>
            <SettingsSection title="Phone pairing" description="Pair a phone to follow tasks, start new ones, and talk to Xerxes">
            <div className="hubphone__card hubphone__block">
              {dualMode || effectiveRelayOrigin !== null ? <div className="hubphone__subhead"><span className="hubphone__pill">{dualMode ? 'Dual mode' : 'Via E2EE Relay'}</span></div> : null}
                <form className="hubphone__pair-controls" onSubmit={e => { e.preventDefault(); if (pair.phase !== 'creating' && canPairPhone) props.onPair() }}>
                  {dualMode && props.onPairTransport !== undefined ? <div className="field"><span>Phone pairing transport</span><SettingsChoices label="Phone pairing transport" value={props.pairTransport ?? 'direct'} disabled={pair.phase === 'creating'} options={pairingTransports} onChange={t => props.onPairTransport?.(t)} /></div> : null}
                  {props.onDeviceLabel ? <div className="field">
                    <label htmlFor="hub-phone-label">Phone label</label>
                    <input id="hub-phone-label" className="hubphone__label-input" type="text" value={props.deviceLabel ?? 'Phone'} maxLength={40} disabled={pair.phase === 'creating'} onChange={e => props.onDeviceLabel?.(e.target.value)} />
                  </div> : null}
                  <button type="submit" className={status.linkedMachineId !== null && pair.phase === 'idle' ? 'btn btn--solid' : 'btn'} disabled={pair.phase === 'creating' || !canPairPhone}>{pair.phase === 'creating' ? 'Creating link…' : pair.phase === 'idle' ? 'Pair a phone' : 'New pairing link'}</button>
                </form>
              {!canPairPhone ? <p className="studio-muted hubphone__hint">In Phone access, turn on Tailscale or add a Cloudflare relay before pairing.</p> : null}
              {pair.phase === 'ready' ? <PairingBlock pairing={pair.pairing} confirming={pair.confirming} {...(pair.error === undefined ? {} : { error: pair.error })} onConfirm={props.onConfirm} /> : null}
              {pair.phase === 'confirmed' ? <p role="status" className="notice">Phone paired. It can open the Hub now.</p> : null}
              {pair.phase === 'error' ? <p role="alert" className="action-card__error">{pair.message}</p> : null}
              {devices && (devices.phase !== 'idle' || devices.devices.length > 0 || devices.error) ? <DevicesList view={devices} {...(props.onRefreshDevices ? { onRefresh: props.onRefreshDevices } : {})} {...(props.onRevokeDevice ? { onRevoke: props.onRevokeDevice } : {})} /> : null}
            </div>
            </SettingsSection>
            {(activeMode === 'local' && savedMode === 'local' || props.relay && props.onRelayEnable && props.onRelayUrl) ? <SettingsSection title="Phone access" description="Choose how phones reach the Hub away from this computer">
              {activeMode === 'local' && savedMode === 'local' ? <div className="hubphone__card hubphone__block">
                <SettingsSwitchRow title="Tailscale" description="Let phones connect to the Hub with Tailscale Serve" checked={tailscaleActive}
                  busy={props.tailscaleBusy === true} disabled={tailscaleActive ? !props.onTailscaleDisable : !props.onTailscaleEnable}
                  status={props.tailscaleBusy ? tailscaleActive ? 'Disabling Tailscale…' : 'Enabling Tailscale…' : tailscaleActive ? `On · ${displayOrigin(effectiveTailscaleOrigin)}` : 'Off'}
                  onChange={next => next ? props.onTailscaleEnable?.() : props.onTailscaleDisable?.()} />
                {props.tailscaleApprovalUrl ? (
                  <div role="status" className="notice hubphone__row">
                    <span>{props.tailscaleNote ?? 'Tailscale Serve needs a one-time approval in your browser.'} Then turn on Tailscale again.</span>
                    {props.onOpenWeb ? <button type="button" className="btn btn--solid" onClick={() => props.onOpenWeb?.(props.tailscaleApprovalUrl!)}>Approve Tailscale Serve</button> : null}
                  </div>
                ) : props.tailscaleNote ? <p role="status" className="notice">{props.tailscaleNote}</p> : null}
              </div> : null}
              {props.relay !== undefined && props.onRelayEnable !== undefined && props.onRelayUrl !== undefined ? (
                <RelayCard relay={props.relay} relayUrl={props.relayUrl ?? ''} onRelayUrl={props.onRelayUrl} onEnable={props.onRelayEnable}
                  {...(props.onRelayDisable ? { onDisable: props.onRelayDisable } : {})} {...(props.onRelayRotate ? { onRotate: props.onRelayRotate } : {})} />
              ) : null}
            </SettingsSection> : null}
          </> : null}
          {(activeMode === 'local' ? savedMode === 'local' : status.target !== null) ? <SettingsSection title="Remove Hub" description="Clear this Hub connection from Xerxes on this computer">
            <div className="hubphone__actions">{forgetControl}</div>
          </SettingsSection> : null}
        </>}
    </section>
  )
}

/** The panel wired to the desktop's main process. */
export function HubPhoneCard(): ReactElement {
  const api = useMemo(() => windowCockpitApi(), []), alive = useAliveRef()
  const [status, setStatus] = useState<CockpitStatus | undefined>(undefined), [selectedMode, setSelectedMode] = useState<HubMode>('remote')
  const [address, setAddress] = useState(''), [relayUrl, setRelayUrl] = useState(''), [deviceLabel, setDeviceLabel] = useState('Phone')
  const [pairTransport, setPairTransport] = useState<PairTransport>('direct')
  const [saving, setSaving] = useState(false), [saveError, setSaveError] = useState<string | undefined>(undefined)
  const [localStatus, setLocalStatus] = useState<CockpitLocalStatus | null>(null), [localBusy, setLocalBusy] = useState(false)
  const [tailscaleBusy, setTailscaleBusy] = useState(false), [tailscaleNote, setTailscaleNote] = useState<string | undefined>(undefined), [tailscaleApprovalUrl, setTailscaleApprovalUrl] = useState<string | undefined>(undefined)
  const [relay, setRelay] = useState<RelayView>({ phase: 'idle', status: null }), [link, setLink] = useState<LinkState>({ phase: 'idle' })
  const [machines, setMachines] = useState<MachinesView>({ phase: 'idle', machines: [] }), [syncingSsh, setSyncingSsh] = useState(false), [syncSshNote, setSyncSshNote] = useState<string | undefined>(undefined)
  const [devices, setDevices] = useState<DevicesView>({ phase: 'idle', devices: [] }), [pair, setPair] = useState<PairState>({ phase: 'idle' })

  const loadMachines = useCallback(async () => {
    if (!api) return
    setMachines(p => ({ phase: 'loading', machines: p.machines }))
    const r = await cockpitCall(api, 'machines')
    if (alive.current) setMachines(r.ok ? { phase: 'ready', machines: r.machines } : { phase: 'error', machines: [], error: r.message })
  }, [api, alive])
  const loadDevices = useCallback(async () => {
    if (!api) return
    setDevices(p => ({ phase: 'loading', devices: p.devices }))
    const r = await cockpitCall(api, 'devices')
    if (alive.current) setDevices(r.ok ? { phase: 'ready', devices: r.devices } : { phase: 'error', devices: [], error: r.message })
  }, [api, alive])
  const loadLocalStatus = useCallback(async () => { if (!api) return; const r = await cockpitCall(api, 'localStatus'); if (alive.current && r.ok) setLocalStatus(r.local) }, [api, alive])
  const loadRelayStatus = useCallback(async () => {
    if (!api) return
    setRelay(p => ({ phase: 'loading', status: p.status }))
    const r = await cockpitCall(api, 'relayStatus')
    if (!alive.current) return
    if (!r.ok) { setRelay(p => ({ phase: 'error', status: p.status, error: r.message })); return }
    setStatus(r.status); setRelay({ phase: 'ready', status: r.relay })
    if (r.relay.relayOrigin !== null) setRelayUrl(r.relay.relayOrigin)
    if (r.relay.enabled && !r.relay.dualMode) setPairTransport('relay')
  }, [api, alive])

  useEffect(() => {
    if (!api) return undefined
    let cancelled = false
    void cockpitCall(api, 'status').then(r => {
      if (cancelled) return
      if (!r.ok) { setStatus(EMPTY_STATUS); setSaveError(r.message); return }
      setStatus(r.status); setSelectedMode(r.status.mode === 'local' ? 'local' : 'remote'); setAddress(r.status.target ?? ''); setRelayUrl(r.status.relayOrigin ?? '')
      if (r.status.linkedMachineId !== null) void loadMachines()
      if (isHubConfigured(r.status)) { void loadDevices(); void loadRelayStatus(); if (r.status.mode === 'local') void loadLocalStatus() }
    })
    return () => { cancelled = true }
  }, [api, loadMachines, loadDevices, loadRelayStatus, loadLocalStatus])
  useEffect(() => api?.onProgress(p => { setLink(prev => (prev.phase === 'running' ? { phase: 'running', lines: [...prev.lines, p.line].slice(-6) } : prev)) }), [api])

  const syncSshHosts = async () => {
    if (!api) return
    setSyncingSsh(true); setSyncSshNote(undefined)
    const r = await cockpitCall(api, 'syncSsh')
    if (!alive.current) return
    setSyncingSsh(false)
    if (!r.ok) { setMachines(p => ({ phase: 'error', machines: p.machines, error: r.message })); return }
    setMachines({ phase: 'ready', machines: r.machines })
    const hosts = r.totalSaved === 1 ? 'host' : 'hosts'
    setSyncSshNote(r.totalSaved === 0 ? 'No saved SSH hosts found in ~/.xerxes/machines.json.' : r.syncedCount === 0 ? `Checked ${r.totalSaved} saved SSH ${hosts}; none had a running Xerxes daemon right now.` : `Synced ${r.syncedCount} of ${r.totalSaved} saved SSH ${hosts}. Projects will appear automatically.`)
    emitHubChanged()
  }
  const save = async () => {
    if (!api) return
    setSaving(true); setSaveError(undefined)
    const r = await cockpitCall(api, 'save', { target: address })
    if (!alive.current) return
    setSaving(false)
    if (!r.ok) { setSaveError(r.message); return }
    setStatus(r.status); setSelectedMode('remote'); setAddress(r.status.target ?? address); setRelayUrl(r.status.relayOrigin ?? ''); setLocalStatus(null); setLink({ phase: 'idle' }); setPair({ phase: 'idle' })
    if (r.status.linkedMachineId !== null) void loadMachines(); else setMachines({ phase: 'idle', machines: [] })
    if (isHubConfigured(r.status)) { void loadDevices(); void loadRelayStatus() } else { setDevices({ phase: 'idle', devices: [] }); setRelay({ phase: 'idle', status: null }) }
    emitHubChanged()
  }
  const setupLocal = async () => {
    if (!api) return
    setSaving(true); setSaveError(undefined); setTailscaleNote(undefined); setTailscaleApprovalUrl(undefined)
    const trimmed = relayUrl.trim(), r = await cockpitCall(api, 'setupLocal', trimmed ? { relayOrigin: trimmed } : {})
    if (!alive.current) return
    setSaving(false)
    if (!r.ok) { setSaveError(r.message); return }
    setStatus(r.status); setSelectedMode('local'); setRelayUrl(r.relay.relayOrigin ?? trimmed); setRelay({ phase: 'ready', status: r.relay })
    setLocalStatus({ running: r.running, pid: null, httpReady: r.running, workspaceCount: r.machines.length })
    setTailscaleApprovalUrl(r.tailscaleApprovalUrl ?? undefined); setTailscaleNote(r.tailscaleNote ?? undefined); setLink({ phase: 'idle' }); setPair({ phase: 'idle' })
    if (r.relay.enabled && !r.relay.dualMode) setPairTransport('relay')
    setMachines(r.machinesError === null ? { phase: 'ready', machines: r.machines } : { phase: 'error', machines: [], error: r.machinesError })
    void loadDevices(); void loadLocalStatus(); emitHubChanged()
  }
  const runTailscale = async (enable: boolean) => {
    if (!api) return
    setTailscaleBusy(true); setSaveError(undefined); setTailscaleNote(undefined); setTailscaleApprovalUrl(undefined)
    if (enable) {
      const r = await cockpitCall(api, 'tailscaleEnable')
      if (!alive.current) return
      setTailscaleBusy(false)
      if (!r.ok) { setSaveError(r.message); return }
      setStatus(r.status); setPair({ phase: 'idle' }); setTailscaleApprovalUrl(r.tailscale.approvalUrl ?? undefined)
      setTailscaleNote(r.tailscale.note ?? (r.tailscale.active ? `Tailscale Serve active at ${displayOrigin(r.tailscale.tailscaleOrigin!)}.` : undefined))
    } else {
      const r = await cockpitCall(api, 'tailscaleDisable')
      if (!alive.current) return
      setTailscaleBusy(false)
      if (!r.ok) { setSaveError(r.message); return }
      setStatus(r.status); setPair({ phase: 'idle' }); setTailscaleNote('Tailscale Serve disabled for this local Hub.')
    }
    void loadRelayStatus(); emitHubChanged()
  }
  const runLocalPower = async (start: boolean) => {
    if (!api) return
    setLocalBusy(true); setSaveError(undefined)
    if (start) {
      const r = await cockpitCall(api, 'localStart')
      if (!alive.current) return
      setLocalBusy(false)
      if (!r.ok) { setSaveError(r.message); return }
      setLocalStatus(r.local); setStatus(r.status); void loadMachines()
    } else {
      const r = await cockpitCall(api, 'localStop')
      if (!alive.current) return
      setLocalBusy(false)
      if (!r.ok) { setSaveError(r.message); return }
      setLocalStatus(r.local)
    }
    emitHubChanged()
  }
  const runRelayAction = async (action: 'relayEnable' | 'relayDisable' | 'relayRotate', params: Record<string, unknown>, notice: (restarted: boolean) => string, emit = true) => {
    if (!api) return
    setRelay(p => ({ phase: 'saving', status: p.status }))
    const r = await cockpitCall(api, action, params)
    if (!alive.current) return
    if (!r.ok) { setRelay(p => ({ phase: 'error', status: p.status, error: r.message })); return }
    setStatus(r.status); setPair({ phase: 'idle' })
    if (action === 'relayEnable') { setRelayUrl(r.relay.relayOrigin ?? relayUrl.trim()); if (r.relay.enabled && !r.relay.dualMode) setPairTransport('relay') }
    else if (action === 'relayDisable') setPairTransport('direct')
    setRelay({ phase: 'ready', status: r.relay, notice: notice(r.restarted) })
    if (emit) emitHubChanged()
  }
  const forget = async () => {
    if (!api) return
    const r = await cockpitCall(api, 'forget')
    if (!alive.current) return
    if (!r.ok) { setSaveError(r.message); return }
    setStatus(r.status); setAddress(''); setRelayUrl(''); setSaveError(undefined); setLocalStatus(null)
    setRelay({ phase: 'idle', status: null }); setLink({ phase: 'idle' }); setPair({ phase: 'idle' }); setMachines({ phase: 'idle', machines: [] }); setDevices({ phase: 'idle', devices: [] }); emitHubChanged()
  }
  const linkMac = async () => {
    if (!api || !status || (status.mode !== 'local' && status.target === null)) return
    setLink({ phase: 'running', lines: [] })
    const r = await cockpitCall(api, 'link', status.mode === 'local' ? {} : { target: status.target })
    if (!alive.current) return
    if (!r.ok) { setLink({ phase: 'error', message: r.message }); return }
    setStatus(r.status); setLink({ phase: 'idle' })
    setMachines(r.machinesError === null ? { phase: 'ready', machines: r.machines } : { phase: 'error', machines: [], error: r.machinesError })
  }
  const pairPhone = async () => {
    if (!api) return
    setPair({ phase: 'creating' })
    const relayInfo = relay.status, hasRelay = (relayInfo?.relayOrigin ?? status?.relayOrigin ?? null) !== null
    const via: PairTransport | undefined = relayInfo?.dualMode === true ? pairTransport : hasRelay && status?.mode === 'local' && (relayInfo?.tailscaleOrigin ?? status?.tailscaleOrigin ?? null) === null ? 'relay' : undefined
    const r = await cockpitCall(api, 'pair', { label: deviceLabel.trim() || 'Phone', ...(via === undefined ? {} : { via }) })
    if (alive.current) setPair(r.ok ? { phase: 'ready', pairing: r.pairing, confirming: false } : { phase: 'error', message: r.message })
  }
  const confirm = async (pairingId: string, code: string) => {
    if (!api) return
    setPair(p => (p.phase === 'ready' ? { phase: 'ready', pairing: p.pairing, confirming: true } : p))
    const r = await cockpitCall(api, 'confirm', { pairingId, code })
    if (!alive.current) return
    setPair(p => r.ok ? { phase: 'confirmed', deviceId: r.deviceId } : p.phase === 'ready' ? { phase: 'ready', pairing: p.pairing, confirming: false, error: r.message } : p)
    if (r.ok) void loadDevices()
  }
  const revokeDevice = async (deviceId: string) => {
    if (!api) return
    setDevices(p => ({ ...p, revokingId: deviceId }))
    const r = await cockpitCall(api, 'revokeDevice', { deviceId })
    if (!alive.current) return
    if (!r.ok) { setDevices(p => ({ phase: 'ready', devices: p.devices, error: r.message })); return }
    void loadDevices()
  }
  const openWeb = useCallback((origin: string) => { void window.xerxes?.openExternal?.(origin).catch(() => undefined) }, [])

  return (
    <HubPhoneView
      available={api !== undefined} status={api === undefined ? EMPTY_STATUS : status} selectedMode={selectedMode}
      onSelectMode={m => { setSelectedMode(m); setSaveError(undefined) }} address={address} onAddress={setAddress} saving={saving}
      {...(saveError === undefined ? {} : { saveError })} onSave={() => { void save() }} onSetupLocal={() => { void setupLocal() }} onForget={() => { void forget() }}
      localStatus={localStatus} localBusy={localBusy} onLocalStart={() => { void runLocalPower(true) }} onLocalStop={() => { void runLocalPower(false) }}
      tailscaleBusy={tailscaleBusy} {...(tailscaleNote === undefined ? {} : { tailscaleNote })} {...(tailscaleApprovalUrl === undefined ? {} : { tailscaleApprovalUrl })}
      onTailscaleEnable={() => { void runTailscale(true) }} onTailscaleDisable={() => { void runTailscale(false) }} relayUrl={relayUrl} onRelayUrl={setRelayUrl} relay={relay}
      onRelayEnable={() => { void runRelayAction('relayEnable', { relayOrigin: relayUrl.trim() }, ok => ok ? 'E2EE relay enabled and Hub restarted.' : 'E2EE relay saved. Restart the Hub to apply.') }}
      onRelayDisable={() => { void runRelayAction('relayDisable', {}, ok => ok ? 'E2EE relay disabled and Hub restarted.' : 'E2EE relay disabled. Restart the Hub to apply.') }}
      onRelayRotate={() => { void runRelayAction('relayRotate', {}, ok => ok ? 'E2EE keys rotated and Hub restarted. Re-pair relay phones below.' : 'E2EE keys rotated. Restart the Hub and re-pair relay phones.', false) }}
      link={link} onLink={() => { void linkMac() }} machines={machines} onRefreshMachines={() => { void loadMachines() }}
      syncingSsh={syncingSsh} {...(syncSshNote === undefined ? {} : { syncSshNote })} onSyncSsh={() => { void syncSshHosts() }}
      pair={pair} onPair={() => { void pairPhone() }} onConfirm={(id, code) => { void confirm(id, code) }}
      pairTransport={pairTransport} onPairTransport={setPairTransport} deviceLabel={deviceLabel} onDeviceLabel={setDeviceLabel}
      devices={devices} onRefreshDevices={() => { void loadDevices() }} onRevokeDevice={id => { void revokeDevice(id) }} onOpenWeb={openWeb}
    />
  )
}
