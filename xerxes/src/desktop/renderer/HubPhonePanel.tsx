// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import {
  displayOrigin, isHubConfigured,
  type CockpitDevice, type CockpitLocalStatus, type CockpitMachine, type CockpitPairing, type CockpitRelayStatus, type CockpitStatus, type HubMode, type PairTransport,
} from '../hubShared.js'
import { CopyButton } from './CopyButton.js'
import { HUB_CHANGED_EVENT, cockpitCall, windowCockpitApi } from './hubClient.js'
import { localMachineLabel } from './runModeView.js'

/**
 * Settings → "Hub & phone". Multi-mode cockpit for running a local Hub right
 * on this computer (with an E2EE Cloudflare Worker relay, Tailscale, or both)
 * OR connecting to a remote Hub server over SSH, inspecting its fleet of
 * machines & projects, pairing phones with a custom label, and revoking paired
 * devices.
 *
 * Every action runs in the desktop's main process; this view only renders
 * validated, secret-free metadata (and renders QR codes strictly as inert
 * base64 `<img>` elements — never inline `<svg>`).
 */

export type LinkState =
  | { readonly phase: 'idle' }
  | { readonly phase: 'running'; readonly lines: readonly string[] }
  | { readonly phase: 'error'; readonly message: string }

export interface MachinesView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'error'
  readonly machines: readonly CockpitMachine[]
  readonly error?: string
}

export interface DevicesView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'error'
  readonly devices: readonly CockpitDevice[]
  readonly error?: string
  readonly revokingId?: string
}

export interface RelayView {
  readonly phase: 'idle' | 'loading' | 'ready' | 'saving' | 'error'
  readonly status: CockpitRelayStatus | null
  readonly error?: string
  readonly notice?: string
}

export type PairState =
  | { readonly phase: 'idle' }
  | { readonly phase: 'creating' }
  | { readonly phase: 'ready'; readonly pairing: CockpitPairing; readonly confirming: boolean; readonly error?: string }
  | { readonly phase: 'confirmed'; readonly deviceId: string }
  | { readonly phase: 'error'; readonly message: string }

export const EMPTY_STATUS: CockpitStatus = {
  target: null, origin: null, wsUrl: null, fingerprint: null, hubVersion: null, linkedMachineId: null, hasSession: false,
}

const HEALTH_TEXT: Readonly<Record<string, string>> = {
  online: 'Online',
  connecting: 'Connecting',
  stale: 'Not responding',
  offline: 'Offline',
  needs_operator: 'Needs attention',
}

export function healthText(health: string): string {
  return HEALTH_TEXT[health] ?? 'Unknown'
}

const DEVICE_STATUS_TEXT: Readonly<Record<string, string>> = {
  active: 'Active',
  pending: 'Pending',
  revoked: 'Revoked',
  expired: 'Expired',
  offline: 'Offline',
}

/** Human-readable device status label for paired devices. */
export function deviceStatusText(status: string): string {
  const mapped = DEVICE_STATUS_TEXT[status]
  if (mapped) return mapped
  const cleaned = status.replace(/[_-]+/g, ' ').trim()
  return cleaned ? cleaned[0]!.toUpperCase() + cleaned.slice(1) : 'Unknown'
}

export interface HubPhoneViewProps {
  /** False outside the desktop app (no cockpit bridge). */
  readonly available: boolean
  /** `undefined` while the saved address is being read. */
  readonly status: CockpitStatus | undefined
  /** Which setup tab is selected ('local' = this computer, 'remote' = SSH Hub server). */
  readonly selectedMode?: HubMode
  readonly onSelectMode?: (mode: HubMode) => void
  readonly address: string
  readonly onAddress: (value: string) => void
  readonly saving: boolean
  readonly saveError?: string
  readonly onSave: () => void
  readonly onSetupLocal?: () => void
  readonly onForget: () => void
  readonly localStatus?: CockpitLocalStatus | null
  readonly localBusy?: boolean
  readonly onLocalStart?: () => void
  readonly onLocalStop?: () => void
  readonly tailscaleBusy?: boolean
  readonly tailscaleNote?: string
  readonly tailscaleApprovalUrl?: string
  readonly onTailscaleEnable?: () => void
  readonly onTailscaleDisable?: () => void
  readonly relayUrl?: string
  readonly onRelayUrl?: (value: string) => void
  readonly relay?: RelayView
  readonly onRelayEnable?: () => void
  readonly onRelayDisable?: () => void
  readonly onRelayRotate?: () => void
  readonly link: LinkState
  readonly onLink: () => void
  readonly machines: MachinesView
  readonly onRefreshMachines: () => void
  readonly syncingSsh?: boolean
  readonly syncSshNote?: string
  readonly onSyncSsh?: () => void
  readonly pair: PairState
  readonly onPair: () => void
  readonly onConfirm: (pairingId: string, code: string) => void
  readonly pairTransport?: PairTransport
  readonly onPairTransport?: (transport: PairTransport) => void
  readonly deviceLabel?: string
  readonly onDeviceLabel?: (value: string) => void
  readonly devices?: DevicesView
  readonly onRefreshDevices?: () => void
  readonly onRevokeDevice?: (deviceId: string) => void
  readonly onOpenWeb?: (origin: string) => void
}

function summarizeFleet(machines: readonly CockpitMachine[]): { totalMachines: number; totalProjects: number; onlineProjects: number } {
  let totalProjects = 0
  let onlineProjects = 0
  for (const machine of machines) {
    totalProjects += machine.projects.length
    for (const project of machine.projects) {
      if (project.health === 'online') onlineProjects += 1
    }
  }
  return { totalMachines: machines.length, totalProjects, onlineProjects }
}

function formatExpiry(iso: string): string | null {
  const ms = Date.parse(iso)
  if (!Number.isFinite(ms)) return null
  return new Date(ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
}

function MachineList({
  view,
  onRefresh,
  onSyncSsh,
  syncingSsh,
  syncSshNote,
}: {
  readonly view: MachinesView
  readonly onRefresh: () => void
  readonly onSyncSsh?: () => void
  readonly syncingSsh?: boolean
  readonly syncSshNote?: string
}): ReactElement {
  const summary = summarizeFleet(view.machines)
  return (
    <div className="hubphone__machines" aria-label="Machines on this Hub">
      <div className="hubphone__row">
        <div className="hubphone__subhead">
          <strong>Machines and projects</strong>
          {view.phase === 'ready' && summary.totalMachines > 0 ? (
            <span className="hubphone__pill">
              {summary.totalMachines} {summary.totalMachines === 1 ? 'machine' : 'machines'} · {summary.onlineProjects}/{summary.totalProjects} online
            </span>
          ) : null}
        </div>
        <div className="hubphone__actions">
          {onSyncSsh ? (
            <button type="button" className="btn" disabled={syncingSsh === true || view.phase === 'loading'} onClick={onSyncSsh}>
              {syncingSsh ? 'Syncing SSH…' : 'Sync SSH hosts'}
            </button>
          ) : null}
          <button type="button" className="btn" disabled={view.phase === 'loading' || syncingSsh === true} onClick={onRefresh}>
            {view.phase === 'loading' ? 'Refreshing…' : 'Refresh'}
          </button>
        </div>
      </div>
      {syncSshNote ? <p role="status" className="notice">{syncSshNote}</p> : null}
      {view.error ? <p role="alert" className="action-card__error">{view.error}</p> : null}
      {view.phase === 'ready' && view.machines.length === 0 ? <p className="studio-muted">The Hub has no machines yet.</p> : null}
      <ul className="hubphone__list">
        {view.machines.map(machine => {
          const onlineCount = machine.projects.filter(p => p.health === 'online').length
          return (
            <li key={machine.id} className="hubphone__machine-card">
              <div className="hubphone__machine-head">
                <p className="hubphone__machine">{machine.label}{machine.discover ? ' · all projects' : ''}</p>
                <span className="hubphone__pill">
                  {machine.projects.length === 0 ? 'Idle' : `${onlineCount}/${machine.projects.length} online`}
                </span>
              </div>
              {machine.projects.length === 0 ? <p className="studio-muted">No projects found yet. They appear as soon as a task runs there.</p> : (
                <ul className="hubphone__projects">
                  {machine.projects.map(project => (
                    <li key={project.workspaceId} className="hubphone__project-row" title={project.projectDir || undefined}>
                      <span className="hubphone__project-name">
                        <span className={`hubphone__dot hubphone__dot--${project.health}`} aria-hidden="true" />
                        <span>{project.label}</span>
                      </span>
                      <span className={`hubphone__health hubphone__health--${project.health}`}>{healthText(project.health)}</span>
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

function DevicesList({
  view,
  onRefresh,
  onRevoke,
}: {
  readonly view: DevicesView
  readonly onRefresh?: () => void
  readonly onRevoke?: (deviceId: string) => void
}): ReactElement {
  const [confirmingId, setConfirmingId] = useState<string | null>(null)
  const active = view.devices.filter(device => device.status !== 'revoked')
  const now = Date.now()
  return (
    <div className="hubphone__devices" aria-label="Paired devices">
      <div className="hubphone__row">
        <div className="hubphone__subhead">
          <strong>Paired devices</strong>
          {view.phase === 'ready' ? <span className="hubphone__pill">{active.length} active</span> : null}
        </div>
        {onRefresh ? (
          <button type="button" className="btn" disabled={view.phase === 'loading'} onClick={onRefresh}>
            {view.phase === 'loading' ? 'Refreshing…' : 'Refresh devices'}
          </button>
        ) : null}
      </div>
      {view.error ? <p role="alert" className="action-card__error">{view.error}</p> : null}
      {view.phase === 'ready' && active.length === 0 ? <p className="studio-muted">No paired phones or desktop sessions yet.</p> : null}
      {active.length > 0 ? (
        <ul className="hubphone__device-list">
          {active.map(device => {
            const busy = view.revokingId === device.id
            const asking = confirmingId === device.id
            return (
              <li key={device.id} className="hubphone__device-row">
                <div className="hubphone__device-info">
                  <span className="hubphone__device-title">
                    <span className={`hubphone__dot ${device.status === 'active' ? 'hubphone__dot--online' : 'hubphone__dot--connecting'}`} aria-hidden="true" />
                    <strong>{device.label}</strong>
                    <span className="hubphone__pill">{deviceStatusText(device.status)}</span>
                  </span>
                  <span className="studio-muted hubphone__device-meta">
                    {device.displayName ? `${device.displayName} · ` : ''}
                    {device.lastSeenAt ? `Last seen ${relativeTime(device.lastSeenAt, now)}` : 'Never connected yet'}
                  </span>
                </div>
                {onRevoke ? (
                  <div className="hubphone__device-actions">
                    {asking ? (
                      <>
                        <button
                          type="button"
                          className="btn btn--danger"
                          disabled={busy}
                          onClick={() => { setConfirmingId(null); onRevoke(device.id) }}
                        >
                          {busy ? 'Revoking…' : 'Confirm revoke'}
                        </button>
                        <button type="button" className="btn" disabled={busy} onClick={() => setConfirmingId(null)}>Cancel</button>
                      </>
                    ) : (
                      <button type="button" className="btn" disabled={busy} onClick={() => setConfirmingId(device.id)}>
                        {busy ? 'Revoking…' : 'Revoke'}
                      </button>
                    )}
                  </div>
                ) : null}
              </li>
            )
          })}
        </ul>
      ) : null}
    </div>
  )
}

function RelayCard({
  relay,
  relayUrl,
  onRelayUrl,
  onEnable,
  onDisable,
  onRotate,
}: {
  readonly relay: RelayView
  readonly relayUrl: string
  readonly onRelayUrl: (value: string) => void
  readonly onEnable: () => void
  readonly onDisable?: () => void
  readonly onRotate?: () => void
}): ReactElement {
  const [confirmRotate, setConfirmRotate] = useState(false)
  const info = relay.status
  const busy = relay.phase === 'saving' || relay.phase === 'loading'
  const enabled = info?.enabled === true
  const dualMode = info?.dualMode === true
  const pill = dualMode ? 'Dual mode' : enabled ? 'Enabled' : relay.phase === 'loading' ? 'Checking…' : 'Off'
  return (
    <div className="hubphone__card hubphone__block" aria-label="E2EE Cloudflare Relay">
      <div className="hubphone__row">
        <div>
          <div className="hubphone__subhead">
            <strong>E2EE Cloudflare Relay</strong>
            <span className="hubphone__pill">{pill}</span>
          </div>
          <p className="studio-muted">
            {dualMode && info?.relayOrigin && info.tailscaleOrigin
              ? `Both Tailscale (${displayOrigin(info.tailscaleOrigin)}) and your E2EE relay (${displayOrigin(info.relayOrigin)}) are active. Pair phones over either.`
              : enabled && info?.relayOrigin
                ? `Phones connect through ${displayOrigin(info.relayOrigin)} with end-to-end encryption — no Tailscale or open ports required.`
                : 'Optional: attach your Cloudflare Worker URL so phones can reach this Hub from any network without Tailscale. Works standalone or alongside Tailscale.'}
          </p>
        </div>
      </div>
      <form className="hubphone__form" onSubmit={event => { event.preventDefault(); if (!busy && relayUrl.trim() !== '') onEnable() }}>
        <div className="field">
          <label htmlFor="hub-relay-url">Cloudflare Worker URL</label>
          <input
            id="hub-relay-url"
            type="text"
            value={relayUrl}
            placeholder="https://xerxes-rc.yourname.workers.dev"
            spellCheck={false}
            autoComplete="off"
            autoCapitalize="off"
            disabled={busy}
            onChange={event => onRelayUrl(event.target.value)}
          />
        </div>
        <div className="hubphone__row">
          <div className="hubphone__actions">
            <button type="submit" className={enabled ? 'btn' : 'btn btn--solid'} disabled={busy || relayUrl.trim() === ''}>
              {relay.phase === 'saving' ? 'Applying…' : enabled ? 'Update relay' : 'Enable relay'}
            </button>
            {enabled && onDisable ? (
              <button type="button" className="btn" disabled={busy} onClick={() => { setConfirmRotate(false); onDisable() }}>
                Disable relay
              </button>
            ) : null}
            {enabled && onRotate ? (
              confirmRotate ? (
                <>
                  <button
                    type="button"
                    className="btn btn--danger"
                    disabled={busy}
                    onClick={() => { setConfirmRotate(false); onRotate() }}
                  >
                    Confirm rotate keys
                  </button>
                  <button type="button" className="btn" disabled={busy} onClick={() => setConfirmRotate(false)}>
                    Cancel
                  </button>
                </>
              ) : (
                <button type="button" className="btn" disabled={busy} onClick={() => setConfirmRotate(true)}>
                  Rotate E2EE keys
                </button>
              )
            ) : null}
          </div>
          {enabled && info?.roomId ? (
            <span className="studio-muted hubphone__mono">Room {info.roomId}</span>
          ) : null}
        </div>
      </form>
      <p className="studio-muted hubphone__hint">Deploy the included <code>relay/</code> worker once with <code>cd relay &amp;&amp; bunx wrangler deploy</code>. The relay only sees encrypted frames.</p>
      {relay.notice ? <p role="status" className="notice">{relay.notice}</p> : null}
      {relay.error ? <p role="alert" className="action-card__error">{relay.error}</p> : null}
    </div>
  )
}

function PairingBlock({ pairing, confirming, error, onConfirm }: {
  readonly pairing: CockpitPairing
  readonly confirming: boolean
  readonly error?: string
  readonly onConfirm: (pairingId: string, code: string) => void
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
          <div className="hubphone__code-card">
            <span className="studio-muted">Comparison code</span>
            <strong className="hubphone__code">{pairing.comparisonCode}</strong>
            {expiresLabel ? <span className="hubphone__pill">Expires {expiresLabel}</span> : null}
          </div>
          <p className="studio-muted">Open the link on the phone (or scan the QR code). If the phone shows the same code, confirm it here. The link works once and expires.</p>
          {pairing.confirmRequired
            ? <button type="button" className="btn btn--solid" disabled={confirming} onClick={() => onConfirm(pairing.pairingId, pairing.comparisonCode)}>{confirming ? 'Confirming…' : `Confirm code ${pairing.comparisonCode} matches`}</button>
            : <p role="status">No confirmation is needed. The phone is ready once it opens the link.</p>}
        </div>
      </div>
      <div className="field hubphone__link-field">
        <label htmlFor="hub-pair-link">Pairing link</label>
        <div className="hubphone__copy-row">
          <input id="hub-pair-link" type="text" readOnly value={pairing.url} spellCheck={false} onFocus={event => event.currentTarget.select()} />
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
  const connected = isHubConfigured(status)
  const savedMode: HubMode | null = connected ? (status?.mode === 'local' ? 'local' : 'remote') : null
  const activeMode: HubMode = props.selectedMode ?? savedMode ?? 'remote'
  const localRunning = props.localStatus === undefined || props.localStatus === null ? true : props.localStatus.running
  const relayStatus = props.relay?.status ?? null
  const effectiveRelayOrigin = relayStatus?.relayOrigin ?? status?.relayOrigin ?? null
  const effectiveTailscaleOrigin = relayStatus?.tailscaleOrigin ?? status?.tailscaleOrigin ?? (savedMode === 'remote' ? status?.origin ?? null : null)
  const dualMode = relayStatus?.dualMode ?? (effectiveRelayOrigin !== null && effectiveTailscaleOrigin !== null)
  const canPairPhone = savedMode === 'remote' || effectiveRelayOrigin !== null || effectiveTailscaleOrigin !== null
  const machine = localMachineLabel()
  const machineTitle = localMachineLabel(true)
  useEffect(() => {
    if (!connected) setConfirmForget(false)
  }, [connected])

  const badgeLive = connected && (savedMode !== 'local' || localRunning)
  const badgeText = !connected ? 'Not connected' : savedMode === 'local' && !localRunning ? 'Stopped' : 'Connected'
  const phoneAccessSummary = dualMode
    ? 'Dual mode (Tailscale + E2EE Relay)'
    : effectiveRelayOrigin !== null
      ? `E2EE Relay (${displayOrigin(effectiveRelayOrigin)})`
      : effectiveTailscaleOrigin !== null
        ? `Tailscale (${displayOrigin(effectiveTailscaleOrigin)})`
        : 'Local only — add an E2EE Relay or Tailscale for phone access'

  return (
    <section className="hubphone" aria-labelledby="hubphone-title">
      <header className="hubphone__header">
        <div className="hubphone__title-row">
          <h2 id="hubphone-title" className="modal__title">Hub &amp; phone</h2>
          {status !== undefined ? (
            <span className={`hubphone__status-badge ${badgeLive ? 'hubphone__status-badge--live' : ''}`}>
              <span className={`hubphone__dot ${badgeLive ? 'hubphone__dot--online' : 'hubphone__dot--offline'}`} aria-hidden="true" />
              {badgeText}
            </span>
          ) : null}
        </div>
        <p className="modal__sub">Connect your phone to your projects. Run a Hub on {machine} or connect to a remote Hub over SSH.</p>
      </header>

      {!available ? (
        <p role="status" className="notice">Hub &amp; phone is only available in the Xerxes desktop app.</p>
      ) : status === undefined ? (
        <p role="status" aria-busy="true">Reading the saved Hub…</p>
      ) : (
        <>
          <div className="hubphone__card">
            {props.onSelectMode !== undefined || savedMode === 'local' ? (
              <div className="hubphone__mode-row">
                <div className="seg" role="group" aria-label="Hub location">
                  <button
                    type="button"
                    className={activeMode === 'local' ? 'is-on' : ''}
                    aria-pressed={activeMode === 'local'}
                    disabled={props.saving}
                    onClick={() => props.onSelectMode?.('local')}
                  >
                    This computer
                  </button>
                  <button
                    type="button"
                    className={activeMode === 'remote' ? 'is-on' : ''}
                    aria-pressed={activeMode === 'remote'}
                    disabled={props.saving}
                    onClick={() => props.onSelectMode?.('remote')}
                  >
                    Remote server (SSH)
                  </button>
                </div>
                {savedMode !== null && savedMode !== activeMode ? (
                  <span className="studio-muted hubphone__hint">
                    Currently using {savedMode === 'local' ? machine : `SSH (${status.target})`}
                  </span>
                ) : null}
              </div>
            ) : null}

            {activeMode === 'local' ? (
              <>
                {savedMode !== 'local' ? (
                  <form className="hubphone__form" onSubmit={event => { event.preventDefault(); props.onSetupLocal?.() }}>
                    <p className="studio-muted hubphone__empty-note">
                      Runs the Hub directly on {machine} — no separate server or Tailscale required. Add your Cloudflare Worker URL for end-to-end encrypted phone access from anywhere, or leave it blank to start locally first.
                    </p>
                    <div className="field">
                      <label htmlFor="hub-local-relay-url">E2EE Cloudflare Worker URL (optional)</label>
                      <input
                        id="hub-local-relay-url"
                        aria-describedby="hub-local-relay-hint"
                        type="text"
                        value={props.relayUrl ?? ''}
                        placeholder="https://xerxes-rc.yourname.workers.dev"
                        spellCheck={false}
                        autoComplete="off"
                        autoCapitalize="off"
                        disabled={props.saving}
                        onChange={event => props.onRelayUrl?.(event.target.value)}
                      />
                      <p id="hub-local-relay-hint" className="studio-muted hubphone__hint">Deploy your Cloudflare Worker with <code>cd relay &amp;&amp; bunx wrangler deploy</code>, then paste its URL here.</p>
                    </div>
                    <div className="hubphone__row">
                      <div className="hubphone__actions">
                        <button type="submit" className="btn btn--solid" disabled={props.saving || props.onSetupLocal === undefined}>
                          {props.saving ? 'Starting local Hub…' : 'Start local Hub'}
                        </button>
                      </div>
                    </div>
                    {props.saveError ? <p id="hub-local-error" role="alert" className="action-card__error">{props.saveError}</p> : null}
                  </form>
                ) : (
                  <>
                    <div className="hubphone__row">
                      <div className="hubphone__subhead">
                        <strong>Local Hub on {machine}</strong>
                        <span className="hubphone__pill">{localRunning ? 'Running' : 'Stopped'}</span>
                      </div>
                      <div className="hubphone__actions">
                        {localRunning && props.onLocalStop ? (
                          <button type="button" className="btn hubphone__quiet-danger" disabled={props.localBusy === true} onClick={props.onLocalStop}>
                            {props.localBusy ? 'Working…' : 'Stop Hub'}
                          </button>
                        ) : !localRunning && props.onLocalStart ? (
                          <button type="button" className="btn btn--solid" disabled={props.localBusy === true} onClick={props.onLocalStart}>
                            {props.localBusy ? 'Starting…' : 'Start Hub'}
                          </button>
                        ) : null}
                        {effectiveTailscaleOrigin === null && props.onTailscaleEnable ? (
                          <button type="button" className="btn" disabled={props.tailscaleBusy === true} onClick={props.onTailscaleEnable}>
                            {props.tailscaleBusy ? 'Enabling Tailscale…' : 'Enable Tailscale'}
                          </button>
                        ) : effectiveTailscaleOrigin !== null && props.onTailscaleDisable ? (
                          <button type="button" className="btn" disabled={props.tailscaleBusy === true} onClick={props.onTailscaleDisable}>
                            {props.tailscaleBusy ? 'Disabling Tailscale…' : 'Disable Tailscale'}
                          </button>
                        ) : null}
                        {confirmForget ? (
                          <>
                            <button
                              type="button"
                              className="btn btn--danger"
                              disabled={props.saving}
                              onClick={() => { setConfirmForget(false); props.onForget() }}
                            >
                              Confirm forget
                            </button>
                            <button type="button" className="btn" disabled={props.saving} onClick={() => setConfirmForget(false)}>
                              Cancel
                            </button>
                          </>
                        ) : (
                          <button type="button" className="btn hubphone__quiet-danger" disabled={props.saving} onClick={() => setConfirmForget(true)}>
                            Forget this Hub
                          </button>
                        )}
                        {props.onOpenWeb ? (
                          <button type="button" className="btn" onClick={() => props.onOpenWeb?.(effectiveTailscaleOrigin ?? status.origin!)}>
                            Open Hub web app
                          </button>
                        ) : null}
                      </div>
                    </div>
                    {props.saveError ? <p id="hub-local-error" role="alert" className="action-card__error">{props.saveError}</p> : null}
                    {props.tailscaleApprovalUrl ? (
                      <div role="status" className="notice hubphone__row">
                        <span>{props.tailscaleNote ?? 'Tailscale Serve needs a one-time approval in your browser, then click Enable Tailscale again.'}</span>
                        {props.onOpenWeb ? (
                          <button type="button" className="btn btn--solid" onClick={() => props.onOpenWeb?.(props.tailscaleApprovalUrl!)}>
                            Approve Tailscale Serve
                          </button>
                        ) : null}
                      </div>
                    ) : props.tailscaleNote ? (
                      <p role="status" className="notice">{props.tailscaleNote}</p>
                    ) : null}
                    <dl className="hubphone__facts">
                      <dt>Local address</dt><dd>{displayOrigin(status.origin!)}</dd>
                      <dt>Phone access</dt><dd>{phoneAccessSummary}</dd>
                      {status.hubVersion !== null ? <><dt>Version</dt><dd>{status.hubVersion}</dd></> : null}
                      {status.fingerprint !== null ? <><dt>Key</dt><dd className="hubphone__mono">{status.fingerprint}</dd></> : null}
                    </dl>
                  </>
                )}
              </>
            ) : (
              <>
                <form className="hubphone__form" onSubmit={event => { event.preventDefault(); props.onSave() }}>
                  <div className="field">
                    <label htmlFor="hub-ssh-address">Hub SSH address</label>
                    <input
                      id="hub-ssh-address" type="text" value={props.address} placeholder="xerxes@203.0.113.10"
                      spellCheck={false} autoComplete="off" autoCapitalize="off" disabled={props.saving}
                      aria-invalid={props.saveError ? true : undefined}
                      {...(props.saveError ? { 'aria-describedby': 'hub-ssh-error' } : {})}
                      onChange={event => props.onAddress(event.target.value)}
                    />
                  </div>
                  <div className="hubphone__row">
                    <div className="hubphone__actions">
                      <button type="submit" className={connected && savedMode === 'remote' ? 'btn' : 'btn btn--solid'} disabled={props.saving || props.address.trim() === ''}>
                        {props.saving ? 'Checking the Hub…' : status.target === null ? 'Save and connect' : 'Save'}
                      </button>
                      {status.target !== null ? (
                        confirmForget ? (
                          <>
                            <button
                              type="button"
                              className="btn btn--danger"
                              disabled={props.saving}
                              onClick={() => { setConfirmForget(false); props.onForget() }}
                            >
                              Confirm forget
                            </button>
                            <button type="button" className="btn" disabled={props.saving} onClick={() => setConfirmForget(false)}>
                              Cancel
                            </button>
                          </>
                        ) : (
                          <button type="button" className="btn hubphone__quiet-danger" disabled={props.saving} onClick={() => setConfirmForget(true)}>
                            Forget this Hub
                          </button>
                        )
                      ) : null}
                    </div>
                    {connected && savedMode === 'remote' && props.onOpenWeb ? (
                      <button type="button" className="btn" onClick={() => props.onOpenWeb?.(status.origin!)}>Open Hub web app</button>
                    ) : null}
                  </div>
                  {props.saveError ? <p id="hub-ssh-error" role="alert" className="action-card__error">{props.saveError}</p> : null}
                </form>

                {!connected || savedMode !== 'remote' ? (
                  <p className="studio-muted hubphone__empty-note">No Hub is saved on {machine} yet.</p>
                ) : (
                  <dl className="hubphone__facts">
                    <dt>Web address</dt><dd>{displayOrigin(status.origin!)}</dd>
                    {effectiveRelayOrigin !== null ? <><dt>E2EE relay</dt><dd>{displayOrigin(effectiveRelayOrigin)}</dd></> : null}
                    {status.hubVersion !== null ? <><dt>Version</dt><dd>{status.hubVersion}</dd></> : null}
                    {status.fingerprint !== null ? <><dt>Key</dt><dd className="hubphone__mono">{status.fingerprint}</dd></> : null}
                  </dl>
                )}
              </>
            )}
          </div>

          {connected ? (
            <>
              {props.relay !== undefined && props.onRelayEnable !== undefined && props.onRelayUrl !== undefined ? (
                <RelayCard
                  relay={props.relay}
                  relayUrl={props.relayUrl ?? ''}
                  onRelayUrl={props.onRelayUrl}
                  onEnable={props.onRelayEnable}
                  {...(props.onRelayDisable ? { onDisable: props.onRelayDisable } : {})}
                  {...(props.onRelayRotate ? { onRotate: props.onRelayRotate } : {})}
                />
              ) : null}

              <div className="hubphone__card hubphone__block">
                <div className="hubphone__row">
                  <div>
                    <div className="hubphone__subhead">
                      <strong>{machineTitle}</strong>
                      <span className="hubphone__pill">{status.linkedMachineId !== null ? 'Linked' : 'Unlinked'}</span>
                    </div>
                    <p className="studio-muted">
                      {status.linkedMachineId !== null
                        ? `Linked to the Hub as ${status.linkedMachineId}. Every project on ${machine} is connected automatically.`
                        : `Not linked yet. Linking connects every project on ${machine} to the Hub.`}
                    </p>
                  </div>
                  <button type="button" className={status.linkedMachineId === null ? 'btn btn--solid' : 'btn'} disabled={link.phase === 'running'} onClick={props.onLink}>
                    {link.phase === 'running' ? 'Linking…' : status.linkedMachineId !== null ? `Link ${machine} again` : `Link ${machine}`}
                  </button>
                </div>
                {link.phase === 'running' ? (
                  <ul className="hubphone__progress" role="status" aria-label="Link progress">
                    {link.lines.length === 0 ? <li>Starting…</li> : link.lines.map((line, index) => <li key={`${index}:${line}`}>{line}</li>)}
                  </ul>
                ) : null}
                {link.phase === 'error' ? <p role="alert" className="action-card__error">{link.message}</p> : null}
                {status.linkedMachineId !== null || machines.machines.length > 0 || machines.error ? (
                  <MachineList
                    view={machines}
                    onRefresh={props.onRefreshMachines}
                    {...(savedMode === 'local' && props.onSyncSsh ? { onSyncSsh: props.onSyncSsh } : {})}
                    {...(props.syncingSsh === undefined ? {} : { syncingSsh: props.syncingSsh })}
                    {...(props.syncSshNote === undefined ? {} : { syncSshNote: props.syncSshNote })}
                  />
                ) : null}
              </div>

              <div className="hubphone__card hubphone__block">
                <div className="hubphone__row">
                  <div>
                    <div className="hubphone__subhead">
                      <strong>Phone</strong>
                      {dualMode ? <span className="hubphone__pill">Dual mode</span> : effectiveRelayOrigin !== null ? <span className="hubphone__pill">Via E2EE Relay</span> : null}
                    </div>
                    <p className="studio-muted">Pair a phone to follow tasks, start new ones, and talk to XERXES from anywhere.</p>
                  </div>
                  <form className="hubphone__pair-controls" onSubmit={event => { event.preventDefault(); if (pair.phase !== 'creating' && canPairPhone) props.onPair() }}>
                    {dualMode && props.onPairTransport !== undefined ? (
                      <div className="seg" role="group" aria-label="Phone pairing transport">
                        <button
                          type="button"
                          className={(props.pairTransport ?? 'direct') === 'direct' ? 'is-on' : ''}
                          aria-pressed={(props.pairTransport ?? 'direct') === 'direct'}
                          disabled={pair.phase === 'creating'}
                          onClick={() => props.onPairTransport?.('direct')}
                        >
                          Tailscale
                        </button>
                        <button
                          type="button"
                          className={props.pairTransport === 'relay' ? 'is-on' : ''}
                          aria-pressed={props.pairTransport === 'relay'}
                          disabled={pair.phase === 'creating'}
                          onClick={() => props.onPairTransport?.('relay')}
                        >
                          E2EE Relay
                        </button>
                      </div>
                    ) : null}
                    {props.onDeviceLabel ? (
                      <input
                        id="hub-phone-label"
                        className="hubphone__label-input"
                        type="text"
                        aria-label="Phone label"
                        value={props.deviceLabel ?? 'Phone'}
                        placeholder="Phone"
                        maxLength={40}
                        disabled={pair.phase === 'creating'}
                        onChange={event => props.onDeviceLabel?.(event.target.value)}
                      />
                    ) : null}
                    <button type="submit" className={status.linkedMachineId !== null && pair.phase === 'idle' ? 'btn btn--solid' : 'btn'} disabled={pair.phase === 'creating' || !canPairPhone}>
                      {pair.phase === 'creating' ? 'Creating link…' : pair.phase === 'idle' ? 'Pair a phone' : 'New pairing link'}
                    </button>
                  </form>
                </div>
                {!canPairPhone ? (
                  <p className="studio-muted hubphone__hint">Click Enable Tailscale above or add an E2EE Cloudflare Worker relay to pair a phone.</p>
                ) : null}
                {pair.phase === 'ready' ? <PairingBlock pairing={pair.pairing} confirming={pair.confirming} {...(pair.error === undefined ? {} : { error: pair.error })} onConfirm={props.onConfirm} /> : null}
                {pair.phase === 'confirmed' ? <p role="status" className="notice">Phone paired. It can open the Hub now.</p> : null}
                {pair.phase === 'error' ? <p role="alert" className="action-card__error">{pair.message}</p> : null}
                {devices && (devices.phase !== 'idle' || devices.devices.length > 0 || devices.error) ? (
                  <DevicesList view={devices} {...(props.onRefreshDevices ? { onRefresh: props.onRefreshDevices } : {})} {...(props.onRevokeDevice ? { onRevoke: props.onRevokeDevice } : {})} />
                ) : null}
              </div>
            </>
          ) : null}
        </>
      )}
    </section>
  )
}

/** The panel wired to the desktop's main process. */
export function HubPhoneCard(): ReactElement {
  const api = useMemo(() => windowCockpitApi(), [])
  const [status, setStatus] = useState<CockpitStatus | undefined>(undefined)
  const [selectedMode, setSelectedMode] = useState<HubMode>('remote')
  const [address, setAddress] = useState('')
  const [relayUrl, setRelayUrl] = useState('')
  const [deviceLabel, setDeviceLabel] = useState('Phone')
  const [pairTransport, setPairTransport] = useState<PairTransport>('direct')
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | undefined>(undefined)
  const [localStatus, setLocalStatus] = useState<CockpitLocalStatus | null>(null)
  const [localBusy, setLocalBusy] = useState(false)
  const [tailscaleBusy, setTailscaleBusy] = useState(false)
  const [tailscaleNote, setTailscaleNote] = useState<string | undefined>(undefined)
  const [tailscaleApprovalUrl, setTailscaleApprovalUrl] = useState<string | undefined>(undefined)
  const [relay, setRelay] = useState<RelayView>({ phase: 'idle', status: null })
  const [link, setLink] = useState<LinkState>({ phase: 'idle' })
  const [machines, setMachines] = useState<MachinesView>({ phase: 'idle', machines: [] })
  const [syncingSsh, setSyncingSsh] = useState(false)
  const [syncSshNote, setSyncSshNote] = useState<string | undefined>(undefined)
  const [devices, setDevices] = useState<DevicesView>({ phase: 'idle', devices: [] })
  const [pair, setPair] = useState<PairState>({ phase: 'idle' })
  const alive = useRef(true)
  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])

  const loadMachines = useCallback(async (): Promise<void> => {
    if (api === undefined) return
    setMachines(previous => ({ phase: 'loading', machines: previous.machines }))
    const result = await cockpitCall(api, 'machines')
    if (!alive.current) return
    setMachines(result.ok ? { phase: 'ready', machines: result.machines } : { phase: 'error', machines: [], error: result.message })
  }, [api])

  const syncSshHosts = useCallback(async (): Promise<void> => {
    if (api === undefined) return
    setSyncingSsh(true)
    setSyncSshNote(undefined)
    const result = await cockpitCall(api, 'syncSsh')
    if (!alive.current) return
    setSyncingSsh(false)
    if (!result.ok) {
      setMachines(previous => ({ phase: 'error', machines: previous.machines, error: result.message }))
      return
    }
    setMachines({ phase: 'ready', machines: result.machines })
    setSyncSshNote(
      result.totalSaved === 0
        ? 'No saved SSH hosts found in ~/.xerxes/machines.json.'
        : result.syncedCount === 0
          ? `Checked ${result.totalSaved} saved SSH ${result.totalSaved === 1 ? 'host' : 'hosts'}; none had a running Xerxes daemon right now.`
          : `Synced ${result.syncedCount} of ${result.totalSaved} saved SSH ${result.totalSaved === 1 ? 'host' : 'hosts'}. Projects will appear automatically.`,
    )
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }, [api])

  const loadDevices = useCallback(async (): Promise<void> => {
    if (api === undefined) return
    setDevices(previous => ({ phase: 'loading', devices: previous.devices }))
    const result = await cockpitCall(api, 'devices')
    if (!alive.current) return
    setDevices(result.ok ? { phase: 'ready', devices: result.devices } : { phase: 'error', devices: [], error: result.message })
  }, [api])

  const loadLocalStatus = useCallback(async (): Promise<void> => {
    if (api === undefined) return
    const result = await cockpitCall(api, 'localStatus')
    if (!alive.current) return
    if (result.ok) setLocalStatus(result.local)
  }, [api])

  const loadRelayStatus = useCallback(async (): Promise<void> => {
    if (api === undefined) return
    setRelay(previous => ({ phase: 'loading', status: previous.status }))
    const result = await cockpitCall(api, 'relayStatus')
    if (!alive.current) return
    if (!result.ok) {
      setRelay(previous => ({ phase: 'error', status: previous.status, error: result.message }))
      return
    }
    setStatus(result.status)
    setRelay({ phase: 'ready', status: result.relay })
    if (result.relay.relayOrigin !== null) setRelayUrl(result.relay.relayOrigin)
    if (result.relay.enabled && !result.relay.dualMode) setPairTransport('relay')
  }, [api])

  useEffect(() => {
    if (api === undefined) return undefined
    let cancelled = false
    void cockpitCall(api, 'status').then(result => {
      if (cancelled) return
      if (result.ok) {
        setStatus(result.status)
        setSelectedMode(result.status.mode === 'local' ? 'local' : 'remote')
        setAddress(result.status.target ?? '')
        setRelayUrl(result.status.relayOrigin ?? '')
        if (result.status.linkedMachineId !== null) void loadMachines()
        if (isHubConfigured(result.status)) {
          void loadDevices()
          void loadRelayStatus()
          if (result.status.mode === 'local') void loadLocalStatus()
        }
      } else {
        setStatus(EMPTY_STATUS)
        setSaveError(result.message)
      }
    })
    return () => { cancelled = true }
  }, [api, loadMachines, loadDevices, loadRelayStatus, loadLocalStatus])

  useEffect(() => api?.onProgress(progress => {
    setLink(previous => (previous.phase === 'running' ? { phase: 'running', lines: [...previous.lines, progress.line].slice(-6) } : previous))
  }), [api])

  const save = async (): Promise<void> => {
    if (api === undefined) return
    setSaving(true)
    setSaveError(undefined)
    const result = await cockpitCall(api, 'save', { target: address })
    if (!alive.current) return
    setSaving(false)
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setStatus(result.status)
    setSelectedMode('remote')
    setAddress(result.status.target ?? address)
    setRelayUrl(result.status.relayOrigin ?? '')
    setLocalStatus(null)
    setLink({ phase: 'idle' })
    setPair({ phase: 'idle' })
    if (result.status.linkedMachineId !== null) void loadMachines()
    else setMachines({ phase: 'idle', machines: [] })
    if (isHubConfigured(result.status)) {
      void loadDevices()
      void loadRelayStatus()
    } else {
      setDevices({ phase: 'idle', devices: [] })
      setRelay({ phase: 'idle', status: null })
    }
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const setupLocal = async (): Promise<void> => {
    if (api === undefined) return
    setSaving(true)
    setSaveError(undefined)
    setTailscaleNote(undefined)
    setTailscaleApprovalUrl(undefined)
    const trimmedRelay = relayUrl.trim()
    const result = await cockpitCall(api, 'setupLocal', trimmedRelay ? { relayOrigin: trimmedRelay } : {})
    if (!alive.current) return
    setSaving(false)
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setStatus(result.status)
    setSelectedMode('local')
    setRelayUrl(result.relay.relayOrigin ?? trimmedRelay)
    setRelay({ phase: 'ready', status: result.relay })
    setLocalStatus({ running: result.running, pid: null, httpReady: result.running, workspaceCount: result.machines.length })
    setTailscaleApprovalUrl(result.tailscaleApprovalUrl ?? undefined)
    setTailscaleNote(result.tailscaleNote ?? undefined)
    setLink({ phase: 'idle' })
    setPair({ phase: 'idle' })
    if (result.relay.enabled && !result.relay.dualMode) setPairTransport('relay')
    setMachines(result.machinesError === null ? { phase: 'ready', machines: result.machines } : { phase: 'error', machines: [], error: result.machinesError })
    void loadDevices()
    void loadLocalStatus()
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const tailscaleEnable = async (): Promise<void> => {
    if (api === undefined) return
    setTailscaleBusy(true)
    setSaveError(undefined)
    setTailscaleNote(undefined)
    setTailscaleApprovalUrl(undefined)
    const result = await cockpitCall(api, 'tailscaleEnable')
    if (!alive.current) return
    setTailscaleBusy(false)
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setStatus(result.status)
    setPair({ phase: 'idle' })
    setTailscaleApprovalUrl(result.tailscale.approvalUrl ?? undefined)
    setTailscaleNote(
      result.tailscale.note
        ?? (result.tailscale.active
          ? `Tailscale Serve active at ${displayOrigin(result.tailscale.tailscaleOrigin!)}.`
          : undefined),
    )
    void loadRelayStatus()
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const tailscaleDisable = async (): Promise<void> => {
    if (api === undefined) return
    setTailscaleBusy(true)
    setSaveError(undefined)
    setTailscaleNote(undefined)
    setTailscaleApprovalUrl(undefined)
    const result = await cockpitCall(api, 'tailscaleDisable')
    if (!alive.current) return
    setTailscaleBusy(false)
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setStatus(result.status)
    setPair({ phase: 'idle' })
    setTailscaleNote('Tailscale Serve disabled for this local Hub.')
    void loadRelayStatus()
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const localStart = async (): Promise<void> => {
    if (api === undefined) return
    setLocalBusy(true)
    setSaveError(undefined)
    const result = await cockpitCall(api, 'localStart')
    if (!alive.current) return
    setLocalBusy(false)
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setLocalStatus(result.local)
    setStatus(result.status)
    void loadMachines()
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const localStop = async (): Promise<void> => {
    if (api === undefined) return
    setLocalBusy(true)
    setSaveError(undefined)
    const result = await cockpitCall(api, 'localStop')
    if (!alive.current) return
    setLocalBusy(false)
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setLocalStatus(result.local)
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const relayEnable = async (): Promise<void> => {
    if (api === undefined) return
    setRelay(previous => ({ phase: 'saving', status: previous.status }))
    const result = await cockpitCall(api, 'relayEnable', { relayOrigin: relayUrl.trim() })
    if (!alive.current) return
    if (!result.ok) {
      setRelay(previous => ({ phase: 'error', status: previous.status, error: result.message }))
      return
    }
    setStatus(result.status)
    setRelayUrl(result.relay.relayOrigin ?? relayUrl.trim())
    setPair({ phase: 'idle' })
    if (result.relay.enabled && !result.relay.dualMode) setPairTransport('relay')
    setRelay({
      phase: 'ready',
      status: result.relay,
      notice: result.restarted
        ? 'E2EE relay enabled and Hub restarted.'
        : 'E2EE relay saved. Restart the Hub to apply.',
    })
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const relayDisable = async (): Promise<void> => {
    if (api === undefined) return
    setRelay(previous => ({ phase: 'saving', status: previous.status }))
    const result = await cockpitCall(api, 'relayDisable')
    if (!alive.current) return
    if (!result.ok) {
      setRelay(previous => ({ phase: 'error', status: previous.status, error: result.message }))
      return
    }
    setStatus(result.status)
    setPair({ phase: 'idle' })
    setPairTransport('direct')
    setRelay({
      phase: 'ready',
      status: result.relay,
      notice: result.restarted
        ? 'E2EE relay disabled and Hub restarted.'
        : 'E2EE relay disabled. Restart the Hub to apply.',
    })
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const relayRotate = async (): Promise<void> => {
    if (api === undefined) return
    setRelay(previous => ({ phase: 'saving', status: previous.status }))
    const result = await cockpitCall(api, 'relayRotate')
    if (!alive.current) return
    if (!result.ok) {
      setRelay(previous => ({ phase: 'error', status: previous.status, error: result.message }))
      return
    }
    setStatus(result.status)
    setPair({ phase: 'idle' })
    setRelay({
      phase: 'ready',
      status: result.relay,
      notice: result.restarted
        ? 'E2EE keys rotated and Hub restarted. Re-pair relay phones below.'
        : 'E2EE keys rotated. Restart the Hub and re-pair relay phones.',
    })
  }

  const forget = async (): Promise<void> => {
    if (api === undefined) return
    const result = await cockpitCall(api, 'forget')
    if (!alive.current) return
    if (!result.ok) {
      setSaveError(result.message)
      return
    }
    setStatus(result.status)
    setAddress('')
    setRelayUrl('')
    setSaveError(undefined)
    setLocalStatus(null)
    setRelay({ phase: 'idle', status: null })
    setLink({ phase: 'idle' })
    setPair({ phase: 'idle' })
    setMachines({ phase: 'idle', machines: [] })
    setDevices({ phase: 'idle', devices: [] })
    window.dispatchEvent(new Event(HUB_CHANGED_EVENT))
  }

  const linkMac = async (): Promise<void> => {
    if (api === undefined || status === undefined) return
    const isLocal = status.mode === 'local'
    if (!isLocal && status.target === null) return
    setLink({ phase: 'running', lines: [] })
    const result = await cockpitCall(api, 'link', isLocal ? {} : { target: status.target })
    if (!alive.current) return
    if (!result.ok) {
      setLink({ phase: 'error', message: result.message })
      return
    }
    setStatus(result.status)
    setLink({ phase: 'idle' })
    setMachines(result.machinesError === null ? { phase: 'ready', machines: result.machines } : { phase: 'error', machines: [], error: result.machinesError })
  }

  const pairPhone = async (): Promise<void> => {
    if (api === undefined) return
    setPair({ phase: 'creating' })
    const cleanLabel = deviceLabel.trim() || 'Phone'
    const relayInfo = relay.status
    const hasRelay = (relayInfo?.relayOrigin ?? status?.relayOrigin ?? null) !== null
    const isDual = relayInfo?.dualMode === true
    const via: PairTransport | undefined = isDual ? pairTransport : hasRelay && status?.mode === 'local' && (relayInfo?.tailscaleOrigin ?? status?.tailscaleOrigin ?? null) === null ? 'relay' : undefined
    const result = await cockpitCall(api, 'pair', { label: cleanLabel, ...(via === undefined ? {} : { via }) })
    if (!alive.current) return
    setPair(result.ok ? { phase: 'ready', pairing: result.pairing, confirming: false } : { phase: 'error', message: result.message })
  }

  const confirm = async (pairingId: string, code: string): Promise<void> => {
    if (api === undefined) return
    setPair(previous => (previous.phase === 'ready' ? { phase: 'ready', pairing: previous.pairing, confirming: true } : previous))
    const result = await cockpitCall(api, 'confirm', { pairingId, code })
    if (!alive.current) return
    setPair(previous => {
      if (result.ok) return { phase: 'confirmed', deviceId: result.deviceId }
      return previous.phase === 'ready' ? { phase: 'ready', pairing: previous.pairing, confirming: false, error: result.message } : previous
    })
    if (result.ok) void loadDevices()
  }

  const revokeDevice = async (deviceId: string): Promise<void> => {
    if (api === undefined) return
    setDevices(previous => ({ ...previous, revokingId: deviceId }))
    const result = await cockpitCall(api, 'revokeDevice', { deviceId })
    if (!alive.current) return
    if (!result.ok) {
      setDevices(previous => ({ phase: 'ready', devices: previous.devices, error: result.message }))
      return
    }
    void loadDevices()
  }

  const openWeb = useCallback((origin: string): void => {
    void window.xerxes?.openExternal?.(origin).catch(() => undefined)
  }, [])

  return (
    <HubPhoneView
      available={api !== undefined}
      status={api === undefined ? EMPTY_STATUS : status}
      selectedMode={selectedMode}
      onSelectMode={mode => { setSelectedMode(mode); setSaveError(undefined) }}
      address={address}
      onAddress={setAddress}
      saving={saving}
      {...(saveError === undefined ? {} : { saveError })}
      onSave={() => { void save() }}
      onSetupLocal={() => { void setupLocal() }}
      onForget={() => { void forget() }}
      localStatus={localStatus}
      localBusy={localBusy}
      onLocalStart={() => { void localStart() }}
      onLocalStop={() => { void localStop() }}
      tailscaleBusy={tailscaleBusy}
      {...(tailscaleNote === undefined ? {} : { tailscaleNote })}
      {...(tailscaleApprovalUrl === undefined ? {} : { tailscaleApprovalUrl })}
      onTailscaleEnable={() => { void tailscaleEnable() }}
      onTailscaleDisable={() => { void tailscaleDisable() }}
      relayUrl={relayUrl}
      onRelayUrl={setRelayUrl}
      relay={relay}
      onRelayEnable={() => { void relayEnable() }}
      onRelayDisable={() => { void relayDisable() }}
      onRelayRotate={() => { void relayRotate() }}
      link={link}
      onLink={() => { void linkMac() }}
      machines={machines}
      onRefreshMachines={() => { void loadMachines() }}
      syncingSsh={syncingSsh}
      {...(syncSshNote === undefined ? {} : { syncSshNote })}
      onSyncSsh={() => { void syncSshHosts() }}
      pair={pair}
      onPair={() => { void pairPhone() }}
      onConfirm={(id, code) => { void confirm(id, code) }}
      pairTransport={pairTransport}
      onPairTransport={setPairTransport}
      deviceLabel={deviceLabel}
      onDeviceLabel={setDeviceLabel}
      devices={devices}
      onRefreshDevices={() => { void loadDevices() }}
      onRevokeDevice={id => { void revokeDevice(id) }}
      onOpenWeb={openWeb}
    />
  )
}
