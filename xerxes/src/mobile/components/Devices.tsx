// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import { workspaceAvailable, type HubState } from '../../client/hubStore.js'
import type { DeviceView, WorkspaceView } from '../../client/hubTypes.js'
import { useHubState, useNow, useServices } from '../context.js'
import { healthLabel, reconnectOf, workspaceName } from '../viewModel.js'
import { Glyph } from './Glyph.js'
import { Page, RefreshButton } from './Page.js'
import { ErrorBanner, Sheet } from './Sheet.js'

const CONNECTION_LABEL: Readonly<Record<string, string>> = { live: 'Connected to Hub', connecting: 'Connecting to Hub…', replaying: 'Catching up with Hub…', reconnecting: 'Reconnecting to Hub…', closed: 'Disconnected from Hub', revoked: 'Signed out' }

function RevokeSheet({ device, onConfirm, onClose }: { readonly device: DeviceView; readonly onConfirm: () => void; readonly onClose: () => void }): ReactElement {
  return (
    <Sheet title={`Sign out ${device.label}?`} onClose={onClose}>
      <p className="hint">It loses access right away and has to be paired again.</p>
      <div className="actions">
        <button type="button" className="btn" onClick={onClose}>Keep it</button>
        <button type="button" className="btn btn-danger" onClick={onConfirm}>Sign out</button>
      </div>
    </Sheet>
  )
}

interface MachineGroup { readonly key: string; readonly label: string; readonly health: string; readonly workspaces: readonly WorkspaceView[] }

/** One entry per machine with its workspaces. A workspace the Hub does not tie to a machine stands on its own. */
export function machineGroups(state: HubState): readonly MachineGroup[] {
  const claimed = new Set(state.machines.list.flatMap(m => m.workspaceIds))
  return [
    ...state.machines.list.map(m => ({ key: `m:${m.id}`, label: m.label, health: m.health, workspaces: m.workspaceIds.flatMap(id => state.workspaces[id] ?? []) })),
    ...state.workspaceOrder.filter(id => !claimed.has(id)).flatMap(id => state.workspaces[id] ?? []).map(w => ({ key: `w:${w.id}`, label: w.label, health: w.health, workspaces: [w] })),
  ]
}

/** Says nothing while all is well. */
function Health({ health }: { readonly health: string }): ReactElement | null {
  return health === 'online' ? null : <span className="row-end">{healthLabel(health)}</span>
}

function MachineCard({ group }: { readonly group: MachineGroup }): ReactElement {
  const state = useHubState(), off = group.health === 'offline' || group.health === 'needs_operator'
  const only = group.workspaces.length === 1 ? group.workspaces[0] : undefined
  const alone = only !== undefined && workspaceName(state, only.id) === group.label
  const limit = (w: WorkspaceView): ReactElement | null => w.readOnly ? <span className="row-sub">View only until Xerxes is updated there</span> : null
  return (
    <section className="card card-rows" aria-label={group.label}>
      <div className={off ? 'row row-head is-off' : 'row row-head'}>
        <span className="mark mark-dim"><Glyph name={off ? 'cloud' : 'laptop'} /></span>
        <div className="row-text"><h3 className="row-title">{group.label}</h3>{alone ? limit(only) : null}</div>
        <Health health={group.health} />
      </div>
      {alone || group.workspaces.length === 0 ? null : (
        <ul className="rows">
          {group.workspaces.map(w => (
            <li key={w.id} className={workspaceAvailable(w) ? 'row row-nested' : 'row row-nested is-off'}>
              <span className="row-text"><span className="row-title">{workspaceName(state, w.id)}</span>{limit(w)}</span>
              {w.health === group.health ? null : <Health health={w.health} />}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

export function DevicesPage(): ReactElement {
  const state = useHubState(), now = useNow()
  const { controller } = useServices()
  const [revoking, setRevoking] = useState<DeviceView | undefined>(undefined)
  const live = state.connection.state === 'live', reconnect = reconnectOf(controller)
  useEffect(() => { if (live) void controller.loadDevices?.() }, [controller, live])

  const workspaces = state.workspaceOrder.flatMap(id => state.workspaces[id] ?? [])
  const groups = machineGroups(state)
  const { devices } = state, active = devices.list.filter(d => d.status !== 'revoked')

  return (
    <Page title="Machines and devices" subtitle={CONNECTION_LABEL[state.connection.state] ?? 'Connecting to Hub…'} back={{ name: 'you' }}
      actions={<RefreshButton busy={devices.phase === 'loading'} disabled={!live} onClick={() => { void controller.refreshInbox(); void controller.loadDevices?.() }} />}>
      <section className="section" aria-label="Machines">
        <h2 className="section-title">Machines{workspaces.length === 0 ? null : <span>{workspaces.filter(workspaceAvailable).length} of {workspaces.length} {workspaces.length === 1 ? 'workspace' : 'workspaces'} online</span>}</h2>
        {groups.length === 0 ? <p className="page-note">No machines are linked to this Hub yet.</p> : groups.map(g => <MachineCard key={g.key} group={g} />)}
      </section>
      {devices.unsupported === true ? null : (
        <section className="section" aria-label="Paired devices">
          <h2 className="section-title">Paired devices</h2>
          {devices.error === undefined ? null : <ErrorBanner message={`Could not load devices: ${devices.error}`} disabled={!live} onRetry={() => { void controller.loadDevices?.() }} />}
          {devices.phase === 'loading' && active.length === 0 ? <p role="status" aria-busy="true" className="page-note">Loading devices…</p> : null}
          {devices.phase === 'ready' && active.length === 0 ? <p className="page-note">No active devices reported.</p> : null}
          {active.length === 0 ? null : (
            <ul className="card card-rows rows">
              {active.map(d => {
                const busy = devices.revokingId === d.id
                const note = [d.displayName, d.current ? 'This device' : d.lastSeenAt ? `Seen ${relativeTime(d.lastSeenAt, now)}` : 'Never seen yet'].filter(Boolean).join(' · ')
                return (
                  <li key={d.id}>
                    <div className="row">
                    <span className="mark mark-dim"><Glyph name="phone" /></span>
                    <span className="row-text"><span className="row-title">{d.label}</span><span className="row-sub">{note}</span></span>
                    {d.current || controller.revokeDevice === undefined ? null : <button type="button" className="btn btn-small" aria-haspopup="dialog" disabled={!live || busy} onClick={() => setRevoking(d)}>{busy ? 'Signing out…' : 'Sign out'}</button>}
                    </div>
                    {devices.revokeError?.deviceId === d.id ? <p role="alert" className="field-error row-error">{`Could not sign out this device: ${devices.revokeError.message}`}</p> : null}
                  </li>
                )
              })}
            </ul>
          )}
        </section>
      )}
      {live || reconnect === undefined ? null : <div className="actions page-actions"><button type="button" className="btn" onClick={reconnect}>Reconnect to the Hub</button></div>}
      {revoking === undefined ? null : <RevokeSheet device={revoking} onClose={() => setRevoking(undefined)} onConfirm={() => { setRevoking(undefined); void controller.revokeDevice?.(revoking.id) }} />}
    </Page>
  )
}
