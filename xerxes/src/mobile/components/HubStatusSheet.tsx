// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import { relativeTime } from '../../client/format.js'
import { workspaceAvailable } from '../../client/hubStore.js'
import { useHubState, useNow, useServices } from '../context.js'
import { reconnectOf } from '../MobileApp.js'
import { ErrorBanner, Sheet } from './Sheet.js'

const HEALTH_LABEL: Readonly<Record<string, string>> = { online: 'Online', connecting: 'Connecting', stale: 'Not responding', offline: 'Offline', needs_operator: 'Needs attention' }
const CONNECTION_LABEL: Readonly<Record<string, string>> = { live: 'Connected to Hub', connecting: 'Connecting to Hub…', replaying: 'Catching up with Hub…', reconnecting: 'Reconnecting to Hub…', closed: 'Disconnected from Hub', revoked: 'Signed out' }

export function HubStatusSheet({ onClose }: { readonly onClose: () => void }): ReactElement {
  const state = useHubState()
  const now = useNow()
  const { controller } = useServices()
  const [confirmRevokeId, setConfirmRevokeId] = useState<string | null>(null)
  const live = state.connection.state === 'live', reconnect = reconnectOf(controller)
  useEffect(() => { if (live) void controller.loadDevices?.() }, [controller, live])

  const workspaces = state.workspaceOrder.map(id => state.workspaces[id]).filter((w): w is NonNullable<typeof w> => w !== undefined)
  const onlineCount = workspaces.filter(workspaceAvailable).length
  const { devices } = state, activeDevices = devices.list.filter(d => d.status !== 'revoked')

  return (
    <Sheet title="Hub & devices" onClose={onClose}>
      <div className="hub-sheet">
        <section className="hub-section" aria-label="Hub connection">
          <div className="hub-card">
            <div className="hub-row-main">
              <p className="hub-row-title"><span className={live ? 'hub-dot hub-dot-live' : 'hub-dot hub-dot-off'} aria-hidden="true" /><strong>{CONNECTION_LABEL[state.connection.state] ?? 'Connecting to Hub…'}</strong></p>
              <p className="hub-meta">{onlineCount} of {workspaces.length} {workspaces.length === 1 ? 'workspace' : 'workspaces'} reachable</p>
            </div>
            <div className="hub-row-actions">
              <button type="button" className="btn" disabled={!live} onClick={() => { void controller.refreshInbox() }}>Refresh</button>
              {reconnect !== undefined ? <button type="button" className="btn" onClick={reconnect}>Reconnect</button> : null}
            </div>
          </div>
        </section>
        <section className="hub-section" aria-label="Connected workspaces">
          <div className="hub-section-head"><h3 className="section-title">Workspaces</h3></div>
          {workspaces.length === 0 ? <p className="empty">No workspaces linked to this Hub yet.</p> : (
            <ul className="hub-list">
              {workspaces.map(w => (
                <li key={w.id} className="hub-row">
                  <div className="hub-row-main">
                    <p className="hub-row-title"><span className={workspaceAvailable(w) ? 'hub-dot hub-dot-live' : 'hub-dot hub-dot-off'} aria-hidden="true" /><strong>{w.label}</strong></p>
                    {w.readOnly ? <p className="hub-meta">View only (update remote Xerxes to send commands)</p> : null}
                  </div>
                  <span className="chip">{HEALTH_LABEL[w.health] ?? w.health}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
        {devices.unsupported ? null : (
          <section className="hub-section" aria-label="Paired devices">
            <div className="hub-section-head">
              <h3 className="section-title">Paired devices</h3>
              <button type="button" className="btn btn-quiet hub-refresh-btn" disabled={!live || devices.phase === 'loading'} onClick={() => { void controller.loadDevices?.() }}>{devices.phase === 'loading' ? 'Loading…' : 'Refresh'}</button>
            </div>
            {devices.error !== undefined ? <ErrorBanner message={`Could not load devices: ${devices.error}`} /> : null}
            {devices.phase === 'ready' && activeDevices.length === 0 ? <p className="empty">No active devices reported.</p> : null}
            {activeDevices.length > 0 ? (
              <ul className="hub-list">
                {activeDevices.map(d => {
                  const busy = devices.revokingId === d.id
                  return (
                    <li key={d.id} className="hub-row">
                      <div className="hub-row-main">
                        <p className="hub-row-title"><strong>{d.label}</strong>{d.current ? <span className="chip">This device</span> : null}</p>
                        <p className="hub-meta">{d.displayName ? `${d.displayName} · ` : ''}{d.lastSeenAt ? `Seen ${relativeTime(d.lastSeenAt, now)}` : 'Never seen yet'}</p>
                      </div>
                      {!d.current && controller.revokeDevice !== undefined ? (
                        <div className="hub-row-actions">
                          {confirmRevokeId === d.id ? (
                            <>
                              <button type="button" className="btn btn-danger" disabled={!live || busy} onClick={() => { setConfirmRevokeId(null); void controller.revokeDevice?.(d.id) }}>{busy ? 'Revoking…' : 'Confirm'}</button>
                              <button type="button" className="btn" disabled={busy} onClick={() => setConfirmRevokeId(null)}>Cancel</button>
                            </>
                          ) : <button type="button" className="btn" disabled={!live || busy} onClick={() => setConfirmRevokeId(d.id)}>{busy ? 'Revoking…' : 'Revoke'}</button>}
                        </div>
                      ) : null}
                    </li>
                  )
                })}
              </ul>
            ) : null}
          </section>
        )}
      </div>
    </Sheet>
  )
}
