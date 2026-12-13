// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'
import { desktopError } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { store, type Snapshot } from './store.js'
import type { ChannelRow } from './types.js'

const EmptyRow = ({ title, body }: { readonly title: string; readonly body: string }): ReactElement => (
  <div className="row"><span className="dot dot--idle" aria-hidden="true" /><div className="row__main"><div className="row__t">{title}</div><div className="row__s">{body}</div></div></div>
)

export function ChannelsCard({ snap }: { snap: Snapshot }): ReactElement {
  useEffect(() => { store.loadChannels() }, [snap.sessionKey])
  const [busy, setBusy] = useState<string | null>(null), [error, setError] = useState('')
  const toggle = (row: ChannelRow): void => {
    setBusy(row.name); setError('')
    void store.setChannelEnabled(row.name, !row.enabled).catch(err => setError(desktopError(err))).finally(() => setBusy(null))
  }
  const locked = busy !== null || snap.channelsLoading || snap.connection !== 'online'
  return (
    <>
      <h2 className="modal__title">Channels</h2>
      <p className="modal__sub">Messaging gateways the runtime answers chats through: Telegram, Discord, Slack, WhatsApp, Email, and Signal. Credentials live outside this app; a gateway only runs when the runtime found its config at startup.</p>
      {(error || snap.channelsError) && <p className="studio-error" role="alert">{error || snap.channelsError}</p>}
      <span className="sr-only" role="status">{snap.channelsLoading ? 'Refreshing channels…' : ''}</span>
      <div className="rowlist">
        {!snap.channelsLoading && !snap.channelsError && !snap.channelsAvailable && (
          <EmptyRow title="Channel manager not configured" body="This runtime started without channel adapters, so there is nothing to enable." />
        )}
        {snap.channelsAvailable && !snap.channelsConfigured && (
          <EmptyRow title="No channel credentials found" body="Configure a gateway (token or secret in env or config), then restart the runtime to list it here." />
        )}
        {snap.channels.map(row => (
          <div className="row" key={row.name}>
            <span className={`dot ${row.enabled ? 'dot--live' : row.lastError ? 'dot--fail' : 'dot--idle'}`} aria-hidden="true" />
            <div className="row__main">
              <div className="row__t">{row.name}{' '}<span className="provcard__badge provcard__badge--quiet">{row.adapterName}</span></div>
              <div className="row__s">
                {row.enabled ? 'Enabled · receiving and sending' : row.lastError ? `Disabled · last attempt failed: ${row.lastError}` : 'Disabled'}
                {row.lastOperation ? ` · last operation: ${row.lastOperation}` : ''}
              </div>
            </div>
            <button type="button" className={`switch${row.enabled ? ' is-on' : ''}`} role="switch" aria-checked={row.enabled}
              aria-label={`Receive messages through ${row.name}`} disabled={locked} aria-busy={busy === row.name} onClick={() => toggle(row)} />
          </div>
        ))}
      </div>
      <div className="settings-actions">
        <button type="button" className="btn btn--ghost" aria-busy={snap.channelsLoading} disabled={locked} onClick={() => { setError(''); store.loadChannels() }}><Icon name="retry" size={13} /> Refresh</button>
      </div>
    </>
  )
}
