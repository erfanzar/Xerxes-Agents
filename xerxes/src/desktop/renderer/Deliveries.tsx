// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import { ActionDialog } from './ActionDialog.js'
import { desktopCall, desktopError, record, records } from './desktopRpc.js'
import { HistoryHeading, HistoryRow } from './HistoryLayout.js'
import type { Snapshot } from './store.js'
import { WorkspaceMessage } from './WorkspaceLibrary.js'

type Delivery = { id: string; platform: string; recipient: string; state: string; attempts: number; content: string; error: string }

export function parseDelivery(value: unknown): Delivery {
  const r = record(value)
  if (typeof r.id !== 'string' || typeof r.platform !== 'string' || typeof r.recipient !== 'string' || !Number.isSafeInteger(r.attempts) || Number(r.attempts) < 0 || !['pending', 'sending', 'sent', 'uncertain'].includes(String(r.state))) throw Error('Invalid delivery record')
  return { id: r.id, platform: r.platform, recipient: r.recipient, state: String(r.state), attempts: Number(r.attempts), content: typeof r.content === 'string' ? r.content : '', error: typeof r.error === 'string' ? r.error : '' }
}

export function Deliveries({ snap, scheduleId, close }: { snap: Snapshot; scheduleId: string; close(): void }): ReactElement {
  const [rows, setRows] = useState<Delivery[]>([]), [detail, setDetail] = useState<Delivery | null>(null), [error, setError] = useState('')
  const [busy, setBusy] = useState(true), [confirm, setConfirm] = useState<'sent' | 'retry' | 'send' | null>(null), [selected, setSelected] = useState<string | null>(null)
  const pending = useRef(false), alive = useRef(true)
  const call = (method: string, params: Record<string, unknown> = {}) => desktopCall(window.xerxes, snap.sessionKey, method, { schedule_id: scheduleId, ...params })
  const run = async (work: () => Promise<void>): Promise<void> => {
    if (pending.current) return
    pending.current = true; setBusy(true); setError('')
    try { await work() } catch (err) { if (alive.current) setError(desktopError(err)) } finally { pending.current = false; if (alive.current) setBusy(false) }
  }
  const load = async (): Promise<void> => { const next = records((await call('schedule.deliveries')).deliveries).map(parseDelivery); if (alive.current) setRows(next) }
  useEffect(() => { alive.current = true; void run(load); return () => { alive.current = false } }, [])
  const inspect = async (id: string): Promise<void> => {
    const val = parseDelivery((await call('schedule.delivery.inspect', { delivery_id: id })).delivery)
    if (val.id !== id) throw Error('Delivery changed. Refresh before acting.')
    if (alive.current) { setDetail(val); setConfirm(null) }
  }
  const submit = (): void => {
    if (!detail || !confirm) return
    const action = confirm
    void run(async () => {
      await call(action === 'send' ? 'schedule.delivery.send' : 'schedule.delivery.resolve', { delivery_id: detail.id, ...(action === 'send' ? {} : { decision: action, attempts: detail.attempts }) })
      if (alive.current) setConfirm(null)
      await inspect(detail.id); await load()
    })
  }
  const closeDialog = (): void => { setSelected(null); setDetail(null); setConfirm(null); setError('') }
  const dialogTitle = confirm === 'send' ? 'Send saved output' : confirm === 'retry' ? 'Allow retry' : confirm === 'sent' ? 'Mark as sent' : 'Delivery details'
  const dialogConfirmLabel = confirm ? dialogTitle : 'Close'
  return (
    <section className="deliveries" aria-label="Schedule deliveries">
      <HistoryHeading title="Deliveries" description="Review saved output and check the destination before sending or retrying." busy={busy} close={close} refresh={() => void run(load)} />
      {busy && selected === null && <p className="studio-progress" role="status"><span className="studio-spinner" />Loading deliveries…</p>}
      {error && selected === null && <p className="studio-error" role="alert">{error}</p>}
      {!rows.length && !busy && !error && <WorkspaceMessage icon="inbox" title="No deliveries recorded">When this schedule sends output to a destination, its delivery attempts will appear here.</WorkspaceMessage>}
      {rows.map(row => (
        <HistoryRow key={row.id} kind="delivery" title={row.platform + ' · ' + (row.recipient || 'Default destination')} status={row.state} meta={<span>{row.attempts} {row.attempts === 1 ? 'attempt' : 'attempts'}</span>}>
          <button type="button" className="btn" disabled={busy} onClick={() => { setSelected(row.id); setDetail(null); setConfirm(null); void run(() => inspect(row.id)) }}>Inspect delivery</button>
        </HistoryRow>
      ))}
      {selected !== null && (
        <ActionDialog title={dialogTitle} done={confirm===null} confirmLabel={dialogConfirmLabel} busyLabel={confirm === 'send' ? 'Sending…' : confirm ? 'Updating…' : 'Loading…'}
          busy={busy} error={error} onCancel={() => (confirm !== null ? setConfirm(null) : closeDialog())} onConfirm={() => (confirm !== null ? submit() : closeDialog())}>
          {busy && !confirm && !detail && <p role="status">Loading delivery…</p>}
          {!detail && !busy && error && <button type="button" className="btn" onClick={() => void run(() => inspect(selected))}>Retry inspection</button>}
          {detail && <div>
            <div className="row__t">{detail.platform} · {detail.recipient || 'Default destination'}</div>
            <p className="row__s">{detail.state} · {detail.attempts} {detail.attempts === 1 ? 'attempt' : 'attempts'}</p>
            {detail.error && <p className="studio-error">{detail.error}</p>}
            {confirm ? <p role="status">{confirm === 'sent' ? 'Confirm you checked the destination and this message arrived.' : confirm === 'retry' ? 'Check the destination first. Allowing retry may send a duplicate message.' : `Send this saved output to ${detail.recipient || 'the default destination'} on ${detail.platform}?`}</p> : <>
              <pre className="studio-source" tabIndex={0}>{detail.content || 'No saved output.'}</pre>
              {(detail.state === 'pending' || detail.state === 'uncertain') && (
                <div className="lsp-actions">
                  {detail.state === 'pending' && <button type="button" className="btn" disabled={busy} onClick={() => setConfirm('send')}>Send saved output</button>}
                  {detail.state === 'uncertain' && <><button type="button" className="btn" disabled={busy} onClick={() => setConfirm('sent')}>Mark as sent</button><button type="button" className="btn" disabled={busy} onClick={() => setConfirm('retry')}>Allow retry</button></>}
                </div>
              )}
            </>}
          </div>}
        </ActionDialog>
      )}
    </section>
  )
}
