// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useRef, useState, type ReactElement } from 'react'
import type { GatewayRpc } from '../../ui/app/interfaces.js'
import { applyWorkspaceReview, checkWorkspaceApply, inspectWorkspace, inspectWorkspaceIntegration, listWorkspaceIntegrations, listWorkspaces, recoverWorkspaceIntegration, type WorkspaceApplyCheck, type WorkspaceIntegration, type WorkspaceRecord, type WorkspaceReview as Review } from '../../ui/lib/workspaces.js'
import { desktopError } from './desktopRpc.js'
import { DiffPreview } from './DiffPreview.js'
import type { Snapshot } from './store.js'

export function WorkspaceReview({ snap, close }: { snap: Snapshot; close(): void }): ReactElement {
  const [rows, setRows] = useState<WorkspaceRecord[]>([]), [next, setNext] = useState<string | undefined>(), [review, setReview] = useState<Review | null>(null), [check, setCheck] = useState<WorkspaceApplyCheck | null>(null)
  const [integrations, setIntegrations] = useState<WorkspaceIntegration[] | null>(null), [recoveryNext, setRecoveryNext] = useState<string | undefined>(), [recovery, setRecovery] = useState<{ id: string; files: Awaited<ReturnType<typeof inspectWorkspaceIntegration>> } | null>(null)
  const [busy, setBusy] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState(''), [confirmation, setConfirmation] = useState<'apply' | 'recover' | null>(null)
  const pending = useRef(false), alive = useRef(true)
  const rpc: GatewayRpc = (m, p) => window.xerxes.call(m, { ...p, session_key: snap.sessionKey })
  const run = async (work: () => Promise<void>): Promise<void> => {
    if (pending.current) return
    pending.current = true; setBusy(true); setError('')
    try { await work() } catch (e) { if (alive.current) { setError(desktopError(e)); setCheck(null); setConfirmation(null) } } finally { pending.current = false; if (alive.current) setBusy(false) }
  }
  const load = async (append = false): Promise<void> => { const p = await listWorkspaces(rpc, append ? next : undefined); if (alive.current) { setRows(o => append ? [...o, ...p.records] : p.records); setNext(p.next) } }
  const recoveries = async (append = false): Promise<void> => { const p = await listWorkspaceIntegrations(rpc, append ? recoveryNext : undefined); if (alive.current) { setIntegrations(o => append ? [...o ?? [], ...p.records] : p.records); setRecoveryNext(p.next) } }
  useEffect(() => { alive.current = true; void run(() => load()); return () => { alive.current = false } }, [])
  return (
    <section className="managed-review" aria-label="Managed workspace review">
      <button type="button" className="btn" disabled={busy} onClick={close}>Back to workspaces</button><h2>Review isolated work</h2><p>Inspect a task workspace, check its patch against the destination, then apply the reviewed changes.</p>
      <div className="lsp-actions"><button type="button" className="btn" disabled={busy} onClick={() => void run(async () => { setReview(null); setCheck(null); setConfirmation(null); setIntegrations(null); await load() })}>Refresh workspaces</button><button type="button" className="btn" disabled={busy} onClick={() => void run(() => recoveries())}>Integration recovery</button></div>
      {busy && <p role="status">Loading workspace review…</p>}{error && <p className="studio-error" role="alert">{error}</p>}{notice && <p role="status">{notice}</p>}
      {integrations === null ? <>
        {!rows.length && !busy && !error && <p>No managed task workspaces recorded.</p>}
        {!review && <>{rows.map(r => <div className="studio-item" key={r.id}><div><strong>{r.branch}</strong><p>{r.path}</p>{r.error && <p className="studio-error">{r.error}</p>}</div><button type="button" className="btn" disabled={busy} onClick={() => void run(async () => { setCheck(null); setConfirmation(null); setNotice(''); const v = await inspectWorkspace(rpc, r.id); if (alive.current) setReview(v) })}>Review changes</button></div>)}{next && <button type="button" className="btn" disabled={busy} onClick={() => void run(() => load(true))}>Load more workspaces</button>}</>}
        {review && <><button type="button" className="btn" disabled={busy} onClick={() => { setReview(null); setCheck(null); setConfirmation(null) }}>Back to workspace list</button><h3>{review.branch}</h3><p>{review.status} · {review.path}</p>{review.setup && <p>{review.setup}</p>}<p>Base: {review.base} · Head: {review.head}</p><DiffPreview diff={review.diff} label="Managed workspace diff" />
          <div className="lsp-actions"><button type="button" className="btn" disabled={busy || !review.reviewId} onClick={() => void run(async () => { setCheck(null); setConfirmation(null); const v = await checkWorkspaceApply(rpc, review); if (alive.current) setCheck(v) })}>Check integration</button>{check?.destinationState && <button type="button" className="btn btn--solid" disabled={busy} onClick={() => setConfirmation('apply')}>Apply reviewed changes</button>}</div>{check && <p>{check.message}</p>}
          {confirmation === 'apply' && check && <div role="group" aria-label="Confirm workspace apply"><p>Apply this reviewed patch to {check.destination}? The runtime creates a recovery backup and rejects changes made since the check.</p><div className="lsp-actions"><button type="button" className="btn btn--solid" disabled={busy} onClick={() => void run(async () => { const m = await applyWorkspaceReview(rpc, review, check); if (alive.current) { setNotice(m); setCheck(null); setConfirmation(null) } })}>Confirm apply</button><button type="button" className="btn" disabled={busy} onClick={() => setConfirmation(null)}>Cancel</button></div></div>}</>}
      </> : <><h3>Integration recovery</h3>{!integrations.length && <p>No integration records.</p>}{integrations.map(r => <div className="goal-criterion" key={r.id}><strong>{r.destination}</strong><p>{r.status} · {r.backupPath}</p>{r.error && <p className="studio-error">{r.error}</p>}<button type="button" className="btn" disabled={busy} onClick={() => void run(async () => { setConfirmation(null); const f = await inspectWorkspaceIntegration(rpc, r.id); if (alive.current) setRecovery({ id: r.id, files: f }) })}>Inspect recovery</button></div>)}{recoveryNext && <button type="button" className="btn" disabled={busy} onClick={() => void run(() => recoveries(true))}>Load earlier integrations</button>}
        {recovery && <><h4>Proposed recovery</h4>{recovery.files.map(f => <p key={f.path}><strong>{f.path}</strong> · {f.action} · {f.reason}</p>)}<button type="button" className="btn btn--solid" disabled={busy} onClick={() => setConfirmation('recover')}>Recover integration</button>{confirmation === 'recover' && <div role="group" aria-label="Confirm workspace recovery"><p>Recover this integration using the recorded backup? Concurrent edits are preserved and conflicts remain visible.</p><div className="lsp-actions"><button type="button" className="btn btn--solid" disabled={busy} onClick={() => void run(async () => { const m = await recoverWorkspaceIntegration(rpc, recovery.id); if (alive.current) { setNotice(m); setRecovery(null); setConfirmation(null) } await recoveries() })}>Confirm recovery</button><button type="button" className="btn" disabled={busy} onClick={() => setConfirmation(null)}>Cancel</button></div></div>}</>}
      </>}
    </section>
  )
}
