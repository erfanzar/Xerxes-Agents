// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useRef, useState, type ReactElement } from 'react'
import type { GatewayRpc } from '../../ui/app/interfaces.js'
import { acknowledgeRun, cancelRun, inspectRun, listRunPage, type RunDetail } from '../../ui/lib/runs.js'
import { ActionDialog } from './ActionDialog.js'
import { desktopError, scheduleTime } from './desktopRpc.js'
import { durationOf } from './duration.js'
import { HistoryHeading, HistoryRow } from './HistoryLayout.js'
import { pageIsBackground, pageIsInactive } from './pageVisibility.js'
import { useAliveRef } from './panelPrimitives.js'
import { SelectField, type SelectFieldOption } from './SelectField.js'
import type { Snapshot } from './store.js'
import { WorkspaceMessage } from './WorkspaceLibrary.js'

type Page = Awaited<ReturnType<typeof listRunPage>>
type Cursor = { startedAt: number; id: string }
const toOpts = (pairs: readonly [string, string][]): SelectFieldOption[] => pairs.map(([value, label]) => ({ value, label }))
const SCOPE_OPTS = toOpts([['workspace', 'Workspace'], ['session', 'This session']])
const KIND_OPTS = toOpts([['', 'All kinds'], ['agent', 'Agent'], ['terminal', 'Terminal'], ['schedule', 'Schedule'], ['monitor', 'Monitor']])
const STATE_OPTS = toOpts([['', 'All states'], ['running', 'Running'], ['failed', 'Failed'], ['interrupted', 'Interrupted'], ['cancelled', 'Cancelled'], ['succeeded', 'Succeeded']])

export function UnifiedRuns({ snap, close }: { snap: Snapshot; close(): void }): ReactElement {
  const [scope, setScope] = useState<'workspace' | 'session'>('workspace'), [kind, setKind] = useState(''), [state, setState] = useState(''), [unread, setUnread] = useState(false)
  const [cursors, setCursors] = useState<Cursor[]>([]), [page, setPage] = useState<Page | null>(null), [detail, setDetail] = useState<RunDetail | null>(null), [confirm, setConfirm] = useState(false)
  const [loadError, setLoadError] = useState(''), [error, setError] = useState(''), [notice, setNotice] = useState(''), [acting, setActing] = useState(false), [refresh, setRefresh] = useState(0)
  const pending = useRef(false), revision = useRef(0), alive = useAliveRef()
  const rpc: GatewayRpc = (method, params) => window.xerxes.call(method, { ...params, session_key: snap.sessionKey })
  const before = cursors.at(-1), filtered = !!(kind || state || unread || scope !== 'workspace'), loading = !page && !loadError

  useEffect(() => {
    let current = true, timer: ReturnType<typeof setTimeout> | undefined
    setPage(null); setLoadError(''); setDetail(null); setError(''); setNotice('')
    const load = async (initial: boolean) => {
      if (pending.current || (initial ? pageIsBackground() : pageIsInactive())) { timer = setTimeout(() => void load(initial), initial ? 500 : 5000); return }
      const version = revision.current
      try { const next = await listRunPage(rpc, unread, scope, undefined, before, { ...(kind ? { kind } : {}), ...(state ? { state } : {}) }); if (current && revision.current === version) { setPage(next); setLoadError('') } }
      catch (e) { if (current && revision.current === version) setLoadError(desktopError(e)) }
      finally { if (current) timer = setTimeout(() => void load(false), 2000) }
    }
    void load(true); return () => { current = false; if (timer) clearTimeout(timer) }
  }, [snap.sessionKey, scope, kind, state, unread, before, refresh])

  const readResult = async (id: string, action?: 'ack' | 'cancel') => {
    if (pending.current) return
    pending.current = true; revision.current++; setActing(true); setError(''); setNotice('')
    try {
      if (action && detail && detail.id === id) {
        await (action === 'ack' ? acknowledgeRun : cancelRun)(rpc, detail, scope)
        if (!alive.current) return
        setNotice(action === 'ack' ? 'Run marked as read.' : 'Cancellation requested.')
      }
      const updated = await inspectRun(rpc, id, scope)
      if (!alive.current) return
      const hidden = (unread && !updated.unread) || (state && updated.state !== state)
      setDetail(hidden ? null : updated)
      setPage(cur => cur && { ...cur, runs: cur.runs.flatMap(r => r.id !== id ? [r] : hidden ? [] : [updated]) })
    } catch (e) { if (alive.current) setError(desktopError(e)) }
    finally { pending.current = false; if (alive.current) setActing(false) }
  }

  const reset = () => setCursors([]), last = page?.runs.at(-1)
  const filters: readonly [string, string, string, string, SelectFieldOption[], (v: string) => void][] = [
    ['runs-scope', 'Scope', 'Run scope', scope, SCOPE_OPTS, v => { setScope(v as typeof scope); reset() }],
    ['runs-kind', 'Kind', 'Run kind', kind, KIND_OPTS, v => { setKind(v); reset() }],
    ['runs-state', 'Status', 'Run status', state, STATE_OPTS, v => { setState(v); reset() }],
  ]
  return <section className="unified-runs" aria-label="All run history">
    <HistoryHeading title="Run history" description="Review results from agents, terminals, schedules and monitors." busy={loading || acting} close={close} refresh={() => setRefresh(v => v + 1)} />
    <div className="run-filters">
      {filters.map(([id, label, listLabel, value, options, onChange]) => <div key={id} className="field"><label htmlFor={id}>{label}</label><SelectField id={id} ariaLabel={label} listLabel={listLabel} value={value} disabled={acting} options={options} onChange={onChange} /></div>)}
      <label className="choice-row"><input type="checkbox" checked={unread} disabled={acting} onChange={e => { setUnread(e.target.checked); reset() }} /> Unread only</label>
    </div>
    <div className="history-summary">
      <h3>{page ? page.runs.length + (page.hasMore ? '+' : '') + (page.runs.length === 1 && !page.hasMore ? ' run' : ' runs') : 'Results'}</h3>
      {filtered && <button type="button" className="btn btn--ghost" disabled={acting} onClick={() => { setScope('workspace'); setKind(''); setState(''); setUnread(false); reset() }}>Clear filters</button>}
    </div>
    {loading && <p className="studio-progress" role="status"><span className="studio-spinner" />Loading run history…</p>}
    {acting && <p className="studio-progress" role="status">Updating result…</p>}
    {loadError && <p className="studio-error" role="alert">{loadError}</p>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {page?.attentionTotal ? <details className="history-info"><summary>{page.attentionTotal} {page.attentionTotal === 1 ? 'request needs' : 'requests need'} attention</summary>{page.attention.map(r => <p key={r.id}>{r.kind}: {r.title}</p>)}<p>Open the owning conversation to respond.</p></details> : null}
    {page?.upcomingTotal ? <details className="history-info"><summary>{page.upcomingTotal} upcoming {page.upcomingTotal === 1 ? 'schedule' : 'schedules'}</summary>{page.upcoming.map(r => <p key={r.id}>{r.title} · {scheduleTime(r.nextRunAt, r.timezone)} · {r.executionState}</p>)}</details> : null}
    {page && !page.runs.length && !loadError && (before ? <WorkspaceMessage icon="timer" title="No earlier runs">Go back to newer runs to see the latest results.</WorkspaceMessage>
      : filtered ? <WorkspaceMessage icon="filterLines" title="No matching runs">Clear the filters to see all workspace runs.</WorkspaceMessage>
      : <WorkspaceMessage icon="timer" title="No runs yet">Start a background task or run a schedule to see its status and output here.</WorkspaceMessage>)}
    {page?.runs.map(run => <div className="run-history__entry" key={run.id}>
      <HistoryRow kind={run.kind} title={run.title || run.kind} status={run.state} unread={run.unread} meta={<><span>{run.kind}</span><span>{new Date(run.startedAt).toLocaleString()}</span>{run.endedAt !== undefined && run.endedAt >= run.startedAt && <span>{durationOf(run.endedAt - run.startedAt)}</span>}</>}>
        <button type="button" className="btn" disabled={acting} aria-expanded={detail?.id === run.id} onClick={() => detail?.id === run.id ? setDetail(null) : void readResult(run.id)}>{detail?.id === run.id ? 'Hide result' : 'View result'}</button>
      </HistoryRow>
      {detail?.id === run.id && <div className="run-history__result">
        {detail.error && <p className={detail.state === 'failed' ? 'studio-error' : 'studio-muted'}>{detail.error}</p>}
        {detail.tokenUsage && <p>{(detail.tokenUsage.inputTokens + detail.tokenUsage.outputTokens).toLocaleString()} tokens{!detail.tokenUsage.complete ? ' · incomplete measurement' : ''}</p>}
        {detail.reactionHealth && <p>Reaction: {detail.reactionHealth.state} · {detail.reactionHealth.attempts}/{detail.reactionHealth.maxReactions} attempts · {detail.reactionHealth.pendingEvents} pending events{detail.reactionHealth.lastError ? ` · ${detail.reactionHealth.lastError}` : ''}</p>}
        {detail.output ? <pre className="studio-source run-history__output" tabIndex={0} aria-label="Run output">{detail.output}</pre> : <p>No output recorded.</p>}{detail.outputTruncated && <p>Only retained output is shown.</p>}
        <div className="workspace-buttons">
          <button type="button" className="btn" disabled={acting} onClick={() => void readResult(run.id)}>Refresh result</button>
          {detail.unread && <button type="button" className="btn" disabled={acting || !!error} onClick={() => void readResult(run.id, 'ack')}>Mark as read</button>}
          {detail.cancelLabel && <button type="button" className="btn btn--danger" disabled={acting || !!error} onClick={() => setConfirm(true)}>{detail.cancelLabel}</button>}
        </div>
      </div>}
    </div>)}
    {detail?.cancelLabel && confirm && <ActionDialog title={detail.cancelLabel + '?'} confirmLabel={detail.cancelLabel} destructive onCancel={() => setConfirm(false)} onConfirm={() => { setConfirm(false); void readResult(detail.id, 'cancel') }}><p>Request cancellation of “{detail.title}”? Work in progress may be lost.</p></ActionDialog>}
    {(before || (page?.hasMore && last)) && <div className="history-paging"><button type="button" className="btn" disabled={acting || !before} onClick={() => setCursors(v => v.slice(0, -1))}>Newer runs</button><span>Page {cursors.length + 1}</span><button type="button" className="btn" disabled={acting || !page?.hasMore || !last} onClick={() => { if (last) setCursors(v => [...v, { id: last.id, startedAt: last.startedAt }]) }}>Older runs</button></div>}
  </section>
}
