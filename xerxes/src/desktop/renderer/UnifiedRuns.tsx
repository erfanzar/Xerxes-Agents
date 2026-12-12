// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useEffect, useRef, useState, type ReactElement } from 'react'
import { pageIsInactive, pageIsBackground } from './pageVisibility.js'
import { acknowledgeRun, cancelRun, inspectRun, listRunPage, type RunDetail } from '../../ui/lib/runs.js'
import type { GatewayRpc } from '../../ui/app/interfaces.js'
import { desktopError, scheduleTime } from './desktopRpc.js'
import { SelectField } from './SelectField.js'
import type { Snapshot } from './store.js'

import { durationOf } from './duration.js'
import { HistoryHeading, HistoryRow } from './HistoryLayout.js'
import { WorkspaceMessage } from './WorkspaceLibrary.js'
import { ActionDialog } from './ActionDialog.js'

type Page = Awaited<ReturnType<typeof listRunPage>>
type Cursor = { startedAt: number; id: string }

export function UnifiedRuns({ snap, close }: { snap: Snapshot; close(): void }): ReactElement {
  const [scope, setScope] = useState<'workspace' | 'session'>('workspace')
  const [kind, setKind] = useState(''), [state, setState] = useState(''), [unread, setUnread] = useState(false)
  const [cursors, setCursors] = useState<Cursor[]>([]), [page, setPage] = useState<Page | null>(null)
  const [detail, setDetail] = useState<RunDetail | null>(null), [confirm, setConfirm] = useState(false)
  const [loadError, setLoadError] = useState(''), [error, setError] = useState(''), [notice, setNotice] = useState('')
  const [acting, setActing] = useState(false), [refresh, setRefresh] = useState(0)
  const pending = useRef(false), revision = useRef(0), alive = useRef(true)
  const rpc: GatewayRpc = (method, params) => window.xerxes.call(method, { ...params, session_key: snap.sessionKey })
  const before = cursors.at(-1)
  const filtered = !!(kind || state || unread || scope !== 'workspace')
  const loading = !page && !loadError

  useEffect(() => {
    alive.current = true
    return () => { alive.current = false }
  }, [])
  useEffect(() => {
    let current = true
    let timer: ReturnType<typeof setTimeout> | undefined
    setPage(null)
    setLoadError('')
    setDetail(null)
    setError('')
    setNotice('')
    // An explicit navigation loads immediately in a visible window. Only subsequent
    // background polling should wait for window focus.
    const load = async (initial: boolean) => {
      if (pending.current || (initial ? pageIsBackground() : pageIsInactive())) {
        timer = setTimeout(() => void load(initial), initial ? 500 : 5000)
        return
      }
      const version = revision.current
      try {
        const next = await listRunPage(rpc, unread, scope, undefined, before,
          { ...(kind ? { kind } : {}), ...(state ? { state } : {}) })
        if (current && revision.current === version) {
          setPage(next)
          setLoadError('')
        }
      } catch (failure) {
        if (current && revision.current === version) setLoadError(desktopError(failure))
      } finally {
        if (current) timer = setTimeout(() => void load(false), 2000)
      }
    }
    void load(true)
    return () => { current = false; if (timer) clearTimeout(timer) }
  }, [snap.sessionKey, scope, kind, state, unread, before, refresh])

  const readResult = async (id: string, action?: 'ack' | 'cancel') => {
    if (pending.current) return
    pending.current = true
    revision.current++
    setActing(true)
    setError('')
    setNotice('')
    try {
      if (action && detail && detail.id === id) {
        if (action === 'ack') await acknowledgeRun(rpc, detail, scope)
        else await cancelRun(rpc, detail, scope)
        if (!alive.current) return
        setNotice(action === 'ack' ? 'Run marked as read.' : 'Cancellation requested.')
      }
      const updated = await inspectRun(rpc, id, scope)
      if (!alive.current) return
      const hidden = (unread && !updated.unread) || (state && updated.state !== state)
      setDetail(hidden ? null : updated)
      setPage(current => current && ({
        ...current,
        runs: current.runs.flatMap(row => row.id !== id ? [row] : hidden ? [] : [updated]),
      }))
    } catch (failure) {
      if (alive.current) setError(desktopError(failure))
    } finally {
      pending.current = false
      if (alive.current) setActing(false)
    }
  }
  const reset = () => setCursors([])
  const clear = () => { setScope('workspace'); setKind(''); setState(''); setUnread(false); reset() }
  const last = page?.runs.at(-1)
  return <section className="unified-runs" aria-label="All run history">
    <HistoryHeading title="Run history" description="Review results from agents, terminals, schedules and monitors."
      busy={loading || acting} close={close} refresh={() => setRefresh(v => v + 1)} />
    <div className="run-filters">
      <div className="field">
        <label htmlFor="runs-scope">Scope</label>
        <SelectField
          id="runs-scope"
          ariaLabel="Scope"
          listLabel="Run scope"
          value={scope}
          disabled={acting}
          options={[
            { value: 'workspace', label: 'Workspace' },
            { value: 'session', label: 'This session' },
          ]}
          onChange={v => { setScope(v as typeof scope); reset() }}
        />
      </div>
      <div className="field">
        <label htmlFor="runs-kind">Kind</label>
        <SelectField
          id="runs-kind"
          ariaLabel="Kind"
          listLabel="Run kind"
          value={kind}
          disabled={acting}
          options={[
            { value: '', label: 'All kinds' },
            { value: 'agent', label: 'Agent' },
            { value: 'terminal', label: 'Terminal' },
            { value: 'schedule', label: 'Schedule' },
            { value: 'monitor', label: 'Monitor' },
          ]}
          onChange={v => { setKind(v); reset() }}
        />
      </div>
      <div className="field">
        <label htmlFor="runs-state">Status</label>
        <SelectField
          id="runs-state"
          ariaLabel="Status"
          listLabel="Run status"
          value={state}
          disabled={acting}
          options={[
            { value: '', label: 'All states' },
            { value: 'running', label: 'Running' },
            { value: 'failed', label: 'Failed' },
            { value: 'interrupted', label: 'Interrupted' },
            { value: 'cancelled', label: 'Cancelled' },
            { value: 'succeeded', label: 'Succeeded' },
          ]}
          onChange={v => { setState(v); reset() }}
        />
      </div>
      <label className="choice-row"><input type="checkbox" checked={unread} disabled={acting}
        onChange={event => { setUnread(event.target.checked); reset() }} /> Unread only</label>
    </div>
    <div className="history-summary">
      <h3>{page ? page.runs.length + (page.hasMore ? '+' : '') + (page.runs.length === 1 && !page.hasMore ? ' run' : ' runs') : 'Results'}</h3>
      {filtered && <button type="button" className="btn btn--ghost" disabled={acting} onClick={clear}>Clear filters</button>}
    </div>
    {loading && <p className="studio-progress" role="status"><span className="studio-spinner" />Loading run history…</p>}
    {acting && <p className="studio-progress" role="status">Updating result…</p>}
    {loadError && <p className="studio-error" role="alert">{loadError}</p>}
    {error && <p className="studio-error" role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {page?.attentionTotal ? <details className="history-info"><summary>{page.attentionTotal} {page.attentionTotal === 1 ? 'request needs' : 'requests need'} attention</summary>{page.attention.map(row => <p key={row.id}>{row.kind}: {row.title}</p>)}<p>Open the owning conversation to respond.</p></details> : null}
    {page?.upcomingTotal ? <details className="history-info"><summary>{page.upcomingTotal} upcoming {page.upcomingTotal === 1 ? 'schedule' : 'schedules'}</summary>{page.upcoming.map(row => <p key={row.id}>{row.title} · {scheduleTime(row.nextRunAt, row.timezone)} · {row.executionState}</p>)}</details> : null}
    {page && !page.runs.length && !loadError && (before
      ? <WorkspaceMessage icon="timer" title="No earlier runs">Go back to newer runs to see the latest results.</WorkspaceMessage>
      : filtered ? <WorkspaceMessage icon="filterLines" title="No matching runs">Clear the filters to see all workspace runs.</WorkspaceMessage>
        : <WorkspaceMessage icon="timer" title="No runs yet">Start a background task or run a schedule to see its status and output here.</WorkspaceMessage>)}
    {page?.runs.map(run => <div className="run-history__entry" key={run.id}>
      <HistoryRow kind={run.kind} title={run.title || run.kind} status={run.state} unread={run.unread}
        meta={<><span>{run.kind}</span><span>{new Date(run.startedAt).toLocaleString()}</span>
          {run.endedAt !== undefined && run.endedAt >= run.startedAt && <span>{durationOf(run.endedAt - run.startedAt)}</span>}</>}>
        <button type="button" className="btn" disabled={acting} aria-expanded={detail?.id === run.id}
          onClick={() => detail?.id === run.id ? setDetail(null) : void readResult(run.id)}>
          {detail?.id === run.id ? 'Hide result' : 'View result'}
        </button>
      </HistoryRow>
      {detail?.id === run.id && <div className="run-history__result">
        {detail.error&&<p className={detail.state === 'failed' ? 'studio-error' : 'studio-muted'}>{detail.error}</p>}
        {detail.tokenUsage&&<p>{(detail.tokenUsage.inputTokens+detail.tokenUsage.outputTokens).toLocaleString()} tokens{!detail.tokenUsage.complete?' · incomplete measurement':''}</p>}
        {detail.reactionHealth&&<p>Reaction: {detail.reactionHealth.state} · {detail.reactionHealth.attempts}/{detail.reactionHealth.maxReactions} attempts · {detail.reactionHealth.pendingEvents} pending events{detail.reactionHealth.lastError?` · ${detail.reactionHealth.lastError}`:''}</p>}
        {detail.output?<pre className="studio-source run-history__output" tabIndex={0} aria-label="Run output">{detail.output}</pre>:<p>No output recorded.</p>}{detail.outputTruncated&&<p>Only retained output is shown.</p>}
        <div className="workspace-buttons">
          <button type="button" className="btn" disabled={acting} onClick={() => void readResult(run.id)}>Refresh result</button>
          {detail.unread && <button type="button" className="btn" disabled={acting || !!error} onClick={() => void readResult(run.id, 'ack')}>Mark as read</button>}
          {detail.cancelLabel && <button type="button" className="btn btn--danger" disabled={acting || !!error} onClick={() => setConfirm(true)}>{detail.cancelLabel}</button>}
        </div>
      </div>}
    </div>)}
    {detail?.cancelLabel && confirm && <ActionDialog title={detail.cancelLabel + '?'} confirmLabel={detail.cancelLabel} destructive
      onCancel={() => setConfirm(false)} onConfirm={() => { setConfirm(false); void readResult(detail.id, 'cancel') }}>
      <p>Request cancellation of “{detail.title}”? Work in progress may be lost.</p>
    </ActionDialog>}
    {(before || (page?.hasMore && last)) && <div className="history-paging">
      <button type="button" className="btn" disabled={acting || !before} onClick={() => setCursors(v => v.slice(0, -1))}>Newer runs</button>
      <span>Page {cursors.length + 1}</span>
      <button type="button" className="btn" disabled={acting || !page?.hasMore || !last}
        onClick={() => { if (last) setCursors(v => [...v, { id: last.id, startedAt: last.startedAt }]) }}>Older runs</button>
    </div>}
  </section>
}
