// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import {
  AUTOPILOT_EXPIRY_LAPSED_NOTE, autopilotExpiresAt, autopilotExpiryOptions, defaultAutopilotExpiry, effectiveExpiryChoice, isExpiryLapsed,
  type AutopilotExpiryChoice,
} from '../../client/autopilot.js'
import { inboxTasks, watchKey } from '../../client/hubStore.js'
import type { WatchRow } from '../../client/hubTypes.js'
import {
  WATCH_EXPLANATION, WATCH_NO_TASKS_NOTE, WATCH_READ_ONLY_NOTE, WATCH_STRIP_NOTE, activityAgo, anomalyLabel, reviewMinutesOf, reviewText, reviewValueOf,
  watchCardRows, watchFacts, watchReviewOptions, watchStateText,
} from '../../client/watch.js'
import { useHubState, useNow, useServices } from '../context.js'
import { ErrorBanner, SelectField, Sheet } from './Sheet.js'

const fmtTime = (iso: string): ReactElement => <time dateTime={iso}>{new Date(iso).toLocaleString()}</time>

export function WatchCard({ row, now }: { row: WatchRow; now: number }): ReactElement {
  const { stats } = row
  const anomalies = stats?.anomalies ?? []
  return (
    <li className={`card${anomalies.length > 0 ? ' card-attention' : ''}`} aria-label={`Watching ${row.title}`} data-task={row.taskId}>
      <h3 className="card-title">{row.title}</h3>
      <p className="block-meta">{row.workspaceLabel} · {watchStateText(row)}</p>
      {stats === null ? <p className="block-meta">Waiting for the first step of the run…</p> : (
        <>
          <p className="block-meta">{stats.status} · last activity {stats.lastActivityAt === null ? activityAgo(null, now) : <time dateTime={stats.lastActivityAt}>{activityAgo(stats.lastActivityAt, now)}</time>}</p>
          {stats.summaryLine === '' ? null : <p className="block-text">{stats.summaryLine}</p>}
          <ul className="chips" aria-label="Counters">{watchFacts(stats).map(f => <li key={f.key} className={`chip${f.tone === 'bad' ? ' chip-bad' : ''}`}>{f.text}</li>)}</ul>
          {stats.tests.last === 'fail' && stats.tests.lastFailing.length > 0 ? <p className="field-error">Failing: {stats.tests.lastFailing.join(', ')}</p> : null}
          {anomalies.length === 0 ? null : <ul className="chips" aria-label="Problems found">{anomalies.map(a => <li key={a.kind} className="chip chip-anomaly" data-kind={a.kind}><strong>{anomalyLabel(a.kind)}</strong>{a.detail === '' ? '' : ` ${a.detail}`}</li>)}</ul>}
        </>
      )}
      <p className="block-meta">{reviewText(row.reviewIntervalMinutes)}{row.expiresAt === null ? '' : <> · until {fmtTime(row.expiresAt)}</>}</p>
    </li>
  )
}

export function WatchCards(): ReactElement | null {
  const { watch } = useHubState()
  const now = useNow(1_000)
  const cards = watch.unsupported ? [] : watchCardRows(watch.rows)
  if (cards.length === 0) return null
  return (
    <section aria-label="Watching">
      <h2 className="section-title">Watching</h2>
      <p className="block-meta">{WATCH_STRIP_NOTE}</p>
      <ul className="cards">{cards.map(row => <WatchCard key={watchKey(row.workspaceId, row.taskId)} row={row} now={now} />)}</ul>
    </section>
  )
}

function WatchSelects({ review, onReview, expiry, onExpiry, current, nowMs }: {
  review: string; onReview: (v: string) => void; expiry: AutopilotExpiryChoice; onExpiry: (v: AutopilotExpiryChoice) => void
  current: Pick<WatchRow, 'expiresAt' | 'reviewIntervalMinutes'>; nowMs: number
}): ReactElement {
  return (
    <>
      <SelectField label="XERXES reviews the run" value={review} onChange={onReview}>
        {watchReviewOptions(current.reviewIntervalMinutes).map(o => <option key={o.value} value={o.value}>{o.label === 'Off' ? 'Off' : `Every ${o.label}`}</option>)}
      </SelectField>
      <SelectField label="Stop watching automatically" value={effectiveExpiryChoice(expiry, current, nowMs)} onChange={v => onExpiry(v as AutopilotExpiryChoice)}>
        {autopilotExpiryOptions(current, nowMs).map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
      </SelectField>
    </>
  )
}

function EditableRow({ row }: { row: WatchRow }): ReactElement {
  const { connection, watch } = useHubState()
  const { controller } = useServices()
  const [review, setReview] = useState(() => reviewValueOf(row.reviewIntervalMinutes))
  const [expiry, setExpiry] = useState<AutopilotExpiryChoice>(() => defaultAutopilotExpiry(row, Date.now()))
  const live = connection.state === 'live', saving = watch.savingKey === watchKey(row.workspaceId, row.taskId), nowMs = Date.now()
  const choice = effectiveExpiryChoice(expiry, row, nowMs)
  const save = async (): Promise<void> => {
    if (!live || saving) return
    const minutes = reviewMinutesOf(review), expiresAt = autopilotExpiresAt(choice, Date.now())
    if (await controller.setWatch({ workspaceId: row.workspaceId, taskId: row.taskId, enabled: true, ...(minutes === row.reviewIntervalMinutes ? {} : { reviewIntervalMinutes: minutes }), ...(expiresAt === undefined ? {} : { expiresAt }) }))
      setExpiry(defaultAutopilotExpiry({ expiresAt: expiresAt === undefined ? row.expiresAt : expiresAt }, Date.now()))
  }
  return (
    <li className="card" aria-label={`Watch for ${row.title}`}>
      <form className="model-form" onSubmit={e => { e.preventDefault(); void save() }}>
        <h3 className="card-title">{row.title} · {watchStateText(row)}</h3>
        <p className="block-meta">{row.workspaceLabel}</p>
        <WatchSelects review={review} onReview={setReview} expiry={expiry} onExpiry={setExpiry} current={row} nowMs={nowMs} />
        {row.expiresAt === null ? null : isExpiryLapsed(row.expiresAt, nowMs) ? <p role="status" className="block-meta">{AUTOPILOT_EXPIRY_LAPSED_NOTE}</p> : <p className="block-meta">Currently until {fmtTime(row.expiresAt)}.</p>}
        <div className="composer-row">
          <button type="submit" className="btn btn-primary" disabled={!live || saving}>{saving ? 'Saving…' : 'Save'}</button>
          <button type="button" className="btn" disabled={!live || saving} onClick={() => { void controller.setWatch({ workspaceId: row.workspaceId, taskId: row.taskId, enabled: false }) }}>Stop watching</button>
        </div>
      </form>
    </li>
  )
}

function StartWatch({ watched }: { watched: ReadonlySet<string> }): ReactElement {
  const state = useHubState()
  const { controller } = useServices()
  const [picked, setPicked] = useState('')
  const [review, setReview] = useState('off')
  const [expiry, setExpiry] = useState<AutopilotExpiryChoice>('none')
  const candidates = inboxTasks(state).filter(t => !watched.has(watchKey(t.workspaceId, t.id))).slice(0, 100)
  const task = candidates.find(c => watchKey(c.workspaceId, c.id) === picked)
  const live = state.connection.state === 'live', saving = state.watch.savingKey !== undefined && !watched.has(state.watch.savingKey)
  if (candidates.length === 0) return <p role="status" className="block-meta">{WATCH_NO_TASKS_NOTE}</p>
  const start = async (): Promise<void> => {
    if (task === undefined || !live || saving) return
    const expiresAt = autopilotExpiresAt(expiry, Date.now())
    if (await controller.setWatch({ workspaceId: task.workspaceId, taskId: task.id, enabled: true, reviewIntervalMinutes: reviewMinutesOf(review), ...(expiresAt === undefined ? {} : { expiresAt }) })) setPicked('')
  }
  return (
    <form className="model-form card" aria-label="Watch another task" onSubmit={e => { e.preventDefault(); void start() }}>
      <SelectField label="Task to watch" value={picked} onChange={setPicked}>
        <option value="">Choose a task…</option>
        {candidates.map(c => <option key={watchKey(c.workspaceId, c.id)} value={watchKey(c.workspaceId, c.id)}>{c.title} — {state.workspaces[c.workspaceId]?.label ?? c.workspaceId}</option>)}
      </SelectField>
      <WatchSelects review={review} onReview={setReview} expiry={expiry} onExpiry={setExpiry} current={{ expiresAt: null, reviewIntervalMinutes: null }} nowMs={Date.now()} />
      <div className="composer-row"><button type="submit" className="btn btn-primary" disabled={!live || saving || task === undefined}>{saving ? 'Saving…' : 'Start watching'}</button></div>
    </form>
  )
}

export function WatchBody(): ReactElement {
  const { watch } = useHubState()
  const { controller } = useServices()
  const enabled = watch.rows.filter(r => r.enabled)
  const watched = new Set(enabled.map(r => watchKey(r.workspaceId, r.taskId)))
  return (
    <>
      <p className="summary">{WATCH_EXPLANATION}</p>
      {watch.phase === 'loading' && watch.rows.length === 0 ? <p role="status" aria-busy="true">Reading Watch settings…</p> : null}
      {watch.phase === 'error' ? <ErrorBanner message={`Could not read Watch: ${watch.error ?? 'unknown error'}`} onRetry={() => { void controller.loadWatches() }} /> : null}
      {watch.phase === 'ready' || watch.rows.length > 0 ? (
        <>
          {watch.canEdit ? null : <p role="status" className="block-meta">{WATCH_READ_ONLY_NOTE}</p>}
          {enabled.length === 0 ? <p role="status" className="notice">No task is being watched.</p> : (
            <ul className="cards" aria-label="Watched tasks">
              {enabled.map(row => watch.canEdit ? <EditableRow key={watchKey(row.workspaceId, row.taskId)} row={row} /> : (
                <li key={watchKey(row.workspaceId, row.taskId)} className="card" aria-label={`Watch for ${row.title}`}>
                  <h3 className="card-title">{row.title} · {watchStateText(row)}</h3>
                  <p className="block-meta">{row.workspaceLabel} · {reviewText(row.reviewIntervalMinutes)}</p>
                  {row.enabledBy === null ? null : <p className="block-meta">Turned on by {row.enabledBy.name}.</p>}
                  {row.expiresAt === null ? null : <p className="block-meta">Until {fmtTime(row.expiresAt)}.</p>}
                </li>
              ))}
            </ul>
          )}
          {watch.canEdit ? <StartWatch watched={watched} /> : null}
        </>
      ) : null}
      {watch.saveError === undefined ? null : <p role="alert" className="field-error">{watch.saveError}</p>}
    </>
  )
}

export function WatchSheet({ onClose }: { onClose: () => void }): ReactElement {
  const { controller } = useServices()
  useEffect(() => { void controller.loadWatches() }, [controller])
  return <Sheet title="Watch" onClose={onClose} tall><WatchBody /></Sheet>
}
