// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'

import {
  AUTOPILOT_EXPIRY_LAPSED_NOTE, autopilotExpiresAt, autopilotExpiryOptions, defaultAutopilotExpiry, effectiveExpiryChoice, isExpiryLapsed,
  type AutopilotExpiryChoice,
} from '../../client/autopilot.js'
import { inboxTasks, watchKey, workspaceAvailable } from '../../client/hubStore.js'
import type { TaskSummary, WatchRow } from '../../client/hubTypes.js'
import {
  WATCH_EXPLANATION, WATCH_NO_TASKS_NOTE, WATCH_READ_ONLY_NOTE, activityAgo, anomalyLabel, reviewMinutesOf, reviewText, reviewValueOf,
  watchCardRows, watchFacts, watchReviewOptions, watchStateText,
} from '../../client/watch.js'
import { useHubState, useNow, useServices } from '../context.js'
import { placeLabel, untilText } from '../viewModel.js'
import { Glyph } from './Glyph.js'
import { ErrorBanner, SelectField, Sheet } from './Sheet.js'

/** Older tasks offered behind "Choose another task". */
const OTHER_LIMIT = 30

const healthText = (row: WatchRow, now: number): string => {
  if (!row.active) return watchStateText(row)
  if (row.stats === null) return 'Waiting for the first step'
  const problem = row.stats.anomalies[0]
  if (problem !== undefined) return anomalyLabel(problem.kind)
  return row.stats.lastActivityAt === null ? 'No activity yet' : `Active ${activityAgo(row.stats.lastActivityAt, now)}`
}

function WatchStatsView({ row, now }: { readonly row: WatchRow; readonly now: number }): ReactElement {
  const { stats } = row
  if (stats === null) return <p className="hint">Waiting for the first step of the run…</p>
  return (
    <>
      {stats.anomalies.length === 0 ? null : <ul className="chips" aria-label="Problems found">{stats.anomalies.map(a => <li key={a.kind} className="chip chip-anomaly" data-kind={a.kind}><strong>{anomalyLabel(a.kind)}</strong>{a.detail === '' ? '' : ` ${a.detail}`}</li>)}</ul>}
      <p className="hint">{stats.status} · last activity {activityAgo(stats.lastActivityAt, now)}</p>
      {stats.summaryLine === '' ? null : <p className="block-text">{stats.summaryLine}</p>}
      <ul className="chips" aria-label="Counters">{watchFacts(stats).map(f => <li key={f.key} className={`chip${f.tone === 'bad' ? ' chip-bad' : ''}`}>{f.text}</li>)}</ul>
      {stats.tests.last === 'fail' && stats.tests.lastFailing.length > 0 ? <p className="field-error">Failing: {stats.tests.lastFailing.join(', ')}</p> : null}
    </>
  )
}

/** One watched task: how it is doing, then how it is watched. */
export function WatchEditor({ row, onClose }: { readonly row: WatchRow; readonly onClose: () => void }): ReactElement {
  const state = useHubState(), now = useNow(1_000), { connection, watch } = state
  const { controller } = useServices()
  const [review, setReview] = useState(() => reviewValueOf(row.reviewIntervalMinutes))
  const [expiry, setExpiry] = useState<AutopilotExpiryChoice>(() => defaultAutopilotExpiry(row, Date.now()))
  const [failed, setFailed] = useState(false)
  const live = connection.state === 'live', saving = watch.savingKey === watchKey(row.workspaceId, row.taskId), nowMs = Date.now()
  const choice = effectiveExpiryChoice(expiry, row, nowMs), lapsed = isExpiryLapsed(row.expiresAt, nowMs)
  const send = async (input: Parameters<typeof controller.setWatch>[0]): Promise<void> => {
    if (!live || saving) return
    setFailed(false)
    if (await controller.setWatch(input)) onClose(); else setFailed(true)
  }
  const save = (): void => {
    const minutes = reviewMinutesOf(review), expiresAt = autopilotExpiresAt(choice, Date.now())
    void send({ workspaceId: row.workspaceId, taskId: row.taskId, enabled: true, ...(minutes === row.reviewIntervalMinutes ? {} : { reviewIntervalMinutes: minutes }), ...(expiresAt === undefined ? {} : { expiresAt }) })
  }
  return (
    <Sheet title={row.title} onClose={onClose}>
      <p className="hint">{placeLabel(state, row.workspaceId, row.workspaceLabel)} · {watchStateText(row)}{row.expiresAt === null || lapsed ? '' : ` ${untilText(row.expiresAt, now)}`}</p>
      <WatchStatsView row={row} now={now} />
      {!watch.canEdit ? <p className="hint">{reviewText(row.reviewIntervalMinutes)}{row.enabledBy === null ? '' : ` · Turned on by ${row.enabledBy.name}.`}</p> : (
        <form className="sheet-form" onSubmit={e => { e.preventDefault(); save() }}>
          <SelectField label="Xerxes also reviews the run" value={review} onChange={setReview}>
            {watchReviewOptions(row.reviewIntervalMinutes).map(o => <option key={o.value} value={o.value}>{o.label === 'Off' ? 'Only when something looks wrong' : `Every ${o.label}`}</option>)}
          </SelectField>
          <SelectField label="Ends" value={choice} onChange={v => setExpiry(v as AutopilotExpiryChoice)}>
            {autopilotExpiryOptions(row, nowMs).map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
          </SelectField>
          {lapsed ? <p role="status" className="hint">{AUTOPILOT_EXPIRY_LAPSED_NOTE}</p> : null}
          {failed ? <p role="alert" className="field-error">{watch.saveError ?? 'That was not saved. Try again.'}</p> : null}
          {live ? null : <p className="hint">Saving needs a live connection.</p>}
          <div className="actions">
            <button type="button" className="btn" disabled={!live || saving} onClick={() => { void send({ workspaceId: row.workspaceId, taskId: row.taskId, enabled: false }) }}>Stop watching</button>
            <button type="submit" className="btn btn-primary" disabled={!live || saving}>{saving ? 'Saving…' : 'Save'}</button>
          </div>
        </form>
      )}
    </Sheet>
  )
}

function Candidate({ task }: { readonly task: TaskSummary }): ReactElement {
  const state = useHubState(), { controller } = useServices()
  const [failed, setFailed] = useState(false)
  const live = state.connection.state === 'live', saving = state.watch.savingKey === watchKey(task.workspaceId, task.id)
  const start = async (): Promise<void> => {
    setFailed(false)
    if (!await controller.setWatch({ workspaceId: task.workspaceId, taskId: task.id, enabled: true, reviewIntervalMinutes: null })) setFailed(true)
  }
  return (
    <li>
      <div className="row">
        <span className="row-text"><span className="row-title">{task.title}</span><span className="row-sub">{saving ? 'Starting…' : placeLabel(state, task.workspaceId)}</span></span>
        <button type="button" className="ap-switch" role="switch" aria-checked={false} aria-label={`Watch ${task.title}`} disabled={!live || saving} onClick={() => { void start() }} />
      </div>
      {failed ? <p role="alert" className="field-error row-error">{state.watch.saveError ?? 'Could not start watching. Try again.'}</p> : null}
    </li>
  )
}

export function WatchBody(): ReactElement {
  const state = useHubState(), now = useNow(), { watch } = state
  const { controller } = useServices()
  const [picked, setPicked] = useState<string | undefined>(undefined)
  const keyOf = (row: WatchRow): string => watchKey(row.workspaceId, row.taskId)
  const watched = watchCardRows(watch.rows), keys = new Set(watched.map(keyOf)), open = watched.find(r => keyOf(r) === picked)
  const candidates = inboxTasks(state).filter(t => !keys.has(watchKey(t.workspaceId, t.id)) && workspaceAvailable(state.workspaces[t.workspaceId]))
  const running = candidates.filter(t => t.status === 'working'), others = candidates.filter(t => t.status !== 'working').slice(0, OTHER_LIMIT)
  const list = (tasks: readonly TaskSummary[]): ReactElement => <ul className="card card-rows rows">{tasks.map(t => <Candidate key={watchKey(t.workspaceId, t.id)} task={t} />)}</ul>
  return (
    <>
      <p className="page-note">Xerxes keeps an eye on the tasks you pick and speaks up when something looks wrong.</p>
      {watch.phase === 'loading' && watch.rows.length === 0 ? <p role="status" aria-busy="true">Reading Watch settings…</p> : null}
      {watch.phase === 'error' ? <ErrorBanner message={`Could not read Watch: ${watch.error ?? 'unknown error'}`} onRetry={() => { void controller.loadWatches() }} /> : null}
      {watch.phase === 'ready' || watch.rows.length > 0 ? (
        <>
          {watch.canEdit ? null : <p role="status" className="page-note">{WATCH_READ_ONLY_NOTE}</p>}
          <h2 className="section-title">Watching</h2>
          {watched.length === 0 ? <p role="status" className="page-note">No task is being watched.</p> : (
            <ul className="card card-rows rows" aria-label="Watched tasks">
              {watched.map(row => (
                <li key={keyOf(row)}>
                  <button type="button" className="row" aria-haspopup="dialog" onClick={() => setPicked(keyOf(row))}>
                    <span className="row-text">
                      <span className="row-title">{row.title}</span>
                      <span className="row-sub"><span className={row.active && (row.stats?.anomalies.length ?? 0) > 0 ? 'is-bad' : undefined}>{healthText(row, now)}</span>{` · ${placeLabel(state, row.workspaceId, row.workspaceLabel)}`}</span>
                    </span>
                    <Glyph name="chev" size={17} />
                  </button>
                </li>
              ))}
            </ul>
          )}
          {!watch.canEdit ? null : candidates.length === 0 && watched.length === 0 ? <p role="status" className="page-note">{WATCH_NO_TASKS_NOTE}</p> : (
            <>
              {running.length === 0 ? null : <><h2 className="section-title">Running tasks</h2>{list(running)}</>}
              {others.length === 0 ? null : <details className="fold"><summary>Choose another task</summary>{list(others)}</details>}
            </>
          )}
        </>
      ) : null}
      <details className="fold"><summary>How Watch works</summary><p className="hint">{WATCH_EXPLANATION}</p></details>
      {open === undefined ? null : <WatchEditor key={keyOf(open)} row={open} onClose={() => setPicked(undefined)} />}
    </>
  )
}
