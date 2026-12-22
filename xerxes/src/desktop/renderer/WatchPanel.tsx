// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useState, type ReactElement } from 'react'
import { AUTOPILOT_EXPIRY_LAPSED_NOTE, autopilotExpiresAt, autopilotExpiryOptions, defaultAutopilotExpiry, effectiveExpiryChoice, isExpiryLapsed, type AutopilotExpiryChoice } from '../../client/autopilot.js'
import type { WatchInput } from '../../client/hubController.js'
import { watchKey, type WatchState } from '../../client/hubStore.js'
import type { TaskSummary, WatchRow, WorkspaceView } from '../../client/hubTypes.js'
import { WATCH_EXPLANATION, WATCH_NO_TASKS_NOTE, WATCH_READ_ONLY_NOTE, WATCH_STRIP_NOTE, activityAgo, anomalyLabel, reviewMinutesOf, reviewText, reviewValueOf, watchCardRows, watchFacts, watchReviewOptions, watchStateText } from '../../client/watch.js'
import { ActionFeedback } from './ActionFeedback.js'
import { Icon } from './Icon.js'
import { useActiveClock } from './pageVisibility.js'
import { ChipChoice, ListChoice, type ChoiceOption } from './XChoice.js'

const reviewChoices = (cur: number | null): readonly ChoiceOption<string>[] => watchReviewOptions(cur).map(o => ({ value: o.value, label: o.label }))

export function WatchCard({ row, now }: { readonly row: WatchRow; readonly now: number }): ReactElement {
  const { stats } = row, anomalies = stats?.anomalies ?? [], first = anomalies[0]
  return (
    <li className={`watchcard${anomalies.length ? ' has-anomaly' : ''}`} aria-label={`Watching ${row.title}`} data-task={row.taskId}>
      <details className="watchcard__fold">
        <summary>
          <span className={`xdot${anomalies.length ? ' is-warn' : ''}`} aria-hidden="true" />
          <strong className="watchcard__title">{row.title}</strong><span className="watchcard__ws">{row.workspaceLabel}</span>
          {first && <span className="watchcard__flag">{anomalyLabel(first.kind)}{anomalies.length > 1 ? ` +${anomalies.length - 1}` : ''}</span>}
          <span className="watchcard__status">{stats === null ? 'Waiting for the first step of the run…' : <><span className="watchcard__run">{stats.status}</span> · last activity {stats.lastActivityAt === null ? <span>{activityAgo(null, now)}</span> : <time dateTime={stats.lastActivityAt}>{activityAgo(stats.lastActivityAt, now)}</time>}</>}</span>
          <span className="watchcard__caret" aria-hidden="true"><Icon name="chevron" size={12} /></span>
        </summary>
        <div className="watchcard__body">
          {stats !== null && <>
            {stats.summaryLine !== '' && <p className="watchcard__summary">{stats.summaryLine}</p>}
            <ul className="watchcard__facts" aria-label="Counters">{watchFacts(stats).map(f => <li key={f.key} className={f.tone === 'bad' ? 'is-bad' : undefined}>{f.text}</li>)}</ul>
            {stats.tests.last === 'fail' && stats.tests.lastFailing.length > 0 && <p className="watchcard__failing">Failing: {stats.tests.lastFailing.join(', ')}</p>}
            {anomalies.length > 0 && <ul className="watchcard__anomalies" aria-label="Problems found">{anomalies.map(a => <li key={a.kind} className="watchcard__chip is-anomaly" data-kind={a.kind}><strong>{anomalyLabel(a.kind)}</strong>{a.detail && <span> {a.detail}</span>}</li>)}</ul>}
          </>}
          <p className="watchcard__review">{reviewText(row.reviewIntervalMinutes)}{row.expiresAt !== null && Number.isFinite(Date.parse(row.expiresAt)) ? <> · until <time dateTime={row.expiresAt}>{new Date(row.expiresAt).toLocaleString()}</time></> : ''}</p>
        </div>
      </details>
    </li>
  )
}

export function WatchStrip({ rows, now }: { readonly rows: readonly WatchRow[]; readonly now: number }): ReactElement | null {
  const cards = watchCardRows(rows), tick = useActiveClock(1_000, cards.length > 0, now)
  return cards.length ? <section className="watchstrip" aria-label="Watching"><p className="watchstrip__head" title={WATCH_STRIP_NOTE}>Watching</p><ul className="watchstrip__rows">{cards.map(r => <WatchCard key={watchKey(r.workspaceId, r.taskId)} row={r} now={tick} />)}</ul></section> : null
}

export function WatchEditor({ row, live, saving, onSave, onDone }: { readonly row: WatchRow; readonly live: boolean; readonly saving: boolean; readonly onSave: (input: WatchInput) => Promise<boolean>; readonly onDone: () => void }): ReactElement {
  const [review, setReview] = useState(() => reviewValueOf(row.reviewIntervalMinutes)), [expiry, setExpiry] = useState<AutopilotExpiryChoice>(() => defaultAutopilotExpiry(row, Date.now()))
  const nowMs = Date.now(), choice = effectiveExpiryChoice(expiry, row, nowMs)
  return (
    <form className="xap__editor" aria-label={`Watch settings for ${row.title}`} onSubmit={async e => {
      e.preventDefault()
      const mins = reviewMinutesOf(review), exp = autopilotExpiresAt(choice, Date.now())
      if (await onSave({ workspaceId: row.workspaceId, taskId: row.taskId, enabled: true, ...(mins === row.reviewIntervalMinutes ? {} : { reviewIntervalMinutes: mins }), ...(exp === undefined ? {} : { expiresAt: exp }) })) onDone()
    }}>
      <div className="xap__grid">
        <span className="xap__label">Superagent reviews</span><ChipChoice label={`Review interval for ${row.title}`} value={review} options={reviewChoices(row.reviewIntervalMinutes)} disabled={!live || saving} onChange={setReview} />
        <span className="xap__label">Stop watching</span><ChipChoice label={`When to stop watching ${row.title}`} value={choice} options={autopilotExpiryOptions(row, nowMs)} disabled={!live || saving} onChange={setExpiry} />
      </div>
      {isExpiryLapsed(row.expiresAt, nowMs) && <p role="status" className="xap__meta">{AUTOPILOT_EXPIRY_LAPSED_NOTE}</p>}
      <div className="xap__actions"><span className="xap__flex" /><button type="button" className="btn" disabled={saving} onClick={onDone}>Cancel</button><button type="submit" className="btn btn--solid" disabled={!live || saving}>{saving ? 'Saving…' : 'Save'}</button></div>
    </form>
  )
}

function WatchLine({ row, canEdit, live, saving, editing, error, onEdit, onSave }: { readonly row: WatchRow; readonly canEdit: boolean; readonly live: boolean; readonly saving: boolean; readonly error?: string | undefined; readonly editing: boolean; readonly onEdit: (open: boolean) => void; readonly onSave: (input: WatchInput) => Promise<boolean> }): ReactElement {
  const meta = [watchStateText(row), row.workspaceLabel, reviewText(row.reviewIntervalMinutes), row.expiresAt !== null && Number.isFinite(Date.parse(row.expiresAt)) ? `until ${new Date(row.expiresAt).toLocaleString()}` : undefined, row.enabledBy === null ? undefined : `Turned on by ${row.enabledBy.name}.`].filter((p): p is string => p !== undefined).join(' · ')
  return (
    <li className={`xap__row${editing ? ' is-editing' : ''}`} aria-label={`Watch for ${row.title}`}>
      <div className="xap__line">
        <span className={`xap__dot${row.active ? ' is-on' : ''}`} aria-hidden="true" />
        <div className="xap__text"><strong>{row.title}</strong><span className="xap__meta">{meta}</span></div>
        {canEdit && <><button type="button" className="btn xap__edit" aria-label={`Edit watch for ${row.title}`} aria-expanded={editing} onClick={() => onEdit(!editing)}>Edit</button><button type="button" className="btn xap__edit" disabled={!live || saving} onClick={() => { void onSave({ workspaceId: row.workspaceId, taskId: row.taskId, enabled: false }) }}>Stop watching</button></>}
      </div>
      <ActionFeedback busy={saving} error={error} />
      {canEdit && editing && <WatchEditor row={row} live={live} saving={saving} onSave={onSave} onDone={() => onEdit(false)} />}
    </li>
  )
}

function StartWatch({ candidates, workspaces, live, saving, onSave }: { readonly candidates: readonly TaskSummary[]; readonly workspaces: Readonly<Record<string, WorkspaceView>>; readonly live: boolean; readonly saving: boolean; readonly onSave: (input: WatchInput) => Promise<boolean> }): ReactElement {
  const [picked, setPicked] = useState(''), [review, setReview] = useState('off'), task = candidates.find(c => watchKey(c.workspaceId, c.id) === picked)
  if (!candidates.length) return <p role="status" className="xap__meta">{WATCH_NO_TASKS_NOTE}</p>
  return (
    <form className="xwatch__start" aria-label="Watch another task" onSubmit={async e => { e.preventDefault(); if (task && await onSave({ workspaceId: task.workspaceId, taskId: task.id, enabled: true, reviewIntervalMinutes: reviewMinutesOf(review) })) setPicked('') }}>
      <ListChoice label="Task to watch" value={picked} disabled={!live || saving} onChange={setPicked} options={candidates.map(c => ({ value: watchKey(c.workspaceId, c.id), label: c.title, hint: workspaces[c.workspaceId]?.label ?? c.workspaceId }))} />
      <div className="xwatch__startbar">
        <span className="xap__label">Superagent reviews</span><ChipChoice label="Review interval for the new watch" value={review} options={reviewChoices(null)} disabled={!live || saving} onChange={setReview} />
        <span className="xap__flex" /><button type="submit" className="btn btn--solid" title={task === undefined ? 'Choose a task above first' : undefined} disabled={!live || saving || task === undefined}>{saving ? 'Saving…' : 'Start watching'}</button>
      </div>
    </form>
  )
}

export interface WatchPanelProps { readonly watch: WatchState; readonly tasks: readonly TaskSummary[]; readonly workspaces: Readonly<Record<string, WorkspaceView>>; readonly live: boolean; readonly onSave: (input: WatchInput) => Promise<boolean>; readonly onRetry: () => void }
export function WatchPanel({ watch, tasks, workspaces, live, onSave, onRetry }: WatchPanelProps): ReactElement {
  const [editing, setEditing] = useState<string | undefined>(), [saveTarget, setSaveTarget] = useState<string>()
  const save = (i: WatchInput): Promise<boolean> => { setSaveTarget(watchKey(i.workspaceId, i.taskId)); return onSave(i) }
  const enabled = watch.rows.filter(r => r.enabled), watched = new Set(enabled.map(r => watchKey(r.workspaceId, r.taskId)))
  const targetInList = saveTarget !== undefined && watched.has(saveTarget), savingNew = watch.savingKey !== undefined && !watched.has(watch.savingKey)
  return (
    <section className="xwatch" aria-label="Watch">
      <p className="modal__sub">{WATCH_EXPLANATION}</p>
      {!targetInList && <ActionFeedback busy={savingNew} error={watch.saveError} />}
      {watch.phase === 'loading' && !watch.rows.length && <p role="status" aria-busy="true" className="xap__meta">Reading Watch settings…</p>}
      {watch.phase === 'error' && <div role="alert" className="notice is-error"><p>Could not read Watch: {watch.error ?? 'unknown error'}</p><button type="button" className="btn" onClick={onRetry}>Try again</button></div>}
      {(watch.phase === 'ready' || watch.rows.length > 0) && <>
        {!watch.canEdit && <p role="status" className="xap__meta">{WATCH_READ_ONLY_NOTE}</p>}
        {watch.canEdit && <><h3 className="cap xap__cap">Watch a task</h3><StartWatch candidates={tasks.filter(t => !watched.has(watchKey(t.workspaceId, t.id))).slice(0, 100)} workspaces={workspaces} live={live} saving={savingNew} onSave={save} /></>}
        <h3 className="cap xap__cap">Watching</h3>
        {!enabled.length ? <p role="status" className="notice">No task is being watched.</p> : (
          <ul className="xap__list" aria-label="Watched tasks">{enabled.map(r => { const k = watchKey(r.workspaceId, r.taskId); return <WatchLine key={k} row={r} canEdit={watch.canEdit} live={live} saving={watch.savingKey === k} error={saveTarget === k ? watch.saveError : undefined} editing={editing === k} onEdit={o => setEditing(o ? k : undefined)} onSave={save} /> })}</ul>
        )}
      </>}
    </section>
  )
}
