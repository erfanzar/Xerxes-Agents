// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useState, useSyncExternalStore, type ReactElement } from 'react'

import { usd } from '../../auth/usageView.js'
import {
  CONTROL_METRICS, parseDailyLimits, type ControlMetric, type DailyLimits, type SuperagentControlClient, type SuperagentControlPatch, type SuperagentControlSnapshot,
} from '../../client/superagentControl.js'
import { Glyph } from './Glyph.js'
import { ErrorBanner, Sheet } from './Sheet.js'

const OVER_NOTE = 'Work runs until the limit is reached, so the last call can go over it.'
const METRICS: Readonly<Record<ControlMetric, { readonly title: string; readonly note?: string }>> = {
  actions: { title: 'Actions' }, wakes: { title: 'Background wake-ups' }, modelCalls: { title: 'Model calls' },
  tokens: { title: 'Tokens', note: OVER_NOTE },
  usd: { title: 'Cost in US dollars', note: `${OVER_NOTE} Models on a plan or on your computer count as free. Xerxes refuses work when it does not know the price.` },
}
const amount = (metric: ControlMetric, value: number): string => (metric === 'usd' ? usd(value) : value.toLocaleString())

export function limitText(metric: ControlMetric, data: Pick<SuperagentControlSnapshot, 'usage' | 'limits'>): string {
  const used = data.usage[metric], limit = data.limits[metric]
  return `${used === null ? 'Use today unknown' : `${amount(metric, used)} used today`}, ${limit === undefined ? 'no limit' : limit === 0 ? 'blocked' : `limit ${amount(metric, limit)}`}`
}

/** All limits with one of them changed. The Hub replaces the whole set; an empty value removes the limit. */
export function withLimit(limits: DailyLimits, metric: ControlMetric, value: string): DailyLimits {
  const next: Partial<Record<ControlMetric, number>> = { ...limits }
  delete next[metric]
  return { ...next, ...parseDailyLimits({ actions: '', wakes: '', modelCalls: '', tokens: '', usd: '', [metric]: value }) }
}

export function LimitSheet({ metric, data, busy, onSave, onClose }: {
  readonly metric: ControlMetric; readonly data: SuperagentControlSnapshot; readonly busy: boolean; readonly onSave: (limits: DailyLimits) => void; readonly onClose: () => void
}): ReactElement {
  const [value, setValue] = useState(() => String(data.limits[metric] ?? ''))
  const [error, setError] = useState<string | undefined>(undefined)
  const errorId = useId(), money = metric === 'usd', { title, note } = METRICS[metric]
  const submit = (): void => {
    try { onSave(withLimit(data.limits, metric, value)) }
    catch { setError(money ? 'Enter an amount of zero or more.' : 'Enter a whole number of zero or more.') }
  }
  return (
    <Sheet title={title} onClose={onClose}>
      <form onSubmit={e => { e.preventDefault(); if (!busy) submit() }}>
        <p className="hint">{limitText(metric, data)}</p>
        <label className="field">
          <span>Daily limit</span>
          <input type="number" inputMode={money ? 'decimal' : 'numeric'} min="0" step={money ? 'any' : '1'} value={value} placeholder="No limit" aria-invalid={error === undefined ? undefined : true} aria-describedby={error === undefined ? undefined : errorId} onChange={e => { setValue(e.target.value); setError(undefined) }} />
        </label>
        {error === undefined ? null : <p id={errorId} role="alert" className="field-error">{error}</p>}
        <p className="hint">Leave it empty for no limit. Zero blocks it. The count starts again at midnight UTC.{note === undefined ? '' : ` ${note}`}</p>
        <div className="actions"><button type="submit" className="btn btn-primary" disabled={busy}>{busy ? 'Saving…' : 'Save'}</button></div>
      </form>
    </Sheet>
  )
}

/** The owner's controls over Xerxes itself. The Hub checks ownership again on every request. */
export function SafetyPanel({ client, online }: { readonly client: SuperagentControlClient; readonly online: boolean }): ReactElement {
  const view = useSyncExternalStore(client.subscribe, client.getSnapshot, client.getSnapshot)
  const [sheet, setSheet] = useState<ControlMetric | 'stop' | undefined>(undefined)
  const [saved, setSaved] = useState(false)
  useEffect(() => { void client.load() }, [client, online])
  const { data } = view, ready = online && view.phase === 'ready', saving = view.phase === 'saving'
  const save = async (patch: SuperagentControlPatch): Promise<void> => {
    setSaved(false)
    const ok = await client.save(patch)
    setSheet(undefined); setSaved(ok)
  }
  const problem = view.error === undefined || !online ? null : <ErrorBanner message={view.error} onRetry={() => { void client.load() }} />
  const offline = online ? null : <p role="status" className="page-note">Reconnect to change these.</p>
  if (data === undefined) return <>{problem}{offline}{problem === null && online ? <p role="status" aria-busy="true">Loading…</p> : null}</>
  const halted = data.paused || data.killed, partial = data.partial === true
  const resume = (): void => { void save({ paused: false, killed: false }) }, pause = (): void => { void save({ paused: true }) }
  return (
    <>
      {problem}{offline}
      <section className="card" aria-labelledby="safety-status">
        <h2 id="safety-status" className="card-title">{partial ? 'Xerxes is partly paused' : data.killed ? 'Xerxes is stopped' : data.paused ? 'Xerxes is paused' : 'Xerxes is running'}</h2>
        <p className="hint">{partial ? (halted ? 'Your chat is paused, but Autopilot and Watch on the Hub can still start work.' : 'Your chat is running, but Autopilot and Watch on the Hub are paused.') : data.killed ? 'Its work was stopped. Resuming does not bring that work back.' : data.paused ? 'Nothing new starts until you resume.' : 'Pause it to keep new work from starting.'}</p>
        <div className="actions">
          {partial ? <>
            <button type="button" className="btn" disabled={!ready} onClick={pause}>Pause both</button>
            <button type="button" className="btn" disabled={!ready} onClick={resume}>Resume both</button>
          </> : <button type="button" className={halted ? 'btn btn-primary' : 'btn'} disabled={!ready} onClick={halted ? resume : pause}>{saving ? 'Saving…' : halted ? 'Resume' : 'Pause'}</button>}
        </div>
      </section>
      <section className="section" aria-label="Daily limits">
        <h2 className="section-title">Daily limits<span role="status">{saved ? 'Saved' : ''}</span></h2>
        <ul className="card card-rows rows">
          {CONTROL_METRICS.map(metric => (
            <li key={metric}>
              <button type="button" className="row" aria-haspopup="dialog" disabled={!ready} onClick={() => { setSaved(false); setSheet(metric) }}>
                <span className="row-text"><span className="row-title">{METRICS[metric].title}</span><span className="row-sub">{limitText(metric, data)}</span></span><Glyph name="chev" size={17} />
              </button>
            </li>
          ))}
        </ul>
        <p className="page-note">These limits cover Xerxes only. They never approve a task’s permissions.</p>
      </section>
      {data.killed ? null : <div className="actions page-actions"><button type="button" className="btn" aria-haspopup="dialog" disabled={!ready} onClick={() => setSheet('stop')}>Stop all Xerxes work</button></div>}
      {sheet === undefined ? null : sheet === 'stop' ? (
        <Sheet title="Stop all Xerxes work?" onClose={() => setSheet(undefined)}>
          <p className="hint">This cancels what Xerxes is doing now and blocks anything new. It cannot undo an action already sent, and resuming does not bring the stopped work back.</p>
          <div className="actions">
            <button type="button" className="btn" onClick={() => setSheet(undefined)}>Keep running</button>
            <button type="button" className="btn btn-danger" disabled={!ready} onClick={() => { void save({ killed: true }) }}>{saving ? 'Stopping…' : 'Stop all work'}</button>
          </div>
        </Sheet>
      ) : <LimitSheet key={sheet} metric={sheet} data={data} busy={!ready} onSave={limits => { void save({ limits }) }} onClose={() => setSheet(undefined)} />}
    </>
  )
}
