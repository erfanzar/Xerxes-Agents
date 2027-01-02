// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useState, useSyncExternalStore, type ReactElement } from 'react'
import { CONTROL_METRICS, parseDailyLimits, type ControlMetric, type DailyLimitsDraft, type SuperagentControlClient, type SuperagentControlSnapshot } from './superagentControl.js'

const LABELS: Readonly<Record<ControlMetric, string>> = { actions: 'actions', wakes: 'wakes', modelCalls: 'model calls', tokens: 'tokens', usd: 'USD' }
const draft = (data?: SuperagentControlSnapshot): DailyLimitsDraft => ({
  actions: String(data?.limits.actions ?? ''), wakes: String(data?.limits.wakes ?? ''),
  modelCalls: String(data?.limits.modelCalls ?? ''), tokens: String(data?.limits.tokens ?? ''), usd: String(data?.limits.usd ?? ''),
})

/** Shared human-only superagent safety controls. Hub independently checks current ownership on every request. */
export function SuperagentControlPanel({ client, online }: { readonly client: SuperagentControlClient; readonly online: boolean }): ReactElement {
  const view = useSyncExternalStore(client.subscribe, client.getSnapshot, client.getSnapshot)
  const [fields, setFields] = useState<DailyLimitsDraft>(() => draft(view.data))
  const [confirmKill, setConfirmKill] = useState(false)
  const [formError, setFormError] = useState<string>()
  const baseId = useId(), errId = `${baseId}-err`
  useEffect(() => { void client.load() }, [client, online])
  useEffect(() => { setFields(draft(view.data)); setConfirmKill(false) }, [view.data])
  const ready = online && view.phase === 'ready', busy = view.phase === 'loading' || view.phase === 'saving', data = view.data
  const partial = data?.partial === true
  return <section className="superagent-controls" aria-label="Superagent safety controls" aria-busy={busy}>
    <h3>Owner controls</h3>
    <p>Pause admissions, kill the current generation, or set daily budgets. These controls never approve a task’s permissions.</p>
    <div className="superagent-controls__actions">
      <button type="button" className="btn" disabled={!online || busy} onClick={() => { setFormError(undefined); void client.load() }}>{view.phase === 'loading' ? 'Reloading…' : 'Reload controls'}</button>
    </div>
    {view.error === undefined ? null : <p role="alert" className="studio-error">{view.error}</p>}
    {!online ? <p role="status">Reconnect before changing controls.</p> : null}
    {data === undefined ? <p role="status">{busy ? 'Loading owner controls…' : 'Load the current Hub state before making changes.'}</p> : <>
      <p>Last confirmed status: <strong>{partial ? 'Partly paused' : data.killed ? 'Killed' : data.paused ? 'Paused' : 'Active'}</strong></p>
      {partial ? <p role="status">{data.paused || data.killed ? 'Your chat is paused, but Autopilot and Watch on the Hub can still start work.' : 'Your chat is running, but Autopilot and Watch on the Hub are paused.'} Pause or resume to make them match.</p> : null}
      <fieldset disabled={!ready}>
        <legend>Admission</legend>
        <div className="superagent-controls__actions">
          <button type="button" className="btn" disabled={!partial && (data.paused || data.killed)} onClick={() => { void client.save({ paused: true }) }}>Pause</button>
          <button type="button" className="btn" disabled={!partial && !data.paused && !data.killed} onClick={() => { void client.save({ paused: false, killed: false }) }}>Resume new work</button>
          <button type="button" className="btn btn--danger" disabled={data.killed} onClick={() => setConfirmKill(true)}>Kill</button>
        </div>
        {confirmKill ? <div className="superagent-controls__confirm" role="group" aria-label="Confirm superagent kill">
          <p>Kill cancels this generation and blocks further dispatch. It cannot undo an operation already sent. Resuming will not revive killed work.</p>
          <div className="superagent-controls__actions">
            <button type="button" className="btn btn--danger" onClick={() => { setConfirmKill(false); void client.save({ killed: true }) }}>Confirm kill</button>
            <button type="button" className="btn" onClick={() => setConfirmKill(false)}>Cancel</button>
          </div>
        </div> : null}
      </fieldset>
      <form onSubmit={e => {
        e.preventDefault()
        if (!ready) return
        try { const limits = parseDailyLimits(fields); setFormError(undefined); void client.save({ limits }) }
        catch (err) { setFormError(err instanceof Error ? err.message : 'Invalid daily budget') }
      }}>
        <fieldset disabled={!ready}>
          <legend>Daily budgets</legend>
          <p>Leave a limit blank for none. Zero blocks it. Work runs until a token or USD limit is reached, so the last call can go over it. Models on a plan or on your computer count as free, and work is refused when its price is unknown. Use starts again at midnight UTC.</p>
          {CONTROL_METRICS.map(key => {
            const inputId = `${baseId}-${key}`
            return <div key={key} className="superagent-controls__field">
              <label htmlFor={inputId}>Daily {LABELS[key]} limit</label>{' '}
              <input
                id={inputId} aria-label={`Daily ${LABELS[key]} limit`} type="number"
                inputMode={key === 'usd' ? 'decimal' : 'numeric'} min="0" step={key === 'usd' ? 'any' : '1'} value={fields[key]}
                aria-invalid={formError !== undefined ? true : undefined} {...(formError !== undefined ? { 'aria-describedby': errId } : {})}
                onChange={e => { const v = e.currentTarget.value; setFields(c => ({ ...c, [key]: v })); if (formError) setFormError(undefined) }}
              />
              <span className="superagent-controls__usage"> Used/reserved: {data.usage[key] === null ? 'Unknown' : String(data.usage[key])}</span>
            </div>
          })}
          {formError === undefined ? null : <p id={errId} role="alert" className="studio-error">{formError}</p>}
          <div className="superagent-controls__actions">
            <button type="submit" className="btn btn--solid">{view.phase === 'saving' ? 'Saving…' : 'Save daily budgets'}</button>
          </div>
        </fieldset>
      </form>
    </>}
  </section>
}
