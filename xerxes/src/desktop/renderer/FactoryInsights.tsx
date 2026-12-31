// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useId, useRef, useState, type ReactElement } from 'react'
import type { FactoryBoardRow } from '../../client/factoryBoard.js'
import {
  FACTORY_RECIPES, FACTORY_RECIPE_ISSUES, FACTORY_RECIPE_VERSION, factoryMetrics, factoryRecipeMatches, factorySample, isFactoryInsightRequest, isFactoryInsights,
  type FactoryInsightRequest, type FactoryInsightResult, type FactoryPreferenceChange, type FactoryProposal,
} from '../../client/factoryInsights.js'
import { isPlainObject } from '../../client/wireSchema.js'
import { durationOf } from './duration.js'
import { canViewFactoryBoard, store, type Snapshot } from './store.js'

interface Props { rows: readonly FactoryBoardRow[]; snap: Snapshot; truncated: boolean }
const available = (snap: Snapshot): boolean => canViewFactoryBoard(snap) && !!snap.factoryBoard?.open && !snap.factoryBoard.error
const identity = (snap: Snapshot): string => JSON.stringify([snap.cwd, snap.sessionKey, snap.currentId, snap.sessionOpenRevision])

export async function requestFactoryInsights(snap: Snapshot, request: FactoryInsightRequest, current = store.getSnapshot,
  bridge: { call(method: string, params: Record<string, unknown>): Promise<unknown> } = window.xerxes): Promise<FactoryInsightResult> {
  const check = () => {
    const live = current()
    if (!available(snap) || !available(live) || identity(live) !== identity(snap) || live.factoryBoard !== snap.factoryBoard) throw new Error('Reopen Insights')
  }
  check()
  if (!isFactoryInsightRequest(request)) throw new Error('Invalid preference')
  const response = await bridge.call('factory.run', { ...request, session_key: snap.sessionKey, session_id: snap.currentId })
  check()
  if (!isPlainObject(response) || response.ok !== true || !isFactoryInsights(response.insights)) throw new Error('Refresh insights')
  if (request.action === 'preference') {
    const { preferences, proposals } = response.insights, { change } = request
    const confirmed = change.kind === 'concurrency' ? preferences.concurrency === change.value
      : change.kind === 'dismiss' ? !preferences[change.recipe] && !proposals.some(p => p.recipe === change.recipe)
      : preferences[change.recipe] === (change.kind === 'adopt')
    if (!confirmed || preferences.revision === request.revision) throw new Error('Refresh preferences')
  }
  return response.insights
}

const count = (n: number, unit: string) => `${n} ${unit}${n === 1 ? '' : 's'}`
const cost = (usd: number): string => usd > 0 && usd < 0.01 ? '<$0.01' : `$${usd.toFixed(2)}`
const date = (time: number) => new Date(time).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })

function Summary({ rows, truncated }: Pick<Props, 'rows' | 'truncated'>): ReactElement {
  const m = factoryMetrics(rows), sample = factorySample(rows)
  const from = m.oldest === undefined ? '' : date(m.oldest), to = m.newest === undefined ? '' : date(m.newest)
  const durations = sample.flatMap(({ startedAt, handoffAt }) =>
    startedAt !== undefined && handoffAt !== undefined && handoffAt >= startedAt ? [handoffAt - startedAt] : []).sort((a, b) => a - b)
  const middle = Math.floor(durations.length / 2), upper = durations[middle]
  const median = upper === undefined ? undefined : durations.length % 2 ? upper : (upper + (durations[middle - 1] ?? upper)) / 2
  const unknown = [m.missingStats && `${m.missingStats} without stats`, m.incompleteUsage && `${m.incompleteUsage} with usage incomplete`,
    m.unpriced && `${m.unpriced} with pricing unavailable`].filter(Boolean).join(' · ')
  return <section className="factory-insights__summary" aria-label="Project outcomes">
    <dl className="factory-insights__metrics">
      <div><dt>First pass</dt><dd>{m.handoffs ? `${Math.round(100 * m.firstPass / m.handoffs)}%` : '—'}</dd></div>
      <div><dt>Needed repair</dt><dd>{m.jobs ? sample.filter(row => row.repairs > 0).length : '—'}</dd></div>
      <div><dt>Stopped</dt><dd>{m.jobs ? sample.filter(row => row.status === 'stopped').length : '—'}</dd></div>
      <div><dt>Median to handoff</dt><dd>{median === undefined ? '—' : durationOf(median)}</dd></div>
    </dl>
    <div className="factory-insights__notes">
      <p>{m.jobs ? `Latest ${count(m.jobs, 'job')} updated ${from}${from === to ? '' : ` – ${to}`}` : 'No jobs yet'}{truncated || rows.length > m.jobs ? ' · History truncated' : ''}</p>
      {m.jobs > 0 && <>
        <p>{m.handoffs ? `${m.firstPass}/${m.handoffs} handoffs without repairs` : 'No handoffs yet'} · {durations.length ? count(durations.length, 'timed handoff') : 'Time to handoff unknown'}</p>
        <p>{[m.calls === null ? 'Calls unknown' : count(m.calls, 'call'), count(m.repairs, 'repair'), m.interventions === null ? 'Interventions unknown' : count(m.interventions, 'intervention'),
          m.estimatedUsd === null ? 'Cost unknown' : `${cost(m.estimatedUsd)} estimated${unknown ? ' (partial)' : ''}`].join(' · ')}</p>
        {unknown && <p>Recorded totals only · {unknown}</p>}
      </>}
    </div>
  </section>
}

const recipes = {
  earlyPreflight: {
    title: 'Check runners before showing the brief',
    before: 'A missing test runner can surface after you review the brief.',
    after: 'Check runner availability before presenting the brief.',
    test: 'Use a brief that needs an unavailable runner. Check that the missing runner is flagged before approval.',
    trial: 'Open an example and use Replay in the job workbench, if available. Compare missing runners detected before approval.',
  },
  fullReview: {
    title: 'Full review for every job',
    before: 'The job can use a smaller review team.',
    after: 'Require code, security, UI and UX reviews before handoff. This can add calls and time.',
    test: 'Use a small change that missed a specialist finding. Check that every specialist reviews it before handoff.',
    trial: 'Select full review for one job in its brief options. Compare findings, calls and time with an example before adopting.',
  },
}

interface RecipeProps {
  result: FactoryInsightResult | null
  rows: readonly FactoryBoardRow[]
  busy: boolean
  change: (change: FactoryPreferenceChange) => void
  open: (row: FactoryBoardRow) => void
  refresh?: () => void
  message?: string
}

function RecipeProposal({ proposal: p, rows, busy, change, open }: Pick<RecipeProps, 'rows' | 'busy' | 'change' | 'open'> & { proposal: FactoryProposal }): ReactElement {
  const titleId = useId()
  const { title, before, after, test, trial } = recipes[p.recipe]
  const matches = rows.filter(row => factoryRecipeMatches(p.recipe, row))
  const examples = p.examples.map(e => matches.find(row => row.id === e.id && row.sessionId === e.sessionId && row.revision === e.revision))
  if (matches.length !== p.count || !examples.every(row => row !== undefined)) return <p role="status">Jobs changed. Refresh insights to review this suggestion.</p>
  const reasons = FACTORY_RECIPE_ISSUES[p.recipe].flatMap(issue => {
    const jobs = matches.filter(row => row.issues?.includes(issue)).length
    const label = issue === 'ui' || issue === 'ux' ? issue.toUpperCase() : issue
    return jobs ? [`${jobs} ${label}`] : []
  })
  return <article className="factory-insights__proposal" aria-labelledby={titleId}>
    <h3 id={titleId}>{title} <span className="factory-insights__version">v{p.version}</span></h3>
    <p>{after}</p>
    <p className="factory-insights__note">Issues across {count(p.count, 'job')} · {reasons.join(' · ')}</p>
    <details className="factory-insights__review">
      <summary>Review suggestion</summary>
      <dl className="factory-insights__comparison">
        <div><dt>Before</dt><dd>{before}</dd></div>
        <div><dt>After</dt><dd>{after}</dd></div>
        <div><dt>Test case</dt><dd>{test}</dd></div>
      </dl>
      <p className="factory-insights__note">Try it first: {trial}</p>
      <div className="factory-insights__actions">
        <button type="button" className="btn" disabled={busy} onClick={() => change({ kind: 'adopt', recipe: p.recipe, proposalId: p.id })}>Adopt</button>
        <button type="button" className="factory-quiet" disabled={busy} onClick={() => change({ kind: 'dismiss', recipe: p.recipe, proposalId: p.id })}>Dismiss</button>
      </div>
    </details>
    <div className="factory-insights__examples">
      <h4>Jobs behind this suggestion</h4>
      <ul role="list">{examples.map(row => <li key={row.id}>
        <button type="button" className="factory-quiet" disabled={busy} onClick={() => open(row)}>{row.title}</button>
      </li>)}</ul>
    </div>
  </article>
}

export function FactoryRecipes({ rows, result, change, busy, open, refresh, message }: RecipeProps): ReactElement {
  const name = useId(), suggestionsId = useId(), preferencesId = useId(), sample = factorySample(rows)
  return <div className="factory-insights__body">
    <section className="factory-insights__suggestions" aria-labelledby={suggestionsId} aria-busy={busy && !result}>
      <h2 id={suggestionsId}>Suggested improvement</h2>
      {result?.proposals.length === 0 && <p className="factory-insights__note">No new suggestions. A pattern needs at least two distinct jobs.</p>}
      {result?.proposals.map(proposal => <RecipeProposal key={proposal.id} proposal={proposal} rows={sample} busy={busy} change={change} open={open} />)}
    </section>
    <section className="factory-insights__preferences" aria-labelledby={preferencesId}>
      <div className="factory-insights__actions">
        <h2 id={preferencesId}>Project preferences</h2>
        {refresh && <button type="button" className="factory-quiet" disabled={busy} onClick={refresh}>Refresh insights</button>}
      </div>
      <p className="factory-insights__note">Private to this project on this computer. Adopted suggestions affect future jobs only.</p>
      <p className="factory-insights__note" role="status">{message}</p>
      {result && <>
        <fieldset className="factory-insights__parallel" disabled={busy}>
          <legend>Parallel jobs</legend>
          <div className="factory-insights__actions">
            {([1, 2] as const).map(value => <label key={value}><input type="radio" name={name} checked={value === result.preferences.concurrency}
              onChange={() => change({ kind: 'concurrency', value })} />{value}</label>)}
          </div>
        </fieldset>
        {FACTORY_RECIPES.map(recipe => result.preferences[recipe] && <div className="factory-insights__active" key={recipe}>
          <p>{recipes[recipe].title} · v{FACTORY_RECIPE_VERSION}</p>
          <p className="factory-insights__note">Active for future jobs</p>
          <button type="button" className="factory-quiet" disabled={busy} aria-label={`Roll back: ${recipes[recipe].title}`}
            onClick={() => change({ kind: 'rollback', recipe })}>Roll back</button>
        </div>)}
      </>}
    </section>
  </div>
}

function InsightReview({ snap, rows }: Pick<Props, 'snap' | 'rows'>): ReactElement {
  const pending = useRef(0), [busy, setBusy] = useState(true), [result, setResult] = useState<FactoryInsightResult | null>(null)
  const [message, setMessage] = useState('')
  const load = async (request: FactoryInsightRequest) => {
    const token = ++pending.current
    setBusy(true); setMessage('')
    try {
      const next = await requestFactoryInsights(snap, request)
      if (token !== pending.current) return
      setResult(next)
      if (request.action === 'preference') setMessage(request.change.kind === 'dismiss' ? 'Suggestion dismissed' : 'Project preferences saved')
    } catch {
      if (token !== pending.current) return
      setResult(null)
      setMessage('Could not confirm project preferences. Refresh and review before trying again.')
    } finally { if (token === pending.current) setBusy(false) }
  }
  useEffect(() => {
    void load({ action: 'insights' })
    return () => { pending.current++ }
  }, [snap.factoryBoard])
  return <FactoryRecipes rows={rows} result={result} busy={busy || snap.workspaceBusy}
    refresh={() => void load({ action: 'insights' })} message={busy ? 'Updating…' : message} open={row => void store.openFactoryJob(snap, row)}
    change={change => { if (result) void load({ action: 'preference', revision: result.preferences.revision, change }) }} />
}

export function FactoryInsights({ snap, rows, truncated }: Props): ReactElement | null {
  if (!available(snap)) return null
  return <div className="factory-insights">
    <header className="factory-board__header"><div><h1>Insights</h1><p className="factory-insights__note">Outcomes and suggestions for this project</p></div></header>
    <Summary rows={rows} truncated={truncated} />
    <InsightReview key={identity(snap)} snap={snap} rows={rows} />
  </div>
}
