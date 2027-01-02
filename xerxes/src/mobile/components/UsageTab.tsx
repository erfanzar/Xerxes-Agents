// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, type ReactElement } from 'react'

import { compactTokens, costLabel, modelUsageSummary, resetIn, usageSourceLabel, usd, windowLabel, windowNote, type ModelUsageView, type UsageProfileView } from '../../auth/usageView.js'
import { useHubState, useServices } from '../context.js'
import { sentenceCase } from '../viewModel.js'
import { Glyph } from './Glyph.js'
import { Page, RefreshButton } from './Page.js'
import { ErrorBanner } from './Sheet.js'

const ALMOST_USED = 90

/** Counted like the totals above the list. Cached tokens are in each model's details. */
const modelTokens = (m: ModelUsageView): number => m.input + m.output
const tightest = (p: UsageProfileView): number => Math.max(-1, ...p.windows.map(w => w.usedPercent))
/** Nothing to show beyond the name: no limits, balance or facts, and no error to report. */
const isBare = (p: UsageProfileView): boolean => p.status === 'unsupported' && p.windows.length === 0 && p.balance === undefined && (p.facts ?? []).length === 0

function ProfileCard({ profile, now }: { profile: UsageProfileView; now: number }): ReactElement {
  // Some providers send the plan as a code, such as self_serve_business.
  const plan = profile.plan === undefined ? undefined : sentenceCase(profile.plan.replace(/_/g, ' '))
  const about = [...new Set([usageSourceLabel(profile.source, profile.provider), plan])].filter(name => name && name !== profile.label)
  return (
    <li className="card card-plain">
      <h3 className="card-title">{profile.label}</h3>
      {about.length === 0 ? null : <p className="block-meta">{about.join(' · ')}</p>}
      {profile.balance === undefined ? null : <p>{profile.balance}</p>}
      {profile.status !== 'ok' ? <p className="block-meta">{profile.status === 'unsupported' ? 'No usage limits published.' : profile.message ?? 'Unavailable.'}</p> : null}
      {(profile.facts ?? []).map(f => <p key={f.label} className="block-meta">{f.label}: {f.value}</p>)}
      {[...profile.windows].sort((a, b) => b.usedPercent - a.usedPercent).map(w => {
        const reset = resetIn(w, profile.fetchedAt, now), pct = Math.round(w.usedPercent), high = pct >= ALMOST_USED
        const note = [high ? 'Almost used up' : undefined, windowNote(w), reset ? `resets in ${reset}` : undefined].filter(Boolean).join(' · ')
        return (
          <div key={w.label + (w.detail ?? '')} className="usage-window">
            <p><span>{windowLabel(w)}</span> <strong>{pct}% used</strong></p>
            <progress className={high ? 'is-high' : undefined} max={100} value={pct} aria-label={`${windowLabel(w)} usage`} />
            {note === '' ? null : <p className={high ? 'block-meta is-bad' : 'block-meta'}>{sentenceCase(note)}</p>}
          </div>
        )
      })}
    </li>
  )
}

export function unavailableNotice(ids: readonly string[], label: (id: string) => string | undefined): string | undefined {
  if (ids.length === 0) return undefined
  const names = [...new Set(ids.map(label).filter((n): n is string => Boolean(n)))], unknown = ids.filter(id => !label(id)).length
  return `Not included, because they did not report usage: ${[...names, ...(unknown > 0 ? [`${unknown} other workspace${unknown === 1 ? '' : 's'}`] : [])].join(', ')}.`
}

export function UsageTab(): ReactElement {
  const state = useHubState()
  const { controller, now } = useServices()
  const { usage } = state, live = state.connection.state === 'live'
  useEffect(() => { if (live) void controller.loadUsage() }, [controller, live])

  const report = usage.phase === 'idle' ? undefined : usage.report, extras = usage.phase === 'idle' ? undefined : usage.extras
  const stamp = now(), missing = unavailableNotice(extras?.unavailable ?? [], id => state.workspaces[id]?.label)
  const profiles = report?.profiles ?? [], profileLabels = new Map(profiles.map(p => [p.profile, p.label] as const))
  const plans = profiles.filter(p => !isBare(p)).sort((a, b) => tightest(b) - tightest(a)), bare = profiles.filter(isBare)
  const models = [...report?.models ?? []].sort((a, b) => modelTokens(b) - modelTokens(a))
  const repeated = new Set(models.map(m => m.model).filter((name, i, all) => all.indexOf(name) !== i))
  const unpriced = models.some(m => m.costBasis === undefined && m.costUsd === undefined && m.local !== true)
  const since = report?.modelsSince === undefined ? undefined : new Date(report.modelsSince).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })

  return (
    <Page title="Usage" back={{ name: 'you' }} actions={<RefreshButton busy={usage.phase === 'loading'} disabled={!live} onClick={() => { void controller.loadUsage() }} />}>
      <div className="page-body">
        {usage.phase === 'loading' && report === undefined ? <p role="status" aria-busy="true">Loading usage…</p> : null}
        {usage.phase === 'idle' && !live ? <p>Usage loads once the connection is live.</p> : null}
        {usage.phase === 'error' ? <ErrorBanner message={`Could not load usage${report === undefined ? '' : ' (showing the last result)'}: ${usage.message}`} onRetry={() => { void controller.loadUsage() }} /> : null}
        {profiles.length === 0 ? null : (
          <>
            <h2 className="section-title">Plan limits</h2>
            {plans.length === 0 ? null : <ul className="cards usage-cards">{plans.map(p => <ProfileCard key={p.profile} profile={p} now={stamp} />)}</ul>}
            {bare.length === 0 ? null : <p className="page-note">No limits published: {bare.map(p => p.label).join(', ')}</p>}
          </>
        )}
        {extras === undefined ? null : (
          <>
            <h2 className="section-title">{since === undefined ? 'Total' : `Since ${since}`}</h2>
            <dl className="usage-metrics" aria-label="Usage summary">
              <div className="usage-metric"><dt className="usage-metric-label">Input tokens</dt><dd className="usage-metric-val">{compactTokens(extras.inputTokens)}</dd></div>
              <div className="usage-metric"><dt className="usage-metric-label">Output tokens</dt><dd className="usage-metric-val">{compactTokens(extras.outputTokens)}</dd></div>
              {extras.billableCostUsd !== undefined ? <div className="usage-metric"><dt className="usage-metric-label">{unpriced ? 'Billed, at least' : 'Billed'}</dt><dd className="usage-metric-val">{usd(extras.billableCostUsd)}</dd></div> : null}
            </dl>
          </>
        )}
        {models.length === 0 ? null : (
          <>
            <h2 className="section-title">By model</h2>
            <ul className="card card-rows rows">
              {models.map(m => {
                const profile = !repeated.has(m.model) ? undefined : m.profile === undefined ? 'no account' : profileLabels.get(m.profile) ?? m.profile
                return (
                  <li key={`${m.profile ?? ''}/${m.model}`}>
                    <details className="usage-model">
                      <summary className="row">
                        <span className="row-text"><span className="row-title">{m.model}</span><span className="row-sub">{[`${compactTokens(modelTokens(m))} tokens`, profile].filter(Boolean).join(' · ')}</span></span>
                        <span className="row-end">{m.local === true ? 'Local' : sentenceCase(costLabel(m.costUsd, m.costBasis))}</span><Glyph name="down" size={17} />
                      </summary>
                      <p className="block-meta">{modelUsageSummary(m)}</p>
                    </details>
                  </li>
                )
              })}
            </ul>
          </>
        )}
        {missing === undefined ? null : <p className="page-note">{missing}</p>}
        {usage.phase === 'ready' && profiles.length === 0 && models.length === 0 ? <p className="empty">No usage recorded yet.</p> : null}
      </div>
    </Page>
  )
}
