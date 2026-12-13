// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useEffect, useState, type ReactElement } from 'react'

import { compactTokens, costLabel, modelUsageSummary, resetIn, usageSourceLabel, usd, windowLabel, windowNote, type UsageProfileView } from '../../auth/usageView.js'
import { useHubState, useServices } from '../context.js'
import { HubStatusSheet } from './HubStatusSheet.js'
import { PushOptIn } from './PushOptIn.js'
import { ErrorBanner } from './Sheet.js'

function ProfileCard({ profile, now }: { profile: UsageProfileView; now: number }): ReactElement {
  return (
    <li className="card card-plain">
      <h3 className="card-title">{[profile.label, usageSourceLabel(profile.source, profile.provider), profile.plan].filter(Boolean).join(' · ')}</h3>
      {profile.balance === undefined ? null : <p>{profile.balance}</p>}
      {profile.status !== 'ok' ? <p className="block-meta">{profile.status === 'unsupported' ? 'No usage limits published.' : profile.message ?? 'Unavailable.'}</p> : null}
      {(profile.facts ?? []).map(f => <p key={f.label} className="block-meta">{f.label}: {f.value}</p>)}
      {profile.windows.map(w => {
        const reset = resetIn(w, profile.fetchedAt, now), pct = Math.round(w.usedPercent)
        return (
          <div key={w.label + (w.detail ?? '')} className="usage-window">
            <p><span>{windowLabel(w)}</span> <strong>{pct}% used</strong></p>
            <progress max={100} value={pct} aria-label={`${windowLabel(w)} usage`} />
            <p className="block-meta">{[windowNote(w), reset ? `resets in ${reset}` : undefined].filter(Boolean).join(' · ')}</p>
          </div>
        )
      })}
    </li>
  )
}

export function unavailableNotice(ids: readonly string[], label: (id: string) => string | undefined): string | undefined {
  if (ids.length === 0) return undefined
  const names = [...new Set(ids.map(label).filter((n): n is string => Boolean(n)))], unknown = ids.filter(id => !label(id)).length
  return `Usage is not available yet for ${[...names, ...(unknown > 0 ? [`${unknown} other workspace${unknown === 1 ? '' : 's'}`] : [])].join(', ')}. Those runtimes did not report usage.`
}

export function UsageTab(): ReactElement {
  const state = useHubState()
  const { controller, now } = useServices()
  const [hubSheet, setHubSheet] = useState(false)
  const { usage } = state, live = state.connection.state === 'live'
  useEffect(() => { if (live) void controller.loadUsage() }, [controller, live])

  const report = usage.phase === 'idle' ? undefined : usage.report, extras = usage.phase === 'idle' ? undefined : usage.extras
  const stamp = now(), missing = unavailableNotice(extras?.unavailable ?? [], id => state.workspaces[id]?.label)
  const profileLabels = new Map((report?.profiles ?? []).map(p => [p.profile, p.label] as const)), models = report?.models ?? []
  const repeated = new Set(models.map(m => m.model).filter((name, i, all) => all.indexOf(name) !== i))

  return (
    <section className="usage-page" aria-labelledby="usage-title">
      <div className="page-head">
        <h1 id="usage-title" className="page-title">Usage</h1>
        <div className="page-actions">
          <button type="button" className="btn" aria-haspopup="dialog" onClick={() => setHubSheet(true)}>Hub &amp; devices</button>
          <button type="button" className="btn" disabled={!live || usage.phase === 'loading'} onClick={() => { void controller.loadUsage() }}>{usage.phase === 'loading' ? 'Refreshing…' : 'Refresh'}</button>
        </div>
      </div>
      {hubSheet ? <HubStatusSheet onClose={() => setHubSheet(false)} /> : null}
      {usage.phase === 'loading' && report === undefined ? <p role="status" aria-busy="true">Loading usage…</p> : null}
      {usage.phase === 'idle' && !live ? <p>Usage loads once the connection is live.</p> : null}
      {usage.phase === 'error' ? <ErrorBanner message={`Could not load usage${report === undefined ? '' : ' (showing the last result)'}: ${usage.message}`} onRetry={() => { void controller.loadUsage() }} /> : null}
      {missing === undefined ? null : <p className="notice">{missing}</p>}
      {extras !== undefined ? (
        <dl className="usage-metrics" aria-label="Usage summary">
          <div className="usage-metric"><dt className="usage-metric-label">Input tokens</dt><dd className="usage-metric-val">{compactTokens(extras.inputTokens)}</dd></div>
          <div className="usage-metric"><dt className="usage-metric-label">Output tokens</dt><dd className="usage-metric-val">{compactTokens(extras.outputTokens)}</dd></div>
          {extras.billableCostUsd !== undefined ? <div className="usage-metric"><dt className="usage-metric-label">Billed</dt><dd className="usage-metric-val">{usd(extras.billableCostUsd)}</dd></div> : null}
        </dl>
      ) : null}
      {report !== undefined && report.profiles.length > 0 ? (
        <>
          <h2 className="section-title">Plans and keys</h2>
          <p className="block-meta">A plan shared by several workspaces is listed once.</p>
          <ul className="cards usage-cards">{report.profiles.map(p => <ProfileCard key={p.profile} profile={p} now={stamp} />)}</ul>
        </>
      ) : null}
      {report !== undefined && models.length > 0 ? (
        <>
          <h2 className="section-title">By model</h2>
          <ul className="cards usage-cards">
            {models.map(m => (
              <li key={`${m.profile ?? ''}/${m.model}`} className="card card-plain">
                <div className="usage-model-head"><h3 className="card-title">{m.model}</h3><strong className="usage-model-cost">{costLabel(m.costUsd, m.costBasis)}</strong></div>
                {m.profile !== undefined && (repeated.has(m.model) || profileLabels.has(m.profile)) ? <p className="block-meta">Profile: {profileLabels.get(m.profile) ?? m.profile}</p> : null}
                <p className="block-meta">{modelUsageSummary(m)}</p>
              </li>
            ))}
          </ul>
          {extras === undefined ? null : <p className="summary">Total {compactTokens(extras.inputTokens)} in · {compactTokens(extras.outputTokens)} out{extras.billableCostUsd !== undefined ? ` · ${usd(extras.billableCostUsd)} billed` : ''}{extras.subscriptionLabel !== undefined ? ` · ${extras.subscriptionLabel}` : ''}</p>}
        </>
      ) : null}
      {usage.phase === 'ready' && (report?.profiles.length ?? 0) === 0 && models.length === 0 ? <p className="empty">No usage recorded yet.</p> : null}
      <PushOptIn />
    </section>
  )
}
