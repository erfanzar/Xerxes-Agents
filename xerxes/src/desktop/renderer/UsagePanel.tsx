// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The rail's Usage tab: this session's statistics (always shown, live while
 * a turn runs), then every imported provider profile with its plan windows —
 * 5-hour, weekly, per-model — its API balance, or the plain reason there is
 * nothing to show. Quota numbers come from the runtime's `usage.report`, the
 * same answer the TUI's /usage panel renders.
 */

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { pageIsInactive, subscribePerfPaused } from './pageVisibility.js'

import {
  costLabel,
  modelUsageSummary,
  parseUsageReport,
  resetIn,
  usd,
  usageSourceLabel,
  windowLabel,
  windowNote,
  type ModelUsageView,
  type UsageProfileView,
  type UsageReportView,
  type UsageWindowView,
} from '../../auth/usageView.js'
import { desktopCall } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { TaskModelsSection } from './TaskModels.js'
import type { Snapshot } from './store.js'

/** Plan windows move slowly; the runtime caches each answer for a minute. */
const REFRESH_MS = 60_000

/** Only a nearly spent window gets colour; amber stays reserved for "you must act". */
function level(percent: number): 'ok' | 'full' {
  return percent >= 90 ? 'full' : 'ok'
}

function ago(at: number, now: number): string {
  const seconds = Math.max(0, Math.round((now - at) / 1_000))
  if (seconds < 10) return 'just now'
  if (seconds < 60) return `${seconds}s ago`
  return `${Math.round(seconds / 60)}m ago`
}

function Meter({ label, percent, note, reset }: { label: string; percent: number; note?: string | undefined; reset?: string | undefined }): ReactElement {
  const rounded = Math.round(percent)
  return <div className="usage-meter" data-level={level(percent)}>
    <div className="usage-meter__row"><span className="usage-meter__label">{label}</span><span className="usage-meter__pct">{rounded}%</span></div>
    <div className="usage-meter__bar" role="meter" aria-label={`${label} used`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={rounded}><i style={{ width: `${Math.max(percent > 0 ? 1.5 : 0, Math.min(100, percent))}%` }} /></div>
    {(note || reset) && <div className="usage-meter__meta">{note && <span>{note}</span>}{reset && <span>Resets in {reset}</span>}</div>}
  </div>
}

function windowMeter(window: UsageWindowView, profile: UsageProfileView, now: number): ReactElement {
  return <Meter key={window.label + (window.detail ?? '')} label={windowLabel(window)} percent={window.usedPercent} note={windowNote(window)} reset={resetIn(window, profile.fetchedAt, now)} />
}

export type UsageGroupKind = 'claude' | 'codex' | 'gemini' | 'other'
const GROUP_ORDER: readonly UsageGroupKind[] = ['claude', 'codex', 'gemini', 'other']
export const USAGE_GROUP_LABEL: Record<UsageGroupKind, string> = { claude: 'Claude Code', codex: 'Codex', gemini: 'Gemini', other: 'Other' }

/** Which family a profile belongs to, from its wire provider (Claude sign-ins run on claude-code or anthropic). */
export function usageGroupOf(provider: string): UsageGroupKind {
  const name = provider.trim().toLowerCase()
  if (name === 'claude-code' || name === 'anthropic') return 'claude'
  if (name === 'openai-codex' || name === 'codex') return 'codex'
  if (name === 'gemini' || name === 'google') return 'gemini'
  return 'other'
}

/** The most-used window's percent; unknown usage sorts after any known headroom. */
function peakUse(profile: UsageProfileView): number {
  return profile.windows.length ? Math.max(...profile.windows.map(window => window.usedPercent)) : 101
}

/** Groups in a fixed order (empty ones dropped); inside one, the active profile first, then most headroom. */
export function groupUsageProfiles(profiles: readonly UsageProfileView[]): readonly { readonly kind: UsageGroupKind; readonly profiles: readonly UsageProfileView[] }[] {
  return GROUP_ORDER.map(kind => ({
    kind,
    profiles: profiles.filter(profile => usageGroupOf(profile.provider) === kind)
      .sort((a, b) => Number(b.active) - Number(a.active) || peakUse(a) - peakUse(b) || a.label.localeCompare(b.label)),
  })).filter(group => group.profiles.length > 0)
}

export function ProfileCard({ profile, now }: { profile: UsageProfileView; now: number }): ReactElement {
  const account = [usageSourceLabel(profile.source, profile.provider), profile.plan].filter(Boolean).join(' · ')
  return <li className="usage-plan" data-status={profile.status} data-active={profile.active || undefined}>
    <div className="usage-plan__head">
      <span className="usage-plan__dot" aria-hidden="true" />
      <strong title={profile.label === profile.profile ? profile.model : `${profile.profile} · ${profile.model}`}>{profile.label}</strong>
      <span className="usage-plan__account">{account}</span>
      {profile.active && <span className="usage-plan__badge">In use</span>}
      {profile.balance && <span className="usage-plan__balance">{profile.balance}</span>}
    </div>
    {profile.windows.length > 0 && <div className="usage-plan__windows">{profile.windows.map(window => windowMeter(window, profile, now))}</div>}
    {profile.facts && profile.facts.length > 0 && <dl className="usage-plan__facts">{profile.facts.map(fact => <div key={fact.label}><dt>{fact.label}</dt><dd>{/^https:\/\//.test(fact.value) ? <a href={fact.value} target="_blank" rel="noreferrer">{fact.value.includes('aistudio.google.com') ? 'Open in AI Studio' : 'Open usage page'}</a> : fact.value}</dd></div>)}</dl>}
    {profile.status === 'error' && <p className="usage-plan__message" role="status">{profile.message || 'Usage is unavailable right now.'}</p>}
    {profile.status === 'unsupported' && <p className="usage-plan__message usage-plan__message--quiet">This provider doesn't publish usage limits or a balance.</p>}
    {profile.status === 'ok' && !profile.windows.length && !profile.balance && !profile.facts?.length && <p className="usage-plan__message usage-plan__message--quiet">No limits reported for this plan.</p>}
  </li>
}

/**
 * Spend by model over the report window, from the runtime's own record of
 * every provider round — tasks and subagents alike. A model nobody publishes
 * a price for shows its tokens and "price unknown", never an invented $0.
 */
export function ModelSpend({ models, since }: { models: readonly ModelUsageView[]; since: number | undefined }): ReactElement {
  // A plan-paid model's dollar figure is what API prices would charge, not
  // spend, so it never joins the total.
  const priced = models.filter(model => model.costUsd !== undefined && model.costBasis !== 'subscription')
  const total = priced.reduce((sum, model) => sum + (model.costUsd ?? 0), 0)
  const ordered = [...models].sort((a, b) => (b.costUsd ?? -1) - (a.costUsd ?? -1) || (b.input + b.output) - (a.input + a.output))
  const days = since ? Math.max(1, Math.round((Date.now() - since) / 86_400_000)) : 30
  return <section className="usage__section" aria-labelledby="usage-models">
    <header className="usage__head">
      <h3 id="usage-models">By model</h3>
      <span className="usage__sub">Last {days} days{priced.length ? ` · ${usd(total)}` : ''}</span>
    </header>
    {!models.length && <p className="usage__empty">No model calls recorded yet. Totals appear here as tasks run.</p>}
    {models.length > 0 && <ul className="usage-models">{ordered.map(model => <li key={model.model + (model.profile ?? '')} className="usage-model">
      <div className="usage-model__row">
        <strong className="usage-model__name" title={model.profile ? `${model.model} · ${model.profile}` : model.model}>{model.model}</strong>
        <span className="usage-model__cost" data-unknown={(model.costUsd === undefined && model.costBasis !== 'subscription') || undefined} data-plan={model.costBasis === 'subscription' || undefined} title={model.costBasis === 'subscription' && model.costUsd !== undefined ? `At API prices: ${usd(model.costUsd)}` : undefined}>{costLabel(model.costUsd, model.costBasis)}</span>
      </div>
      <div className="usage-model__meta">{modelUsageSummary(model)}</div>
    </li>)}</ul>}
    <p className="usage__note">Estimated by Xerxes from the tokens it sent, at each model's published price. Models on a subscription plan are included in the plan and not counted in the total.</p>
  </section>
}

export function UsagePanel({ snap }: { snap: Snapshot }): ReactElement {
  const [report, setReport] = useState<UsageReportView | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const alive = useRef(true)
  useEffect(() => { alive.current = true; return () => { alive.current = false } }, [])
  const online = snap.connection === 'online'

  const load = useCallback(async (refresh: boolean) => {
    setLoading(true)
    try {
      const result = await desktopCall(window.xerxes, snap.sessionKey, 'usage.report', refresh ? { refresh: true } : {})
      if (!alive.current) return
      setReport(parseUsageReport(result)); setError('')
    } catch (failure) {
      if (!alive.current) return
      const message = failure instanceof Error ? failure.message : String(failure)
      setError(/unknown method/i.test(message) ? 'Plan limits need the latest runtime. Update the runtime to see them.' : message)
    } finally { if (alive.current) setLoading(false) }
  }, [snap.sessionKey])

  useEffect(() => {
    if (!online) return
    void load(false)
    const timer = setInterval(() => { if (!pageIsInactive()) void load(false) }, REFRESH_MS)
    return () => clearInterval(timer)
  }, [load, online])
  // Countdowns and "updated 20s ago" stay true between fetches while active.
  useEffect(() => {
    const timer = setInterval(() => { if (!pageIsInactive()) setNow(Date.now()) }, 15_000)
    const unsub = subscribePerfPaused(() => { if (!pageIsInactive()) setNow(Date.now()) })
    return () => { clearInterval(timer); unsub() }
  }, [])

  const profiles = report?.profiles ?? []

  // This task's models first (where it ran, and what the cloud cost), then
  // the account: plans, keys and limits. The task's timings stay in the
  // Activity card's session statistics.
  return <div className="usage">
    <TaskModelsSection snap={snap} />
    <section className="usage__section" aria-labelledby="usage-plans" aria-busy={loading || undefined}>
      <header className="usage__head">
        <h3 id="usage-plans">Plans &amp; keys</h3>
        {report && <span className="usage__sub">{online ? 'Updated' : 'Offline · last updated'} {ago(report.fetchedAt, now)}</span>}
        <button type="button" className="usage__refresh" disabled={loading || !online} onClick={() => void load(true)} aria-label="Refresh plan usage" title="Refresh plan usage"><Icon name="retry" size={13} /></button>
      </header>
      {error && <p className="usage__error" role="alert">{error}</p>}
      {!report && !error && <p className="usage__empty" role="status">{online ? 'Checking your plans…' : 'Plan usage appears when the runtime is connected.'}</p>}
      {report && !profiles.length && <p className="usage__empty">No provider profiles yet. Add one from the model picker to see its limits here.</p>}
      {groupUsageProfiles(profiles).map(group => <div className="usage-group" key={group.kind} data-kind={group.kind}>
        <h4 className="usage-group__head"><span>{USAGE_GROUP_LABEL[group.kind]}</span><span className="usage-group__count">{group.profiles.length}</span></h4>
        <ul className="usage-plans">{group.profiles.map(profile => <ProfileCard key={profile.profile} profile={profile} now={now} />)}</ul>
      </div>)}
    </section>
    {report?.models && <ModelSpend models={report.models} since={report.modelsSince} />}
  </div>
}
