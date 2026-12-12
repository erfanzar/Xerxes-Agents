// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { pageIsInactive, subscribePerfPaused, usePerfPaused } from './pageVisibility.js'

import {
  compactTokens,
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
} from '../../auth/usageView.js'
import { desktopCall } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { AntigravityLoginDialog } from './AcpRuntimePicker.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import { TaskModelsView, useTaskModels, type AgentUsage } from './TaskModels.js'
import type { AcpSessionBinding, Snapshot } from './store.js'

/** Plan windows are cached by the runtime. Never project a native profile's limits onto an ACP login. */
const REFRESH_MS = 60_000
const AGY_REFRESH_MS = 5 * REFRESH_MS

function ago(at: number, now: number): string {
  const seconds = Math.max(0, Math.round((now - at) / 1_000))
  if (seconds < 10) return 'just now'
  if (seconds < 60) return `${seconds}s ago`
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  return `${Math.floor(seconds / 3600)}h ago`
}

function percent(value: number): string {
  if (value > 0 && value < 0.1) return '<0.1%'
  if (value > 99.9 && value < 100) return '>99.9%'
  return `${Number(value.toFixed(1))}%`
}

function planName(name?: string): string {
  return name?.replace(/[_-]+/g, ' ').replace(/\bprolite\b/i, 'Pro Lite').trim() ?? ''
}

export function LimitMeter({ label, used, note, reset, prominent = false }: {
  label: string; used: number; note?: string | undefined; reset?: string | undefined; prominent?: boolean
}): ReactElement {
  const left = Math.max(0, Math.min(100, 100 - used))
  return <div className="usage-meter" data-level={left <= 10 ? 'full' : left <= 25 ? 'low' : 'ok'} data-main={prominent || undefined}>
    <div className="usage-meter__row">
      <span className="usage-meter__label">{label}</span>
      <span className="usage-meter__pct">{percent(left)} <span>left</span></span>
    </div>
    <div className="usage-meter__bar" role="meter" aria-label={`${label} remaining`} aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Number(left.toFixed(3))} aria-valuetext={`${percent(left)} left`}>
      <i style={{ width: `${left}%` }} />
    </div>
    <div className="usage-meter__meta">
      <span>{note || `${percent(100 - left)} used`}</span>
      {reset && <span>{reset === '0m' ? 'Reset due' : `Resets in ${reset}`}</span>}
    </div>
  </div>
}

function Limits({ profile, now, prominent = false }: { profile: UsageProfileView; now: number; prominent?: boolean }): ReactElement {
  return <div className="usage-plan__windows">
    {profile.windows.map((window, i) => <LimitMeter key={`${window.label}:${window.detail ?? ''}:${i}`}
      label={windowLabel(window)} used={window.usedPercent} note={windowNote(window)}
      prominent={prominent && profile.windows.length === 1} reset={resetIn(window, profile.fetchedAt, now)} />)}
  </div>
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
  const account = [usageSourceLabel(profile.source, profile.provider), planName(profile.plan)].filter(Boolean).join(' · ')
  return <li className="usage-plan" data-status={profile.status} data-active={profile.active || undefined}>
    <div className="usage-plan__head">
      <span className="usage-plan__dot" aria-hidden="true" />
      <strong title={profile.label === profile.profile ? profile.model : `${profile.profile} · ${profile.model}`}>{profile.label}</strong>
      <span className="usage-plan__account">{account}</span>
      {profile.active && <span className="usage-plan__badge">In use</span>}
      {profile.balance && <span className="usage-plan__balance">{profile.balance}</span>}
    </div>
    {profile.windows.length > 0 && <Limits profile={profile} now={now} />}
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
    {models.length > 0 && <ul className="usage-models">{ordered.map(model => <li key={JSON.stringify([model.model, model.profile])} className="usage-model">
      <div className="usage-model__row">
        <strong className="usage-model__name" title={model.profile ? `${model.model} · ${model.profile}` : model.model}>{model.model}</strong>
        <span className="usage-model__cost" data-unknown={(model.costUsd === undefined && model.costBasis !== 'subscription') || undefined} data-plan={model.costBasis === 'subscription' || undefined} title={model.costBasis === 'subscription' && model.costUsd !== undefined ? `At API prices: ${usd(model.costUsd)}` : undefined}>{costLabel(model.costUsd, model.costBasis)}</span>
      </div>
      <div className="usage-model__meta">{model.profile && <span>{model.profile} · </span>}{modelUsageSummary(model)}</div>
    </li>)}</ul>}
    <p className="usage__note">Estimates use published API prices. The total excludes subscription calls and models without prices.</p>
  </section>
}

type CompanionId = 'codex' | 'claude-code' | 'antigravity'
const companions: readonly CompanionId[] = ['codex', 'claude-code', 'antigravity']
const agentNames = { codex: 'Codex', 'claude-code': 'Claude Code', antigravity: 'Antigravity' }
type PlanState = {
  plan?: UsageProfileView
  error?: string
  loading?: boolean
  canSignIn?: boolean
  needsCli?: boolean
  signIn?: () => void
}
type AgentPlans = Partial<Record<CompanionId, PlanState>>

function activeAgent(snap: Snapshot): AcpSessionBinding | null {
  return snap.acpBinding?.transport && snap.acpBinding.transport !== 'native' ? snap.acpBinding : null
}

function planSummary(plan: UsageProfileView | undefined): string | undefined {
  if (!plan?.windows.length) return undefined
  const windows = plan.windows
  const limiting = windows.reduce((a, b) => a.usedPercent > b.usedPercent ? a : b)
  const left = percent(100 - limiting.usedPercent)
  return `${windowLabel(limiting)} · ${left} left`
}

function AgentMetrics({ usage }: { usage: AgentUsage }): ReactElement {
  const used = usage.context_used
  const max = usage.context_max
  const remaining = Math.max(0, (max ?? 0) - (used ?? 0))
  const left = max && used && compactTokens(max) === compactTokens(remaining)
    ? remaining.toLocaleString() : compactTokens(remaining)
  const rows = [
    ['Input', usage.input], ['Output', usage.output], ['Cached', usage.cached], ['Cache writes', usage.cache_write], ['Reasoning', usage.reasoning],
  ] as const
  const counts = rows.flatMap(([label, count]) => count !== undefined && (count > 0 || label === 'Input' || label === 'Output')
    ? [{ label, count }] : [])
  const cost = usage.cost
  return <div className="usage-agent__metrics">
    {used === 0 && max !== undefined && max > 0 && <span className="usage-context-empty">Context window · 0 of {compactTokens(max)} tokens used</span>}
    {used !== undefined && used > 0 && max !== undefined && max > 0 && <LimitMeter label="Context window" used={used / max * 100}
      note={`${compactTokens(used)} of ${compactTokens(max)} tokens used · ${left} left`} />}
    {(counts.length > 0 || usage.total !== undefined || cost || (used !== undefined && !max)) &&
      <dl className="usage-stats">
        {counts.map(({ label, count }) => <div key={label}><dt>{label}</dt><dd title={`${count.toLocaleString()} tokens`}>{compactTokens(count)}</dd></div>)}
        {usage.total !== undefined && <div><dt>Total tokens</dt><dd>{compactTokens(usage.total)}</dd></div>}
        {used !== undefined && !max && <div><dt>Context used</dt><dd>{compactTokens(used)}</dd></div>}
        {cost && <div><dt>Reported cost</dt><dd>{cost.currency === 'USD' ? usd(cost.amount) : `${cost.amount} ${cost.currency}`}</dd></div>}
      </dl>}
  </div>
}

function AgentLimits({ state, now, active }: { state: PlanState | undefined; now: number; active: boolean }): ReactElement {
  const profile = state?.plan
  return <>
    {profile?.windows.length ? <>
      <Limits profile={profile} now={now} prominent={active} />
      {state?.error && <p className="usage__empty" role="status">Last known limits · {state.error}</p>}
    </> : <p className="usage__empty" role="status">{state?.loading ? 'Checking limits…' : state?.error ||
      'This agent hasn’t reported plan limits.'}</p>}
    {state?.error && state.canSignIn && state.signIn && <div className="usage-check">
      <button type="button" disabled={state.loading} onClick={state.signIn}>Sign in to Antigravity</button>
    </div>}
    {state?.needsCli && <a className="usage-install" href="https://antigravity.google/docs/install/" target="_blank" rel="noreferrer">Install Antigravity CLI</a>}
  </>
}

export function AgentOverview({ binding, usage, plans, now }: {
  binding: AcpSessionBinding | null; usage: AgentUsage | undefined; plans: AgentPlans; now: number
}): ReactElement {
  const current = companions.find(id => id === binding?.agent_id && id === binding.provider)
  const source = current ? plans[current] : undefined
  // Old daemons used canSignIn for any quota failure. A live ACP connection
  // must never be shown as signed out, even while the daemon is upgrading.
  const state = current === 'antigravity' && binding?.connected && source?.error &&
    (source.canSignIn || /sign[ -]?in|log[ -]?in/i.test(source.error))
    ? { ...source, canSignIn: false, error: 'Antigravity is connected. Plan limits are temporarily unavailable.' }
    : source
  const others = companions.filter(id => id !== current && plans[id])
  const activeUsage = usage && usage.agentId === binding?.agent_id ? usage : undefined
  return <>
    {binding && <section className="usage-agent" aria-label="Current agent">
      <header className="usage-agent__header">
        <RuntimeBrandIcon provider={binding.provider} size={22} />
        <div>
          <h3>{binding.name}<span className="usage-agent__badge">{binding.transport === 'acp' ? 'ACP' : 'CLI'}</span></h3>
          <p>{[binding.current_model_name || binding.current_model, planName(state?.plan?.plan)].filter(Boolean).join(' · ')}</p>
        </div>
      </header>
      <AgentLimits state={state} active now={now} />
      {activeUsage ? <AgentMetrics usage={activeUsage} /> : <p className="usage__empty">No token usage reported for this conversation yet.</p>}
    </section>}
    {others.length > 0 && <section className="usage__section" aria-label="Agent limits">
      <h3 className="usage-section-title">{binding ? 'Other agents' : 'Agent limits'}</h3>
      <div className="usage-agent-list">{others.map(id => {
        const entry = plans[id]
        return <details key={id} className="usage-agent-row">
          <summary>
            <RuntimeBrandIcon provider={id} size={17} />
            <strong>{agentNames[id]}</strong>
            <span>{planSummary(entry?.plan) ?? (entry?.loading ? 'Checking…' : entry?.canSignIn ? 'Sign in' : entry?.needsCli ? 'Not installed' : 'Unavailable')}</span>
            <Icon name="chevron" size={12} />
          </summary>
          <AgentLimits state={entry} active={false} now={now} />
        </details>
      })}</div>
    </section>}
  </>
}

type UsageView = 'Overview' | 'Accounts' | 'Models'
const tabs: readonly UsageView[] = ['Overview', 'Accounts', 'Models']

// During an in-place upgrade, the old daemon checks a blank temporary home
// unless explicitly asked for the CLI's settings. Only retry that old reply.
export async function readAgentLimits(bridge: Parameters<typeof desktopCall>[0], key: string, id: CompanionId, refresh: boolean) {
  const raw = await desktopCall(bridge, key, 'usage.acp', { agent_id: id, refresh })
  const plan = raw.plan
  if (id === 'antigravity' && plan && typeof plan === 'object' &&
      'canSignIn' in plan && plan.canSignIn === true && !('loginStatus' in plan))
    return desktopCall(bridge, key, 'usage.acp', { agent_id: id, refresh: true, use_cli_settings: true })
  return raw
}

async function loadAgentPlan(key: string, id: CompanionId, refresh: boolean): Promise<PlanState> {
  try {
    const raw = await readAgentLimits(window.xerxes, key, id, refresh)
    if (id === 'antigravity' && raw.plan === null)
      return { needsCli: true, error: 'The official agy CLI is needed on this host to read plan limits.' }
    const plan = parseUsageReport({ profiles: [raw.plan] }).profiles[0]
    if (plan && plan.profile === id && plan.status === 'ok') return { plan }
    const canSignIn = id === 'antigravity' && raw.plan != null && typeof raw.plan === 'object' &&
      'loginStatus' in raw.plan && raw.plan.loginStatus === 'signed_out'
    const message = plan?.message ?? 'No plan limits reported by this agent.'
    return { error: id === 'antigravity' && !canSignIn && /sign[ -]?in|log[ -]?in/i.test(message)
      ? 'Antigravity plan limits are temporarily unavailable.' : message, canSignIn }
  } catch (e) {
    return { error: /unknown method/i.test(String(e)) ? 'Update the workspace runtime to read agent limits.' : 'Couldn’t refresh agent limits.' }
  }
}

export function UsagePanel({ snap }: { snap: Snapshot }): ReactElement {
  return <UsageWorkspace key={JSON.stringify([snap.storageScope, snap.sessionKey, snap.currentId])} snap={snap} />
}

function UsageWorkspace({ snap }: { snap: Snapshot }): ReactElement {
  const [view, setView] = useState<UsageView>('Overview')
  const [report, setReport] = useState<UsageReportView | null>(null)
  const [plans, setPlans] = useState<AgentPlans>({})
  const [agy, setAgy] = useState<PlanState>({})
  const [loginOpen, setLoginOpen] = useState(false)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const request = useRef(0)
  const online = snap.connection === 'online'
  const [revision, setRevision] = useState(0)
  const task = useTaskModels(snap, revision)
  const binding = activeAgent(snap)
  const ids = companions.filter(id => (binding?.agent_id === id && binding.provider === id) ||
    snap.acpAgents?.some(a => a.id === id && a.available && a.provider === id)).join(',')

  const hasAgy = ids.split(',').includes('antigravity')
  const paused = usePerfPaused()
  const checkActive = online && hasAgy && !paused && view === 'Overview' && !loginOpen
  const nextCheck = useRef(0)
  const checking = useRef(0)
  const checkAgy = useCallback(async (refresh = false) => {
    if (!online || !hasAgy || (!refresh && Date.now() < nextCheck.current)) return
    const generation = ++checking.current
    nextCheck.current = Infinity
    setAgy(previous => ({ ...previous, loading: true }))
    const result = await loadAgentPlan(snap.sessionKey, 'antigravity', refresh)
    if (generation !== checking.current) return
    nextCheck.current = (result.plan?.fetchedAt ?? Date.now()) + AGY_REFRESH_MS
    setAgy(previous => result.error && !result.canSignIn && !result.needsCli && previous.plan
      ? { ...result, plan: previous.plan } : result)
    setNow(Date.now())
  }, [snap.sessionKey, online, hasAgy])

  // Leave the other providers responsive while the local CLI starts.
  useEffect(() => {
    if (!checkActive) return
    void checkAgy()
    const timer = setInterval(() => { if (!pageIsInactive()) void checkAgy() }, REFRESH_MS)
    return () => clearInterval(timer)
  }, [checkActive, checkAgy])

  const missingAgy = snap.acpAgents?.some(a => a.id === 'antigravity' && a.provider === 'antigravity' && !a.available)
  const agentPlans = hasAgy ? { ...plans, antigravity: {
    ...agy, ...(online ? { signIn: () => setLoginOpen(true) } : {}),
  } } : missingAgy ? { ...plans, antigravity: {
    needsCli: true, error: 'The official agy CLI is needed on this host to read plan limits.',
  } } : plans

  const load = useCallback(async (refresh: boolean) => {
    if (refresh) setRevision(current => current + 1)
    const generation = ++request.current
    const active = () => generation === request.current
    const params = refresh ? { refresh: true } : {}
    const agents = companions.filter(id => id !== 'antigravity' && ids.split(',').includes(id))
    setLoading(true)
    setPlans(previous => Object.fromEntries(agents.map(id => [id, { ...previous[id], loading: true }])))
    // Slow or unavailable CLIs must never delay another provider's figures.
    const accounts = desktopCall(window.xerxes, snap.sessionKey, 'usage.report', params)
      .then(result => { if (active()) { setReport(parseUsageReport(result)); setError('') } })
      .catch(() => { if (active()) setError('Couldn’t refresh accounts. Try again when the runtime is connected.') })
    const requests = agents.map(async id => {
      const result = await loadAgentPlan(snap.sessionKey, id, refresh)
      if (active()) setPlans(previous => ({ ...previous, [id]: result.error && previous[id]?.plan
        ? { plan: previous[id]?.plan, error: result.error } : result }))
    })
    await Promise.all([accounts, ...requests])
    if (active()) { setNow(Date.now()); setLoading(false) }
  }, [snap.sessionKey, ids])

  useEffect(() => {
    if (!online) { setLoading(false); return }
    void load(false)
    const timer = setInterval(() => { if (!pageIsInactive()) void load(false) }, REFRESH_MS)
    return () => { clearInterval(timer); ++request.current }
  }, [load, online])
  useEffect(() => {
    const timer = setInterval(() => { if (!pageIsInactive()) setNow(Date.now()) }, 15_000)
    const unsub = subscribePerfPaused(() => { if (!pageIsInactive()) setNow(Date.now()) })
    return () => { clearInterval(timer); unsub() }
  }, [])

  const profiles = report?.profiles ?? []
  const activeProfile = profiles.find(row => row.active)
  const latest = view === 'Overview' && binding
    ? agentPlans[binding.agent_id as CompanionId]?.plan?.fetchedAt : report?.fetchedAt
  return <div className="usage usage-dashboard">
    {loginOpen && <AntigravityLoginDialog open onClose={() => setLoginOpen(false)}
      onSuccess={() => { setAgy({}); void checkAgy(true) }} />}
    <div className="usage-toolbar">
      <div className="usage-switch" role="group" aria-label="Usage view">
        {tabs.map(tab => <button key={tab} type="button" aria-pressed={tab === view} onClick={() => setView(tab)}>{tab}</button>)}
      </div>
      <button type="button" className="usage__refresh" disabled={loading || !online || (checkActive && agy.loading)}
        onClick={() => { void load(true); if (checkActive) void checkAgy(true) }}
        aria-label="Refresh usage" title="Refresh usage"><Icon name="retry" size={15} /></button>
    </div>
    {!online && <p className="usage__empty" role="status">Offline · Showing the last available figures</p>}
    {error && <p className="usage__error" role="alert">{error}</p>}
    {view === 'Overview' && <>
      {!binding && activeProfile && <ul className="usage-plans"><ProfileCard profile={activeProfile} now={now} /></ul>}
      <AgentOverview binding={binding} usage={task?.acp} plans={agentPlans} now={now} />
      {(!binding || !!task?.models.length) && <TaskModelsView task={task} hybrid={snap.runMode?.mode === 'hybrid'} />}
      {!binding && !activeProfile && !task && !ids && <p className="usage__empty">{loading ? 'Checking usage…' : 'Choose an account or agent to see usage.'}</p>}
    </>}
    {view === 'Accounts' && <section className="usage__section" aria-label="Xerxes accounts">
      {!profiles.length && <p className="usage__empty">{loading ? 'Checking accounts…' : 'No provider accounts found.'}</p>}
      {groupUsageProfiles(profiles).map(group => <div className="usage-group" key={group.kind}>
        <h4 className="usage-group__head"><span>{USAGE_GROUP_LABEL[group.kind]}</span><span className="usage-group__count">{group.profiles.length}</span></h4>
        <ul className="usage-plans">{group.profiles.map(profile => <ProfileCard key={profile.profile}
          profile={binding && profile.active ? { ...profile, active: false } : profile} now={now} />)}</ul>
      </div>)}
    </section>}
    {view === 'Models' && (report?.models ? <ModelSpend models={report.models} since={report.modelsSince} />
      : <p className="usage__empty">{loading ? 'Checking model usage…' : 'No model history available.'}</p>)}
    {online && <p className="usage-updated" role="status">{loading || (checkActive && agy.loading) ? 'Refreshing usage…' : latest ? `Updated ${ago(latest, now)}` : ''}</p>}
  </div>
}
