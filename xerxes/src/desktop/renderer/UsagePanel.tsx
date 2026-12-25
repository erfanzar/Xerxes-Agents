// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import { pageIsInactive, subscribePerfPaused, usePerfPaused } from './pageVisibility.js'
import { compactTokens, costLabel, modelUsageSummary, parseUsageReport, resetIn, usd, usageSourceLabel, windowLabel, windowNote, type ModelUsageView, type UsageProfileView, type UsageReportView } from '../../auth/usageView.js'
import { useShowsAgentChoices } from './agentChoices.js'
import { desktopCall } from './desktopRpc.js'
import { Icon } from './Icon.js'
import { AntigravityLoginDialog } from './AcpRuntimePicker.js'
import { RuntimeBrandIcon } from './BrandMark.js'
import { cloudLeads, TaskModelsView, useTaskModels, type AgentUsage } from './TaskModels.js'
import type { AcpSessionBinding, Snapshot } from './store.js'

const REFRESH_MS = 60_000, AGY_REFRESH_MS = 5 * REFRESH_MS, MISSING_AGY_MSG = 'The official agy CLI is needed on this host to read plan limits.'
const ago = (at: number, now: number): string => { const s = Math.max(0, Math.round((now - at) / 1_000)); return s < 10 ? 'just now' : s < 60 ? `${s}s ago` : s < 3600 ? `${Math.floor(s / 60)}m ago` : `${Math.floor(s / 3600)}h ago` }
const percent = (v: number): string => v > 0 && v < 0.1 ? '<0.1%' : v > 99.9 && v < 100 ? '>99.9%' : `${Number(v.toFixed(1))}%`
const planName = (name?: string): string => name?.replace(/[_-]+/g, ' ').replace(/\bprolite\b/i, 'Pro Lite').trim() ?? ''

export function LimitMeter({ label, used, note, reset, prominent = false }: { label: string; used: number; note?: string | undefined; reset?: string | undefined; prominent?: boolean }): ReactElement {
  const left = Math.max(0, Math.min(100, 100 - used))
  return <div className="usage-meter" data-level={left <= 10 ? 'full' : left <= 25 ? 'low' : 'ok'} data-main={prominent || undefined}>
    <div className="usage-meter__row"><span className="usage-meter__label">{label}</span><span className="usage-meter__pct">{percent(left)} <span>left</span></span></div>
    <div className="usage-meter__bar" role="meter" aria-label={`${label} remaining`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number(left.toFixed(3))} aria-valuetext={`${percent(left)} left`}><i style={{ width: `${left}%` }} /></div>
    <div className="usage-meter__meta"><span>{note || `${percent(100 - left)} used`}</span>{reset && <span>{reset === '0m' ? 'Reset due' : `Resets in ${reset}`}</span>}</div>
  </div>
}

const Limits = ({ profile, now, prominent = false }: { profile: UsageProfileView; now: number; prominent?: boolean }): ReactElement => (
  <div className="usage-plan__windows">{profile.windows.map((w, i) => <LimitMeter key={`${w.label}:${w.detail ?? ''}:${i}`} label={windowLabel(w)} used={w.usedPercent} note={windowNote(w)} prominent={prominent && profile.windows.length === 1} reset={resetIn(w, profile.fetchedAt, now)} />)}</div>
)

export type UsageGroupKind = 'claude' | 'codex' | 'gemini' | 'other'
const GROUP_ORDER: readonly UsageGroupKind[] = ['claude', 'codex', 'gemini', 'other']
export const USAGE_GROUP_LABEL: Record<UsageGroupKind, string> = { claude: 'Claude Code', codex: 'Codex', gemini: 'Gemini', other: 'Other' }
export const usageGroupOf = (provider: string): UsageGroupKind => { const n = provider.trim().toLowerCase(); return n === 'claude-code' || n === 'anthropic' ? 'claude' : n === 'openai-codex' || n === 'codex' ? 'codex' : n === 'gemini' || n === 'google' ? 'gemini' : 'other' }
const peakUse = (p: UsageProfileView): number => p.windows.length ? Math.max(...p.windows.map(w => w.usedPercent)) : 101
export const groupUsageProfiles = (profiles: readonly UsageProfileView[]): readonly { readonly kind: UsageGroupKind; readonly profiles: readonly UsageProfileView[] }[] =>
  GROUP_ORDER.map(kind => ({ kind, profiles: profiles.filter(p => usageGroupOf(p.provider) === kind).sort((a, b) => Number(b.active) - Number(a.active) || peakUse(a) - peakUse(b) || a.label.localeCompare(b.label)) })).filter(g => g.profiles.length > 0)

export function ProfileCard({ profile, now }: { profile: UsageProfileView; now: number }): ReactElement {
  const account = [usageSourceLabel(profile.source, profile.provider), planName(profile.plan)].filter(Boolean).join(' · ')
  return <li className="usage-plan" data-status={profile.status} data-active={profile.active || undefined}>
    <div className="usage-plan__head">
      <span className="usage-plan__dot" aria-hidden="true" /><strong title={profile.label === profile.profile ? profile.model : `${profile.profile} · ${profile.model}`}>{profile.label}</strong>
      <span className="usage-plan__account">{account}</span>{profile.active && <span className="usage-plan__badge">In use</span>}{profile.balance && <span className="usage-plan__balance">{profile.balance}</span>}
    </div>
    {profile.windows.length > 0 && <Limits profile={profile} now={now} />}
    {profile.facts && profile.facts.length > 0 && <dl className="usage-plan__facts">{profile.facts.map(f => <div key={f.label}><dt>{f.label}</dt><dd>{/^https:\/\//.test(f.value) ? <a href={f.value} target="_blank" rel="noreferrer">{f.value.includes('aistudio.google.com') ? 'Open in AI Studio' : 'Open usage page'}</a> : f.value}</dd></div>)}</dl>}
    {profile.status === 'error' && <p className="usage-plan__message" role="status">{profile.message || 'Usage is unavailable right now.'}</p>}
    {profile.status === 'unsupported' && <p className="usage-plan__message usage-plan__message--quiet">This provider doesn't publish usage limits or a balance.</p>}
    {profile.status === 'ok' && !profile.windows.length && !profile.balance && !profile.facts?.length && <p className="usage-plan__message usage-plan__message--quiet">No limits reported for this plan.</p>}
  </li>
}

export function ModelSpend({ models, since }: { models: readonly ModelUsageView[]; since: number | undefined }): ReactElement {
  const priced = models.filter(m => m.costUsd !== undefined && m.costBasis !== 'subscription'), total = priced.reduce((s, m) => s + (m.costUsd ?? 0), 0)
  const ordered = [...models].sort((a, b) => (b.costUsd ?? -1) - (a.costUsd ?? -1) || (b.input + b.output) - (a.input + a.output))
  const days = since ? Math.max(1, Math.round((Date.now() - since) / 86_400_000)) : 30
  return <section className="usage__section" aria-labelledby="usage-models">
    <header className="usage__head"><h3 id="usage-models">By model</h3><span className="usage__sub">Last {days} days{priced.length ? ` · ${usd(total)}` : ''}</span></header>
    {!models.length && <p className="usage__empty">No model calls recorded yet. Totals appear here as tasks run.</p>}
    {models.length > 0 && <ul className="usage-models">{ordered.map(m => <li key={JSON.stringify([m.model, m.profile])} className="usage-model">
      <div className="usage-model__row"><strong className="usage-model__name" title={m.profile ? `${m.model} · ${m.profile}` : m.model}>{m.model}</strong><span className="usage-model__cost" data-unknown={(m.costUsd === undefined && m.costBasis !== 'subscription') || undefined} data-plan={m.costBasis === 'subscription' || undefined} title={m.costBasis === 'subscription' && m.costUsd !== undefined ? `At API prices: ${usd(m.costUsd)}` : undefined}>{costLabel(m.costUsd, m.costBasis)}</span></div>
      <div className="usage-model__meta">{m.profile && <span>{m.profile} · </span>}{modelUsageSummary(m)}</div>
    </li>)}</ul>}
    <p className="usage__note">Estimates use published API prices. The total excludes subscription calls and models without prices.</p>
  </section>
}

type CompanionId = 'codex' | 'claude-code' | 'antigravity'
type PlanState = { plan?: UsageProfileView; error?: string; loading?: boolean; canSignIn?: boolean; needsCli?: boolean; signIn?: () => void }
type AgentPlans = Partial<Record<CompanionId, PlanState>>
type UsageView = 'Overview' | 'Accounts' | 'Models'
const companions: readonly CompanionId[] = ['codex', 'claude-code', 'antigravity'], tabs: readonly UsageView[] = ['Overview', 'Accounts', 'Models']
const agentNames = { codex: 'Codex', 'claude-code': 'Claude Code', antigravity: 'Antigravity' }
const activeAgent = (snap: Snapshot): AcpSessionBinding | null => snap.acpBinding?.transport && snap.acpBinding.transport !== 'native' ? snap.acpBinding : null
const planSummary = (plan: UsageProfileView | undefined): string | undefined => { if (!plan?.windows.length) return undefined; const l = plan.windows.reduce((a, b) => a.usedPercent > b.usedPercent ? a : b); return `${windowLabel(l)} · ${percent(100 - l.usedPercent)} left` }

function AgentMetrics({ usage }: { usage: AgentUsage }): ReactElement {
  const used = usage.context_used, max = usage.context_max, rem = Math.max(0, (max ?? 0) - (used ?? 0))
  const left = max && used && compactTokens(max) === compactTokens(rem) ? rem.toLocaleString() : compactTokens(rem)
  const counts = ([['Input', usage.input], ['Output', usage.output], ['Cached', usage.cached], ['Cache writes', usage.cache_write], ['Reasoning', usage.reasoning]] as const).flatMap(([label, count]) => count !== undefined && (count > 0 || label === 'Input' || label === 'Output') ? [{ label, count }] : [])
  return <div className="usage-agent__metrics">
    {used === 0 && max !== undefined && max > 0 && <span className="usage-context-empty">Context window · 0 of {compactTokens(max)} tokens used</span>}
    {used !== undefined && used > 0 && max !== undefined && max > 0 && <LimitMeter label="Context window" used={used / max * 100} note={`${compactTokens(used)} of ${compactTokens(max)} tokens used · ${left} left`} />}
    {(counts.length > 0 || usage.total !== undefined || usage.cost || (used !== undefined && !max)) && <dl className="usage-stats">
      {counts.map(({ label, count }) => <div key={label}><dt>{label}</dt><dd title={`${count.toLocaleString()} tokens`}>{compactTokens(count)}</dd></div>)}
      {usage.total !== undefined && <div><dt>Total tokens</dt><dd>{compactTokens(usage.total)}</dd></div>}
      {used !== undefined && !max && <div><dt>Context used</dt><dd>{compactTokens(used)}</dd></div>}
      {usage.cost && <div><dt>Reported cost</dt><dd>{usage.cost.currency === 'USD' ? usd(usage.cost.amount) : `${usage.cost.amount} ${usage.cost.currency}`}</dd></div>}
    </dl>}
  </div>
}

const AgentLimits = ({ state, now, active }: { state: PlanState | undefined; now: number; active: boolean }): ReactElement => <>
  {state?.plan?.windows.length ? <><Limits profile={state.plan} now={now} prominent={active} />{state?.error && <p className="usage__empty" role="status">Last known limits · {state.error}</p>}</>
    : <p className="usage__empty" role="status">{state?.loading ? 'Checking limits…' : state?.error || 'This agent hasn’t reported plan limits.'}</p>}
  {state?.error && state.canSignIn && state.signIn && <div className="usage-check"><button type="button" disabled={state.loading} onClick={state.signIn}>Sign in to Antigravity</button></div>}
  {state?.needsCli && <a className="usage-install" href="https://antigravity.google/docs/install/" target="_blank" rel="noreferrer">Install Antigravity CLI</a>}
</>

export function AgentOverview({ binding, usage, plans, now }: { binding: AcpSessionBinding | null; usage: AgentUsage | undefined; plans: AgentPlans; now: number }): ReactElement {
  const current = companions.find(id => id === binding?.agent_id && id === binding.provider), source = current ? plans[current] : undefined
  const state = current === 'antigravity' && binding?.connected && source?.error && (source.canSignIn || /sign[ -]?in|log[ -]?in/i.test(source.error)) ? { ...source, canSignIn: false, error: 'Antigravity is connected. Plan limits are temporarily unavailable.' } : source
  const others = companions.filter(id => id !== current && plans[id]), activeUsage = usage && usage.agentId === binding?.agent_id ? usage : undefined
  return <>
    {binding && <section className="usage-agent" aria-label="Current agent">
      <header className="usage-agent__header"><RuntimeBrandIcon provider={binding.provider} size={22} /><div><h3>{binding.name}<span className="usage-agent__badge">{binding.transport === 'acp' ? 'ACP' : 'CLI'}</span></h3><p>{[binding.current_model_name || binding.current_model, planName(state?.plan?.plan)].filter(Boolean).join(' · ')}</p></div></header>
      <AgentLimits state={state} active now={now} />
      {activeUsage ? <AgentMetrics usage={activeUsage} /> : <p className="usage__empty">No token usage reported for this conversation yet.</p>}
    </section>}
    {others.length > 0 && <section className="usage__section" aria-label="Agent limits">
      <h3 className="usage-section-title">{binding ? 'Other agents' : 'Agent limits'}</h3>
      <div className="usage-agent-list">{others.map(id => { const entry = plans[id]; return <details key={id} className="usage-agent-row"><summary><RuntimeBrandIcon provider={id} size={17} /><strong>{agentNames[id]}</strong><span>{planSummary(entry?.plan) ?? (entry?.loading ? 'Checking…' : entry?.canSignIn ? 'Sign in' : entry?.needsCli ? 'Not installed' : 'Unavailable')}</span><Icon name="chevron" size={12} /></summary><AgentLimits state={entry} active={false} now={now} /></details> })}</div>
    </section>}
  </>
}

export async function readAgentLimits(bridge: Parameters<typeof desktopCall>[0], key: string, id: CompanionId, refresh: boolean) {
  const raw = await desktopCall(bridge, key, 'usage.acp', { agent_id: id, refresh }), plan = raw.plan
  return id === 'antigravity' && plan && typeof plan === 'object' && 'canSignIn' in plan && plan.canSignIn === true && !('loginStatus' in plan)
    ? desktopCall(bridge, key, 'usage.acp', { agent_id: id, refresh: true, use_cli_settings: true }) : raw
}

async function loadAgentPlan(key: string, id: CompanionId, refresh: boolean): Promise<PlanState> {
  try {
    const raw = await readAgentLimits(window.xerxes, key, id, refresh)
    if (id === 'antigravity' && raw.plan === null) return { needsCli: true, error: MISSING_AGY_MSG }
    const plan = parseUsageReport({ profiles: [raw.plan] }).profiles[0]
    if (plan && plan.profile === id && plan.status === 'ok') return { plan }
    const canSignIn = id === 'antigravity' && raw.plan != null && typeof raw.plan === 'object' && 'loginStatus' in raw.plan && raw.plan.loginStatus === 'signed_out'
    const message = plan?.message ?? 'No plan limits reported by this agent.'
    return { error: id === 'antigravity' && !canSignIn && /sign[ -]?in|log[ -]?in/i.test(message) ? 'Antigravity plan limits are temporarily unavailable.' : message, canSignIn }
  } catch (e) { return { error: /unknown method/i.test(String(e)) ? 'Update the workspace runtime to read agent limits.' : 'Couldn’t refresh agent limits.' } }
}

export const UsagePanel = ({ snap }: { snap: Snapshot }): ReactElement => <UsageWorkspace key={JSON.stringify([snap.storageScope, snap.sessionKey, snap.currentId])} snap={snap} />

function UsageWorkspace({ snap }: { snap: Snapshot }): ReactElement {
  const [view, setView] = useState<UsageView>('Overview'), [report, setReport] = useState<UsageReportView | null>(null), [plans, setPlans] = useState<AgentPlans>({}), [agy, setAgy] = useState<PlanState>({})
  const [loginOpen, setLoginOpen] = useState(false), [error, setError] = useState(''), [loading, setLoading] = useState(false), [now, setNow] = useState(() => Date.now()), [revision, setRevision] = useState(0)
  const request = useRef(0), nextCheck = useRef(0), checking = useRef(0), online = snap.connection === 'online', task = useTaskModels(snap, revision), binding = activeAgent(snap)
  // Other agents' own limits matter only to someone who runs chats with them.
  const agents = useShowsAgentChoices()
  const ids = companions.filter(id => (binding?.agent_id === id && binding.provider === id) || agents && snap.acpAgents?.some(a => a.id === id && a.available && a.provider === id)).join(',')
  const hasAgy = ids.split(',').includes('antigravity'), paused = usePerfPaused(), checkActive = online && hasAgy && !paused && view === 'Overview' && !loginOpen
  const checkAgy = useCallback(async (refresh = false) => {
    if (!online || !hasAgy || (!refresh && Date.now() < nextCheck.current)) return
    const gen = ++checking.current; nextCheck.current = Infinity; setAgy(p => ({ ...p, loading: true }))
    const res = await loadAgentPlan(snap.sessionKey, 'antigravity', refresh)
    if (gen !== checking.current) return
    nextCheck.current = (res.plan?.fetchedAt ?? Date.now()) + AGY_REFRESH_MS
    setAgy(p => res.error && !res.canSignIn && !res.needsCli && p.plan ? { ...res, plan: p.plan } : res); setNow(Date.now())
  }, [snap.sessionKey, online, hasAgy])
  useEffect(() => { if (!checkActive) return; void checkAgy(); const t = setInterval(() => { if (!pageIsInactive()) void checkAgy() }, REFRESH_MS); return () => clearInterval(t) }, [checkActive, checkAgy])
  const missingAgy = agents && snap.acpAgents?.some(a => a.id === 'antigravity' && a.provider === 'antigravity' && !a.available)
  const agentPlans = hasAgy ? { ...plans, antigravity: { ...agy, ...(online ? { signIn: () => setLoginOpen(true) } : {}) } } : missingAgy ? { ...plans, antigravity: { needsCli: true, error: MISSING_AGY_MSG } } : plans
  const load = useCallback(async (refresh: boolean) => {
    if (refresh) setRevision(c => c + 1)
    const gen = ++request.current, active = () => gen === request.current, agents = companions.filter(id => id !== 'antigravity' && ids.split(',').includes(id))
    setLoading(true); setPlans(p => Object.fromEntries(agents.map(id => [id, { ...p[id], loading: true }])))
    const accounts = desktopCall(window.xerxes, snap.sessionKey, 'usage.report', refresh ? { refresh: true } : {}).then(r => { if (active()) { setReport(parseUsageReport(r)); setError('') } }).catch(() => { if (active()) setError('Couldn’t refresh accounts. Try again when the runtime is connected.') })
    await Promise.all([accounts, ...agents.map(async id => { const r = await loadAgentPlan(snap.sessionKey, id, refresh); if (active()) setPlans(p => ({ ...p, [id]: r.error && p[id]?.plan ? { plan: p[id]?.plan, error: r.error } : r })) })])
    if (active()) { setNow(Date.now()); setLoading(false) }
  }, [snap.sessionKey, ids])
  useEffect(() => { if (!online) { setLoading(false); return } void load(false); const t = setInterval(() => { if (!pageIsInactive()) void load(false) }, REFRESH_MS); return () => { clearInterval(t); ++request.current } }, [load, online])
  useEffect(() => { const t = setInterval(() => { if (!pageIsInactive()) setNow(Date.now()) }, 15_000), u = subscribePerfPaused(() => { if (!pageIsInactive()) setNow(Date.now()) }); return () => { clearInterval(t); u() } }, [])
  const profiles = report?.profiles ?? [], activeProfile = profiles.find(r => r.active), latest = view === 'Overview' && binding ? agentPlans[binding.agent_id as CompanionId]?.plan?.fetchedAt : report?.fetchedAt
  return <div className="usage usage-dashboard">
    {loginOpen && <AntigravityLoginDialog open onClose={() => setLoginOpen(false)} onSuccess={() => { setAgy({}); void checkAgy(true) }} />}
    <div className="usage-toolbar">
      <div className="usage-switch" role="group" aria-label="Usage view">{tabs.map(t => <button key={t} type="button" aria-pressed={t === view} onClick={() => setView(t)}>{t}</button>)}</div>
      <button type="button" className="usage__refresh" disabled={loading || !online || (checkActive && agy.loading)} onClick={() => { void load(true); if (checkActive) void checkAgy(true) }} aria-label="Refresh usage" title="Refresh usage"><Icon name="retry" size={15} /></button>
    </div>
    {!online && <p className="usage__empty" role="status">Offline · Showing the last available figures</p>}
    {error && <p className="usage__error" role="alert">{error}</p>}
    {view === 'Overview' && <>
      {!binding && activeProfile && <ul className="usage-plans"><ProfileCard profile={activeProfile} now={now} /></ul>}
      <AgentOverview binding={binding} usage={task?.acp} plans={agentPlans} now={now} />
      {(!binding || !!task?.models.length) && <TaskModelsView task={task} hybrid={snap.runMode?.mode === 'hybrid'} cloudLeads={cloudLeads(snap)} />}
      {!binding && !activeProfile && !task && !ids && <p className="usage__empty">{loading ? 'Checking usage…' : 'Choose an account or agent to see usage.'}</p>}
    </>}
    {view === 'Accounts' && <section className="usage__section" aria-label="Xerxes accounts">
      {!profiles.length && <p className="usage__empty">{loading ? 'Checking accounts…' : 'No provider accounts found.'}</p>}
      {groupUsageProfiles(profiles).map(g => <div className="usage-group" key={g.kind}><h4 className="usage-group__head"><span>{USAGE_GROUP_LABEL[g.kind]}</span><span className="usage-group__count">{g.profiles.length}</span></h4><ul className="usage-plans">{g.profiles.map(p => <ProfileCard key={p.profile} profile={binding && p.active ? { ...p, active: false } : p} now={now} />)}</ul></div>)}
    </section>}
    {view === 'Models' && (report?.models ? <ModelSpend models={report.models} since={report.modelsSince} /> : <p className="usage__empty">{loading ? 'Checking model usage…' : 'No model history available.'}</p>)}
    {online && <p className="usage-updated" role="status">{loading || (checkActive && agy.loading) ? 'Refreshing usage…' : latest ? `Updated ${ago(latest, now)}` : ''}</p>}
  </div>
}
