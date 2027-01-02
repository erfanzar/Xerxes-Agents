// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure usage report types, parsers, and formatters (compiles under tsconfig.mobile.json with types: []). */

export interface UsageWindowView { readonly label: string; readonly usedPercent: number; readonly resetsAt?: number; readonly resetAfterSeconds?: number; readonly detail?: string }
export interface UsageProfileView {
  readonly profile: string; readonly label: string; readonly provider: string; readonly model: string; readonly active: boolean
  readonly source?: string; readonly status: 'ok' | 'unsupported' | 'error'; readonly plan?: string; readonly windows: readonly UsageWindowView[]
  readonly balance?: string; readonly facts?: readonly { readonly label: string; readonly value: string }[]; readonly message?: string; readonly fetchedAt?: number
}
export interface ModelUsageView {
  readonly model: string; readonly profile?: string; readonly calls: number; readonly input: number; readonly output: number
  readonly cacheRead: number; readonly cacheWrite: number; readonly costUsd?: number; readonly costBasis?: 'subscription'; readonly local?: boolean | null
}
export type ModelRole = 'worker' | 'advisor' | 'subagent'
export interface TaskModelUsageView extends ModelUsageView { readonly role?: ModelRole; readonly bytesSent?: number }
export interface AdvisorLimitsView { readonly profile: string; readonly maxCalls: number; readonly maxUsd: number }
export interface SessionUsageView {
  readonly model: string; readonly turns: number; readonly steps: number; readonly modelMs: number; readonly toolMs: number
  readonly ttftMs?: number; readonly tokensPerSecond?: number; readonly cacheHitRate?: number; readonly input: number; readonly output: number
  readonly calls?: number; readonly contextUsed: number; readonly contextMax: number; readonly costUsd?: number
  readonly costBasis?: 'subscription'; readonly models?: readonly TaskModelUsageView[]; readonly advisor?: AdvisorLimitsView
}
export interface UsageReportView {
  readonly fetchedAt: number; readonly profiles: readonly UsageProfileView[]; readonly session?: SessionUsageView
  readonly models?: readonly ModelUsageView[]; readonly modelsSince?: number
}
export interface TaskSplit {
  readonly localTokens: number; readonly cloudTokens: number; readonly unknownTokens: number; readonly localShare: number | null
  readonly advisorCalls: number; readonly cloudUsd: number | undefined; readonly cloudOnPlan: boolean; readonly bytesSent: number
}

const SOURCE_NAMES: Readonly<Record<string, string>> = { claude: 'Claude', codex: 'ChatGPT', kimi: 'Kimi Code', zai: 'Z.ai', openrouter: 'OpenRouter', deepseek: 'DeepSeek', moonshot: 'Moonshot' }
export const usageSourceLabel = (source: string | undefined, provider: string): string => (source && SOURCE_NAMES[source]) || provider
export const usd = (amount: number): string => `$${amount.toFixed(amount > 0 && amount < 0.01 ? 4 : 2)}`
export const costLabel = (costUsd: number | undefined, costBasis: 'subscription' | undefined | null): string =>
  costBasis === 'subscription' ? 'Included in plan' : costUsd === undefined ? 'price unknown' : usd(costUsd)

const rec = (v: unknown): Record<string, unknown> => (v !== null && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : {})
const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
const str = (v: unknown): string | undefined => (typeof v === 'string' && v.trim() ? v : undefined)

function windowOf(v: unknown): UsageWindowView | null {
  const i = rec(v), label = str(i.label), usedPercent = num(i.usedPercent)
  if (!label || usedPercent === undefined) return null
  const resetsAt = num(i.resetsAt), resetAfterSeconds = num(i.resetAfterSeconds), detail = str(i.detail)
  return { label, usedPercent: Math.max(0, Math.min(100, usedPercent)), ...(resetsAt === undefined ? {} : { resetsAt }), ...(resetAfterSeconds === undefined ? {} : { resetAfterSeconds }), ...(detail ? { detail } : {}) }
}

function profileOf(v: unknown): UsageProfileView | null {
  const i = rec(v), profile = str(i.profile)
  if (!profile) return null
  const opt = (k: 'source' | 'plan' | 'balance' | 'message') => { const t = str(i[k]); return t ? { [k]: t } : {} }
  const fetchedAt = num(i.fetchedAt)
  const facts = Array.isArray(i.facts) ? i.facts.map(rec).flatMap(f => { const l = str(f.label), val = str(f.value); return l && val ? [{ label: l, value: val }] : [] }) : []
  return {
    profile, label: str(i.label) ?? profile, provider: str(i.provider) ?? '', model: str(i.model) ?? '', active: i.active === true,
    status: i.status === 'ok' || i.status === 'error' ? i.status : 'unsupported',
    windows: Array.isArray(i.windows) ? i.windows.map(windowOf).filter((e): e is UsageWindowView => e !== null) : [],
    ...opt('source'), ...opt('plan'), ...opt('balance'), ...opt('message'),
    ...(facts.length ? { facts } : {}), ...(fetchedAt === undefined ? {} : { fetchedAt }),
  }
}

function sessionOf(v: unknown): SessionUsageView | undefined {
  const i = rec(v)
  if (!Object.keys(i).length) return undefined
  const pos = (k: string, name: keyof SessionUsageView) => { const n = num(i[k]); return n === undefined || n <= 0 ? {} : { [name]: n } }
  const cacheHitRate = num(i.cache_hit_rate), calls = num(i.calls)
  return {
    model: str(i.model) ?? '', turns: num(i.turn_count) ?? 0, steps: (num(i.llm_steps) ?? 0) + (num(i.tool_steps) ?? 0),
    modelMs: num(i.llm_duration_ms) ?? 0, toolMs: num(i.tool_duration_ms) ?? 0, input: num(i.input) ?? 0, output: num(i.output) ?? 0,
    contextUsed: num(i.context_used) ?? 0, contextMax: num(i.context_max) ?? 0,
    ...pos('ttft_avg_ms', 'ttftMs'), ...pos('tokens_per_second', 'tokensPerSecond'), ...pos('cost_usd', 'costUsd'),
    ...(cacheHitRate === undefined ? {} : { cacheHitRate }), ...(calls === undefined ? {} : { calls }),
    ...(i.cost_basis === 'subscription' ? { costBasis: 'subscription' as const } : {}), ...taskModelsOf(i),
  } as SessionUsageView
}

export function taskModelsOf(v: unknown): Pick<SessionUsageView, 'models' | 'advisor'> {
  const i = rec(v), adv = rec(i.advisor), profile = str(adv.profile), maxCalls = num(adv.max_calls), maxUsd = num(adv.max_usd)
  return {
    ...(Array.isArray(i.models) ? { models: i.models.map(taskModelOf).filter((e): e is TaskModelUsageView => e !== null) } : {}),
    ...(profile && maxCalls !== undefined && maxUsd !== undefined ? { advisor: { profile, maxCalls, maxUsd } } : {}),
  }
}

function taskModelOf(v: unknown): TaskModelUsageView | null {
  const base = modelOf(v)
  if (!base) return null
  const i = rec(v), bytes = num(i.bytes_sent)
  const role = i.role === 'worker' || i.role === 'advisor' || i.role === 'subagent' ? i.role : undefined
  return { ...base, ...(role ? { role } : {}), ...(bytes !== undefined && bytes > 0 ? { bytesSent: bytes } : {}) }
}

function modelOf(v: unknown): ModelUsageView | null {
  const i = rec(v), model = str(i.model)
  if (!model) return null
  const profile = str(i.profile), cost = num(i.cost_usd)
  return {
    model, ...(profile ? { profile } : {}), calls: num(i.calls) ?? 0, input: num(i.input_tokens) ?? 0, output: num(i.output_tokens) ?? 0,
    cacheRead: num(i.cache_read_tokens) ?? 0, cacheWrite: num(i.cache_write_tokens) ?? 0, ...(cost === undefined ? {} : { costUsd: cost }),
    ...(i.cost_basis === 'subscription' ? { costBasis: 'subscription' as const } : {}),
    ...(typeof i.local === 'boolean' || i.local === null ? { local: i.local } : {}),
  }
}

export const processedTokens = (m: Pick<ModelUsageView, 'input' | 'output' | 'cacheRead' | 'cacheWrite'>): number => m.input + m.output + m.cacheRead + m.cacheWrite

export function taskSplit(models: readonly TaskModelUsageView[]): TaskSplit {
  let localTokens = 0, cloudTokens = 0, unknownTokens = 0, advisorCalls = 0, bytesSent = 0, cloudUsd: number | undefined = 0, cloudOnPlan = true, anyCloud = false
  for (const m of models) {
    const tokens = processedTokens(m)
    if (m.role === 'advisor') advisorCalls += m.calls
    bytesSent += m.bytesSent ?? 0
    if (m.local === true) { localTokens += tokens; continue }
    if (m.local !== false) { unknownTokens += tokens; continue }
    cloudTokens += tokens; anyCloud = true
    if (m.costBasis === 'subscription') continue
    cloudOnPlan = false
    cloudUsd = m.costUsd === undefined || cloudUsd === undefined ? undefined : cloudUsd + m.costUsd
  }
  const known = localTokens + cloudTokens
  return { localTokens, cloudTokens, unknownTokens, localShare: known > 0 ? localTokens / known : null, advisorCalls, cloudUsd: anyCloud && cloudOnPlan ? undefined : cloudUsd, cloudOnPlan: anyCloud && cloudOnPlan, bytesSent }
}

export const compactBytes = (b: number): string => b < 1_000 ? `${b} B` : b < 1_000_000 ? `${(b / 1_000).toFixed(b < 10_000 ? 1 : 0)} KB` : `${(b / 1_000_000).toFixed(1)} MB`
export const compactTokens = (t: number): string => t < 1_000 ? String(Math.round(t)) : t < 1_000_000 ? `${(t / 1_000).toFixed(t < 10_000 ? 1 : 0)}K` : t < 1_000_000_000 ? `${(t / 1_000_000).toFixed(1)}M` : `${(t / 1_000_000_000).toFixed(1)}B`
export const modelRoleLabel = (role: ModelRole | undefined): string => role === 'advisor' ? 'Advisor' : role === 'subagent' ? 'Subagent' : role === 'worker' ? 'Main' : 'Model'

export function parseUsageReport(value: unknown): UsageReportView {
  const i = rec(value), session = sessionOf(i.session), modelsSince = num(i.models_since)
  return {
    fetchedAt: num(i.fetched_at) ?? Date.now(),
    profiles: Array.isArray(i.profiles) ? i.profiles.map(profileOf).filter((e): e is UsageProfileView => e !== null) : [],
    ...(session ? { session } : {}),
    ...(Array.isArray(i.models) ? { models: i.models.map(modelOf).filter((e): e is ModelUsageView => e !== null) } : {}),
    ...(modelsSince === undefined ? {} : { modelsSince }),
  }
}

export function modelUsageSummary(m: ModelUsageView): string {
  const parts = [`${m.calls.toLocaleString('en-US')} ${m.calls === 1 ? 'call' : 'calls'}`, `${compactTokens(m.input)} in`, `${compactTokens(m.output)} out`]
  if (m.cacheRead > 0) parts.push(`${compactTokens(m.cacheRead)} cached`)
  return parts.join(' · ')
}

export function resetIn(win: Pick<UsageWindowView, 'resetsAt' | 'resetAfterSeconds'>, fetchedAt: number | undefined, now = Date.now()): string | undefined {
  const target = win.resetsAt ?? (win.resetAfterSeconds !== undefined && fetchedAt !== undefined ? fetchedAt + win.resetAfterSeconds * 1_000 : undefined)
  if (target === undefined) return undefined
  const mins = Math.max(0, Math.round((target - now) / 60_000)), days = Math.floor(mins / 1_440), hours = Math.floor((mins % 1_440) / 60)
  return days > 0 ? `${days}d ${hours}h` : hours > 0 ? `${hours}h ${mins % 60}m` : `${mins % 60}m`
}

export function windowNote(win: UsageWindowView): string | undefined {
  const d = win.detail?.trim()
  if (!d) return undefined
  if (d.startsWith('$') || d.startsWith('¥')) return d
  const m = /^(\d+(?:\.\d+)?)\s+remaining$/i.exec(d)
  return m ? `${compactTokens(Number(m[1]))} left` : undefined
}

export function windowLabel(win: UsageWindowView): string {
  const name = win.label.charAt(0).toUpperCase() + win.label.slice(1), d = win.detail?.trim()
  return !d || windowNote(win) || /^[a-z]+(?:_[a-z]+)+$/i.test(d) || d.toLowerCase() === win.label.toLowerCase() ? name : `${name} · ${d}`
}

const duration = (ms: number): string => { const s = Math.max(0, Math.round(ms / 1_000)); return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m${s % 60 ? ` ${s % 60}s` : ''}` }
const textBar = (pct: number, cells = 16): string => { const f = pct <= 0 ? 0 : Math.min(cells, Math.max(1, Math.round((pct / 100) * cells))); return '▰'.repeat(f) + '▱'.repeat(cells - f) }

export function sessionUsageRows(s: SessionUsageView): [string, string][] {
  const rows: [string, string][] = [['Turns', String(s.turns)], ['Steps', String(s.steps)], ['Model time', duration(s.modelMs)], ['Tool time', duration(s.toolMs)]]
  if (s.ttftMs !== undefined) rows.push(['First response', s.ttftMs < 1_000 ? `${Math.round(s.ttftMs)}ms` : `${(s.ttftMs / 1_000).toFixed(1)}s`])
  if (s.tokensPerSecond !== undefined) rows.push(['Generation', `${s.tokensPerSecond.toFixed(1)} tok/s`])
  if (s.cacheHitRate !== undefined) rows.push(['Cache hit', `${Math.round(s.cacheHitRate * 100)}%`])
  rows.push(['Tokens', `${compactTokens(s.input)} in · ${compactTokens(s.output)} out`])
  if (s.calls !== undefined && s.calls > 0) rows.push(['API calls', String(s.calls)])
  if (s.costBasis === 'subscription') rows.push(['Cost', costLabel(s.costUsd, s.costBasis)])
  else if (s.costUsd !== undefined) rows.push(['Cost', `$${s.costUsd.toFixed(s.costUsd < 0.01 ? 4 : 2)}`])
  return rows
}

export function formatUsageText(report: UsageReportView, now = Date.now()): string {
  const lines: string[] = [], s = report.session
  if (s) {
    lines.push(`Session${s.model ? ` · ${s.model}` : ''}`)
    for (const [l, v] of sessionUsageRows(s)) lines.push(`  ${l.padEnd(15)}${v}`)
    if (s.contextMax > 0) { const pct = (s.contextUsed / s.contextMax) * 100; lines.push(`  ${'Context'.padEnd(15)}${textBar(pct)} ${Math.round(pct)}%  ${compactTokens(s.contextUsed)} / ${compactTokens(s.contextMax)}`) }
    const models = s.models ?? []
    if (models.length) {
      const split = taskSplit(models)
      if (split.localShare !== null && split.cloudTokens > 0) lines.push(`  ${'Where it ran'.padEnd(15)}${textBar(split.localShare * 100)} ${Math.round(split.localShare * 100)}% on this machine`)
      for (const m of models) {
        const where = m.local === true ? 'this machine' : m.local === false ? 'cloud' : 'unknown'
        lines.push(`  ${modelRoleLabel(m.role).padEnd(15)}${m.model} (${where})  ${modelUsageSummary(m)}${m.local === false ? `  ${costLabel(m.costUsd, m.costBasis)}` : ''}`)
      }
      if (s.advisor) {
        const spent = split.cloudOnPlan ? 'included in plan' : split.cloudUsd === undefined ? 'spend unknown' : `${usd(split.cloudUsd)} of ${usd(s.advisor.maxUsd)}`
        lines.push(`  ${'Advisor budget'.padEnd(15)}${split.advisorCalls} of ${s.advisor.maxCalls} calls · ${spent}`)
      }
    }
  }
  if (report.profiles.length) {
    if (lines.length) lines.push('')
    lines.push('Plans & keys')
    for (const p of report.profiles) {
      lines.push(`${p.active ? '●' : '○'} ${[p.label, usageSourceLabel(p.source, p.provider), p.plan].filter(Boolean).join(' · ')}${p.balance ? `  —  ${p.balance}` : ''}`)
      if (p.status !== 'ok') lines.push(`    ${p.status === 'unsupported' ? 'No usage limits published' : p.message ?? 'Unavailable'}`)
      for (const f of p.facts ?? []) lines.push(`    ${f.label.padEnd(18)}${f.value}`)
      for (const w of p.windows) {
        const reset = resetIn(w, p.fetchedAt, now), note = windowNote(w)
        lines.push(`    ${windowLabel(w).padEnd(18)}${textBar(w.usedPercent)} ${String(Math.round(w.usedPercent)).padStart(3)}%${note ? `  ${note}` : ''}${reset ? `  resets in ${reset}` : ''}`)
      }
    }
  }
  if (report.models?.length) {
    if (lines.length) lines.push('')
    lines.push('By model · last 30 days')
    for (const m of report.models) lines.push(`  ${m.model.padEnd(28)}${costLabel(m.costUsd, m.costBasis).padEnd(17)}${modelUsageSummary(m)}`)
  }
  return lines.join('\n') || 'No usage recorded yet.'
}
