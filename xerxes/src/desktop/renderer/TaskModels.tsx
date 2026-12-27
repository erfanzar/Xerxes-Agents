// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { useCallback, useEffect, useRef, useState, type ReactElement } from 'react'
import {
  compactBytes, compactTokens, costLabel, modelRoleLabel, modelUsageSummary, processedTokens, taskModelsOf, taskSplit, usd,
  type AdvisorLimitsView, type TaskModelUsageView, type TaskSplit,
} from '../../auth/usageView.js'
import { desktopCall } from './desktopRpc.js'
import { pageIsInactive } from './pageVisibility.js'
import { localMachineLabel } from './runModeView.js'
import type { Snapshot } from './store.js'

export interface TaskModels { readonly models: readonly TaskModelUsageView[]; readonly advisor?: AdvisorLimitsView; readonly acp?: AgentUsage }
export interface AgentUsage {
  readonly agentId: string; readonly input?: number; readonly output?: number; readonly cached?: number; readonly cache_write?: number
  readonly reasoning?: number; readonly total?: number; readonly context_used?: number; readonly context_max?: number; readonly cost?: { amount: number; currency: string }
}

const USAGE_KEYS = ['input', 'output', 'cached', 'cache_write', 'reasoning', 'total', 'context_used', 'context_max'] as const

export function agentUsageOf(raw: unknown): AgentUsage | undefined {
  if (!raw || typeof raw !== 'object') return undefined
  const row = raw as Record<string, unknown>
  if (typeof row.agent_id !== 'string' || !row.agent_id) return undefined
  const c: Record<string, number> = {}
  for (const k of USAGE_KEYS) if (typeof row[k] === 'number' && Number.isFinite(row[k]) && (row[k] as number) >= 0) c[k] = Math.floor(row[k] as number)
  const { amount, currency } = (row.cost as Record<string, unknown> | undefined) ?? {}
  return { agentId: row.agent_id, ...c, ...(typeof amount === 'number' && Number.isFinite(amount) && amount >= 0 && typeof currency === 'string' ? { cost: { amount, currency } } : {}) }
}

export function useTaskModels(snap: Snapshot, revision = 0): TaskModels | null {
  const [value, setValue] = useState<TaskModels | null>(null), online = snap.connection === 'online'
  const task = `${snap.sessionKey}\0${snap.currentId}\0${snap.acpBinding?.agent_id ?? ''}\0${snap.acpBinding?.external_session_id ?? ''}`
  const latest = useRef(task); latest.current = task
  const refresh = useCallback(async () => {
    if (!online) return
    try {
      const r = await desktopCall(window.xerxes, snap.sessionKey, 'session.usage', {}), p = taskModelsOf(r), acp = agentUsageOf(r.acp_usage)
      if (latest.current === task) setValue(p.models || acp ? { models: p.models ?? [], ...(p.advisor ? { advisor: p.advisor } : {}), ...(acp ? { acp } : {}) } : null)
    } catch { if (latest.current === task) setValue(null) }
  }, [online, snap.sessionKey, task])
  useEffect(() => { setValue(null) }, [task])
  useEffect(() => { void refresh() }, [refresh, snap.turnActive, revision])
  useEffect(() => {
    if (!snap.turnActive || !online) return
    const t = setInterval(() => { if (!pageIsInactive()) void refresh() }, 4_000)
    return () => clearInterval(t)
  }, [refresh, snap.turnActive, online])
  return value
}

const pctOf = (s: TaskSplit): number => { const r = Math.round((s.localShare ?? 0) * 100); return s.cloudTokens > 0 && r >= 100 ? 99 : s.localTokens > 0 && r <= 0 ? 1 : r }
const cloudSpend = (s: TaskSplit): string | null => (!s.cloudTokens ? null : s.cloudOnPlan ? 'included in plan' : s.cloudUsd === undefined ? 'price unknown' : usd(s.cloudUsd))
const whereOf = (m: TaskModelUsageView): 'local' | 'cloud' | 'unknown' => (m.local === true ? 'local' : m.local === false ? 'cloud' : 'unknown')
const SplitBar = ({ split, className }: { split: TaskSplit; className: string }): ReactElement => (
  <span className={className} aria-hidden="true">
    {split.localTokens > 0 && <span data-where="local" style={{ flexGrow: split.localTokens }} />}
    {split.cloudTokens > 0 && <span data-where="cloud" style={{ flexGrow: split.cloudTokens }} />}
  </span>
)

export const ModelSplitChip = ({ snap, onOpen }: { snap: Snapshot; onOpen: () => void }): ReactElement | null =>
  <ModelSplitChipView task={useTaskModels(snap)} hybrid={snap.runMode?.mode === 'hybrid'} cloudLeads={cloudLeads(snap)} onOpen={onOpen} />

/** Whether a cloud model answers in this chat, so that tokens it did not report are never shown as "all local". */
export const cloudLeads = (snap: Pick<Snapshot, 'runMode'>): boolean => snap.runMode?.mode === 'hybrid' && snap.runMode.lead !== 'local'

export function ModelSplitChipView({ task, hybrid, cloudLeads = false, onOpen }: { task: TaskModels | null; hybrid: boolean; cloudLeads?: boolean; onOpen: () => void }): ReactElement | null {
  if (!task?.models.length) return null
  const split = taskSplit(task.models)
  if (cloudLeads && !split.cloudTokens) return null
  if (split.localShare === null || (!hybrid && (!split.localTokens || !split.cloudTokens))) return null
  const pct = pctOf(split), spend = cloudSpend(split), machine = localMachineLabel()
  // "Local" pairs with "cloud"; the title still says where local is.
  const text = !split.cloudTokens ? 'All local' : !split.localTokens ? 'Cloud model only' : `${pct}% local`
  const title = [
    !split.cloudTokens ? `This task ran entirely on ${machine}.` : !split.localTokens ? `Only the cloud model has written in this task${spend ? ` (${spend})` : ''}. Scripts and commands ran on ${machine}.` : `This task: ${pct}% of tokens on ${machine}, ${100 - pct}% in the cloud${spend ? ` (${spend})` : ''}.`,
    ...task.models.map(m => {
      const p = whereOf(m), loc = p === 'local' ? `on ${machine}` : p === 'cloud' ? 'cloud' : 'unknown location'
      return `${modelRoleLabel(m.role)} · ${m.model} (${loc}): ${compactTokens(processedTokens(m))} tokens in ${m.calls} ${m.calls === 1 ? 'call' : 'calls'}${p === 'cloud' ? `, ${costLabel(m.costUsd, m.costBasis)}` : ''}`
    }), 'Open Usage for details.',
  ].join('\n')
  return (
    <button type="button" className="cchip composer__text modelsplit" title={title} aria-label={`${text}${spend && split.cloudTokens > 0 ? `, cloud ${spend}` : ''}. Open usage.`} onClick={onOpen}>
      <SplitBar split={split} className="modelsplit__bar" /><span>{text}</span>
      {spend && split.cloudTokens > 0 && !split.cloudOnPlan && <span className="modelsplit__spend">{spend}</span>}
    </button>
  )
}

export const TaskModelsSection = ({ snap }: { snap: Snapshot }): ReactElement | null =>
  <TaskModelsView task={useTaskModels(snap)} hybrid={snap.runMode?.mode === 'hybrid'} cloudLeads={cloudLeads(snap)} />

export function TaskModelsView({ task, hybrid, cloudLeads = false }: { task: TaskModels | null; hybrid: boolean; cloudLeads?: boolean }): ReactElement | null {
  if (!task) return null
  const split = taskSplit(task.models), unreported = cloudLeads && task.models.length > 0 && !split.cloudTokens, pct = pctOf(split), spend = cloudSpend(split), machine = localMachineLabel()
  return (
    <section className="usage__section" aria-labelledby="usage-task">
      <header className="usage__head"><h3 id="usage-task">This task</h3><span className="usage__sub">{hybrid ? 'Hybrid · by tokens processed' : 'By tokens processed'}</span></header>
      {!task.models.length && <p className="usage__empty">No model calls in this task yet.</p>}
      {unreported && <p className="usage__empty">The cloud model did not say how many tokens it used, so its share is not shown.</p>}
      {split.localShare !== null && !unreported && (hybrid || (split.localTokens > 0 && split.cloudTokens > 0)) && (
        <div className="tasksplit">
          <SplitBar split={split} className="tasksplit__bar" />
          <ul className="tasksplit__legend">
            <li data-where="local"><span className="tasksplit__swatch" aria-hidden="true" />On {machine} <b>{!split.cloudTokens ? 100 : pct}%</b> · {compactTokens(split.localTokens)} tokens</li>
            <li data-where="cloud"><span className="tasksplit__swatch" aria-hidden="true" />Cloud <b>{!split.cloudTokens ? 0 : 100 - pct}%</b> · {compactTokens(split.cloudTokens)} tokens{spend ? ` · ${spend}` : ''}</li>
            {split.unknownTokens > 0 && <li data-where="unknown">{compactTokens(split.unknownTokens)} tokens from a model whose location is unknown</li>}
          </ul>
        </div>
      )}
      {task.models.length > 0 && <ul className="usage-models">{task.models.map(m => {
        const place = whereOf(m)
        return (
          <li key={`${m.role ?? ''}\0${m.model}\0${m.profile ?? ''}`} className="usage-model">
            <div className="usage-model__row">
              <span className="taskmodel__name"><span className="tasksplit__swatch" data-where={place} aria-hidden="true" /><strong className="usage-model__name" title={m.profile ? `${m.model} · ${m.profile}` : m.model}>{m.model}</strong></span>
              <span className="usage-model__cost" data-unknown={(place === 'cloud' && m.costUsd === undefined && m.costBasis !== 'subscription') || undefined}>{place === 'local' ? `On ${machine}` : costLabel(m.costUsd, m.costBasis)}</span>
            </div>
            <div className="usage-model__meta">{modelRoleLabel(m.role)} · {place === 'unknown' ? 'location unknown' : place === 'local' ? `on ${machine}` : 'cloud'} · {modelUsageSummary(m)}{m.bytesSent ? ` · ${compactBytes(m.bytesSent)} sent` : ''}</div>
          </li>
        )
      })}</ul>}
      {hybrid && task.advisor && (
        <dl className="usage-plan__facts taskadvisor">
          <div><dt>Advisor</dt><dd>{task.advisor.profile}</dd></div>
          <div><dt>Advisor calls</dt><dd>{split.advisorCalls}</dd></div>
          <div><dt>Sent to the advisor</dt><dd>{split.bytesSent > 0 ? compactBytes(split.bytesSent) : 'Nothing yet'}</dd></div>
          <div><dt>Limits per task</dt><dd>{task.advisor.maxCalls} calls · {usd(task.advisor.maxUsd)}</dd></div>
        </dl>
      )}
    </section>
  )
}
