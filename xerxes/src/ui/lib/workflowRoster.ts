// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { SubagentProgress } from '../types.js'

export type WorkflowAgentState = 'working' | 'done' | 'failed'
export interface WorkflowPhaseSummary { readonly name: string; readonly total: number; readonly working: number; readonly done: number; readonly failed: number }
export interface WorkflowRosterSummary {
  readonly total: number; readonly working: number; readonly done: number; readonly failed: number
  readonly phases: readonly WorkflowPhaseSummary[]; readonly running: readonly SubagentProgress[]; readonly failures: readonly SubagentProgress[]
}

export const workflowAgentState = (agent: SubagentProgress): WorkflowAgentState =>
  agent.status === 'running' || agent.status === 'queued' ? 'working' : agent.status === 'completed' ? 'done' : 'failed'

export function summarizeWorkflowRoster(agents: readonly SubagentProgress[], label: string): WorkflowRosterSummary {
  const byId = new Map<string, SubagentProgress>()
  for (const a of agents) if (a.group?.label === label) byId.set(a.id, a)
  const members = [...byId.values()], phases = new Map<string, { total: number; working: number; done: number; failed: number }>()
  let working = 0, done = 0, failed = 0
  for (const a of members) {
    const st = workflowAgentState(a), name = a.group?.phase ?? ''
    const ph = phases.get(name) ?? { total: 0, working: 0, done: 0, failed: 0 }
    ph.total += 1; ph[st] += 1; phases.set(name, ph)
    if (st === 'working') working += 1; else if (st === 'done') done += 1; else failed += 1
  }
  return {
    total: members.length, working, done, failed,
    phases: [...phases.entries()].map(([name, c]) => ({ name, ...c })),
    running: members.filter(a => workflowAgentState(a) === 'working'),
    failures: members.filter(a => workflowAgentState(a) === 'failed'),
  }
}
