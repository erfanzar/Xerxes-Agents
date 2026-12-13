// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { NocturneState } from '../domain/nocturne.js'
import type { SubagentStatus } from '../types.js'

export type AgentGroup = 'failed' | 'input' | 'review' | 'working'

export const AGENT_GROUP_LABEL: Record<AgentGroup, string> = { failed: 'FAILED', input: 'NEEDS INPUT', review: 'READY TO REVIEW', working: 'WORKING' }
export const AGENT_GROUP_STATE: Record<AgentGroup, NocturneState> = { failed: 'failed', input: 'needsInput', review: 'done', working: 'working' }

const RANK: Record<AgentGroup, number> = { input: 0, working: 1, review: 2, failed: 3 }
const FAILED_STATUSES = new Set<SubagentStatus>(['error', 'failed', 'timeout'])

export const agentGroup = (status: SubagentStatus): AgentGroup =>
  status === 'running' || status === 'queued' ? 'working' : status === 'completed' ? 'review' : FAILED_STATUSES.has(status) ? 'failed' : 'input'

interface Groupable { item: { index?: number; startedAt?: number; status: SubagentStatus } }

export const orderAgentRecords = <T extends Groupable>(records: readonly T[]): T[] =>
  [...records].sort((a, b) =>
    (RANK[agentGroup(a.item.status)] - RANK[agentGroup(b.item.status)])
    || ((b.item.startedAt ?? 0) - (a.item.startedAt ?? 0))
    || ((a.item.index ?? 0) - (b.item.index ?? 0)),
  )

export function agentHeading<T extends Groupable>(records: readonly T[], index: number): string {
  const record = records[index]
  if (!record) return ''
  const group = agentGroup(record.item.status)
  if (records[index - 1] && agentGroup(records[index - 1]!.item.status) === group) return ''
  return `${AGENT_GROUP_LABEL[group]} · ${records.filter(c => agentGroup(c.item.status) === group).length}`
}
