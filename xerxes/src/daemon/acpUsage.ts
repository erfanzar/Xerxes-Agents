// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AcpBridgeStreamEvent } from '../acp/externalAgents.js'

type Data = Record<string, unknown>
type Agent = { readonly agent_id: string; readonly external_session_id?: string }

function matches(value: unknown, binding: Agent): value is Data {
  if (!value || typeof value !== 'object') return false
  const row = value as Data
  return row.agent_id === binding.agent_id && (!row.thread || row.thread === binding.external_session_id)
}

// A context window is a snapshot, never a token delta. Keep native rounds
// and earlier conversations out of the connected agent's counters.
export function recordAgentUsage(extra: Data, binding: Agent, event: Extract<AcpBridgeStreamEvent, { type: 'usage' }>): void {
  const previous = extra.acp_usage
  const usage: Data = matches(previous, binding) ? { ...previous } : { agent_id: binding.agent_id }
  if (binding.external_session_id) usage.thread = binding.external_session_id
  for (const [key, count] of Object.entries({
    input: event.inputTokens, output: event.outputTokens, cached: event.cachedReadTokens,
    cache_write: event.cachedWriteTokens, reasoning: event.thoughtTokens, total: event.totalTokens,
  })) {
    if (count !== undefined && Number.isFinite(count) && count >= 0) {
      usage[key] = (typeof usage[key] === 'number' ? usage[key] : 0) + count
    }
  }
  if (event.contextUsed !== undefined && Number.isFinite(event.contextUsed) && event.contextUsed >= 0) usage.context_used = event.contextUsed
  if (event.contextSize !== undefined && Number.isFinite(event.contextSize) && event.contextSize > 0) usage.context_max = event.contextSize
  if (event.cost || event.costUsd !== undefined) {
    const amount = event.cost?.amount ?? event.costUsd
    if (amount !== undefined && Number.isFinite(amount) && amount >= 0) {
      usage.cost = { amount, currency: event.cost?.currency || 'USD' }
    }
  }
  extra.acp_usage = usage
}

export function agentUsage(extra: Data, binding: Agent | null): Data | undefined {
  if (!binding || !matches(extra.acp_usage, binding)) return undefined
  const { thread: _thread, ...usage } = extra.acp_usage
  return usage
}
