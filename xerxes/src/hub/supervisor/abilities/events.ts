// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord } from '../../protocol.js'
import { isTestRunCommand, parseTestOutput, type WatchEvent } from '../watch.js'
import { sha256Hex } from './storeUtils.js'
import type { WakeKind } from './wakes.js'

type SubscriptionEventInput = WatchEvent & { readonly event_id?: string }

export interface SubscriptionSignal {
  readonly id: string; readonly workspace: string; readonly kind: WakeKind; readonly digest: string
  readonly value?: number; readonly at?: number; readonly clear?: boolean
}

const sha = (value: unknown): string => sha256Hex(JSON.stringify(value)).slice(0, 32)
const scalar = (v: unknown): string | number | null => typeof v === 'string' || (typeof v === 'number' && Number.isFinite(v)) ? v : null

export function goalBlockedTaskKey(workspaceId: string, sessionId: string | undefined): string {
  return `goal_blocked:${sha([workspaceId, sessionId ?? ''])}:`
}

/** Only typed event facts can wake subscriptions; task prose is never interpreted as an instruction. */
export function subscriptionEvent(event: SubscriptionEventInput): SubscriptionSignal | undefined {
  const occurred = event.occurred_at === undefined ? Number.NaN : Date.parse(event.occurred_at)
  const at = Number.isFinite(occurred) ? { at: occurred } : {}
  const p = event.payload
  if (event.type === 'status_update' && 'goal_phase' in p) {
    const key = goalBlockedTaskKey(event.workspace_id, event.session_id)
    if (p.goal_phase !== 'blocked') return { id: key, workspace: event.workspace_id, kind: 'goal_blocked', digest: '', clear: true, ...at }
    const state = sha([scalar(p.goal_revision), typeof p.goal === 'string' ? p.goal : null, scalar(p.blocked_reason ?? p.goal_blocked_reason)])
    return { id: `${key}${state}`, workspace: event.workspace_id, kind: 'goal_blocked', digest: `goal_blocked for task ${JSON.stringify((event.session_id ?? 'workspace').slice(0, 200))}`, ...at }
  }
  let kind: WakeKind | undefined, value: number | undefined
  if (event.type === 'turn_end' && p.error === undefined && p.failed !== true) kind = 'task_idle'
  else if (event.type === 'question_request') kind = 'question_waiting'
  else if (event.type === 'test_result' && typeof p.failed === 'number' && p.failed > 0) kind = 'tests_failing'
  else if (event.type === 'machine_health' && typeof p.disk_used_percent === 'number' && Number.isFinite(p.disk_used_percent)) {
    kind = 'disk_threshold'; value = p.disk_used_percent
  }
  const id = event.event_id ?? (event.sequence === undefined ? undefined : `sequence:${event.sequence}`)
  if (kind === undefined || id === undefined) return undefined
  return {
    id, workspace: event.workspace_id, kind,
    digest: `${kind} for task ${JSON.stringify((event.session_id ?? 'workspace').slice(0, 200))}`,
    ...(value === undefined ? {} : { value }), ...at,
  }
}

/** Correlates the daemon's real command/result events without retaining task content. */
export class SubscriptionEvents {
  private readonly tests = new Set<string>()
  observe(event: SubscriptionEventInput): SubscriptionSignal | undefined {
    const key = (id: string) => JSON.stringify([event.workspace_id, event.session_id ?? '', id])
    const p = event.payload
    if (event.type === 'tool_call' && typeof p.name === 'string' && /^(exec_command|ExecuteShell|Bash|shell|run_command)$/.test(p.name)) {
      let args: unknown = p.arguments
      if (typeof args === 'string' && args.length <= 16000) { try { args = JSON.parse(args) } catch { args = undefined } }
      const id = typeof p.tool_call_id === 'string' ? p.tool_call_id : typeof p.id === 'string' ? p.id : undefined
      if (id !== undefined && isTestRunCommand(isRecord(args) ? args : undefined, p.arguments)) {
        if (this.tests.size >= 1000) this.tests.delete(this.tests.values().next().value ?? '')
        this.tests.add(key(id))
      }
    }
    if (event.type === 'tool_result' && typeof p.tool_call_id === 'string' && this.tests.delete(key(p.tool_call_id))) {
      const parsed = parseTestOutput(typeof p.result === 'string' ? p.result : '')
      if (parsed.outcome === 'fail') return subscriptionEvent({ ...event, type: 'test_result', payload: { failed: parsed.failed ?? 1 } })
    }
    return subscriptionEvent(event)
  }
}
