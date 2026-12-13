// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { intNum, isPlainObject } from '../../client/wireSchema.js'
import type { GatewayRpc } from '../app/interfaces.js'

export interface MonitorView {
  policy?: { revision: string; maxReactions: number; maxDurationMs: number; maxTotalTokens: number | null }
  id: string; terminalId: string; match: string; state: string; expiresAt: number
  source?: { kind: 'terminal'; terminalId: string } | { kind: 'file'; path: string; workspace: string } | { kind: 'websocket'; url: string } | { kind: 'webhook'; name: string }
  trigger: 'output' | 'completion' | 'change'; stopAction?: 'stop-watch' | 'cancel-reactions' | null
  sourceStatus?: string; reaction: string; error: string; events: string[]; omittedEvents: number
}
export interface MonitorSettings {
  max_total_tokens?: number; terminal_id?: string; source_kind?: 'file' | 'websocket' | 'webhook'
  file_path?: string; websocket_url?: string; webhook_name?: string; trigger?: 'output' | 'completion' | 'change'
  match?: string; duration_seconds: number; react: boolean; max_reactions: number; reaction_timeout_seconds?: number
}

interface Response { ok?: boolean; error?: string; monitors?: unknown; monitor?: unknown }
const STATES = new Set(['watching', 'stopped', 'expired', 'source-ended', 'limit-reached', 'failed', 'archived', 'interrupted', 'detached'])
const nonBlank = (v: unknown): v is string => typeof v === 'string' && v.trim().length > 0

function reactionTokenLabel(health: Record<string, unknown>): string {
  if (health.tokenBudget == null) return ''
  const b = health.tokenBudget, u = health.usage
  if (!isPlainObject(b) || intNum(b.maximum, 1) === undefined || typeof b.blocked !== 'boolean'
    || !isPlainObject(u) || intNum(u.inputTokens, 0) === undefined || intNum(u.outputTokens, 0) === undefined || typeof u.complete !== 'boolean') {
    throw new Error('Invalid monitor token budget')
  }
  const total = (u.inputTokens as number) + (u.outputTokens as number)
  return ` · tokens ${Number.isSafeInteger(total) && total >= 0 ? total : 'unknown'}/${b.maximum}${u.complete ? '' : ' (incomplete)'}${b.blocked ? ' · token admission blocked' : ''}`
}

function parse(value: unknown): MonitorView {
  if (!isPlainObject(value) || typeof value.id !== 'string' || typeof value.terminalId !== 'string' || typeof value.match !== 'string'
    || typeof value.state !== 'string' || !STATES.has(value.state)) throw new Error('Invalid monitor response')
  const trigger = value.trigger === undefined ? 'output' : value.trigger
  if (trigger !== 'output' && trigger !== 'completion' && trigger !== 'change') throw new Error('Invalid monitor trigger')
  let source: MonitorView['source']
  if (value.source !== undefined) {
    if (!isPlainObject(value.source)) throw new Error('Invalid monitor source')
    const s = value.source
    if (s.kind === 'terminal' && nonBlank(s.terminalId)) source = { kind: 'terminal', terminalId: s.terminalId }
    else if (s.kind === 'file' && nonBlank(s.path) && nonBlank(s.workspace)) source = { kind: 'file', path: s.path, workspace: s.workspace }
    else if (s.kind === 'websocket' && nonBlank(s.url)) source = { kind: 'websocket', url: s.url }
    else if (s.kind === 'webhook' && nonBlank(s.name)) source = { kind: 'webhook', name: s.name }
    else throw new Error('Invalid monitor source')
    if ((source.kind === 'file' && trigger !== 'change') || ((source.kind === 'websocket' || source.kind === 'webhook') && trigger !== 'output') || (source.kind === 'terminal' && trigger === 'change')) {
      throw new Error('Invalid monitor source trigger')
    }
  } else {
    if (trigger === 'change') throw new Error('File monitor source is required for change events')
    source = { kind: 'terminal', terminalId: value.terminalId }
  }
  if (value.stopAction !== undefined && value.stopAction !== null && value.stopAction !== 'stop-watch' && value.stopAction !== 'cancel-reactions') throw new Error('Invalid monitor action')
  const health = isPlainObject(value.reactionHealth) ? value.reactionHealth : undefined
  const policy = health?.policy as MonitorView['policy']
  if (policy && (typeof policy.revision !== 'string' || !Number.isSafeInteger(policy.maxReactions) || !Number.isSafeInteger(policy.maxDurationMs) || (policy.maxTotalTokens !== null && !Number.isSafeInteger(policy.maxTotalTokens)))) {
    throw new Error('Invalid monitor policy')
  }
  return {
    id: value.id, terminalId: value.terminalId, match: value.match, state: value.state, trigger, source,
    expiresAt: typeof value.expiresAt === 'number' ? value.expiresAt : 0, ...(policy ? { policy } : {}),
    stopAction: value.stopAction === undefined ? (value.state === 'watching' ? 'stop-watch' : null) : value.stopAction,
    sourceStatus: typeof value.sourceStatus === 'string' ? value.sourceStatus : '',
    reaction: health && typeof health.state === 'string' && typeof health.attempts === 'number' && typeof health.maxReactions === 'number'
      ? `${health.state} · ${health.attempts}/${health.maxReactions} attempts${reactionTokenLabel(health)}` : 'Notifications only',
    error: [typeof value.error === 'string' ? value.error : '', typeof health?.lastError === 'string' ? health.lastError : '',
      typeof value.deliveryError === 'string' ? `Notification delivery: ${value.deliveryError}` : ''].filter(Boolean).join('\n'),
    events: Array.isArray(value.events) ? value.events.flatMap(e => isPlainObject(e) && typeof e.text === 'string' ? [e.text] : []) : [],
    omittedEvents: typeof value.omittedEvents === 'number' ? value.omittedEvents : 0,
  }
}

export async function listMonitors(rpc: GatewayRpc): Promise<MonitorView[]> {
  const res = await rpc<Response>('monitor.list', {})
  if (!res?.ok || !Array.isArray(res.monitors)) throw new Error(res?.error || 'Monitors unavailable')
  return res.monitors.map(parse)
}

export async function monitorAction(rpc: GatewayRpc, id: string, action: 'inspect' | 'stop'): Promise<MonitorView> {
  const res = await rpc<Response>(`monitor.${action}`, { monitor_id: id })
  if (!res?.ok) throw new Error(res?.error || 'Monitor action failed')
  const watch = parse(res.monitor)
  if (watch.id !== id) throw new Error('Monitor identity changed')
  return watch
}

export async function createMonitor(rpc: GatewayRpc, settings: MonitorSettings): Promise<MonitorView> {
  const res = await rpc<Response>('monitor.create', { ...settings })
  if (!res?.ok) throw new Error(res?.error || 'Could not create monitor')
  return parse(res.monitor)
}

export async function listMonitorWebhooks(rpc: GatewayRpc): Promise<string[]> {
  const res = await rpc<{ ok?: boolean; error?: string; webhooks?: unknown }>('monitor.sources', {})
  if (!res?.ok || !Array.isArray(res.webhooks)) throw new Error(res?.error || 'Webhook sources unavailable')
  return res.webhooks.map(v => {
    if (!isPlainObject(v) || !nonBlank(v.name)) throw new Error('Invalid webhook source response')
    return v.name
  })
}
