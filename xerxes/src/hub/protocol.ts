// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Wire contract between Xerxes Hub and its clients (browser-safe: zero Node/Bun imports).

export const HUB_PROTOCOL_VERSION = 1 as const

export const HUB_LIMITS = Object.freeze({
  normalFrameBytes: 256 * 1024,
  maxFrameBytes: 1024 * 1024,
  maxBatchEvents: 500,
  maxIdsPerRequest: 200,
  maxIdLength: 200,
})

export const HUB_SLACK_METHODS = [
  'supervisor.slack.status', 'supervisor.slack.connect', 'supervisor.slack.app.save', 'supervisor.slack.app.create',
  'supervisor.slack.app.remove', 'supervisor.slack.confirm_connection', 'supervisor.slack.disconnect',
  'supervisor.slack.contact.lookup', 'supervisor.slack.contact.confirm', 'supervisor.slack.contact.remove',
  'supervisor.slack.contact.mode', 'supervisor.slack.dm.open', 'supervisor.slack.draft.send',
] as const
export type HubSlackMethod = (typeof HUB_SLACK_METHODS)[number]
const SLACK_METHOD_SET: ReadonlySet<string> = new Set(HUB_SLACK_METHODS)
export const isHubSlackMethod = (method: string): method is HubSlackMethod => SLACK_METHOD_SET.has(method)

export const HUB_METHODS = [
  'hub.hello', 'hub.workspaces.list', 'hub.snapshot', 'hub.events.subscribe', 'hub.events.read', 'hub.events.ack',
  'hub.events.unsubscribe', 'hub.history', 'hub.command', 'hub.command.status', 'hub.presence.update',
  'hub.pairing.create', 'hub.pairing.consume', 'hub.devices.list', 'hub.devices.revoke', 'hub.invites.create',
  'hub.invites.accept', 'hub.grants.update', 'hub.notifications.subscribe', 'hub.notifications.unsubscribe', 'hub.usage',
  'supervisor.thread.open', 'supervisor.message.submit', 'supervisor.turn.cancel', 'supervisor.confirmation.respond',
  'supervisor.action.status', 'hub.machines.list', 'supervisor.config.get', 'supervisor.config.options', 'supervisor.config.set',
  'supervisor.autopilot.get', 'supervisor.autopilot.set', 'supervisor.watch.list', 'supervisor.watch.set',
  'supervisor.control.get', 'supervisor.control.set', 'supervisor.needs.list', 'supervisor.needs.update', 'supervisor.jobs.list', 'supervisor.memory.list',
  'supervisor.schedules.list', 'supervisor.dots.list', 'supervisor.watches.list', 'supervisor.inbox.list',
  'supervisor.inbox.mark_read', 'supervisor.envelopes.list', 'supervisor.envelopes.grant', 'supervisor.envelopes.revoke',
  ...HUB_SLACK_METHODS,
  'agents.list', 'agents.inspect', 'hub.task.options', 'hub.workspace.diff',
] as const
export type HubMethod = (typeof HUB_METHODS)[number]

export const HUB_COMMAND_ACTIONS = [
  'session.open', 'turn.submit', 'turn.steer', 'turn.cancel', 'permission.respond', 'question.respond',
  'question.answer', 'plan.answer', 'permission.answer', 'goal.set', 'model.set', 'effort.set', 'mode.set',
  'subagent.message', 'subagent.interrupt', 'session.title', 'session.delete', 'acp.connect', 'acp.reconnect',
] as const
export type HubCommandAction = (typeof HUB_COMMAND_ACTIONS)[number]

export const HUB_EVENT_TYPES = [
  'hub.event_batch', 'hub.stream_gap', 'hub.presence', 'hub.workspace_status', 'hub.command_result', 'hub.revoked',
  'supervisor.thread_event', 'supervisor.confirmation', 'supervisor.config_changed', 'supervisor.autopilot_changed', 'supervisor.watch_update',
] as const
export type HubEventType = (typeof HUB_EVENT_TYPES)[number]

export type HubErrorCode =
  | 'unauthorized' | 'forbidden' | 'not_found' | 'invalid_request' | 'unknown_method' | 'frame_too_large'
  | 'unavailable' | 'conflict' | 'submission_conflict' | 'interaction_already_resolved' | 'gap'
  | 'rate_limited' | 'unsupported' | 'unconfigured' | 'limit' | 'internal'

export type PrincipalKind = 'user' | 'agent'
export interface HubActor {
  readonly principal_kind: PrincipalKind; readonly principal_id: string; readonly display_name: string
  readonly user_id?: string; readonly device_id?: string; readonly requested_by?: string; readonly confirmed_by?: string
}
export interface HubEvent {
  readonly event_id: string; readonly sequence: number; readonly cursor: string; readonly workspace_id: string
  readonly session_id?: string; readonly type: string; readonly payload: Readonly<Record<string, unknown>>
  readonly occurred_at: string; readonly actor?: HubActor
}
export interface HubEventBatch { readonly subscription_id: string; readonly events: readonly HubEvent[]; readonly through_cursor: string }
export type HubGapReason = 'retention' | 'stream_replaced' | 'journal_unavailable' | 'scope_changed'
export interface HubStreamGap {
  readonly subscription_id: string; readonly reason: HubGapReason
  readonly requested_cursor?: string; readonly oldest_cursor?: string; readonly watermark: string
}
export type HubCommandState = 'accepted' | 'rejected' | 'unknown' | 'pending_confirmation'
export interface HubCommandResult {
  readonly ok: boolean; readonly command_id: string; readonly state: HubCommandState
  readonly result?: Readonly<Record<string, unknown>>
  readonly error?: { readonly code: HubErrorCode; readonly message: string }
}
export type WorkspaceHealth = 'online' | 'connecting' | 'stale' | 'offline' | 'needs_operator'
export interface HubRequestFrame {
  readonly v: typeof HUB_PROTOCOL_VERSION; readonly kind: 'request'; readonly id: string
  readonly method: HubMethod; readonly params: Readonly<Record<string, unknown>>
}
export type HubResponseFrame =
  | { readonly v: typeof HUB_PROTOCOL_VERSION; readonly kind: 'response'; readonly id: string; readonly ok: true; readonly result: Readonly<Record<string, unknown>> }
  | { readonly v: typeof HUB_PROTOCOL_VERSION; readonly kind: 'response'; readonly id: string | null; readonly ok: false; readonly error: { readonly code: HubErrorCode; readonly message: string } }
export interface HubEventFrame {
  readonly v: typeof HUB_PROTOCOL_VERSION; readonly kind: 'event'; readonly type: HubEventType; readonly payload: Readonly<Record<string, unknown>>
}
export type HubServerFrame = HubResponseFrame | HubEventFrame

export class HubProtocolError extends Error {
  constructor(readonly code: HubErrorCode, message: string, readonly requestId: string | null = null) { super(message); this.name = 'HubProtocolError' }
}

export function utf8ByteLength(text: string): number {
  let bytes = 0
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i)
    if (code < 0x80) bytes += 1
    else if (code < 0x800) bytes += 2
    else if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length && text.charCodeAt(i + 1) >= 0xdc00 && text.charCodeAt(i + 1) <= 0xdfff) { bytes += 4; i += 1 }
    else bytes += 3
  }
  return bytes
}

const METHOD_SET: ReadonlySet<string> = new Set(HUB_METHODS)
const ACTION_SET: ReadonlySet<string> = new Set(HUB_COMMAND_ACTIONS)
const EVENT_SET: ReadonlySet<string> = new Set(HUB_EVENT_TYPES)
export const isHubMethod = (value: unknown): value is HubMethod => typeof value === 'string' && METHOD_SET.has(value)
export const isHubCommandAction = (value: unknown): value is HubCommandAction => typeof value === 'string' && ACTION_SET.has(value)

function parseJsonFrame(text: string, maxBytes: number): unknown {
  if (utf8ByteLength(text) > maxBytes) throw new HubProtocolError('frame_too_large', `frame exceeds ${maxBytes} bytes`)
  try { return JSON.parse(text) as unknown } catch { throw new HubProtocolError('invalid_request', 'frame is not valid JSON') }
}

export function parseHubRequestFrame(text: string, maxBytes: number = HUB_LIMITS.maxFrameBytes): HubRequestFrame {
  const value = parseJsonFrame(text, maxBytes)
  if (!isRecord(value)) throw new HubProtocolError('invalid_request', 'frame must be a JSON object')
  const id = typeof value.id === 'string' && value.id.length > 0 && value.id.length <= HUB_LIMITS.maxIdLength ? value.id : null
  if (value.v !== HUB_PROTOCOL_VERSION) throw new HubProtocolError('unsupported', `unsupported hub protocol version ${String(value.v)}`, id)
  if (value.kind !== 'request') throw new HubProtocolError('invalid_request', 'client frames must be requests', id)
  if (id === null) throw new HubProtocolError('invalid_request', 'request id must be a non-empty string of at most 200 characters')
  if (!isHubMethod(value.method)) {
    if (typeof value.method === 'string' && value.method.startsWith('supervisor.slack.')) throw new HubProtocolError('unknown_method', 'unknown Hub Slack method', id)
    throw new HubProtocolError('invalid_request', `unknown hub method ${JSON.stringify(value.method)}`, id)
  }
  if (value.params !== undefined && !isRecord(value.params)) throw new HubProtocolError('invalid_request', 'params must be an object', id)
  return { v: HUB_PROTOCOL_VERSION, kind: 'request', id, method: value.method, params: value.params ?? {} }
}

export function parseHubServerFrame(text: string, maxBytes: number = HUB_LIMITS.maxFrameBytes): HubServerFrame {
  const value = parseJsonFrame(text, maxBytes)
  if (!isRecord(value) || value.v !== HUB_PROTOCOL_VERSION) throw new HubProtocolError('unsupported', 'not a hub protocol v1 frame')
  if (value.kind === 'event') {
    if (typeof value.type !== 'string' || !EVENT_SET.has(value.type) || !isRecord(value.payload)) throw new HubProtocolError('invalid_request', 'malformed event frame')
    return { v: HUB_PROTOCOL_VERSION, kind: 'event', type: value.type as HubEventType, payload: value.payload }
  }
  if (value.kind === 'response') {
    const id = typeof value.id === 'string' ? value.id : null
    if (value.ok === true && isRecord(value.result) && id !== null) return { v: HUB_PROTOCOL_VERSION, kind: 'response', id, ok: true, result: value.result }
    if (value.ok === false && isRecord(value.error) && typeof value.error.message === 'string') {
      return { v: HUB_PROTOCOL_VERSION, kind: 'response', id, ok: false, error: { code: String(value.error.code ?? 'internal') as HubErrorCode, message: value.error.message } }
    }
  }
  throw new HubProtocolError('invalid_request', 'malformed server frame')
}

export function encodeHubFrame(frame: HubServerFrame | HubRequestFrame, maxBytes: number = HUB_LIMITS.maxFrameBytes): string {
  const text = JSON.stringify(frame), bytes = utf8ByteLength(text)
  if (bytes > maxBytes) throw new HubProtocolError('frame_too_large', `frame of ${bytes} bytes exceeds ${maxBytes}`)
  return text
}

export const hubResponse = (id: string, result: Readonly<Record<string, unknown>>): HubResponseFrame => ({ v: HUB_PROTOCOL_VERSION, kind: 'response', id, ok: true, result })
export const hubError = (id: string | null, code: HubErrorCode, message: string): HubResponseFrame => ({ v: HUB_PROTOCOL_VERSION, kind: 'response', id, ok: false, error: { code, message } })
export const hubEvent = (type: HubEventType, payload: Readonly<Record<string, unknown>>): HubEventFrame => ({ v: HUB_PROTOCOL_VERSION, kind: 'event', type, payload })

export function readIdList(value: unknown, field: string, options: { required?: boolean } = {}): string[] {
  if (value === undefined) { if (options.required) throw new HubProtocolError('invalid_request', `${field} is required`); return [] }
  if (!Array.isArray(value)) throw new HubProtocolError('invalid_request', `${field} must be an array of ids`)
  if (value.length > HUB_LIMITS.maxIdsPerRequest) throw new HubProtocolError('invalid_request', `${field} accepts at most ${HUB_LIMITS.maxIdsPerRequest} ids`)
  return [...new Set(value.map(item => readId(item, field)))]
}

export function readId(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0 || value.length > HUB_LIMITS.maxIdLength) {
    throw new HubProtocolError('invalid_request', `${field} must be a non-empty string of at most ${HUB_LIMITS.maxIdLength} characters`)
  }
  return value
}

export const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)
