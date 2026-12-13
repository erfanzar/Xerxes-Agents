// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const TRANSCRIPT_EVENT_SCHEMA_VERSION = 1

export type TranscriptEventMessage = Readonly<Record<string, unknown>>
export interface TranscriptEventIdentity { readonly eventId: string; readonly sequence: number }
interface TranscriptEventBase extends TranscriptEventIdentity {
  readonly eventSchemaVersion: typeof TRANSCRIPT_EVENT_SCHEMA_VERSION
  readonly sessionId: string
}

export interface TranscriptMessageAppendedEvent {
  readonly cwd?: string
  readonly eventId?: string
  readonly eventSchemaVersion: typeof TRANSCRIPT_EVENT_SCHEMA_VERSION
  readonly index: number
  readonly message: TranscriptEventMessage
  readonly sequence?: number
  readonly sessionId: string
  readonly type: 'message_appended'
}
export interface TranscriptTurnStartedEvent extends TranscriptEventBase {
  readonly details: Readonly<{ readonly mode?: string }>
  readonly turnId: string
  readonly type: 'turn_started'
}
export interface TranscriptRequestPreparedEvent extends TranscriptEventBase {
  readonly details: Readonly<{ readonly ephemeralFields?: readonly string[]; readonly model: string; readonly provider: string }>
  readonly turnId: string
  readonly type: 'request_prepared'
}
export interface TranscriptContextComposedEvent extends TranscriptEventBase {
  readonly details: Readonly<{ readonly messageCount: number; readonly modelVisible: boolean; readonly sources: readonly string[] }>
  readonly turnId: string
  readonly type: 'context_composed'
}
export interface TranscriptPolicyDecidedEvent extends TranscriptEventBase {
  readonly details: Readonly<{ readonly action: string; readonly decision: 'allow' | 'deny' | 'ask'; readonly reason?: string }>
  readonly turnId: string
  readonly type: 'policy_decided'
}
export interface TranscriptToolStartedEvent extends TranscriptEventBase {
  readonly details: Readonly<{ readonly arguments: Readonly<Record<string, unknown>>; readonly callId: string; readonly name: string }>
  readonly turnId: string
  readonly type: 'tool_started'
}
export interface TranscriptToolCompletedEvent extends TranscriptEventBase {
  readonly details: Readonly<{ readonly callId: string; readonly name: string; readonly ok: boolean; readonly result?: unknown }>
  readonly turnId: string
  readonly type: 'tool_completed'
}
export interface TranscriptTurnCompletedEvent extends TranscriptEventBase {
  readonly details: Readonly<{
    readonly stopReason: string
    readonly usage?: Readonly<{ readonly inputTokens: number; readonly outputTokens: number }>
  }>
  readonly turnId: string
  readonly type: 'turn_completed'
}

export type TranscriptEvent =
  | TranscriptMessageAppendedEvent
  | TranscriptTurnStartedEvent | TranscriptRequestPreparedEvent | TranscriptContextComposedEvent
  | TranscriptPolicyDecidedEvent | TranscriptToolStartedEvent | TranscriptToolCompletedEvent
  | TranscriptTurnCompletedEvent

export interface TranscriptEventReadResult {
  readonly events: readonly TranscriptEvent[]
  readonly malformedLines: number
  readonly partialTail: boolean
}
export interface TranscriptEventRecord { readonly endOffset: number; readonly event: TranscriptEvent }
export interface TranscriptEventRecordReadResult extends TranscriptEventReadResult {
  readonly records: readonly TranscriptEventRecord[]
}

const DECODER = new TextDecoder()
const ENCODER = new TextEncoder()

export function transcriptMessageAppendedEvent(
  sessionId: string, index: number, message: TranscriptEventMessage, identity?: TranscriptEventIdentity, cwd?: string,
): TranscriptMessageAppendedEvent {
  if (!sessionId || !Number.isSafeInteger(index) || index < 0 || !isRecord(message)
    || (identity !== undefined && !validIdentity(identity))) throw new TypeError('invalid transcript message event')
  return { ...(identity ?? {}), ...(cwd ? { cwd } : {}), eventSchemaVersion: 1, index, message: { ...message }, sessionId, type: 'message_appended' }
}

function makeLifecycle<T extends Exclude<TranscriptEvent['type'], 'message_appended'>, D>(
  type: T, sessionId: string, turnId: string, details: D, identity: TranscriptEventIdentity, ok: boolean,
): { readonly type: T; readonly sessionId: string; readonly turnId: string; readonly details: D } & TranscriptEventBase {
  if (!sessionId || !turnId || !validIdentity(identity) || !ok) throw new TypeError('invalid transcript lifecycle event')
  return { ...identity, details: { ...(details as object) } as D, eventSchemaVersion: 1, sessionId, turnId, type }
}

export const transcriptTurnStartedEvent = (s: string, t: string, d: TranscriptTurnStartedEvent['details'], id: TranscriptEventIdentity): TranscriptTurnStartedEvent =>
  makeLifecycle('turn_started', s, t, d, id, isRecord(d))
export const transcriptRequestPreparedEvent = (s: string, t: string, d: TranscriptRequestPreparedEvent['details'], id: TranscriptEventIdentity): TranscriptRequestPreparedEvent =>
  makeLifecycle('request_prepared', s, t, d, id, typeof d.model === 'string' && typeof d.provider === 'string')
export const transcriptContextComposedEvent = (s: string, t: string, d: TranscriptContextComposedEvent['details'], id: TranscriptEventIdentity): TranscriptContextComposedEvent =>
  makeLifecycle('context_composed', s, t, d, id, Number.isSafeInteger(d.messageCount) && d.messageCount >= 0 && typeof d.modelVisible === 'boolean' && Array.isArray(d.sources) && d.sources.every(x => typeof x === 'string'))
export const transcriptPolicyDecidedEvent = (s: string, t: string, d: TranscriptPolicyDecidedEvent['details'], id: TranscriptEventIdentity): TranscriptPolicyDecidedEvent =>
  makeLifecycle('policy_decided', s, t, d, id, typeof d.action === 'string' && (d.decision === 'allow' || d.decision === 'deny' || d.decision === 'ask'))
export const transcriptToolStartedEvent = (s: string, t: string, d: TranscriptToolStartedEvent['details'], id: TranscriptEventIdentity): TranscriptToolStartedEvent =>
  makeLifecycle('tool_started', s, t, d, id, !!d.callId && !!d.name && isRecord(d.arguments))
export const transcriptToolCompletedEvent = (s: string, t: string, d: TranscriptToolCompletedEvent['details'], id: TranscriptEventIdentity): TranscriptToolCompletedEvent =>
  makeLifecycle('tool_completed', s, t, d, id, !!d.callId && !!d.name && typeof d.ok === 'boolean')
export const transcriptTurnCompletedEvent = (s: string, t: string, d: TranscriptTurnCompletedEvent['details'], id: TranscriptEventIdentity): TranscriptTurnCompletedEvent =>
  makeLifecycle('turn_completed', s, t, d, id, !!d.stopReason)

const LIFECYCLE_PARSERS: Readonly<Record<string, (s: string, t: string, d: Record<string, unknown>, id: TranscriptEventIdentity) => TranscriptEvent>> = {
  turn_started: (s, t, d, id) => transcriptTurnStartedEvent(s, t, d, id),
  request_prepared: (s, t, d, id) => transcriptRequestPreparedEvent(s, t, d as TranscriptRequestPreparedEvent['details'], id),
  context_composed: (s, t, d, id) => transcriptContextComposedEvent(s, t, d as unknown as TranscriptContextComposedEvent['details'], id),
  policy_decided: (s, t, d, id) => transcriptPolicyDecidedEvent(s, t, d as unknown as TranscriptPolicyDecidedEvent['details'], id),
  tool_started: (s, t, d, id) => transcriptToolStartedEvent(s, t, d as unknown as TranscriptToolStartedEvent['details'], id),
  tool_completed: (s, t, d, id) => transcriptToolCompletedEvent(s, t, d as unknown as TranscriptToolCompletedEvent['details'], id),
  turn_completed: (s, t, d, id) => transcriptTurnCompletedEvent(s, t, d as unknown as TranscriptTurnCompletedEvent['details'], id),
}

export function encodeTranscriptEvent(event: TranscriptEvent): string {
  const common = {
    event_schema_version: event.eventSchemaVersion,
    type: event.type,
    session_id: event.sessionId,
    ...(event.eventId === undefined ? {} : { event_id: event.eventId }),
    ...(event.sequence === undefined ? {} : { sequence: event.sequence }),
  }
  return `${JSON.stringify(event.type === 'message_appended'
    ? { ...common, index: event.index, ...(event.cwd ? { cwd: event.cwd } : {}), message: event.message }
    : { ...common, turn_id: event.turnId, details: event.details })}\n`
}

export function parseTranscriptEvent(raw: unknown, expectedSessionId: string): TranscriptEvent | undefined {
  if (!isRecord(raw)) return undefined
  if (!('type' in raw) && !('event_schema_version' in raw) && !('session_id' in raw)) {
    return validMessage(raw) ? transcriptMessageAppendedEvent(expectedSessionId, raw.index, raw.message) : undefined
  }
  if (raw.event_schema_version !== 1 || raw.session_id !== expectedSessionId || typeof raw.type !== 'string') return undefined
  const identity = typeof raw.event_id === 'string' && raw.event_id && Number.isSafeInteger(raw.sequence) && Number(raw.sequence) > 0
    ? { eventId: raw.event_id, sequence: Number(raw.sequence) }
    : undefined
  if (raw.type === 'message_appended') {
    if (!validMessage(raw) || (!identity && ('event_id' in raw || 'sequence' in raw))) return undefined
    const cwd = typeof raw.cwd === 'string' && raw.cwd ? raw.cwd : undefined
    return transcriptMessageAppendedEvent(expectedSessionId, raw.index, raw.message, identity, cwd)
  }
  const parser = LIFECYCLE_PARSERS[raw.type]
  if (!parser || !identity || typeof raw.turn_id !== 'string' || !raw.turn_id || !isRecord(raw.details)) return undefined
  try { return parser(expectedSessionId, raw.turn_id, raw.details, identity) } catch { return undefined }
}

export function readTranscriptEventRecords(bytes: Uint8Array, expectedSessionId: string, baseOffset = 0): TranscriptEventRecordReadResult {
  const records: TranscriptEventRecord[] = []
  const events: TranscriptEvent[] = []
  let malformedLines = 0
  let start = 0
  for (let cursor = 0; cursor < bytes.length; cursor += 1) {
    if (bytes[cursor] !== 0x0a) continue
    const line = DECODER.decode(bytes.subarray(start, cursor))
    const endOffset = baseOffset + cursor + 1
    start = cursor + 1
    if (!line.trim()) continue
    let raw: unknown
    try { raw = JSON.parse(line) as unknown } catch { malformedLines += 1; continue }
    const event = parseTranscriptEvent(raw, expectedSessionId)
    if (!event) { malformedLines += 1; continue }
    events.push(event)
    records.push({ endOffset, event })
  }
  return { events, malformedLines, partialTail: start < bytes.length, records }
}

export function readTranscriptEventLines(text: string, expectedSessionId: string): TranscriptEventReadResult {
  const { events, malformedLines, partialTail } = readTranscriptEventRecords(ENCODER.encode(text), expectedSessionId)
  return { events, malformedLines, partialTail }
}

const validIdentity = (v: TranscriptEventIdentity): boolean => !!v.eventId && Number.isSafeInteger(v.sequence) && v.sequence > 0
const validMessage = (r: Record<string, unknown>): r is Record<string, unknown> & { index: number; message: Record<string, unknown> } =>
  Number.isSafeInteger(r.index) && (r.index as number) >= 0 && isRecord(r.message)
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
