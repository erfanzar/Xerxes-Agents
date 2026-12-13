// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import type { JsonRpcPayload } from '../protocol/jsonRpc.js'
import type { VerifiedHubContext } from '../security/hubIdentityVerifier.js'
import type { SteerAuthor, SteerInput } from '../streaming/steer.js'
import type { XerxesActor, XerxesInteractionRecord } from '../types/messages.js'
import { imageUrlContentParts, type TurnImage } from './images.js'

export const COLLAB_KEY = 'xerxes_collaboration', MAX_QUEUED_STEERS = 64
export const PENDING_INTERACTION_REVISION = 1, RESOLVED_INTERACTION_REVISION = 2
const MAX_SETTLED_STEERS = 128, MAX_SUBMISSIONS = 512, MAX_PENDING_DECISIONS = 128, MAX_PARTICIPANTS = 64, MAX_RESOLUTIONS = 1024

export type SteerStatus = 'queued' | 'applied' | 'cancelled'
export type ActorKind = XerxesActor['action_kind']
export type InteractionVisibility = 'full' | 'questions' | 'none'
export type SubmissionLookup = { readonly kind: 'new' } | { readonly kind: 'duplicate'; readonly outcome: Record<string, unknown> } | { readonly kind: 'conflict' }

export interface SteerEntry {
  readonly steer_id: string; readonly submission_id?: string; readonly principal_id: string; readonly queue_sequence: number
  readonly text: string; readonly image_count: number; readonly actor?: XerxesActor; readonly user_authored?: boolean
  readonly display_name: string; status: SteerStatus; readonly queued_at: string; settled_at?: string; reason?: string
}
export interface SubmissionRecord { readonly principal_id: string; readonly submission_id: string; readonly digest: string; readonly outcome: Record<string, unknown>; readonly recorded_at: string }
export interface PendingDecision { readonly tool_call_id: string; readonly record: XerxesInteractionRecord }
export interface CollabState {
  version: 1; next_sequence: number; steers: SteerEntry[]; submissions: SubmissionRecord[]
  decisions: PendingDecision[]; participants: string[]; owner?: string; shared: boolean
}
export interface SteerInputRecord {
  readonly text: string; readonly image_count: number; readonly actor?: XerxesActor; readonly user_authored?: boolean
  readonly display_name: string; readonly principal_id: string; readonly submission_id?: string; readonly now?: Date
}
export interface InteractionResolution {
  readonly interaction_id: string; readonly kind: 'permission' | 'question'; readonly decision: string
  readonly decided_by: string; readonly actor?: XerxesActor; readonly interaction_revision: number; readonly recorded_at: string
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const defined = (entries: Record<string, unknown>): JsonRpcPayload => Object.fromEntries(Object.entries(entries).filter(([, v]) => v !== undefined))
const pushBounded = <T>(list: T[], item: T, max: number): void => { while (list.length >= max) list.shift(); list.push(item) }

export function collabState(metadata: Record<string, unknown>): CollabState {
  const e = metadata[COLLAB_KEY]
  if (isRecord(e) && e.version === 1 && Array.isArray(e.steers) && Array.isArray(e.submissions) && Array.isArray(e.decisions) && Array.isArray(e.participants) && typeof e.next_sequence === 'number') {
    return e as unknown as CollabState
  }
  const created: CollabState = { version: 1, next_sequence: 1, steers: [], submissions: [], decisions: [], participants: [], shared: false }
  metadata[COLLAB_KEY] = created
  return created
}
export const peekCollabState = (metadata: Readonly<Record<string, unknown>>): CollabState | undefined => {
  const e = metadata[COLLAB_KEY]
  return isRecord(e) && e.version === 1 && Array.isArray(e.steers) ? e as unknown as CollabState : undefined
}
export const isSharedSession = (metadata: Readonly<Record<string, unknown>> | undefined): boolean => metadata !== undefined && peekCollabState(metadata)?.shared === true

export function actorFromContext(ctx: VerifiedHubContext, kind: ActorKind, extra: { readonly submission_id?: string; readonly interaction_id?: string; readonly now?: Date } = {}): XerxesActor {
  return {
    principal_kind: ctx.principal_kind, principal_id: ctx.principal_id, display_name: ctx.display_name,
    action_id: ctx.human_action_id ?? ctx.request_id, action_kind: kind, recorded_at: (extra.now ?? new Date()).toISOString(),
    ...(ctx.user_id === undefined ? {} : { user_id: ctx.user_id }),
    ...(ctx.device_id === undefined ? {} : { device_id: ctx.device_id }),
    ...(extra.submission_id === undefined ? {} : { submission_id: extra.submission_id }),
    ...(extra.interaction_id === undefined ? {} : { interaction_id: extra.interaction_id }),
    ...(ctx.requested_by === undefined ? {} : { requested_by: ctx.requested_by }),
    ...(ctx.confirmed_by === undefined ? {} : { confirmed_by: ctx.confirmed_by }),
  }
}
export const authorSummary = (a: XerxesActor): JsonRpcPayload => defined({ display_name: a.display_name, principal_kind: a.principal_kind, principal_id: a.principal_id, user_id: a.user_id })

export function recordParticipant(metadata: Record<string, unknown>, ctx: VerifiedHubContext, hadHistory: boolean): boolean {
  const state = collabState(metadata), id = `${ctx.principal_kind}:${ctx.user_id ?? ctx.principal_id}`
  if (!state.participants.includes(id)) pushBounded(state.participants, id, MAX_PARTICIPANTS)
  if (state.owner === undefined) state.owner = hadHistory ? 'local' : id
  const was = state.shared
  if (id !== state.owner) state.shared = true
  return state.shared && !was
}

export const contentDigest = (parts: readonly unknown[]): string => createHash('sha256').update(JSON.stringify(parts)).digest('hex')
export function lookupSubmission(state: CollabState, principalId: string, submissionId: string, digest: string): SubmissionLookup {
  const found = state.submissions.find(r => r.principal_id === principalId && r.submission_id === submissionId)
  return !found ? { kind: 'new' } : found.digest === digest ? { kind: 'duplicate', outcome: found.outcome } : { kind: 'conflict' }
}
export const recordSubmission = (state: CollabState, principalId: string, submissionId: string, digest: string, outcome: Record<string, unknown>, now = new Date()): void =>
  pushBounded(state.submissions, { principal_id: principalId, submission_id: submissionId, digest, outcome, recorded_at: now.toISOString() }, MAX_SUBMISSIONS)

export class SteerQueueFullError extends Error {
  constructor() { super('steer-queue-full'); this.name = 'SteerQueueFullError' }
}

export function enqueueSteer(state: CollabState, input: SteerInputRecord): SteerEntry {
  if (state.steers.filter(e => e.status === 'queued').length >= MAX_QUEUED_STEERS) throw new SteerQueueFullError()
  const entry: SteerEntry = {
    steer_id: randomUUID().replaceAll('-', ''), principal_id: input.principal_id, queue_sequence: state.next_sequence++,
    text: input.text, image_count: input.image_count, display_name: input.display_name, status: 'queued', queued_at: (input.now ?? new Date()).toISOString(),
    ...(input.submission_id === undefined ? {} : { submission_id: input.submission_id }),
    ...(input.actor ? { actor: input.actor } : {}), ...(input.user_authored === true ? { user_authored: true } : {}),
  }
  state.steers.push(entry)
  let settled = state.steers.filter(e => e.status !== 'queued').length
  if (settled > MAX_SETTLED_STEERS) state.steers = state.steers.filter(e => e.status === 'queued' || settled-- <= MAX_SETTLED_STEERS)
  return entry
}

export const submissionDigest = (text: string, displayText: string, ifBusy: string, images: readonly TurnImage[]): string =>
  contentDigest([text, displayText, ifBusy, images.map(img => createHash('sha256').update(img.mediaType).update('\0').update(img.data).digest('hex'))])

export function steerInputOf(entry: SteerEntry, images: readonly TurnImage[] = []): SteerInput {
  if (!entry.actor && !images.length) return entry.text
  const author: SteerAuthor | undefined = entry.actor
    ? { display_name: entry.display_name, actor: entry.actor, steer_id: entry.steer_id, queue_sequence: entry.queue_sequence, ...(entry.submission_id === undefined ? {} : { submission_id: entry.submission_id }) }
    : undefined
  return { text: entry.text, images: imageUrlContentParts(images), ...(author ? { author } : {}) }
}

export const hasQueuedSteers = (metadata: Readonly<Record<string, unknown>>): boolean => peekCollabState(metadata)?.steers.some(e => e.status === 'queued') === true
export const queuedSteers = (state: CollabState): SteerEntry[] => state.steers.filter(e => e.status === 'queued').sort((a, b) => a.queue_sequence - b.queue_sequence)

export function settleSteers(state: CollabState, ids: ReadonlySet<string> | undefined, status: 'applied' | 'cancelled', reason?: string, now = new Date()): SteerEntry[] {
  const changed: SteerEntry[] = [], at = now.toISOString()
  for (const entry of state.steers) {
    if (entry.status !== 'queued' || (ids !== undefined && !ids.has(entry.steer_id))) continue
    entry.status = status; entry.settled_at = at
    if (reason !== undefined) entry.reason = reason
    changed.push(entry)
  }
  return changed
}

export const steerStatusPayload = (sessionId: string, entry: SteerEntry, turnId?: string): JsonRpcPayload => defined({
  session_id: sessionId, steer_id: entry.steer_id, submission_id: entry.submission_id, status: entry.status,
  queue_sequence: entry.queue_sequence, turn_id: turnId || undefined, reason: entry.reason,
  author: entry.actor ? authorSummary(entry.actor) : { display_name: entry.display_name, principal_kind: 'user', principal_id: entry.principal_id },
})

export class InteractionResolutions {
  private readonly resolved = new Map<string, InteractionResolution>()
  record(resolution: InteractionResolution): void {
    while (this.resolved.size >= MAX_RESOLUTIONS) { const oldest = this.resolved.keys().next().value; if (oldest === undefined) break; this.resolved.delete(oldest) }
    this.resolved.set(resolution.interaction_id, resolution)
  }
  get(interactionId: string): InteractionResolution | undefined { return this.resolved.get(interactionId) }
}

export const resolutionPayload = (r: InteractionResolution): JsonRpcPayload => defined({ interaction_id: r.interaction_id, kind: r.kind, decided_by: r.decided_by, decision: r.decision, interaction_revision: r.interaction_revision, recorded_at: r.recorded_at, actor: r.actor ? authorSummary(r.actor) : undefined })
export const alreadyResolvedFailure = (resolution: InteractionResolution): JsonRpcPayload => ({ ok: false, code: 'interaction-already-resolved', error: 'interaction-already-resolved', resolution: resolutionPayload(resolution) })
export const resolutionEventFields = (r: InteractionResolution): JsonRpcPayload => defined({ decision: r.decision, resolved_by: r.actor ? authorSummary(r.actor) : undefined, decided_by: r.decided_by, interaction_revision: r.interaction_revision })
export const interactionRecord = (r: InteractionResolution & { readonly actor: XerxesActor }, extra: { readonly tool_name?: string; readonly tool_call_id?: string }): XerxesInteractionRecord => ({
  interaction_id: r.interaction_id, kind: r.kind, decision: r.decision, decided_by: r.actor, revision: r.interaction_revision, recorded_at: r.recorded_at,
  ...(extra.tool_name === undefined ? {} : { tool_name: extra.tool_name }), ...(extra.tool_call_id === undefined ? {} : { tool_call_id: extra.tool_call_id }),
})
export const addPendingDecision = (state: CollabState, decision: PendingDecision): void => pushBounded(state.decisions, decision, MAX_PENDING_DECISIONS)

export function applyInteractionRecords<T extends Record<string, unknown>>(messages: readonly T[], metadata: Readonly<Record<string, unknown>>): readonly T[] {
  const state = peekCollabState(metadata)
  if (!state?.decisions.length) return messages
  let result: T[] | undefined
  const remaining: PendingDecision[] = []
  for (const decision of state.decisions) {
    const idx = (result ?? messages).findIndex(m => m.role === 'tool' && m.tool_call_id === decision.tool_call_id)
    if (idx < 0) { remaining.push(decision); continue }
    result ??= [...messages]
    const target = result[idx]!
    const existing = Array.isArray(target.xerxes_interaction) ? target.xerxes_interaction as XerxesInteractionRecord[] : []
    result[idx] = { ...target, xerxes_interaction: [...existing, decision.record] }
  }
  state.decisions = remaining
  return result ?? messages
}

export function redactInteractionPayload(type: string, payload: JsonRpcPayload): JsonRpcPayload {
  if (type === 'approval_request') return defined({ id: payload.id ?? payload.request_id, request_id: payload.request_id, tool_call_id: payload.tool_call_id, session_id: payload.session_id, redacted: true, interaction_revision: PENDING_INTERACTION_REVISION })
  if (type === 'question_request') return defined({ id: payload.id, tool_call_id: payload.tool_call_id, session_id: payload.session_id, questions: [], redacted: true, interaction_revision: PENDING_INTERACTION_REVISION })
  return payload
}

export function interactionVisibility(ctx: { readonly principal_kind: 'user' | 'agent'; readonly scopes: readonly string[] }): InteractionVisibility {
  // Agents never see permission arguments, regardless of scopes.
  if (ctx.principal_kind === 'agent') return ctx.scopes.includes('question.delegated') ? 'questions' : 'none'
  return ctx.scopes.includes('permission.respond') ? 'full' : 'none'
}

const shouldRedact = (type: string, v: InteractionVisibility): boolean => v !== 'full' && !(v === 'questions' && type === 'question_request')

export function redactEventPage(page: JsonRpcPayload, visibility: InteractionVisibility = 'none'): JsonRpcPayload {
  if (!Array.isArray(page.events)) return page
  let changed = false
  const mapped = page.events.map(ev => {
    if (!isRecord(ev) || (ev.type !== 'approval_request' && ev.type !== 'question_request') || !isRecord(ev.payload) || !shouldRedact(ev.type, visibility)) return ev
    changed = true
    return { ...ev, payload: redactInteractionPayload(ev.type, ev.payload) }
  })
  return changed ? { ...page, events: mapped } : page
}
export const redactPendingFrames = <T extends { readonly type: string; readonly payload: JsonRpcPayload }>(frames: readonly T[], visibility: InteractionVisibility = 'none'): T[] =>
  frames.map(f => (shouldRedact(f.type, visibility) ? { ...f, payload: redactInteractionPayload(f.type, f.payload) } : f))
