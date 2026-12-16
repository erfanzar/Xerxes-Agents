// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import type { Database, Statement } from 'bun:sqlite'
import { canonicalJson, paramsHash, type HubAuthClaims } from '../security/hubAuthEnvelope.js'
import { HUMAN_ONLY_SCOPES, hasScope, type HubGrant, type HubScope } from '../security/principal.js'
import type { DaemonCallOptions } from './daemonClient.js'
import type { AuthenticatedContext, HubIdentityPort } from './identityPort.js'
import { HUB_COMMAND_ACTIONS, HubProtocolError, isHubCommandAction, isRecord, readId, type HubCommandAction, type HubCommandResult, type HubErrorCode } from './protocol.js'
import type { PoolCallResult } from './runtimePool.js'
import type { HubSigner } from './signer.js'
import { openHubDatabase } from './sqlite.js'
import { SUPERVISOR_PRINCIPAL_ID } from './supervisor/audit.js'

export interface CommandBackend {
  call(workspaceId: string, method: string, params: Readonly<Record<string, unknown>>, options?: DaemonCallOptions): Promise<PoolCallResult>
  projectDir(workspaceId: string): string | undefined
}
export interface HubCommandRouterOptions {
  readonly databasePath: string; readonly backend: CommandBackend
  readonly identity: Pick<HubIdentityPort, 'grantsFor' | 'audit'>; readonly signer: Pick<HubSigner, 'hubId' | 'sign'>
  readonly clock?: () => number; readonly revision?: (workspaceId: string, sessionId: string | undefined) => number | undefined
  readonly onError?: (error: unknown, context: string) => void; readonly retentionMs?: number; readonly overlayGrants?: () => readonly HubGrant[]
}

export const HUB_AUTH_LIFETIME_MS = 60_000
const MAX_TEXT = 32_000, MAX_ID = 200, MAX_IMAGES = 16, MAX_IMAGE_BASE64_CHARS = 28 * 1024 * 1024
const PERMISSION_RESPONSES = ['approve', 'approve_for_session', 'reject'] as const

interface CommandSpec {
  readonly scope: HubScope; readonly method: string; readonly needsSession: boolean; readonly interaction: boolean
  readonly build: (args: Record<string, unknown>, namespacedId: string) => Record<string, unknown>
}

const invalid = (m: string): HubProtocolError => new HubProtocolError('invalid_request', m)
function shape(args: Record<string, unknown>, allowed: readonly string[], required: readonly string[]): void {
  for (const k of Object.keys(args)) if (!allowed.includes(k)) throw invalid(`unknown argument ${JSON.stringify(k.slice(0, 40))}`)
  for (const k of required) if (args[k] === undefined) throw invalid(`args.${k} is required`)
}
function text(v: unknown, field: string, max: number): string {
  if (typeof v !== 'string' || !v.trim() || v.length > max) throw invalid(`args.${field} must be a non-empty string of at most ${max} characters`)
  return v
}
function answers(v: unknown): Record<string, string> {
  if (!isRecord(v)) throw invalid('args.answers must be an object of strings')
  const entries = Object.entries(v); if (entries.length > 50) throw invalid('args.answers accepts at most 50 entries')
  const res: Record<string, string> = {}
  for (const [k, a] of entries) { if (!k || k.length > MAX_ID || typeof a !== 'string' || a.length > 8000) throw invalid('args.answers entries must map short ids to strings of at most 8000 characters'); res[k] = a }
  return res
}
function images(v: unknown): Record<string, unknown>[] | undefined {
  if (v === undefined) return undefined
  if (!Array.isArray(v)) throw invalid('args.images must be an array of { media_type, data } entries')
  if (v.length > MAX_IMAGES) throw invalid(`args.images accepts at most ${MAX_IMAGES} entries`)
  let total = 0
  return v.map((entry, i) => {
    if (!isRecord(entry)) throw invalid(`args.images[${i}] must be an object with media_type and data`)
    const { media_type: mt, data } = entry
    if (typeof mt !== 'string' || !/^image\/[a-z0-9.+-]{1,40}$/.test(mt)) throw invalid(`args.images[${i}].media_type must be an image/* type`)
    if (typeof data !== 'string' || !data) throw invalid(`args.images[${i}].data must be a non-empty base64 string`)
    if ((total += data.length) > MAX_IMAGE_BASE64_CHARS) throw invalid('args.images exceed the combined size limit')
    return { media_type: mt, data }
  })
}
const textAndImages = (args: Record<string, unknown>, idField: string, idVal: string): Record<string, unknown> => {
  shape(args, ['text', 'images'], [])
  if (args.text === undefined && args.images === undefined) throw invalid('args.text is required')
  const attached = images(args.images), hasImages = !!attached?.length
  const emptyText = args.text === undefined || (typeof args.text === 'string' && !args.text.trim())
  return { text: emptyText && hasImages ? '' : text(args.text, 'text', MAX_TEXT), ...(hasImages ? { images: attached } : {}), [idField]: idVal }
}
const buildPlanResponse = (args: Record<string, unknown>): Record<string, unknown> => {
  shape(args, ['request_id', 'decision', 'feedback'], ['request_id', 'decision'])
  const { decision, feedback } = args
  if (decision !== 'continue' && decision !== 'revise') throw invalid('expected continue or revise')
  if (decision === 'revise' || feedback !== undefined) {
    if (typeof feedback !== 'string' || !feedback.trim() || [...feedback].length > 2000) throw invalid('expected feedback of 1–2000 characters')
  }
  return { request_id: readId(args.request_id, 'args.request_id'), decision, ...(decision === 'revise' ? { feedback } : {}) }
}
const buildPermissionResponse = (args: Record<string, unknown>): Record<string, unknown> => {
  shape(args, ['request_id', 'response'], ['request_id', 'response'])
  if (typeof args.response !== 'string' || !(PERMISSION_RESPONSES as readonly string[]).includes(args.response)) throw invalid(`args.response must be one of ${PERMISSION_RESPONSES.join(', ')}`)
  return { request_id: readId(args.request_id, 'args.request_id'), response: args.response }
}
const buildQuestionResponse = (args: Record<string, unknown>): Record<string, unknown> => {
  shape(args, ['request_id', 'answers'], ['request_id', 'answers'])
  return { request_id: readId(args.request_id, 'args.request_id'), answers: answers(args.answers) }
}
const emptyBuild = (args: Record<string, unknown>): Record<string, unknown> => { shape(args, [], []); return {} }
const singleTextBuild = (field: string, max: number, wireField = field) => (args: Record<string, unknown>): Record<string, unknown> => {
  shape(args, [field], [field]); return { [wireField]: text(args[field], field, max) }
}

export const COMMAND_SPECS: Readonly<Record<HubCommandAction, CommandSpec>> = Object.freeze({
  'session.open': { scope: 'session.submit', method: 'session.open', needsSession: false, interaction: false, build: a => { shape(a, ['agent_id'], []); return a.agent_id === undefined ? {} : { agent_id: text(a.agent_id, 'agent_id', MAX_ID) } } },
  'turn.submit': { scope: 'session.submit', method: 'turn.submit', needsSession: true, interaction: false, build: (a, id) => textAndImages(a, 'submission_id', id) },
  'turn.steer': { scope: 'session.steer', method: 'turn.steer', needsSession: true, interaction: false, build: (a, id) => textAndImages(a, 'client_steer_id', id.slice(0, 40)) },
  'turn.cancel': { scope: 'session.cancel', method: 'turn.cancel', needsSession: true, interaction: false, build: emptyBuild },
  'permission.respond': { scope: 'permission.respond', method: 'permission_response', needsSession: true, interaction: true, build: buildPermissionResponse },
  'question.respond': { scope: 'question.respond', method: 'question_response', needsSession: true, interaction: true, build: buildQuestionResponse },
  'question.answer': { scope: 'question.delegated', method: 'question_response', needsSession: true, interaction: true, build: buildQuestionResponse },
  'plan.answer': { scope: 'permission.delegated', method: 'plan_response', needsSession: true, interaction: true, build: buildPlanResponse },
  'permission.answer': { scope: 'permission.delegated', method: 'permission_response', needsSession: true, interaction: true, build: buildPermissionResponse },
  'goal.set': { scope: 'goal.write', method: 'session.goal', needsSession: true, interaction: false, build: singleTextBuild('input', 4000) },
  'model.set': { scope: 'session.configure', method: 'set_model', needsSession: true, interaction: false, build: a => { shape(a, ['model', 'provider_profile'], ['model']); return { model: text(a.model, 'model', MAX_ID), ...(a.provider_profile === undefined ? {} : { provider_profile: text(a.provider_profile, 'provider_profile', MAX_ID) }) } } },
  'effort.set': { scope: 'session.configure', method: 'set_reasoning', needsSession: true, interaction: false, build: singleTextBuild('effort', 64, 'reasoning_effort') },
  'mode.set': { scope: 'session.configure', method: 'set_mode', needsSession: true, interaction: false, build: singleTextBuild('mode', 64) },
  'subagent.message': { scope: 'session.steer', method: 'subagent.steer', needsSession: true, interaction: false, build: a => { shape(a, ['task', 'message'], ['task', 'message']); return { task: text(a.task, 'task', MAX_ID), message: text(a.message, 'message', 8000) } } },
  'subagent.interrupt': { scope: 'session.cancel', method: 'subagent.interrupt', needsSession: true, interaction: false, build: singleTextBuild('task', MAX_ID) },
  'session.title': { scope: 'session.configure', method: 'session.title', needsSession: true, interaction: false, build: singleTextBuild('title', 200) },
  'session.delete': { scope: 'session.configure', method: 'session.delete', needsSession: true, interaction: false, build: emptyBuild },
  'acp.connect': { scope: 'session.submit', method: 'acp.connect', needsSession: true, interaction: false, build: a => { shape(a, ['agent_id'], ['agent_id']); const id = text(a.agent_id, 'agent_id', MAX_ID); if (id !== 'claude-code' && id !== 'codex') throw invalid("args.agent_id must be 'claude-code' or 'codex'"); return { agent_id: id } } },
  'acp.reconnect': { scope: 'session.submit', method: 'acp.reconnect', needsSession: true, interaction: false, build: emptyBuild },
})

export const commandScope = (action: HubCommandAction): HubScope => COMMAND_SPECS[action].scope
export const commandDaemonMethod = (action: HubCommandAction): string => COMMAND_SPECS[action].method

interface ParsedCommand { readonly workspaceId: string; readonly sessionId?: string; readonly commandId: string; readonly action: HubCommandAction; readonly args: Record<string, unknown>; readonly expectedRevision?: number }
function parseCommand(params: Readonly<Record<string, unknown>>): ParsedCommand {
  const allowed = ['workspace_id', 'session_id', 'command_id', 'action', 'args', 'expected_revision']
  for (const k of Object.keys(params)) if (!allowed.includes(k)) throw invalid(`unknown parameter ${JSON.stringify(k.slice(0, 40))}`)
  if (!isHubCommandAction(params.action)) throw invalid(`action must be one of ${HUB_COMMAND_ACTIONS.join(', ')}`)
  const args = params.args === undefined ? {} : params.args
  if (!isRecord(args)) throw invalid('args must be an object')
  const rev = params.expected_revision
  if (rev !== undefined && (typeof rev !== 'number' || !Number.isSafeInteger(rev) || rev < 0)) throw invalid('expected_revision must be a non-negative integer')
  return {
    workspaceId: readId(params.workspace_id, 'workspace_id'), commandId: readId(params.command_id, 'command_id'),
    action: params.action, args, ...(params.session_id === undefined ? {} : { sessionId: readId(params.session_id, 'session_id') }),
    ...(rev === undefined ? {} : { expectedRevision: rev }),
  }
}

type StoredState = 'in_flight' | 'accepted' | 'rejected' | 'unknown'
interface CommandRow { key: string; command_id: string; request_hash: string; state: StoredState; result: string | null; error_code: string | null; error_message: string | null }
const sha256 = (v: string): string => createHash('sha256').update(v).digest('hex')
const requestHash = (r: ParsedCommand): string => sha256(canonicalJson({ action: r.action, workspace_id: r.workspaceId, session_id: r.sessionId ?? null, args: r.args, expected_revision: r.expectedRevision ?? null }))
const namespacedId = (principalId: string, r: Pick<ParsedCommand, 'workspaceId' | 'sessionId' | 'commandId'>): string => sha256(JSON.stringify([principalId, r.workspaceId, r.sessionId ?? '', r.commandId]))
const rowToResult = (r: CommandRow): HubCommandResult => r.state === 'accepted'
  ? { ok: true, command_id: r.command_id, state: 'accepted', result: r.result === null ? {} : (JSON.parse(r.result) as Record<string, unknown>) }
  : { ok: false, command_id: r.command_id, state: r.state === 'rejected' ? 'rejected' : 'unknown', error: { code: (r.error_code ?? 'internal') as HubErrorCode, message: r.error_message ?? 'no detail recorded' } }
const inFlightResult = (id: string): HubCommandResult => ({ ok: false, command_id: id, state: 'unknown', error: { code: 'unavailable', message: 'the command is still in flight' } })

export async function resolveSessionKey(backend: Pick<CommandBackend, 'call'>, workspaceId: string, sessionId: string, options: { readonly signal?: AbortSignal; readonly timeoutMs?: number } = {}): Promise<string | undefined> {
  options.signal?.throwIfAborted()
  const listed = await backend.call(workspaceId, 'session.active_list', { history_limit: 0 }, options)
  if (listed.state !== 'accepted') throw new HubProtocolError('unavailable', 'workspace is not available; try again when it is online')
  if (!Array.isArray(listed.result.sessions)) return undefined
  for (const r of listed.result.sessions) if (isRecord(r) && r.id === sessionId && typeof r.key === 'string' && r.key) return r.key
  return undefined
}

function sanitizeResult(action: HubCommandAction, result: Readonly<Record<string, unknown>>): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const k of ['duplicate', 'delivered', 'cancelled', 'connected'] as const) if (typeof result[k] === 'boolean') out[k] = result[k]
  if (action === 'acp.reconnect' || action === 'acp.connect') {
    for (const k of ['agent_id', 'name'] as const) if (typeof result[k] === 'string') out[k] = result[k]
    if (isRecord(result.binding)) {
      if (typeof out.agent_id !== 'string' && typeof result.binding.agent_id === 'string') out.agent_id = result.binding.agent_id
      if (typeof out.name !== 'string' && typeof result.binding.name === 'string') out.name = result.binding.name
      if (typeof out.connected !== 'boolean' && typeof result.binding.connected === 'boolean') out.connected = result.binding.connected
    }
  }
  if (action === 'session.open') {
    const id = isRecord(result.session) && typeof result.session.id === 'string' ? result.session.id : typeof result.session_id === 'string' ? result.session_id : undefined
    if (id !== undefined) out.session_id = id
  }
  return out
}

function mapRejection(action: HubCommandAction, code: string, message: string): { code: HubErrorCode; message: string } {
  const bounded = message.length > 300 ? `${message.slice(0, 297)}...` : message
  if (code === 'forbidden' || code === 'read_only') return { code: 'forbidden', message: bounded }
  if (code === 'turn-active') return { code: 'conflict', message: bounded }
  if (COMMAND_SPECS[action].interaction) return { code: 'interaction_already_resolved', message: bounded }
  if (code.includes('not-found') || code.includes('not_found')) return { code: 'not_found', message: bounded }
  return { code: 'invalid_request', message: bounded }
}

export class HubCommandRouter {
  private readonly db: Database
  private readonly clock: () => number
  private readonly inflight = new Map<string, { readonly hash: string; readonly promise: Promise<HubCommandResult> }>()
  private readonly stmtLookup: Statement<CommandRow, [string]>
  private readonly stmtInsert: Statement<unknown, [string, string, string, string | null, string, string, string, number, number]>
  private readonly stmtUpdate: Statement<unknown, [string, string | null, string | null, string | null, number, string]>
  private readonly stmtForget: Statement<unknown, [string]>
  private closed = false

  constructor(private readonly options: HubCommandRouterOptions) {
    this.clock = options.clock ?? Date.now
    this.db = openHubDatabase(options.databasePath)
    this.db.exec(`CREATE TABLE IF NOT EXISTS hub_commands (key TEXT PRIMARY KEY, principal_id TEXT NOT NULL, workspace_id TEXT NOT NULL, session_id TEXT, command_id TEXT NOT NULL, action TEXT NOT NULL, request_hash TEXT NOT NULL, state TEXT NOT NULL, result TEXT, error_code TEXT, error_message TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL); CREATE INDEX IF NOT EXISTS hub_commands_updated ON hub_commands(updated_at);`)
    this.stmtLookup = this.db.query('SELECT key, command_id, request_hash, state, result, error_code, error_message FROM hub_commands WHERE key = ?')
    this.stmtInsert = this.db.query("INSERT INTO hub_commands (key, principal_id, workspace_id, session_id, command_id, action, request_hash, state, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, 'in_flight', ?, ?)")
    this.stmtUpdate = this.db.query('UPDATE hub_commands SET state = ?, result = ?, error_code = ?, error_message = ?, updated_at = ? WHERE key = ?')
    this.stmtForget = this.db.query("DELETE FROM hub_commands WHERE key = ? AND state = 'in_flight'")
    const now = this.clock()
    this.db.query("UPDATE hub_commands SET state = 'unknown', error_code = 'unavailable', error_message = 'The Hub restarted before the outcome was recorded; check the session before retrying with a new command id.', updated_at = ? WHERE state = 'in_flight'").run(now)
    this.db.query('DELETE FROM hub_commands WHERE updated_at < ?').run(now - (options.retentionMs ?? 14 * 24 * 60 * 60 * 1000))
  }

  close(): void { if (!this.closed) { this.closed = true; this.db.close() } }

  async execute(context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): Promise<HubCommandResult> {
    const req = parseCommand(params), spec = COMMAND_SPECS[req.action], hash = requestHash(req)
    const target = { workspaceId: req.workspaceId, ...(req.sessionId === undefined ? {} : { sessionId: req.sessionId }) }
    const grants = this.options.identity.grantsFor(context.principal.id), now = this.clock()
    const autopilotRoute = req.action === 'question.answer' || req.action === 'permission.answer' || req.action === 'plan.answer'
    const autopilotAllowed = !autopilotRoute || (context.principal.kind === 'agent' && context.principal.id === SUPERVISOR_PRINCIPAL_ID && this.options.overlayGrants !== undefined && hasScope(context.principal, this.options.overlayGrants(), target, spec.scope, now))
    if ((context.principal.kind === 'agent' && HUMAN_ONLY_SCOPES.has(spec.scope)) || !autopilotAllowed || !hasScope(context.principal, grants, target, spec.scope, now)) {
      await this.auditBestEffort(context, req, hash); throw new HubProtocolError('forbidden', `not permitted: ${req.action} requires ${spec.scope}`)
    }
    if (spec.needsSession && req.sessionId === undefined) throw invalid(`session_id is required for ${req.action}`)
    const signedScopes: string[] = [spec.scope]
    if (spec.method === 'session.open') {
      if (!hasScope(context.principal, grants, target, 'session.read', now)) { await this.auditBestEffort(context, req, hash); throw new HubProtocolError('forbidden', `not permitted: ${req.action} also requires session.read`) }
      signedScopes.push('session.read')
    } else if (spec.method === 'turn.steer' && context.principal.kind === 'user' && hasScope(context.principal, grants, target, 'session.submit', now)) signedScopes.push('session.submit')
    const key = namespacedId(context.principal.id, req), forwarded = spec.build(req.args, key)
    if (req.expectedRevision !== undefined) {
      if (!this.options.revision) throw new HubProtocolError('unsupported', 'expected_revision is not supported by this Hub')
      if (this.options.revision(req.workspaceId, req.sessionId) !== req.expectedRevision) throw new HubProtocolError('conflict', 'the session changed since expected_revision')
    }
    const running = this.inflight.get(key)
    if (running) { if (running.hash !== hash) throw new HubProtocolError('submission_conflict', 'command_id was already used with different content'); return running.promise }
    const promise = this.run(context, req, spec, key, hash, forwarded, signedScopes)
    this.inflight.set(key, { hash, promise })
    void promise.then(() => this.inflight.delete(key), () => this.inflight.delete(key))
    return promise
  }

  status(context: AuthenticatedContext, params: Readonly<Record<string, unknown>>): HubCommandResult {
    for (const k of Object.keys(params)) if (!['workspace_id', 'session_id', 'command_id'].includes(k)) throw invalid(`unknown parameter ${JSON.stringify(k.slice(0, 40))}`)
    const req = { workspaceId: readId(params.workspace_id, 'workspace_id'), ...(params.session_id === undefined ? {} : { sessionId: readId(params.session_id, 'session_id') }), commandId: readId(params.command_id, 'command_id') }
    const key = namespacedId(context.principal.id, req)
    if (this.inflight.has(key)) return inFlightResult(req.commandId)
    const row = this.stmtLookup.get(key)
    if (!row) throw new HubProtocolError('not_found', 'no such command for this caller')
    return row.state === 'in_flight' ? inFlightResult(req.commandId) : rowToResult(row)
  }

  private async run(context: AuthenticatedContext, req: ParsedCommand, spec: CommandSpec, key: string, hash: string, forwarded: Record<string, unknown>, signedScopes: readonly string[]): Promise<HubCommandResult> {
    try { await this.audit(context, req, hash, 'allowed', 'n/a') } catch (e) { this.options.onError?.(e, 'audit'); throw new HubProtocolError('unavailable', 'the audit log is unavailable; the command was not sent') }
    const existing = this.stmtLookup.get(key)
    if (existing) {
      if (existing.request_hash !== hash) throw new HubProtocolError('submission_conflict', 'command_id was already used with different content')
      return existing.state === 'in_flight' ? inFlightResult(req.commandId) : rowToResult(existing)
    }
    const projectDir = this.options.backend.projectDir(req.workspaceId)
    if (projectDir === undefined) throw new HubProtocolError('not_found', 'unknown workspace')
    let sessionKey: string
    if (req.sessionId === undefined) sessionKey = `hub:${key.slice(0, 32)}`
    else {
      const resolved = await resolveSessionKey(this.options.backend, req.workspaceId, req.sessionId)
      if (resolved !== undefined) sessionKey = resolved
      else if (req.action === 'session.open') sessionKey = req.sessionId
      else throw new HubProtocolError('not_found', 'the session is not active in this workspace; open it first')
    }
    const wire: Record<string, unknown> = { ...forwarded, session_key: sessionKey, project_dir: projectDir, ...(spec.method === 'session.open' ? { history_limit: 0 } : {}) }
    const now = this.clock(), p = context.principal, requestedBy = context.actor.requested_by ?? (p.kind === 'agent' ? p.onBehalfOf : undefined)
    const claims: HubAuthClaims = {
      hub_id: this.options.signer.hubId, principal_id: p.id, principal_kind: p.kind,
      ...(p.kind === 'user' ? { user_id: p.id, device_id: p.deviceId, ...(p.hubOwner === true ? { hub_owner: true } : {}) } : {}),
      display_name: p.displayName || p.id, ...(requestedBy ? { requested_by: requestedBy } : {}),
      ...(context.actor.confirmed_by ? { confirmed_by: context.actor.confirmed_by } : {}),
      workspace_id: req.workspaceId, session_id: req.sessionId ?? sessionKey, method: spec.method, params_hash: paramsHash(wire),
      request_id: key, nonce: crypto.randomUUID(), issued_at: now, expires_at: now + HUB_AUTH_LIFETIME_MS, scopes: [...signedScopes],
      ...(spec.interaction ? { human_action_id: req.commandId } : {}),
    }
    const envelope = this.options.signer.sign(claims)
    try { this.stmtInsert.run(key, p.id, req.workspaceId, req.sessionId ?? null, req.commandId, req.action, hash, now, now) }
    catch (e) { this.options.onError?.(e, 'command journal'); throw new HubProtocolError('unavailable', 'the command journal is unavailable; the command was not sent') }
    const outcome = await this.options.backend.call(req.workspaceId, spec.method, { ...wire, hub_auth: envelope })
    if (outcome.state === 'rejected' && (outcome.error.code === 'unavailable' || outcome.error.code === 'cancelled')) {
      try { this.stmtForget.run(key) } catch (e) { this.options.onError?.(e, 'command journal') }
      throw new HubProtocolError('unavailable', outcome.error.message)
    }
    const result: HubCommandResult = outcome.state === 'accepted'
      ? { ok: true, command_id: req.commandId, state: 'accepted', result: sanitizeResult(req.action, outcome.result) }
      : outcome.state === 'unknown'
        ? { ok: false, command_id: req.commandId, state: 'unknown', error: { code: 'unavailable', message: outcome.error.message } }
        : { ok: false, command_id: req.commandId, state: 'rejected', error: mapRejection(req.action, outcome.error.code, outcome.error.message) }
    try { this.stmtUpdate.run(result.state, result.result === undefined ? null : JSON.stringify(result.result), result.error?.code ?? null, result.error?.message ?? null, this.clock(), key) } catch (e) { this.options.onError?.(e, 'command outcome') }
    try { await this.audit(context, req, hash, 'allowed', outcome.state) } catch (e) { this.options.onError?.(e, 'audit outcome') }
    return result
  }

  private async audit(context: AuthenticatedContext, req: ParsedCommand, hash: string, decision: 'allowed' | 'denied', outcome: 'accepted' | 'rejected' | 'unknown' | 'n/a'): Promise<void> {
    const interaction = COMMAND_SPECS[req.action].interaction && typeof req.args.request_id === 'string' ? req.args.request_id : undefined
    await this.options.identity.audit({ actor: context.actor, action: `command.${req.action}`, workspaceId: req.workspaceId, ...(req.sessionId ? { sessionId: req.sessionId } : {}), ...(interaction ? { interactionId: interaction } : {}), submissionId: req.commandId, requestHash: hash, decision, outcome })
  }
  private async auditBestEffort(context: AuthenticatedContext, req: ParsedCommand, hash: string): Promise<void> {
    try { await this.audit(context, req, hash, 'denied', 'rejected') } catch (e) { this.options.onError?.(e, 'audit denial') }
  }
}
