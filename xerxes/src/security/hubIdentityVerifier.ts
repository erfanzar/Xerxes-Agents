// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createPublicKey, type KeyObject } from 'node:crypto'
import { mkdirSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { dirname, isAbsolute, relative, resolve, sep } from 'node:path'

import { atomicWriteTextSync, isMissingFileError } from '../core/atomicFs.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { publicKeyFingerprint, verifyHubAuth, type HubAuthClaims } from './hubAuthEnvelope.js'
import { AGENT_SCOPE_CEILING, HUMAN_ONLY_SCOPES, isHubScope, type HubScope } from './principal.js'

export interface HubEnrollmentRecord {
  readonly hub_id: string
  readonly public_key_pem: string
  readonly fingerprint: string
  readonly workspace_ids: readonly string[]
  readonly project_dirs: readonly string[]
  readonly enrolled_at: string
}

export interface HubEnrollmentInput {
  readonly hub_id: string
  readonly public_key_pem: string
  readonly project_dirs?: readonly string[]
  readonly workspace_ids?: readonly string[]
  readonly replace?: boolean
  readonly now?: () => Date
}

export type HubRejectionReason =
  | 'malformed' | 'bad_signature' | 'expired' | 'not_yet_valid' | 'wrong_method' | 'params_mismatch'
  | 'unknown_hub' | 'hub_not_enrolled_for_project' | 'hub_not_enrolled_for_workspace'
  | 'replayed_nonce' | 'session_mismatch' | 'lifetime_too_long' | 'enrollment_unavailable'

export interface VerifiedHubContext {
  readonly hub_id: string
  readonly workspace_id: string
  readonly principal_kind: 'user' | 'agent'
  readonly principal_id: string
  readonly user_id?: string
  readonly device_id?: string
  readonly hub_owner?: true
  readonly display_name: string
  readonly requested_by?: string
  readonly confirmed_by?: string
  readonly scopes: readonly string[]
  readonly human_action_id?: string
  readonly request_id: string
  readonly session_id?: string
}

export type HubVerification =
  | { readonly ok: true; readonly context: VerifiedHubContext }
  | { readonly ok: false; readonly reason: HubRejectionReason; readonly message: string }

export interface HubVerifyRequest {
  readonly method: string
  readonly params: Readonly<Record<string, unknown>>
  readonly projectDir: string
  readonly sessionId?: string
  readonly sessionKey?: string
}

export interface HubIdentityVerifierOptions {
  readonly path: string
  readonly now?: () => number
  readonly maxNonces?: number
  readonly maxLifetimeMs?: number
  readonly clockSkewMs?: number
}

const DEFAULT_MAX_NONCES = 50_000
const DEFAULT_MAX_LIFETIME_MS = 5 * 60_000
const MAX_EPOCH_ENTRIES = 256
const writeEpochs = new Map<string, number>()

const REASON_TEXT: Readonly<Record<HubRejectionReason, string>> = {
  malformed: 'the hub_auth envelope is malformed',
  bad_signature: 'the signature does not match the enrolled hub key',
  expired: 'the envelope has expired',
  not_yet_valid: 'the envelope is not valid yet (clock skew?)',
  wrong_method: 'the envelope was signed for a different method',
  params_mismatch: 'the request parameters differ from the signed parameters',
  unknown_hub: 'this hub is not enrolled on this daemon',
  hub_not_enrolled_for_project: 'this hub is not enrolled for this project',
  hub_not_enrolled_for_workspace: 'this hub is not enrolled for this workspace id',
  replayed_nonce: 'this envelope was already used',
  session_mismatch: 'the envelope was signed for a different session',
  lifetime_too_long: 'the envelope lifetime exceeds the accepted maximum',
  enrollment_unavailable: 'the hub enrollment file could not be read; refusing hub requests',
}

export class HubAuthError extends Error {
  constructor(readonly reason: HubRejectionReason | 'forbidden', message: string) {
    super(message)
    this.name = 'HubAuthError'
  }
}

export class HubIdentityVerifier {
  private readonly now: () => number
  private readonly maxNonces: number
  private readonly maxLifetimeMs: number
  private readonly clockSkewMs: number
  private readonly resolvedPath: string
  private hubs = new Map<string, HubEnrollmentRecord>()
  private keyCache = new Map<string, KeyObject>()
  private loadError: string | undefined
  private loadedStamp: string | undefined
  private readonly nonces = new Map<string, number>()

  constructor(private readonly options: HubIdentityVerifierOptions) {
    this.resolvedPath = resolve(options.path)
    this.now = options.now ?? (() => Date.now())
    this.maxNonces = options.maxNonces ?? DEFAULT_MAX_NONCES
    this.maxLifetimeMs = options.maxLifetimeMs ?? DEFAULT_MAX_LIFETIME_MS
    this.clockSkewMs = options.clockSkewMs ?? 30_000
    this.refresh()
  }

  get path(): string { return this.options.path }
  get nonceCount(): number { return this.nonces.size }

  list(): readonly HubEnrollmentRecord[] { this.refresh(); return [...this.hubs.values()] }

  enroll(input: Omit<HubEnrollmentInput, 'now'>): HubEnrollmentRecord {
    const record = enrollHub(this.options.path, { ...input, now: () => new Date(this.now()) })
    this.refresh(true)
    return record
  }

  revoke(hubId: string): boolean {
    const removed = revokeHub(this.options.path, hubId)
    this.refresh(true)
    return removed
  }

  verify(envelope: unknown, request: HubVerifyRequest): HubVerification {
    this.refresh()
    if (this.loadError) return reject('enrollment_unavailable')
    const hubId = peekHubId(envelope)
    if (!hubId) return reject('malformed')
    const enrollment = this.hubs.get(hubId)
    if (!enrollment) return reject('unknown_hub')
    const now = this.now()
    const verified = verifyHubAuth(envelope, {
      publicKey: this.keyCache.get(hubId) ?? enrollment.public_key_pem,
      method: request.method, params: request.params, now, clockSkewMs: this.clockSkewMs,
    })
    if (!verified.ok) return reject(verified.reason)
    const { claims } = verified
    if (claims.expires_at - claims.issued_at > this.maxLifetimeMs) return reject('lifetime_too_long')
    if (enrollment.project_dirs.length && !projectEnrolled(enrollment.project_dirs, request.projectDir)) return reject('hub_not_enrolled_for_project')
    if (enrollment.workspace_ids.length && !enrollment.workspace_ids.includes(claims.workspace_id)) return reject('hub_not_enrolled_for_workspace')
    if (request.sessionId !== undefined || request.sessionKey !== undefined) {
      if (claims.session_id === undefined || (claims.session_id !== request.sessionId && claims.session_id !== request.sessionKey)) {
        return reject('session_mismatch')
      }
    }
    const nonceKey = `${hubId}\0${claims.nonce}`
    this.pruneNonces(now)
    if (this.nonces.has(nonceKey)) return reject('replayed_nonce')
    this.nonces.set(nonceKey, claims.expires_at + this.clockSkewMs)
    return { ok: true, context: contextFrom(claims) }
  }

  private pruneNonces(now: number): void {
    if (this.nonces.size < this.maxNonces) return
    for (const [key, expiry] of this.nonces) if (expiry < now) this.nonces.delete(key)
    while (this.nonces.size >= this.maxNonces) {
      const oldest = this.nonces.keys().next().value
      if (oldest === undefined) break
      this.nonces.delete(oldest)
    }
  }

  private refresh(force = false): void {
    const epoch = writeEpochs.get(this.resolvedPath) ?? 0
    let stamp: string
    try {
      const st = statSync(this.options.path, { bigint: true })
      stamp = `${epoch}:${st.ino}:${st.size}:${st.mtimeNs}:${st.ctimeNs}`
    } catch (error) {
      if (isMissingFileError(error)) {
        stamp = `${epoch}:missing`
        if (!force && stamp === this.loadedStamp) return
        this.loadedStamp = stamp
        this.loadError = undefined
        this.hubs.clear()
        this.keyCache.clear()
        return
      }
      this.loadedStamp = undefined
      this.loadError = errorMessage(error)
      this.hubs.clear()
      this.keyCache.clear()
      return
    }
    if (!force && stamp === this.loadedStamp) return
    this.loadedStamp = stamp
    const loaded = readEnrollmentFile(this.options.path)
    this.loadError = loaded.error
    this.hubs = new Map()
    this.keyCache = new Map()
    for (const record of loaded.records) {
      this.hubs.set(record.hub_id, record)
      try { this.keyCache.set(record.hub_id, createPublicKey(record.public_key_pem)) } catch { /* verified via PEM fallback */ }
    }
  }
}

const reject = (reason: HubRejectionReason): HubVerification => ({ ok: false, reason, message: REASON_TEXT[reason] })

function peekHubId(envelope: unknown): string | undefined {
  if (!isRecord(envelope) || !isRecord(envelope.claims)) return undefined
  return typeof envelope.claims.hub_id === 'string' && envelope.claims.hub_id ? envelope.claims.hub_id : undefined
}

function contextFrom(c: HubAuthClaims): VerifiedHubContext {
  const scopes = c.principal_kind === 'agent'
    ? c.scopes.filter(s => isHubScope(s) && AGENT_SCOPE_CEILING.has(s))
    : [...c.scopes]
  return {
    hub_id: c.hub_id, workspace_id: c.workspace_id, principal_kind: c.principal_kind, principal_id: c.principal_id,
    display_name: c.display_name, scopes, request_id: c.request_id,
    ...(c.user_id === undefined ? {} : { user_id: c.user_id }),
    ...(c.device_id === undefined ? {} : { device_id: c.device_id }),
    ...(c.principal_kind === 'user' && c.hub_owner === true ? { hub_owner: true as const } : {}),
    ...(c.requested_by === undefined ? {} : { requested_by: c.requested_by }),
    ...(c.confirmed_by === undefined ? {} : { confirmed_by: c.confirmed_by }),
    ...(c.human_action_id === undefined ? {} : { human_action_id: c.human_action_id }),
    ...(c.session_id === undefined ? {} : { session_id: c.session_id }),
  }
}

export type HubMethodPolicy =
  | { readonly kind: 'scope'; readonly scope: HubScope }
  | { readonly kind: 'refused'; readonly reason: string }

const READ_METHODS = new Set([
  'session.open', 'session.status', 'session.history', 'session.active_list', 'session.list', 'goal.inspect',
  'superagent.observe', 'superagent.open', 'learning.list', 'lessons.shared.list', 'runtime.status', 'subagent.inspect',
  'reasoning_levels', 'fetch_models', 'workspace.diff', 'acp.agents',
  'events.subscribe', 'events.read', 'events.unsubscribe',
])

const WRITE_METHODS: Readonly<Record<string, HubScope>> = {
  'turn.submit': 'session.submit', prompt: 'session.submit', 'acp.reconnect': 'session.submit',
  'turn.steer': 'session.steer', steer: 'session.steer', 'subagent.steer': 'session.steer',
  'turn.cancel': 'session.cancel', cancel: 'session.cancel', 'subagent.interrupt': 'session.cancel',
  permission_response: 'permission.respond', question_response: 'question.respond', plan_response: 'permission.delegated',
  set_model: 'session.configure', set_reasoning: 'session.configure', set_mode: 'session.configure',
  'session.title': 'session.configure', 'session.delete': 'session.configure',
  'learning.review': 'approvals.manage', 'lessons.shared.apply': 'lessons.sync',
  'superagent.send': 'session.submit', 'superagent.cancel': 'session.cancel', 'superagent.respond': 'permission.respond',
  'superagent.config': 'session.configure', 'superagent.safety': 'session.configure', 'superagent.needs': 'session.submit',
}

/** The owner's private Superagent chat. A scope alone never opens it: the signed caller must be the Hub owner in person. */
export const OWNER_CHAT_METHODS: ReadonlySet<string> = new Set(['superagent.open', 'superagent.send', 'superagent.cancel', 'superagent.respond', 'superagent.config', 'superagent.safety', 'superagent.needs'])

const HUMAN_ONLY_WRITE_METHODS: ReadonlySet<string> = new Set(['set_mode', 'session.delete'])
export const HUB_MODEL_METHODS: ReadonlySet<string> = new Set(['hub.models.catalog', 'hub.models.options', 'hub.model.complete'])

export function hubMethodPolicy(method: string, params: Readonly<Record<string, unknown>>): HubMethodPolicy {
  if (method === 'session.goal') {
    const text = typeof (params.input ?? params.text) === 'string' ? String(params.input ?? params.text).trim().toLowerCase() : ''
    return { kind: 'scope', scope: text === '' || text === 'milestone' ? 'session.read' : 'goal.write' }
  }
  if (method === 'acp.connect') {
    const agentId = typeof params.agent_id === 'string' ? params.agent_id.trim() : ''
    if ((agentId === 'claude-code' || agentId === 'codex') && params.command === undefined && params.args === undefined) {
      return { kind: 'scope', scope: 'session.submit' }
    }
    return { kind: 'refused', reason: 'hub_auth acp.connect only permits built-in claude-code or codex without custom command args' }
  }
  if (HUB_MODEL_METHODS.has(method)) return { kind: 'scope', scope: 'supervisor.model' }
  const write = Object.hasOwn(WRITE_METHODS, method) ? WRITE_METHODS[method] : undefined
  if (write) return { kind: 'scope', scope: write }
  if (READ_METHODS.has(method)) return { kind: 'scope', scope: 'session.read' }
  return { kind: 'refused', reason: `hub_auth is not accepted for ${method}` }
}

const DELEGATED_AGENT_ROUTES: Readonly<Record<string, HubScope>> = {
  question_response: 'question.delegated',
  permission_response: 'permission.delegated',
}

export function hubAuthorizationFailure(
  context: VerifiedHubContext,
  method: string,
  params: Readonly<Record<string, unknown>>,
): string | undefined {
  const policy = hubMethodPolicy(method, params)
  if (policy.kind === 'refused') return policy.reason
  if (OWNER_CHAT_METHODS.has(method) && (context.principal_kind !== 'user' || context.hub_owner !== true)) return `${method} is only for the Hub owner`
  if (context.principal_kind === 'agent') {
    const delegated = Object.hasOwn(DELEGATED_AGENT_ROUTES, method) ? DELEGATED_AGENT_ROUTES[method] : undefined
    if (delegated) {
      return context.scopes.includes(delegated)
        ? undefined
        : `${method} is a human-only route for agent principals unless the owner delegated ${delegated}`
    }
    if (HUMAN_ONLY_SCOPES.has(policy.scope) || HUMAN_ONLY_WRITE_METHODS.has(method)) {
      return `${method} is a human-only route; agent principals can never use it`
    }
  }
  return context.scopes.includes(policy.scope) ? undefined : `${method} requires the ${policy.scope} scope`
}

function readEnrollmentFile(path: string): { readonly records: readonly HubEnrollmentRecord[]; readonly error?: string } {
  let text: string
  try { text = readFileSync(path, 'utf8') } catch (error) {
    return isMissingFileError(error) ? { records: [] } : { records: [], error: errorMessage(error) }
  }
  try {
    const parsed: unknown = JSON.parse(text)
    if (!isRecord(parsed) || parsed.version !== 1 || !Array.isArray(parsed.hubs)) throw new Error('unsupported enrollment file')
    return { records: parsed.hubs.map(parseRecord) }
  } catch (error) { return { records: [], error: errorMessage(error) } }
}

function parseRecord(value: unknown): HubEnrollmentRecord {
  if (!isRecord(value)) throw new Error('invalid enrollment record')
  const strings = (field: string): string[] => {
    const raw = value[field]
    if (!Array.isArray(raw) || raw.some(item => typeof item !== 'string')) throw new Error(`invalid enrollment ${field}`)
    return raw as string[]
  }
  if (typeof value.hub_id !== 'string' || !value.hub_id || typeof value.public_key_pem !== 'string'
    || typeof value.fingerprint !== 'string' || typeof value.enrolled_at !== 'string') throw new Error('invalid enrollment record')
  if (publicKeyFingerprint(value.public_key_pem) !== value.fingerprint) throw new Error('enrollment fingerprint does not match its key')
  return {
    hub_id: value.hub_id, public_key_pem: value.public_key_pem, fingerprint: value.fingerprint,
    workspace_ids: strings('workspace_ids'), project_dirs: strings('project_dirs'), enrolled_at: value.enrolled_at,
  }
}

function writeEnrollmentFile(path: string, hubs: readonly HubEnrollmentRecord[]): void {
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 })
  atomicWriteTextSync(path, `${JSON.stringify({ version: 1, hubs }, null, 2)}\n`, { mode: 0o600 })
  const key = resolve(path)
  if (writeEpochs.size >= MAX_EPOCH_ENTRIES && !writeEpochs.has(key)) writeEpochs.clear()
  writeEpochs.set(key, (writeEpochs.get(key) ?? 0) + 1)
}

function canonicalDirectory(path: string): string {
  const raw = resolve(path)
  try { return realpathSync(raw) } catch { return raw }
}

function projectEnrolled(enrolled: readonly string[], projectDir: string): boolean {
  const project = canonicalDirectory(projectDir)
  return enrolled.some(dir => {
    const rel = relative(dir, project)
    return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel) && !rel.startsWith(`..${sep}`))
  })
}

export function enrollHub(path: string, input: HubEnrollmentInput): HubEnrollmentRecord {
  const hubId = input.hub_id.trim()
  if (!hubId) throw new Error('hub_id is required')
  let key: KeyObject
  try { key = createPublicKey(input.public_key_pem) } catch { throw new Error('public_key_pem is not a valid public key') }
  if (key.asymmetricKeyType !== 'ed25519') throw new Error('hub keys must be Ed25519')
  const projectDirs = (input.project_dirs ?? []).map(dir => {
    if (typeof dir !== 'string' || !isAbsolute(dir)) throw new Error('project_dirs must be absolute paths')
    return canonicalDirectory(dir)
  })
  const workspaceIds = (input.workspace_ids ?? []).map(id => {
    if (typeof id !== 'string' || !id.trim()) throw new Error('workspace_ids must be non-empty strings')
    return id.trim()
  })
  if (!projectDirs.length && !workspaceIds.length) throw new Error('enroll for at least one project_dir or workspace_id')
  const loaded = readEnrollmentFile(path)
  if (loaded.error) throw new Error(`refusing to modify the unreadable enrollment file: ${loaded.error}`)
  const fingerprint = publicKeyFingerprint(key)
  const existing = loaded.records.find(r => r.hub_id === hubId)
  if (existing && existing.fingerprint !== fingerprint && input.replace !== true) {
    throw new Error(`hub ${hubId} is already enrolled with a different key; revoke it first or pass replace`)
  }
  const merge = existing !== undefined && existing.fingerprint === fingerprint && input.replace !== true
  const record: HubEnrollmentRecord = {
    hub_id: hubId, public_key_pem: key.export({ type: 'spki', format: 'pem' }).toString(), fingerprint,
    workspace_ids: merge ? [...new Set([...existing.workspace_ids, ...workspaceIds])] : workspaceIds,
    project_dirs: merge ? [...new Set([...existing.project_dirs, ...projectDirs])] : projectDirs,
    enrolled_at: (input.now?.() ?? new Date()).toISOString(),
  }
  writeEnrollmentFile(path, [...loaded.records.filter(r => r.hub_id !== hubId), record])
  return record
}

export function revokeHub(path: string, hubId: string): boolean {
  const loaded = readEnrollmentFile(path)
  if (loaded.error) throw new Error(`refusing to modify the unreadable enrollment file: ${loaded.error}`)
  const remaining = loaded.records.filter(r => r.hub_id !== hubId)
  if (remaining.length === loaded.records.length) return false
  writeEnrollmentFile(path, remaining)
  return true
}

export function listHubEnrollments(path: string): readonly HubEnrollmentRecord[] {
  const loaded = readEnrollmentFile(path)
  if (loaded.error) throw new Error(`enrollment file is unreadable: ${loaded.error}`)
  return loaded.records
}
