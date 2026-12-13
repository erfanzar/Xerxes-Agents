// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import { isAbsolute } from 'node:path'

import { SUPERVISOR_PRINCIPAL_ID } from '../audit.js'
import { parseStringArray, PROTECTED_PATH_SEGMENT_RE, StmtCache } from './storeUtils.js'

export const MAX_ENVELOPE_TTL_MS = 7 * 24 * 60 * 60 * 1000
const DEFAULT_TTL_MS = 8 * 60 * 60 * 1000

export interface CapabilityEnvelope {
  readonly id: string; readonly owner: string; readonly workspace: string; readonly job_id: string | null
  readonly isolated_worktree: boolean; readonly allowed_paths: readonly string[]; readonly allowed_commands: readonly string[]
  readonly allow_network: false; readonly allow_push: false
  readonly created_at: number; readonly expires_at: number; readonly revoked_at: number | null
}
export interface GrantCapabilityEnvelopeInput {
  readonly workspace: string; readonly job_id?: string; readonly isolated_worktree?: boolean
  readonly allowed_paths?: readonly string[]; readonly allowed_commands?: readonly string[]
  readonly allow_network?: false; readonly allow_push?: false; readonly expires_at?: number; readonly ttl_ms?: number
}
export interface CapabilityEvaluationRequest { readonly kind: 'edit' | 'command'; readonly target: string; readonly in_isolated_worktree?: boolean }
export type CapabilityEvaluationResult =
  | { readonly allowed: true; readonly matched: string; readonly isolated_worktree_required: boolean }
  | { readonly allowed: false; readonly reason: string }

interface EnvelopeRow {
  id: string; owner: string; workspace: string; job_id: string | null; isolated_worktree: number
  allowed_paths: string; allowed_commands: string; allow_network: number; allow_push: number
  created_at: number; expires_at: number; revoked_at: number | null
}

const SHELL_META_RE = /[;&|$`()<>\\\r\n\0~*?{}!#]/
const BLOCKED_EXES: ReadonlySet<string> = new Set(
  'rm rmdir unlink shred sudo su doas chmod chown chgrp mkfs dd fdisk diskutil kill pkill killall shutdown reboot halt curl wget nc ncat netcat socat ssh scp sftp rsync ftp telnet eval exec sh bash zsh dash fish csh tcsh ksh python python3 node perl ruby php osascript launchctl systemctl docker podman kubectl terraform aws gcloud az gh'.split(' '),
)
const BLOCKED_PREFIXES: readonly (readonly string[])[] = [
  ['git', 'push'], ['git', 'remote'], ['git', 'config'], ['git', 'clean'], ['git', 'reset'], ['git', 'rebase'],
  ['git', 'filter-branch'], ['git', 'submodule'], ['git', 'credential'], ['bun', 'publish'], ['bun', 'x'],
  ['bunx', 'publish'], ['npm', 'publish'], ['pnpm', 'publish'], ['yarn', 'publish'],
]
const BLOCKED_FLAGS: ReadonlySet<string> = new Set(['-e', '--eval', '--print', '-p', '--force', '-f', '-rf', '-fr', '--hard', '--mirror', '--delete'])
const PKG_MANAGERS: ReadonlySet<string> = new Set(['bun', 'npm', 'pnpm', 'yarn'])

function requireId(v: string, label: string): string {
  const t = v.trim(); if (!t || t.length > 200 || /[\0\r\n]/.test(t)) throw new Error(`${label} must be 1..200 safe characters`); return t
}
function assertHumanOwner(owner: string): string {
  const o = requireId(owner, 'owner')
  if (o === SUPERVISOR_PRINCIPAL_ID || o.startsWith('agent:') || o.startsWith('supervisor:')) {
    throw new Error('Capability envelopes can only be granted or managed by an authenticated human owner')
  }
  return o
}

/** Validates and normalizes a workspace-relative path or path prefix, rejecting escapes and secrets. */
export function normalizeEnvelopePath(rawPath: string): string {
  const t = rawPath.trim()
  if (!t || t.length > 512) throw new Error('Envelope path must contain 1..512 characters')
  if (/[\0\r\n\\*?[\]]/.test(t) || isAbsolute(t) || t.startsWith('/') || /^[A-Za-z]:/.test(t)) {
    throw new Error(`Invalid envelope path '${rawPath}': must be a relative POSIX path without globs`)
  }
  let s = t
  while (s.startsWith('./')) s = s.slice(2)
  while (s.endsWith('/')) s = s.slice(0, -1)
  if (!s || s === '.') throw new Error(`Invalid envelope path '${rawPath}': explicit relative path prefix is required`)
  const segs = s.split('/')
  if (segs.length > 32) throw new Error('Envelope path depth exceeds limit')
  for (const seg of segs) {
    if (!seg || seg === '.' || seg === '..') throw new Error(`Envelope path '${rawPath}' must not contain traversal segments`)
    if (PROTECTED_PATH_SEGMENT_RE.test(seg)) throw new Error(`Envelope path '${rawPath}' refuses protected segment '${seg}'`)
  }
  return segs.join('/')
}

function tokenizeCommand(raw: string): readonly string[] {
  const t = raw.trim()
  if (!t || t.length > 512) throw new Error('Command must contain 1..512 characters')
  if (SHELL_META_RE.test(t)) throw new Error('Command contains forbidden shell metacharacters')
  if (t.includes('"') || t.includes("'")) throw new Error('Command quotes are not permitted in capability envelopes')
  const tokens = t.split(/\s+/).filter(Boolean)
  if (!tokens.length || tokens.length > 64) throw new Error('Command token count is out of bounds')
  return tokens
}

function assertSafeTokens(tokens: readonly string[]): void {
  const head = tokens[0]!.toLowerCase(), lower = tokens.map(t => t.toLowerCase())
  if (head.includes('/') || head.startsWith('-')) throw new Error(`Command executable '${tokens[0]}' must be a bare allow-listed command name`)
  if (BLOCKED_EXES.has(head)) throw new Error(`Command executable '${tokens[0]}' is forbidden in capability envelopes`)
  for (const blocked of BLOCKED_PREFIXES) {
    if (blocked.every((p, i) => lower[i] === p)) throw new Error(`Command prefix '${blocked.join(' ')}' is forbidden in capability envelopes`)
  }
  if (head === 'git' && lower.includes('push')) throw new Error('git push is forbidden in capability envelopes and requires Tier-D owner confirmation')
  for (let i = 1; i < lower.length; i++) {
    if (BLOCKED_FLAGS.has(lower[i]!)) throw new Error(`Command flag '${tokens[i]}' is forbidden in capability envelopes`)
    if (lower[i] === 'publish' && PKG_MANAGERS.has(head)) throw new Error('Package publishing is forbidden in capability envelopes')
  }
}

export function normalizeEnvelopeCommandPrefix(rawPrefix: string): string {
  const tokens = tokenizeCommand(rawPrefix); assertSafeTokens(tokens); return tokens.join(' ')
}

function toEnvelope(r: EnvelopeRow): CapabilityEnvelope {
  if (r.allow_network !== 0 || r.allow_push !== 0) throw new Error('Corrupted capability envelope violates immutable security ceiling')
  return {
    id: r.id, owner: r.owner, workspace: r.workspace, job_id: r.job_id, isolated_worktree: r.isolated_worktree === 1,
    allowed_paths: parseStringArray(r.allowed_paths), allowed_commands: parseStringArray(r.allowed_commands),
    allow_network: false, allow_push: false, created_at: r.created_at, expires_at: r.expires_at, revoked_at: r.revoked_at,
  }
}

/** Pure, strict fail-closed evaluator for an owner-preapproved capability envelope. */
export function evaluateCapabilityEnvelope(env: CapabilityEnvelope, req: CapabilityEvaluationRequest, now: number = Date.now()): CapabilityEvaluationResult {
  if (!Number.isFinite(now)) return { allowed: false, reason: 'Invalid evaluation timestamp' }
  if (env.revoked_at !== null) return { allowed: false, reason: 'Capability envelope has been revoked' }
  if (now >= env.expires_at) return { allowed: false, reason: 'Capability envelope has expired' }
  if ((env.allow_network as boolean) !== false || (env.allow_push as boolean) !== false) return { allowed: false, reason: 'Capability envelope violates immutable network/push ceiling' }
  if (env.isolated_worktree && req.in_isolated_worktree === false) return { allowed: false, reason: 'Capability envelope requires an isolated worktree' }
  if (req.kind === 'edit') {
    let target: string
    try { target = normalizeEnvelopePath(req.target) } catch (e) { return { allowed: false, reason: e instanceof Error ? e.message : 'Invalid edit target path' } }
    for (const raw of env.allowed_paths) {
      let p: string; try { p = normalizeEnvelopePath(raw) } catch { continue }
      if (target === p || target.startsWith(`${p}/`)) return { allowed: true, matched: p, isolated_worktree_required: env.isolated_worktree }
    }
    return { allowed: false, reason: `Edit target '${target}' is outside envelope allowed_paths` }
  }
  if (req.kind === 'command') {
    let toks: readonly string[]
    try { toks = tokenizeCommand(req.target); assertSafeTokens(toks) } catch (e) { return { allowed: false, reason: e instanceof Error ? e.message : 'Unsafe command target' } }
    for (const raw of env.allowed_commands) {
      let pref: readonly string[]; try { pref = tokenizeCommand(raw); assertSafeTokens(pref) } catch { continue }
      if (toks.length >= pref.length && pref.every((tok, i) => toks[i] === tok)) return { allowed: true, matched: pref.join(' '), isolated_worktree_required: env.isolated_worktree }
    }
    return { allowed: false, reason: 'Command is outside envelope allowed_commands' }
  }
  return { allowed: false, reason: 'Unsupported capability evaluation request kind' }
}

/** Durable SQLite store for owner-preapproved, job-scoped capability envelopes. */
export class SupervisorCapabilityEnvelopes {
  private readonly s: StmtCache
  constructor(db: Database, private readonly clock: () => number = Date.now) {
    this.s = new StmtCache(db)
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_envelopes (
      id TEXT PRIMARY KEY, owner TEXT NOT NULL, workspace TEXT NOT NULL, job_id TEXT,
      isolated_worktree INTEGER NOT NULL DEFAULT 1, allowed_paths TEXT NOT NULL, allowed_commands TEXT NOT NULL,
      allow_network INTEGER NOT NULL DEFAULT 0, allow_push INTEGER NOT NULL DEFAULT 0,
      created_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, revoked_at INTEGER);
      CREATE INDEX IF NOT EXISTS hub_superagent_envelopes_owner_ws ON hub_superagent_envelopes(owner, workspace, expires_at);
      CREATE INDEX IF NOT EXISTS hub_superagent_envelopes_job ON hub_superagent_envelopes(owner, workspace, job_id);`)
  }

  grant(owner: string, input: GrantCapabilityEnvelopeInput): CapabilityEnvelope {
    const o = assertHumanOwner(owner), ws = requireId(input.workspace, 'workspace'), jobId = input.job_id === undefined ? null : requireId(input.job_id, 'job_id')
    if ((input.allow_network as unknown) === true) throw new Error('Capability envelopes cannot enable network access (allow_network must be false)')
    if ((input.allow_push as unknown) === true) throw new Error('Capability envelopes cannot enable git push (allow_push must be false; push remains Tier D)')
    if (input.expires_at !== undefined && input.ttl_ms !== undefined) throw new Error('Specify either expires_at or ttl_ms, not both')
    const now = this.clock()
    let expiresAt: number
    if (input.expires_at !== undefined) { if (!Number.isSafeInteger(input.expires_at)) throw new Error('expires_at must be an integer epoch timestamp'); expiresAt = input.expires_at }
    else if (input.ttl_ms !== undefined) { if (!Number.isSafeInteger(input.ttl_ms) || input.ttl_ms <= 0) throw new Error('ttl_ms must be a positive integer'); expiresAt = now + input.ttl_ms }
    else expiresAt = now + DEFAULT_TTL_MS
    if (expiresAt <= now) throw new Error('Envelope expires_at must be in the future')
    if (expiresAt - now > MAX_ENVELOPE_TTL_MS) throw new Error('Envelope duration exceeds maximum lifetime of 7 days')
    const rawP = input.allowed_paths ?? [], rawC = input.allowed_commands ?? []
    if (rawP.length > 50) throw new Error('allowed_paths accepts at most 50 entries')
    if (rawC.length > 50) throw new Error('allowed_commands accepts at most 50 entries')
    const allowed_paths = [...new Set(rawP.map(normalizeEnvelopePath))], allowed_commands = [...new Set(rawC.map(normalizeEnvelopeCommandPrefix))]
    if (!allowed_paths.length && !allowed_commands.length) throw new Error('Capability envelope must grant at least one allowed_paths or allowed_commands rule')
    const active = this.s.q<{ n: number }, [string, string, number]>('SELECT COUNT(*) AS n FROM hub_superagent_envelopes WHERE owner=? AND workspace=? AND revoked_at IS NULL AND expires_at>?').get(o, ws, now)?.n ?? 0
    if (active >= 50) throw new Error(`Active envelope limit (50) reached for workspace '${ws}'`)
    const isolated_worktree = input.isolated_worktree ?? true, id = `env-${randomUUID()}`
    this.s.q(`INSERT INTO hub_superagent_envelopes (id,owner,workspace,job_id,isolated_worktree,allowed_paths,allowed_commands,allow_network,allow_push,created_at,expires_at,revoked_at) VALUES (?,?,?,?,?,?,?,0,0,?,?,NULL)`)
      .run(id, o, ws, jobId, isolated_worktree ? 1 : 0, JSON.stringify(allowed_paths), JSON.stringify(allowed_commands), now, expiresAt)
    return { id, owner: o, workspace: ws, job_id: jobId, isolated_worktree, allowed_paths, allowed_commands, allow_network: false, allow_push: false, created_at: now, expires_at: expiresAt, revoked_at: null }
  }

  revoke(owner: string, id: string): boolean {
    return this.s.q('UPDATE hub_superagent_envelopes SET revoked_at=? WHERE owner=? AND id=? AND revoked_at IS NULL').run(this.clock(), assertHumanOwner(owner), requireId(id, 'id')).changes === 1
  }

  list(owner: string, workspace?: string): readonly CapabilityEnvelope[] {
    const o = assertHumanOwner(owner)
    return (workspace !== undefined
      ? this.s.q<EnvelopeRow, [string, string]>('SELECT * FROM hub_superagent_envelopes WHERE owner=? AND workspace=? ORDER BY created_at DESC, rowid DESC').all(o, requireId(workspace, 'workspace'))
      : this.s.q<EnvelopeRow, [string]>('SELECT * FROM hub_superagent_envelopes WHERE owner=? ORDER BY created_at DESC, rowid DESC').all(o)
    ).map(toEnvelope)
  }

  getActiveForJob(owner: string, workspace: string, jobId?: string): CapabilityEnvelope | undefined {
    const o = assertHumanOwner(owner), ws = requireId(workspace, 'workspace'), now = this.clock()
    if (jobId !== undefined) {
      const row = this.s.q<EnvelopeRow, [string, string, string, number]>(
        'SELECT * FROM hub_superagent_envelopes WHERE owner=? AND workspace=? AND job_id=? AND revoked_at IS NULL AND expires_at>? ORDER BY created_at DESC, rowid DESC LIMIT 1',
      ).get(o, ws, requireId(jobId, 'job_id'), now)
      if (row) return toEnvelope(row)
    }
    const row = this.s.q<EnvelopeRow, [string, string, number]>(
      'SELECT * FROM hub_superagent_envelopes WHERE owner=? AND workspace=? AND job_id IS NULL AND revoked_at IS NULL AND expires_at>? ORDER BY created_at DESC, rowid DESC LIMIT 1',
    ).get(o, ws, now)
    return row ? toEnvelope(row) : undefined
  }

  evaluate(envelope: CapabilityEnvelope, request: CapabilityEvaluationRequest, now?: number): CapabilityEvaluationResult {
    return evaluateCapabilityEnvelope(envelope, request, now ?? this.clock())
  }
}
