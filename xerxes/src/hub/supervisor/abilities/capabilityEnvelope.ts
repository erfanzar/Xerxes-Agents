// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Database } from 'bun:sqlite'
import { randomUUID } from 'node:crypto'
import { isAbsolute } from 'node:path'

import { SUPERVISOR_PRINCIPAL_ID } from '../audit.js'

/** Maximum lifetime for any owner-preapproved capability envelope (7 days). */
export const MAX_ENVELOPE_TTL_MS = 7 * 24 * 60 * 60 * 1000
const DEFAULT_ENVELOPE_TTL_MS = 8 * 60 * 60 * 1000
const MAX_PATH_RULES = 50
const MAX_COMMAND_RULES = 50
const MAX_ACTIVE_ENVELOPES_PER_WORKSPACE = 50

export interface CapabilityEnvelope {
  readonly id: string
  readonly owner: string
  readonly workspace: string
  readonly job_id: string | null
  readonly isolated_worktree: boolean
  readonly allowed_paths: readonly string[]
  readonly allowed_commands: readonly string[]
  readonly allow_network: false
  readonly allow_push: false
  readonly created_at: number
  readonly expires_at: number
  readonly revoked_at: number | null
}

export interface GrantCapabilityEnvelopeInput {
  readonly workspace: string
  readonly job_id?: string
  readonly isolated_worktree?: boolean
  readonly allowed_paths?: readonly string[]
  readonly allowed_commands?: readonly string[]
  /** Must always remain `false`; network access cannot be granted via capability envelopes. */
  readonly allow_network?: false
  /** Must always remain `false`; git push remains Tier-D owner confirmation only. */
  readonly allow_push?: false
  /** Absolute epoch ms expiration (at most 7 days from now). Mutually exclusive with `ttl_ms`. */
  readonly expires_at?: number
  /** Relative duration in ms (at most 7 days). Mutually exclusive with `expires_at`. */
  readonly ttl_ms?: number
}

export interface CapabilityEvaluationRequest {
  readonly kind: 'edit' | 'command'
  readonly target: string
  /** Optional caller attestation of whether execution occurs in an isolated worktree. */
  readonly in_isolated_worktree?: boolean
}

export type CapabilityEvaluationResult =
  | { readonly allowed: true; readonly matched: string; readonly isolated_worktree_required: boolean }
  | { readonly allowed: false; readonly reason: string }

interface EnvelopeRow {
  id: string
  owner: string
  workspace: string
  job_id: string | null
  isolated_worktree: number
  allowed_paths: string
  allowed_commands: string
  allow_network: number
  allow_push: number
  created_at: number
  expires_at: number
  revoked_at: number | null
}

const SHELL_METACHARS_RE = /[;&|$`()<>\\\r\n\0~*?{}!#]/

const FORBIDDEN_PATH_SEGMENT_RE = /^(?:\.git|\.ssh|\.env(?:\..+)?|credentials(?:\..+)?|id_rsa(?:\..+)?|id_ed25519(?:\..+)?)$/i

const BLOCKED_EXECUTABLES: ReadonlySet<string> = new Set([
  'rm',
  'rmdir',
  'unlink',
  'shred',
  'sudo',
  'su',
  'doas',
  'chmod',
  'chown',
  'chgrp',
  'mkfs',
  'dd',
  'fdisk',
  'diskutil',
  'kill',
  'pkill',
  'killall',
  'shutdown',
  'reboot',
  'halt',
  'curl',
  'wget',
  'nc',
  'ncat',
  'netcat',
  'socat',
  'ssh',
  'scp',
  'sftp',
  'rsync',
  'ftp',
  'telnet',
  'eval',
  'exec',
  'sh',
  'bash',
  'zsh',
  'dash',
  'fish',
  'csh',
  'tcsh',
  'ksh',
  'python',
  'python3',
  'node',
  'perl',
  'ruby',
  'php',
  'osascript',
  'launchctl',
  'systemctl',
  'docker',
  'podman',
  'kubectl',
  'terraform',
  'aws',
  'gcloud',
  'az',
  'gh',
])

const BLOCKED_COMMAND_PREFIXES: readonly (readonly string[])[] = [
  ['git', 'push'],
  ['git', 'remote'],
  ['git', 'config'],
  ['git', 'clean'],
  ['git', 'reset'],
  ['git', 'rebase'],
  ['git', 'filter-branch'],
  ['git', 'submodule'],
  ['git', 'credential'],
  ['bun', 'publish'],
  ['bun', 'x'],
  ['bunx', 'publish'],
  ['npm', 'publish'],
  ['pnpm', 'publish'],
  ['yarn', 'publish'],
]

const BLOCKED_COMMAND_FLAGS: ReadonlySet<string> = new Set([
  '-e',
  '--eval',
  '--print',
  '-p',
  '--force',
  '-f',
  '-rf',
  '-fr',
  '--hard',
  '--mirror',
  '--delete',
])

function requireId(value: string, label: string): string {
  const trimmed = value.trim()
  if (trimmed === '' || trimmed.length > 200 || /[\0\r\n]/.test(trimmed)) {
    throw new Error(`${label} must be 1..200 safe characters`)
  }
  return trimmed
}

function assertHumanOwner(owner: string): string {
  const normalized = requireId(owner, 'owner')
  if (normalized === SUPERVISOR_PRINCIPAL_ID || normalized.startsWith('agent:') || normalized.startsWith('supervisor:')) {
    throw new Error('Capability envelopes can only be granted or managed by an authenticated human owner')
  }
  return normalized
}

/** Validates and normalizes a workspace-relative path or path prefix, rejecting escapes and secrets. */
export function normalizeEnvelopePath(rawPath: string): string {
  const trimmed = rawPath.trim()
  if (trimmed === '' || trimmed.length > 512) {
    throw new Error('Envelope path must contain 1..512 characters')
  }
  if (/[\0\r\n\\*?[\]]/.test(trimmed) || isAbsolute(trimmed) || trimmed.startsWith('/') || /^[A-Za-z]:/.test(trimmed)) {
    throw new Error(`Invalid envelope path '${rawPath}': must be a relative POSIX path without globs`)
  }
  let stripped = trimmed
  while (stripped.startsWith('./')) stripped = stripped.slice(2)
  while (stripped.endsWith('/')) stripped = stripped.slice(0, -1)
  if (stripped === '' || stripped === '.') {
    throw new Error(`Invalid envelope path '${rawPath}': explicit relative path prefix is required`)
  }
  const segments = stripped.split('/')
  if (segments.length > 32) throw new Error('Envelope path depth exceeds limit')
  for (const segment of segments) {
    if (segment === '' || segment === '.' || segment === '..') {
      throw new Error(`Envelope path '${rawPath}' must not contain traversal segments`)
    }
    if (FORBIDDEN_PATH_SEGMENT_RE.test(segment)) {
      throw new Error(`Envelope path '${rawPath}' refuses protected segment '${segment}'`)
    }
  }
  return segments.join('/')
}

function tokenizeCommand(rawCommand: string): readonly string[] {
  const trimmed = rawCommand.trim()
  if (trimmed === '' || trimmed.length > 512) {
    throw new Error('Command must contain 1..512 characters')
  }
  if (SHELL_METACHARS_RE.test(trimmed)) {
    throw new Error('Command contains forbidden shell metacharacters')
  }
  if (trimmed.includes('"') || trimmed.includes("'")) {
    throw new Error('Command quotes are not permitted in capability envelopes')
  }
  const tokens = trimmed.split(/\s+/).filter(Boolean)
  if (tokens.length === 0 || tokens.length > 64) {
    throw new Error('Command token count is out of bounds')
  }
  return tokens
}

function assertSafeCommandTokens(tokens: readonly string[]): void {
  const head = tokens[0]!.toLowerCase()
  if (head.includes('/') || head.startsWith('-')) {
    throw new Error(`Command executable '${tokens[0]}' must be a bare allow-listed command name`)
  }
  if (BLOCKED_EXECUTABLES.has(head)) {
    throw new Error(`Command executable '${tokens[0]}' is forbidden in capability envelopes`)
  }
  const lowerTokens = tokens.map(token => token.toLowerCase())
  for (const blocked of BLOCKED_COMMAND_PREFIXES) {
    if (blocked.every((part, index) => lowerTokens[index] === part)) {
      throw new Error(`Command prefix '${blocked.join(' ')}' is forbidden in capability envelopes`)
    }
  }
  if (head === 'git' && lowerTokens.includes('push')) {
    throw new Error('git push is forbidden in capability envelopes and requires Tier-D owner confirmation')
  }
  for (let index = 1; index < lowerTokens.length; index++) {
    const token = lowerTokens[index]!
    if (BLOCKED_COMMAND_FLAGS.has(token)) {
      throw new Error(`Command flag '${tokens[index]}' is forbidden in capability envelopes`)
    }
    if (token === 'publish' && (head === 'bun' || head === 'npm' || head === 'pnpm' || head === 'yarn')) {
      throw new Error('Package publishing is forbidden in capability envelopes')
    }
  }
}

/** Validates and normalizes a strict command prefix for an envelope. */
export function normalizeEnvelopeCommandPrefix(rawPrefix: string): string {
  const tokens = tokenizeCommand(rawPrefix)
  assertSafeCommandTokens(tokens)
  return tokens.join(' ')
}

function parseStringArray(json: string): readonly string[] {
  try {
    const parsed: unknown = JSON.parse(json)
    return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === 'string') : []
  } catch {
    return []
  }
}

function toEnvelope(row: EnvelopeRow): CapabilityEnvelope {
  if (row.allow_network !== 0 || row.allow_push !== 0) {
    throw new Error('Corrupted capability envelope violates immutable security ceiling')
  }
  return {
    id: row.id,
    owner: row.owner,
    workspace: row.workspace,
    job_id: row.job_id,
    isolated_worktree: row.isolated_worktree === 1,
    allowed_paths: parseStringArray(row.allowed_paths),
    allowed_commands: parseStringArray(row.allowed_commands),
    allow_network: false,
    allow_push: false,
    created_at: row.created_at,
    expires_at: row.expires_at,
    revoked_at: row.revoked_at,
  }
}

/**
 * Pure, strict fail-closed evaluator for an owner-preapproved capability envelope.
 * Denies revoked, expired, out-of-scope, metacharacter, traversal, or unisolated requests.
 */
export function evaluateCapabilityEnvelope(
  envelope: CapabilityEnvelope,
  request: CapabilityEvaluationRequest,
  now: number = Date.now(),
): CapabilityEvaluationResult {
  if (!Number.isFinite(now)) return { allowed: false, reason: 'Invalid evaluation timestamp' }
  if (envelope.revoked_at !== null) return { allowed: false, reason: 'Capability envelope has been revoked' }
  if (now >= envelope.expires_at) return { allowed: false, reason: 'Capability envelope has expired' }
  if ((envelope.allow_network as boolean) !== false || (envelope.allow_push as boolean) !== false) {
    return { allowed: false, reason: 'Capability envelope violates immutable network/push ceiling' }
  }
  if (envelope.isolated_worktree && request.in_isolated_worktree === false) {
    return { allowed: false, reason: 'Capability envelope requires an isolated worktree' }
  }

  if (request.kind === 'edit') {
    let normalizedTarget: string
    try {
      normalizedTarget = normalizeEnvelopePath(request.target)
    } catch (error) {
      return { allowed: false, reason: error instanceof Error ? error.message : 'Invalid edit target path' }
    }
    for (const rawPrefix of envelope.allowed_paths) {
      let prefix: string
      try {
        prefix = normalizeEnvelopePath(rawPrefix)
      } catch {
        continue
      }
      if (normalizedTarget === prefix || normalizedTarget.startsWith(`${prefix}/`)) {
        return { allowed: true, matched: prefix, isolated_worktree_required: envelope.isolated_worktree }
      }
    }
    return { allowed: false, reason: `Edit target '${normalizedTarget}' is outside envelope allowed_paths` }
  }

  if (request.kind === 'command') {
    let targetTokens: readonly string[]
    try {
      targetTokens = tokenizeCommand(request.target)
      assertSafeCommandTokens(targetTokens)
    } catch (error) {
      return { allowed: false, reason: error instanceof Error ? error.message : 'Unsafe command target' }
    }
    for (const rawPrefix of envelope.allowed_commands) {
      let prefixTokens: readonly string[]
      try {
        prefixTokens = tokenizeCommand(rawPrefix)
        assertSafeCommandTokens(prefixTokens)
      } catch {
        continue
      }
      if (targetTokens.length < prefixTokens.length) continue
      const matches = prefixTokens.every((token, index) => targetTokens[index] === token)
      if (matches) {
        return { allowed: true, matched: prefixTokens.join(' '), isolated_worktree_required: envelope.isolated_worktree }
      }
    }
    return { allowed: false, reason: 'Command is outside envelope allowed_commands' }
  }

  return { allowed: false, reason: 'Unsupported capability evaluation request kind' }
}

/**
 * Durable SQLite store for owner-preapproved, job-scoped capability envelopes (`hub_superagent_envelopes`).
 * Only authenticated human owner RPCs may call `grant` or `revoke`; models can never mint envelopes.
 */
export class SupervisorCapabilityEnvelopes {
  constructor(
    private readonly db: Database,
    private readonly clock: () => number = Date.now,
  ) {
    db.exec(`CREATE TABLE IF NOT EXISTS hub_superagent_envelopes (
      id TEXT PRIMARY KEY,
      owner TEXT NOT NULL,
      workspace TEXT NOT NULL,
      job_id TEXT,
      isolated_worktree INTEGER NOT NULL DEFAULT 1,
      allowed_paths TEXT NOT NULL,
      allowed_commands TEXT NOT NULL,
      allow_network INTEGER NOT NULL DEFAULT 0,
      allow_push INTEGER NOT NULL DEFAULT 0,
      created_at INTEGER NOT NULL,
      expires_at INTEGER NOT NULL,
      revoked_at INTEGER
    );
    CREATE INDEX IF NOT EXISTS hub_superagent_envelopes_owner_ws
      ON hub_superagent_envelopes(owner, workspace, expires_at);
    CREATE INDEX IF NOT EXISTS hub_superagent_envelopes_job
      ON hub_superagent_envelopes(owner, workspace, job_id);`)
  }

  grant(owner: string, input: GrantCapabilityEnvelopeInput): CapabilityEnvelope {
    const normalizedOwner = assertHumanOwner(owner)
    const workspace = requireId(input.workspace, 'workspace')
    const jobId = input.job_id === undefined ? null : requireId(input.job_id, 'job_id')

    if ((input.allow_network as unknown) === true) {
      throw new Error('Capability envelopes cannot enable network access (allow_network must be false)')
    }
    if ((input.allow_push as unknown) === true) {
      throw new Error('Capability envelopes cannot enable git push (allow_push must be false; push remains Tier D)')
    }

    const now = this.clock()
    if (input.expires_at !== undefined && input.ttl_ms !== undefined) {
      throw new Error('Specify either expires_at or ttl_ms, not both')
    }
    let expiresAt: number
    if (input.expires_at !== undefined) {
      if (!Number.isSafeInteger(input.expires_at)) throw new Error('expires_at must be an integer epoch timestamp')
      expiresAt = input.expires_at
    } else if (input.ttl_ms !== undefined) {
      if (!Number.isSafeInteger(input.ttl_ms) || input.ttl_ms <= 0) throw new Error('ttl_ms must be a positive integer')
      expiresAt = now + input.ttl_ms
    } else {
      expiresAt = now + DEFAULT_ENVELOPE_TTL_MS
    }
    if (expiresAt <= now) {
      throw new Error('Envelope expires_at must be in the future')
    }
    if (expiresAt - now > MAX_ENVELOPE_TTL_MS) {
      throw new Error('Envelope duration exceeds maximum lifetime of 7 days')
    }

    const rawPaths = input.allowed_paths ?? []
    const rawCommands = input.allowed_commands ?? []
    if (rawPaths.length > MAX_PATH_RULES) throw new Error(`allowed_paths accepts at most ${MAX_PATH_RULES} entries`)
    if (rawCommands.length > MAX_COMMAND_RULES) throw new Error(`allowed_commands accepts at most ${MAX_COMMAND_RULES} entries`)

    const allowedPaths = [...new Set(rawPaths.map(normalizeEnvelopePath))]
    const allowedCommands = [...new Set(rawCommands.map(normalizeEnvelopeCommandPrefix))]
    if (allowedPaths.length === 0 && allowedCommands.length === 0) {
      throw new Error('Capability envelope must grant at least one allowed_paths or allowed_commands rule')
    }

    const activeCount =
      this.db
        .query<{ n: number }, [string, string, number]>(
          'SELECT COUNT(*) AS n FROM hub_superagent_envelopes WHERE owner = ? AND workspace = ? AND revoked_at IS NULL AND expires_at > ?',
        )
        .get(normalizedOwner, workspace, now)?.n ?? 0
    if (activeCount >= MAX_ACTIVE_ENVELOPES_PER_WORKSPACE) {
      throw new Error(`Active envelope limit (${MAX_ACTIVE_ENVELOPES_PER_WORKSPACE}) reached for workspace '${workspace}'`)
    }

    const isolatedWorktree = input.isolated_worktree ?? true
    const id = `env-${randomUUID()}`
    this.db
      .query(
        `INSERT INTO hub_superagent_envelopes
          (id, owner, workspace, job_id, isolated_worktree, allowed_paths, allowed_commands, allow_network, allow_push, created_at, expires_at, revoked_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, NULL)`,
      )
      .run(
        id,
        normalizedOwner,
        workspace,
        jobId,
        isolatedWorktree ? 1 : 0,
        JSON.stringify(allowedPaths),
        JSON.stringify(allowedCommands),
        now,
        expiresAt,
      )

    return {
      id,
      owner: normalizedOwner,
      workspace,
      job_id: jobId,
      isolated_worktree: isolatedWorktree,
      allowed_paths: allowedPaths,
      allowed_commands: allowedCommands,
      allow_network: false,
      allow_push: false,
      created_at: now,
      expires_at: expiresAt,
      revoked_at: null,
    }
  }

  revoke(owner: string, id: string): boolean {
    const normalizedOwner = assertHumanOwner(owner)
    const normalizedId = requireId(id, 'id')
    const now = this.clock()
    return (
      this.db
        .query(
          'UPDATE hub_superagent_envelopes SET revoked_at = ? WHERE owner = ? AND id = ? AND revoked_at IS NULL',
        )
        .run(now, normalizedOwner, normalizedId).changes === 1
    )
  }

  list(owner: string, workspace?: string): readonly CapabilityEnvelope[] {
    const normalizedOwner = assertHumanOwner(owner)
    if (workspace !== undefined) {
      const normalizedWorkspace = requireId(workspace, 'workspace')
      const rows = this.db
        .query<EnvelopeRow, [string, string]>(
          'SELECT * FROM hub_superagent_envelopes WHERE owner = ? AND workspace = ? ORDER BY created_at DESC, rowid DESC',
        )
        .all(normalizedOwner, normalizedWorkspace)
      return rows.map(toEnvelope)
    }
    const rows = this.db
      .query<EnvelopeRow, [string]>(
        'SELECT * FROM hub_superagent_envelopes WHERE owner = ? ORDER BY created_at DESC, rowid DESC',
      )
      .all(normalizedOwner)
    return rows.map(toEnvelope)
  }

  /**
   * Returns the highest-precedence active (non-revoked, non-expired) envelope for `(owner, workspace, jobId)`.
   * Prefers an envelope explicitly scoped to `jobId`, falling back to a workspace-wide (`job_id IS NULL`) envelope.
   */
  getActiveForJob(owner: string, workspace: string, jobId?: string): CapabilityEnvelope | undefined {
    const normalizedOwner = assertHumanOwner(owner)
    const normalizedWorkspace = requireId(workspace, 'workspace')
    const now = this.clock()

    if (jobId !== undefined) {
      const normalizedJobId = requireId(jobId, 'job_id')
      const jobRow = this.db
        .query<EnvelopeRow, [string, string, string, number]>(
          `SELECT * FROM hub_superagent_envelopes
           WHERE owner = ? AND workspace = ? AND job_id = ? AND revoked_at IS NULL AND expires_at > ?
           ORDER BY created_at DESC, rowid DESC LIMIT 1`,
        )
        .get(normalizedOwner, normalizedWorkspace, normalizedJobId, now)
      if (jobRow !== null) return toEnvelope(jobRow)
    }

    const wsRow = this.db
      .query<EnvelopeRow, [string, string, number]>(
        `SELECT * FROM hub_superagent_envelopes
         WHERE owner = ? AND workspace = ? AND job_id IS NULL AND revoked_at IS NULL AND expires_at > ?
         ORDER BY created_at DESC, rowid DESC LIMIT 1`,
      )
      .get(normalizedOwner, normalizedWorkspace, now)
    return wsRow === null ? undefined : toEnvelope(wsRow)
  }

  evaluate(
    envelope: CapabilityEnvelope,
    request: CapabilityEvaluationRequest,
    now?: number,
  ): CapabilityEvaluationResult {
    return evaluateCapabilityEnvelope(envelope, request, now ?? this.clock())
  }
}
