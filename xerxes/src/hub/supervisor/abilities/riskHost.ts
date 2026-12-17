// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstatSync, realpathSync } from 'node:fs'
import { lstat, realpath, rmdir, unlink } from 'node:fs/promises'
import { dirname, isAbsolute, join } from 'node:path'

import type { ActionRecord, RiskActionHost } from '../actions.js'
import { isSupervisorThreadId, type UserPrincipal } from '../threads.js'
import { boundedAbort, formatFileRevision, isStrictlyInsideRoot, isWithinRoot, readBoundedStream, resolveCanonicalDir } from './storeUtils.js'

export const RISK_OPERATIONS = [
  'git.push', 'publish', 'delete', 'cloud.spend', 'credentials.change', 'service.control', 'permission.change', 'goal.complete', 'external.write',
  'app.update', 'computer.use',
] as const
export type RiskOperation = (typeof RISK_OPERATIONS)[number]
/** Operations that only a live private owner message may propose; each binds a typed target namespace. */
export const LIVE_OWNER_RISK_OPERATIONS: ReadonlySet<string> = new Set(['app.update', 'computer.use'])
/**
 * The only operation that may ever run without a fresh per-action owner Confirm, and only while the owner has turned
 * on Autonomous computer control in Desktop. Every other risky operation always waits for Confirm.
 */
export const OWNER_AUTONOMY_RISK_OPERATIONS: ReadonlySet<string> = new Set(['computer.use'])
export const APP_UPDATE_RISK_TARGET = 'xerxes-app'
export const COMPUTER_USE_TARGET_PREFIX = 'computer:'
const typedTargetOp = (target: string): RiskOperation | undefined =>
  target === APP_UPDATE_RISK_TARGET ? 'app.update' : target.startsWith(COMPUTER_USE_TARGET_PREFIX) ? 'computer.use' : undefined

/** Thrown before any side effect: the card settles as rejected ("nothing ran"), never as an unknown outcome. */
export class RiskActionRefused extends Error {
  constructor(message: string) { super(message); this.name = 'RiskActionRefused' }
}

/** A typed host for one operation that owns its live revision (refreshed asynchronously before proposal and confirmation). */
export interface TypedRiskTarget {
  /** Refresh the cached revision for `target`; throw RiskActionRefused to refuse a proposal. */
  prepare(target: string, args: Readonly<Record<string, unknown>>, signal?: AbortSignal): Promise<void>
  revision(target: string): string | undefined
  /** Owner-controlled switch read live: true lets a live private owner step run without a per-action Confirm. */
  autonomous?(): boolean
  execute: RiskOperationCallback
}
export const SERVICE_CONTROL_ACTIONS = ['workspace.reconnect', 'daemon.reload', 'hub.status'] as const
export type ServiceControlAction = (typeof SERVICE_CONTROL_ACTIONS)[number]

export interface GitPushTarget { readonly remote: string; readonly branch: string }
export interface GitPushRequest {
  readonly workspaceId: string; readonly workspaceRoot: string; readonly remote: string; readonly branch: string
  readonly details: string; readonly action: ActionRecord; readonly owner: UserPrincipal
}
export interface DeletePathRequest {
  readonly workspaceId: string; readonly workspaceRoot: string; readonly target: string
  readonly details: string; readonly action: ActionRecord; readonly owner: UserPrincipal
}
export interface RiskHandlerContext {
  readonly workspaceId: string; readonly target: string; readonly details: string
  readonly expectedRevision: string; readonly action: ActionRecord; readonly owner: UserPrincipal; readonly signal?: AbortSignal
}
export type RiskOperationCallback = (context: RiskHandlerContext) => Promise<Readonly<Record<string, unknown>>>
export interface ServiceControlCallbacks { readonly workspaceReconnect?: RiskOperationCallback; readonly daemonReload?: RiskOperationCallback; readonly hubStatus?: RiskOperationCallback }
export interface ProductionRiskHostOptions {
  readonly resolveWorkspaceRoot: (workspaceId: string) => string | undefined
  readonly revision?: (workspaceId: string, target: string) => string | undefined
  readonly gitPush?: (request: GitPushRequest, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly deletePath?: (request: DeletePathRequest, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly serviceControl?: ServiceControlCallbacks
  readonly completeGoal?: (workspaceId: string, sessionId: string, details: string, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly externalWrite?: RiskOperationCallback; readonly publish?: RiskOperationCallback; readonly cloudSpend?: RiskOperationCallback
  readonly credentialsChange?: RiskOperationCallback; readonly permissionChange?: RiskOperationCallback; readonly gitPushTimeoutMs?: number
  readonly appUpdate?: TypedRiskTarget; readonly computerUse?: TypedRiskTarget
}

const REMOTE_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/, BRANCH_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/
const FORBIDDEN_GIT_RE = /[\s\0\r\n;|&$`()<>\\"'*?[\]~^:!]/, FORBIDDEN_DEL: ReadonlySet<string> = new Set(['.git', '.ssh'])
const SCRUBBED_ENV = ['PATH', 'HOME', 'USER', 'LOGNAME', 'TMPDIR', 'SSH_AUTH_SOCK', 'LANG', 'LC_ALL'] as const

const isSvcAction = (v: string): v is ServiceControlAction => (SERVICE_CONTROL_ACTIONS as readonly string[]).includes(v)
function reqArg(action: ActionRecord, key: string, max: number): string {
  const v = action.args[key]
  if (typeof v !== 'string') throw new Error(`Risk action argument '${key}' must be a string`)
  const t = v.trim(); if (!t || t.length > max) throw new Error(`Risk action argument '${key}' must contain 1..${max} characters`); return t
}

/** Validates a `git.push` target strictly as `<remote>/<branch>`. */
export function parseGitPushTarget(target: string): GitPushTarget {
  const t = target.trim()
  if (!t || t.length > 200) throw new Error('git.push target must be 1..200 characters')
  if (t.startsWith('-') || t.includes('://') || t.includes('..') || t.includes('@{') || t.includes('//')) throw new Error('git.push target must be a safe <remote>/<branch> ref without flags, URLs, or traversal')
  if (FORBIDDEN_GIT_RE.test(t)) throw new Error('git.push target contains forbidden whitespace or shell metacharacters')
  const slash = t.indexOf('/')
  if (slash <= 0 || slash === t.length - 1) throw new Error('git.push target must have the exact form <remote>/<branch>')
  const remote = t.slice(0, slash), branch = t.slice(slash + 1)
  if (!REMOTE_RE.test(remote) || remote.includes('..')) throw new Error(`Invalid git.push remote '${remote}'`)
  if (branch.length > 128 || branch.startsWith('/') || branch.endsWith('/') || branch.startsWith('.') || branch.endsWith('.')) throw new Error(`Invalid git.push branch '${branch}'`)
  const segs = branch.split('/')
  if (segs.length > 8) throw new Error('git.push branch depth exceeds limit')
  for (const s of segs) if (!BRANCH_RE.test(s) || s.endsWith('.lock') || s.includes('..')) throw new Error(`Invalid git.push branch segment '${s}'`)
  return { remote, branch }
}

/** Validates a `delete` target as a strictly workspace-relative path. */
export function validateRelativeDeleteTarget(target: string): readonly string[] {
  const t = target.trim()
  if (!t || t.length > 200) throw new Error('delete target must be 1..200 characters')
  if (/[\0\r\n\\]/.test(t) || isAbsolute(t) || t.startsWith('/') || /^[A-Za-z]:/.test(t)) throw new Error('delete target must be a workspace-relative POSIX path')
  if (t.endsWith('/')) throw new Error('delete target must not end with a trailing slash')
  const segs = t.split('/')
  if (!segs.length || segs.length > 32) throw new Error('delete target path depth is invalid')
  for (const s of segs) {
    if (!s || s === '.' || s === '..') throw new Error('delete target must not contain empty, current, or parent traversal segments')
    if (FORBIDDEN_DEL.has(s.toLowerCase())) throw new Error(`delete target refuses protected path segment '${s}'`)
  }
  return segs
}

/** Safe default `git.push` executor: disables hooks, scrubs `GIT_*` env, enforces timeout. */
export async function executeSafeGitPush(request: Pick<GitPushRequest, 'workspaceRoot' | 'remote' | 'branch'>, timeoutMs = 30_000, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>> {
  signal?.throwIfAborted()
  const canonicalRoot = await realpath(request.workspaceRoot), bounded = boundedAbort(signal, Math.max(1000, Math.min(timeoutMs, 120_000)))
  const env: Record<string, string> = {}
  for (const k of SCRUBBED_ENV) { const v = process.env[k]; if (typeof v === 'string' && v.length > 0) env[k] = v }
  env.PATH ??= '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin'; env.GIT_TERMINAL_PROMPT = '0'; env.LC_ALL = 'C'
  const child = Bun.spawn(['git', '-c', 'core.hooksPath=/dev/null', 'push', request.remote, `HEAD:refs/heads/${request.branch}`], { cwd: canonicalRoot, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', env })
  const kill = () => { try { child.kill('SIGKILL') } catch { /* ignore */ } }
  bounded.addEventListener('abort', kill, { once: true })
  if (bounded.aborted) kill()
  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      readBoundedStream(child.stdout, 8192, { redact: true, trim: true }), readBoundedStream(child.stderr, 8192, { redact: true, trim: true }), child.exited,
    ])
    bounded.throwIfAborted()
    if (exitCode !== 0) throw new Error(`git.push failed (${exitCode}): ${(stderr.text || stdout.text || `exit code ${exitCode}`).slice(0, 400)}`)
    return {
      operation: 'git.push', remote: request.remote, branch: request.branch, refspec: `HEAD:refs/heads/${request.branch}`, applied: true,
      ...(stdout.text ? { stdout: stdout.text } : {}), ...(stderr.text ? { stderr: stderr.text } : {}),
    }
  } finally { bounded.removeEventListener('abort', kill); if (child.exitCode === null) kill() }
}

/** Safe default `delete` executor: verifies every segment via `lstat`, removes only one regular file or empty dir. */
export async function executeSafeWorkspaceDelete(workspaceRoot: string, relativeTarget: string, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>> {
  signal?.throwIfAborted()
  const segs = validateRelativeDeleteTarget(relativeTarget), canonicalRoot = await realpath(workspaceRoot)
  let current = canonicalRoot
  for (let i = 0; i < segs.length; i++) {
    signal?.throwIfAborted(); current = join(current, segs[i]!)
    const info = await lstat(current)
    if (info.isSymbolicLink()) throw new Error(`delete refused symlink component '${segs.slice(0, i + 1).join('/')}'`)
    if (i < segs.length - 1 && !info.isDirectory()) throw new Error(`delete parent component '${segs.slice(0, i + 1).join('/')}' is not a directory`)
  }
  const parentReal = await realpath(dirname(current))
  if (!isWithinRoot(canonicalRoot, parentReal)) throw new Error('delete target escaped workspace root')
  const finalCheck = join(parentReal, segs[segs.length - 1]!)
  if (!isStrictlyInsideRoot(canonicalRoot, finalCheck)) throw new Error('delete target is not contained within workspace root')
  const stat = await lstat(finalCheck)
  if (stat.isSymbolicLink()) throw new Error('delete refused symbolic link target')
  if (stat.isFile()) { await unlink(finalCheck); return { operation: 'delete', target: segs.join('/'), kind: 'file', applied: true } }
  if (stat.isDirectory()) { await rmdir(finalCheck); return { operation: 'delete', target: segs.join('/'), kind: 'empty_directory', applied: true } }
  throw new Error('delete only supports regular files and empty directories')
}

function defaultRevision(resolveRoot: (id: string) => string | undefined, workspaceId: string, target: string): string | undefined {
  const t = target.trim()
  if (!t || t.length > 200) return undefined
  if (isSvcAction(t)) return `service:${t}`
  const rawRoot = resolveRoot(workspaceId)
  if (!rawRoot || !isAbsolute(rawRoot)) return undefined
  try {
    const segs = validateRelativeDeleteTarget(t), root = realpathSync(rawRoot)
    let cur = root
    for (const seg of segs) { cur = join(cur, seg); if (lstatSync(cur).isSymbolicLink()) return undefined }
    if (!isWithinRoot(root, realpathSync(dirname(cur)))) return undefined
    return formatFileRevision(lstatSync(cur))
  } catch { return undefined }
}

/** Production Tier-D typed risk action executor. Never falls back to an arbitrary shell. */
export function createProductionRiskHost(options: ProductionRiskHostOptions): Omit<RiskActionHost, 'isOwner'> {
  const resolveWs = (id: string) => {
    const raw = options.resolveWorkspaceRoot(id)
    if (raw === undefined) throw new Error(`Workspace root is unavailable for '${id}'`)
    return resolveCanonicalDir(raw, `Workspace root is unavailable for '${id}'`, `Workspace root for '${id}' is not a directory`)
  }
  const optionalOps: Readonly<Record<string, RiskOperationCallback | undefined>> = {
    'external.write': options.externalWrite, publish: options.publish, 'cloud.spend': options.cloudSpend,
    'credentials.change': options.credentialsChange, 'permission.change': options.permissionChange,
  }
  const typed = (op: RiskOperation | undefined): TypedRiskTarget | undefined => op === 'app.update' ? options.appUpdate : op === 'computer.use' ? options.computerUse : undefined
  // Only computer.use with its own typed target, and only while the owner's switch is on right now.
  const ownerAutonomous = (op: string, target: string): boolean => {
    const owner = typedTargetOp(target.trim())
    return owner !== undefined && owner === op && OWNER_AUTONOMY_RISK_OPERATIONS.has(owner) && typed(owner)?.autonomous?.() === true
  }
  return {
    autonomous: (_wsId, op, target) => ownerAutonomous(op, target),
    revision: (wsId, target) => {
      const op = typedTargetOp(target.trim())
      if (op !== undefined) return typed(op)?.revision(target.trim())
      return options.revision ? options.revision(wsId, target) : defaultRevision(options.resolveWorkspaceRoot, wsId, target)
    },
    async prepare(_wsId, target, args, signal) {
      const op = typeof args.operation === 'string' ? args.operation : '', t = target.trim(), owner = typedTargetOp(t)
      // Typed targets belong to exactly one operation; typed operations accept only their own target.
      if (owner !== undefined && owner !== op) throw new RiskActionRefused(`Target ${t} can only be used with ${owner}`)
      if (LIVE_OWNER_RISK_OPERATIONS.has(op) && owner !== op) throw new RiskActionRefused(`${op} needs a ${op === 'app.update' ? APP_UPDATE_RISK_TARGET : `${COMPUTER_USE_TARGET_PREFIX}<App name>`} target`)
      const host = typed(owner)
      if (owner !== undefined && host === undefined) throw new RiskActionRefused(`${owner} is not available on this host`)
      await host?.prepare(t, args, signal)
    },
    async execute(action: ActionRecord, owner: UserPrincipal, signal?: AbortSignal): Promise<Readonly<Record<string, unknown>>> {
      signal?.throwIfAborted()
      if (action.tool !== 'risk.execute') throw new Error(`Risk host only handles 'risk.execute', received '${action.tool}'`)
      const autoOp = typeof action.args.operation === 'string' ? action.args.operation : '', autoTarget = typeof action.args.target === 'string' ? action.args.target : ''
      if (action.auto && !ownerAutonomous(autoOp, autoTarget)) throw new Error('Risky actions cannot execute via Autopilot; fresh owner confirmation is required')
      if (typeof action.args.workspace_id === 'string' && action.args.workspace_id !== action.workspaceId) throw new Error('Risk action workspace_id mismatch')
      const op = reqArg(action, 'operation', 64)
      if (!(RISK_OPERATIONS as readonly string[]).includes(op)) throw new Error(`Unsupported risk operation '${op}'`)
      const target = reqArg(action, 'target', 200), expectedRevision = reqArg(action, 'expected_revision', 200), details = reqArg(action, 'details', 500)
      const ctx: RiskHandlerContext = { workspaceId: action.workspaceId, target, details, expectedRevision, action, owner, ...(signal ? { signal } : {}) }
      const targetOp = typedTargetOp(target)
      if (targetOp !== undefined || LIVE_OWNER_RISK_OPERATIONS.has(op)) {
        if (targetOp !== op) throw new RiskActionRefused(`Target ${target} does not match ${op}`)
        const host = typed(targetOp)
        if (host === undefined) throw new RiskActionRefused(`${op} is not available on this host`)
        return await host.execute(ctx)
      }
      if (op === 'git.push') {
        const parsed = parseGitPushTarget(target), req: GitPushRequest = { workspaceId: action.workspaceId, workspaceRoot: await resolveWs(action.workspaceId), remote: parsed.remote, branch: parsed.branch, details, action, owner }
        return options.gitPush ? await options.gitPush(req, signal) : await executeSafeGitPush(req, options.gitPushTimeoutMs ?? 30_000, signal)
      }
      if (op === 'delete') {
        validateRelativeDeleteTarget(target); const workspaceRoot = await resolveWs(action.workspaceId)
        return options.deletePath ? await options.deletePath({ workspaceId: action.workspaceId, workspaceRoot, target, details, action, owner }, signal) : await executeSafeWorkspaceDelete(workspaceRoot, target, signal)
      }
      if (op === 'service.control') {
        if (!isSvcAction(target)) throw new Error(`Unsupported service.control target '${target}'; allowed actions: ${SERVICE_CONTROL_ACTIONS.join(', ')}`)
        const cb = target === 'workspace.reconnect' ? options.serviceControl?.workspaceReconnect : target === 'daemon.reload' ? options.serviceControl?.daemonReload : options.serviceControl?.hubStatus
        if (!cb) throw new Error(`service.control action '${target}' is not bound on this Hub host`)
        return await cb(ctx)
      }
      if (op === 'goal.complete') {
        const sid = (action.sessionId ?? target).trim()
        if (!sid || /[\0\r\n]/.test(sid) || isSupervisorThreadId(sid)) throw new Error('goal.complete requires a valid non-supervisor target session ID')
        if (!options.completeGoal) throw new Error('goal.complete handler is not configured on this Hub host')
        return await options.completeGoal(action.workspaceId, sid, details, signal)
      }
      const cb = optionalOps[op]
      if (!cb) throw new Error(`Risk operation '${op}' is not configured on this host; supply an explicit typed handler to enable it.`)
      return await cb(ctx)
    },
  }
}
