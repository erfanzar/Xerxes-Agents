// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstatSync, realpathSync } from 'node:fs'
import { lstat, realpath, rmdir, unlink } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, sep } from 'node:path'

import { redactString } from '../../../security/redact.js'
import type { ActionRecord, RiskActionHost } from '../actions.js'
import { isSupervisorThreadId, type UserPrincipal } from '../threads.js'

export const RISK_OPERATIONS = [
  'git.push',
  'publish',
  'delete',
  'cloud.spend',
  'credentials.change',
  'service.control',
  'permission.change',
  'goal.complete',
  'external.write',
] as const

export type RiskOperation = (typeof RISK_OPERATIONS)[number]

export const SERVICE_CONTROL_ACTIONS = ['workspace.reconnect', 'daemon.reload', 'hub.status'] as const
export type ServiceControlAction = (typeof SERVICE_CONTROL_ACTIONS)[number]

export interface GitPushTarget {
  readonly remote: string
  readonly branch: string
}

export interface GitPushRequest {
  readonly workspaceId: string
  readonly workspaceRoot: string
  readonly remote: string
  readonly branch: string
  readonly details: string
  readonly action: ActionRecord
  readonly owner: UserPrincipal
}

export interface DeletePathRequest {
  readonly workspaceId: string
  readonly workspaceRoot: string
  readonly target: string
  readonly details: string
  readonly action: ActionRecord
  readonly owner: UserPrincipal
}

export interface RiskHandlerContext {
  readonly workspaceId: string
  readonly target: string
  readonly details: string
  readonly expectedRevision: string
  readonly action: ActionRecord
  readonly owner: UserPrincipal
  readonly signal?: AbortSignal
}

export type RiskOperationCallback = (context: RiskHandlerContext) => Promise<Readonly<Record<string, unknown>>>

export interface ServiceControlCallbacks {
  readonly workspaceReconnect?: RiskOperationCallback
  readonly daemonReload?: RiskOperationCallback
  readonly hubStatus?: RiskOperationCallback
}

export interface ProductionRiskHostOptions {
  /** Resolves a registered workspace ID to its canonical absolute directory on disk. */
  readonly resolveWorkspaceRoot: (workspaceId: string) => string | undefined
  /** Synchronous revision provider used at proposal and confirmation time. */
  readonly revision?: (workspaceId: string, target: string) => string | undefined
  /** Optional injectable git.push executor; defaults to safe scrubbed `git push`. */
  readonly gitPush?: (request: GitPushRequest, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  /** Optional injectable delete executor; defaults to symlink-safe workspace file/empty-dir removal. */
  readonly deletePath?: (request: DeletePathRequest, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  /** Typed Hub control callbacks for allow-listed `service.control` operations. */
  readonly serviceControl?: ServiceControlCallbacks
  /** Explicit owner-confirmed goal completion callback. */
  readonly completeGoal?: (
    workspaceId: string,
    sessionId: string,
    details: string,
    signal?: AbortSignal,
  ) => Promise<Readonly<Record<string, unknown>>>
  /** Explicitly configured outbound write / channel port for `external.write`. */
  readonly externalWrite?: RiskOperationCallback
  /** Explicitly configured typed callbacks for optional high-risk operations. */
  readonly publish?: RiskOperationCallback
  readonly cloudSpend?: RiskOperationCallback
  readonly credentialsChange?: RiskOperationCallback
  readonly permissionChange?: RiskOperationCallback
  /** Timeout in milliseconds for default `git.push` execution. Default 30_000 ms. */
  readonly gitPushTimeoutMs?: number
}

const REMOTE_SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/
const BRANCH_SEGMENT_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/
const FORBIDDEN_GIT_CHARS_RE = /[\s\0\r\n;|&$`()<>\\"'*?[\]~^:!]/
const FORBIDDEN_DELETE_SEGMENTS: ReadonlySet<string> = new Set(['.git', '.ssh'])
const MAX_OUTPUT_BYTES = 8 * 1024
const DEFAULT_GIT_PUSH_TIMEOUT_MS = 30_000

const SCRUBBED_ENV_ALLOWLIST = ['PATH', 'HOME', 'USER', 'LOGNAME', 'TMPDIR', 'SSH_AUTH_SOCK', 'LANG', 'LC_ALL'] as const

function isRiskOperation(value: string): value is RiskOperation {
  return (RISK_OPERATIONS as readonly string[]).includes(value)
}

function isServiceControlAction(value: string): value is ServiceControlAction {
  return (SERVICE_CONTROL_ACTIONS as readonly string[]).includes(value)
}

function requiredStringArg(action: ActionRecord, key: string, maxLength: number): string {
  const value = action.args[key]
  if (typeof value !== 'string') throw new Error(`Risk action argument '${key}' must be a string`)
  const trimmed = value.trim()
  if (trimmed === '' || trimmed.length > maxLength) {
    throw new Error(`Risk action argument '${key}' must contain 1..${maxLength} characters`)
  }
  return trimmed
}

/**
 * Validates a `git.push` target strictly as `<remote>/<branch>`.
 * Rejects flags (`--force`, `--mirror`, leading `-`), URLs, traversal (`..`), and shell/git metacharacters.
 */
export function parseGitPushTarget(target: string): GitPushTarget {
  const trimmed = target.trim()
  if (trimmed === '' || trimmed.length > 200) throw new Error('git.push target must be 1..200 characters')
  if (trimmed.startsWith('-') || trimmed.includes('://') || trimmed.includes('..') || trimmed.includes('@{') || trimmed.includes('//')) {
    throw new Error('git.push target must be a safe <remote>/<branch> ref without flags, URLs, or traversal')
  }
  if (FORBIDDEN_GIT_CHARS_RE.test(trimmed)) {
    throw new Error('git.push target contains forbidden whitespace or shell metacharacters')
  }
  const slashIndex = trimmed.indexOf('/')
  if (slashIndex <= 0 || slashIndex === trimmed.length - 1) {
    throw new Error('git.push target must have the exact form <remote>/<branch>')
  }
  const remote = trimmed.slice(0, slashIndex)
  const branch = trimmed.slice(slashIndex + 1)
  if (!REMOTE_SEGMENT_RE.test(remote) || remote.includes('..')) {
    throw new Error(`Invalid git.push remote '${remote}'`)
  }
  if (branch.length > 128 || branch.startsWith('/') || branch.endsWith('/') || branch.startsWith('.') || branch.endsWith('.')) {
    throw new Error(`Invalid git.push branch '${branch}'`)
  }
  const segments = branch.split('/')
  if (segments.length > 8) throw new Error('git.push branch depth exceeds limit')
  for (const segment of segments) {
    if (!BRANCH_SEGMENT_RE.test(segment) || segment.endsWith('.lock') || segment.includes('..')) {
      throw new Error(`Invalid git.push branch segment '${segment}'`)
    }
  }
  return { remote, branch }
}

/**
 * Validates a `delete` target as a strictly workspace-relative path.
 * Rejects absolute paths, `..`, backslashes, control characters, and `.git`/`.ssh`.
 */
export function validateRelativeDeleteTarget(target: string): readonly string[] {
  const trimmed = target.trim()
  if (trimmed === '' || trimmed.length > 200) throw new Error('delete target must be 1..200 characters')
  if (/[\0\r\n\\]/.test(trimmed) || isAbsolute(trimmed) || trimmed.startsWith('/') || /^[A-Za-z]:/.test(trimmed)) {
    throw new Error('delete target must be a workspace-relative POSIX path')
  }
  if (trimmed.endsWith('/')) throw new Error('delete target must not end with a trailing slash')
  const segments = trimmed.split('/')
  if (segments.length === 0 || segments.length > 32) throw new Error('delete target path depth is invalid')
  for (const segment of segments) {
    if (segment === '' || segment === '.' || segment === '..') {
      throw new Error('delete target must not contain empty, current, or parent traversal segments')
    }
    if (FORBIDDEN_DELETE_SEGMENTS.has(segment.toLowerCase())) {
      throw new Error(`delete target refuses protected path segment '${segment}'`)
    }
  }
  return segments
}

function buildScrubbedGitEnv(): Record<string, string> {
  const env: Record<string, string> = {}
  for (const key of SCRUBBED_ENV_ALLOWLIST) {
    const value = process.env[key]
    if (typeof value === 'string' && value.length > 0) env[key] = value
  }
  if (env.PATH === undefined) env.PATH = '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin'
  env.GIT_TERMINAL_PROMPT = '0'
  env.LC_ALL = 'C'
  return env
}

async function readBoundedStream(stream: ReadableStream<Uint8Array>, maxBytes: number): Promise<{ readonly text: string; readonly truncated: boolean }> {
  const chunks: Uint8Array[] = []
  let used = 0
  let truncated = false
  const reader = stream.getReader()
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      const remaining = Math.max(0, maxBytes - used)
      if (remaining > 0) {
        const slice = value.subarray(0, remaining)
        chunks.push(slice)
        used += slice.byteLength
      }
      if (value.byteLength > remaining) {
        truncated = true
      }
    }
  } finally {
    reader.releaseLock()
  }
  return { text: redactString(Buffer.concat(chunks).toString('utf8')).trim(), truncated }
}

function isContainedInRoot(canonicalRoot: string, candidatePath: string): boolean {
  const rel = relative(canonicalRoot, candidatePath)
  return rel !== '' && rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel)
}

async function resolveCanonicalWorkspaceRoot(resolveRoot: (workspaceId: string) => string | undefined, workspaceId: string): Promise<string> {
  const raw = resolveRoot(workspaceId)
  if (raw === undefined || raw.trim() === '' || !isAbsolute(raw) || /[\0\r\n]/.test(raw)) {
    throw new Error(`Workspace root is unavailable for '${workspaceId}'`)
  }
  const canonical = await realpath(raw)
  const info = await lstat(canonical)
  if (!info.isDirectory()) throw new Error(`Workspace root for '${workspaceId}' is not a directory`)
  return canonical
}

/** Safe default `git.push` executor: disables hooks, scrubs `GIT_*` env, enforces 30s timeout. */
export async function executeSafeGitPush(
  request: Pick<GitPushRequest, 'workspaceRoot' | 'remote' | 'branch'>,
  timeoutMs = DEFAULT_GIT_PUSH_TIMEOUT_MS,
  signal?: AbortSignal,
): Promise<Readonly<Record<string, unknown>>> {
  signal?.throwIfAborted()
  const canonicalRoot = await realpath(request.workspaceRoot)
  const deadline = AbortSignal.timeout(Math.max(1000, Math.min(timeoutMs, 120_000)))
  const bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
  const child = Bun.spawn(
    ['git', '-c', 'core.hooksPath=/dev/null', 'push', request.remote, `HEAD:refs/heads/${request.branch}`],
    {
      cwd: canonicalRoot,
      stdin: 'ignore',
      stdout: 'pipe',
      stderr: 'pipe',
      env: buildScrubbedGitEnv(),
    },
  )
  const killChild = () => {
    try { child.kill('SIGKILL') } catch { /* process may already have exited */ }
  }
  bounded.addEventListener('abort', killChild, { once: true })
  if (bounded.aborted) killChild()
  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      readBoundedStream(child.stdout, MAX_OUTPUT_BYTES),
      readBoundedStream(child.stderr, MAX_OUTPUT_BYTES),
      child.exited,
    ])
    bounded.throwIfAborted()
    if (exitCode !== 0) {
      const detail = stderr.text || stdout.text || `exit code ${exitCode}`
      throw new Error(`git.push failed (${exitCode}): ${detail.slice(0, 400)}`)
    }
    return {
      operation: 'git.push',
      remote: request.remote,
      branch: request.branch,
      refspec: `HEAD:refs/heads/${request.branch}`,
      applied: true,
      ...(stdout.text === '' ? {} : { stdout: stdout.text }),
      ...(stderr.text === '' ? {} : { stderr: stderr.text }),
    }
  } finally {
    bounded.removeEventListener('abort', killChild)
    if (child.exitCode === null) killChild()
  }
}

/**
 * Safe default `delete` executor: verifies every path segment via `lstat`, rejects symlinks and
 * workspace escapes, and removes only a single regular file or an empty directory.
 */
export async function executeSafeWorkspaceDelete(
  workspaceRoot: string,
  relativeTarget: string,
  signal?: AbortSignal,
): Promise<Readonly<Record<string, unknown>>> {
  signal?.throwIfAborted()
  const segments = validateRelativeDeleteTarget(relativeTarget)
  const canonicalRoot = await realpath(workspaceRoot)

  // Walk every component from canonicalRoot to target and reject symlinks at any level.
  let current = canonicalRoot
  for (let index = 0; index < segments.length; index++) {
    signal?.throwIfAborted()
    const segment = segments[index]!
    current = join(current, segment)
    const info = await lstat(current)
    if (info.isSymbolicLink()) {
      throw new Error(`delete refused symlink component '${segments.slice(0, index + 1).join('/')}'`)
    }
    if (index < segments.length - 1 && !info.isDirectory()) {
      throw new Error(`delete parent component '${segments.slice(0, index + 1).join('/')}' is not a directory`)
    }
  }

  const parentReal = await realpath(dirname(current))
  if (parentReal !== canonicalRoot && !isContainedInRoot(canonicalRoot, parentReal)) {
    throw new Error('delete target escaped workspace root')
  }
  const finalRealCheck = join(parentReal, segments[segments.length - 1]!)
  if (!isContainedInRoot(canonicalRoot, finalRealCheck)) {
    throw new Error('delete target is not contained within workspace root')
  }

  const targetStat = await lstat(finalRealCheck)
  if (targetStat.isSymbolicLink()) {
    throw new Error('delete refused symbolic link target')
  }
  if (targetStat.isFile()) {
    await unlink(finalRealCheck)
    return { operation: 'delete', target: segments.join('/'), kind: 'file', applied: true }
  }
  if (targetStat.isDirectory()) {
    await rmdir(finalRealCheck)
    return { operation: 'delete', target: segments.join('/'), kind: 'empty_directory', applied: true }
  }
  throw new Error('delete only supports regular files and empty directories')
}

function defaultRevision(
  resolveWorkspaceRoot: (workspaceId: string) => string | undefined,
  workspaceId: string,
  target: string,
): string | undefined {
  const trimmed = target.trim()
  if (trimmed === '' || trimmed.length > 200) return undefined
  if (isServiceControlAction(trimmed)) return `service:${trimmed}`
  const rawRoot = resolveWorkspaceRoot(workspaceId)
  if (rawRoot === undefined || !isAbsolute(rawRoot)) return undefined
  try {
    const segments = validateRelativeDeleteTarget(trimmed)
    const canonicalRoot = realpathSync(rawRoot)
    let current = canonicalRoot
    for (const segment of segments) {
      current = join(current, segment)
      const info = lstatSync(current)
      if (info.isSymbolicLink()) return undefined
    }
    const parentReal = realpathSync(dirname(current))
    if (parentReal !== canonicalRoot && !isContainedInRoot(canonicalRoot, parentReal)) return undefined
    const stat = lstatSync(current)
    return `fs:${stat.ino}:${stat.size}:${Math.trunc(stat.mtimeMs)}`
  } catch {
    return undefined
  }
}

function unconfiguredError(operation: RiskOperation): Error {
  return new Error(
    `Risk operation '${operation}' is not configured on this host; supply an explicit typed handler to enable it.`,
  )
}

/**
 * Production Tier-D typed risk action executor.
 *
 * Called ONLY by `ActionService` after verifying live Hub owner confirmation,
 * target revision, and canonical argument hash. Never falls back to an arbitrary shell.
 */
export function createProductionRiskHost(options: ProductionRiskHostOptions): Omit<RiskActionHost, 'isOwner'> {
  return {
    revision(workspaceId: string, target: string): string | undefined {
      if (options.revision !== undefined) return options.revision(workspaceId, target)
      return defaultRevision(options.resolveWorkspaceRoot, workspaceId, target)
    },

    async execute(
      action: ActionRecord,
      owner: UserPrincipal,
      signal?: AbortSignal,
    ): Promise<Readonly<Record<string, unknown>>> {
      signal?.throwIfAborted()
      if (action.tool !== 'risk.execute') {
        throw new Error(`Risk host only handles 'risk.execute', received '${action.tool}'`)
      }
      if (action.auto) {
        throw new Error('Risky actions cannot execute via Autopilot; fresh owner confirmation is required')
      }

      const workspaceIdArg = action.args.workspace_id
      if (typeof workspaceIdArg === 'string' && workspaceIdArg !== action.workspaceId) {
        throw new Error('Risk action workspace_id mismatch')
      }

      const operation = requiredStringArg(action, 'operation', 64)
      if (!isRiskOperation(operation)) {
        throw new Error(`Unsupported risk operation '${operation}'`)
      }
      const target = requiredStringArg(action, 'target', 200)
      const expectedRevision = requiredStringArg(action, 'expected_revision', 200)
      const details = requiredStringArg(action, 'details', 500)

      const context: RiskHandlerContext = {
        workspaceId: action.workspaceId,
        target,
        details,
        expectedRevision,
        action,
        owner,
        ...(signal === undefined ? {} : { signal }),
      }

      switch (operation) {
        case 'git.push': {
          const parsed = parseGitPushTarget(target)
          const workspaceRoot = await resolveCanonicalWorkspaceRoot(options.resolveWorkspaceRoot, action.workspaceId)
          const request: GitPushRequest = {
            workspaceId: action.workspaceId,
            workspaceRoot,
            remote: parsed.remote,
            branch: parsed.branch,
            details,
            action,
            owner,
          }
          if (options.gitPush !== undefined) {
            return await options.gitPush(request, signal)
          }
          return await executeSafeGitPush(request, options.gitPushTimeoutMs ?? DEFAULT_GIT_PUSH_TIMEOUT_MS, signal)
        }

        case 'delete': {
          validateRelativeDeleteTarget(target)
          const workspaceRoot = await resolveCanonicalWorkspaceRoot(options.resolveWorkspaceRoot, action.workspaceId)
          if (options.deletePath !== undefined) {
            return await options.deletePath(
              { workspaceId: action.workspaceId, workspaceRoot, target, details, action, owner },
              signal,
            )
          }
          return await executeSafeWorkspaceDelete(workspaceRoot, target, signal)
        }

        case 'service.control': {
          if (!isServiceControlAction(target)) {
            throw new Error(
              `Unsupported service.control target '${target}'; allowed actions: ${SERVICE_CONTROL_ACTIONS.join(', ')}`,
            )
          }
          const controls = options.serviceControl
          const callback =
            target === 'workspace.reconnect'
              ? controls?.workspaceReconnect
              : target === 'daemon.reload'
                ? controls?.daemonReload
                : controls?.hubStatus
          if (callback === undefined) {
            throw new Error(`service.control action '${target}' is not bound on this Hub host`)
          }
          return await callback(context)
        }

        case 'goal.complete': {
          const sessionId = (action.sessionId ?? target).trim()
          if (sessionId === '' || /[\0\r\n]/.test(sessionId) || isSupervisorThreadId(sessionId)) {
            throw new Error('goal.complete requires a valid non-supervisor target session ID')
          }
          if (options.completeGoal === undefined) {
            throw new Error('goal.complete handler is not configured on this Hub host')
          }
          return await options.completeGoal(action.workspaceId, sessionId, details, signal)
        }

        case 'external.write': {
          if (options.externalWrite === undefined) throw unconfiguredError('external.write')
          return await options.externalWrite(context)
        }

        case 'publish': {
          if (options.publish === undefined) throw unconfiguredError('publish')
          return await options.publish(context)
        }

        case 'cloud.spend': {
          if (options.cloudSpend === undefined) throw unconfiguredError('cloud.spend')
          return await options.cloudSpend(context)
        }

        case 'credentials.change': {
          if (options.credentialsChange === undefined) throw unconfiguredError('credentials.change')
          return await options.credentialsChange(context)
        }

        case 'permission.change': {
          if (options.permissionChange === undefined) throw unconfiguredError('permission.change')
          return await options.permissionChange(context)
        }
      }
    },
  }
}
