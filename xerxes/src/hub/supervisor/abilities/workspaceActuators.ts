// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { constants as fsConstants } from 'node:fs'
import { lstat, mkdir, open, realpath, rename, unlink } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join } from 'node:path'

import {
  formatFileRevision, isErrno, isStrictlyInsideRoot, isWithinRoot,
  PROTECTED_PATH_SEGMENT_RE, readBoundedStream, resolveCanonicalDir, type StreamBudget,
} from './storeUtils.js'

export const MAX_WORKSPACE_WRITE_BYTES = 256 * 1024
export const MAX_WORKSPACE_EDIT_BYTES = 1024 * 1024
export const MAX_WORKSPACE_RUN_OUTPUT_BYTES = 64 * 1024
export const DEFAULT_WORKSPACE_RUN_TIMEOUT_SECONDS = 30
export const MIN_WORKSPACE_RUN_TIMEOUT_SECONDS = 1
export const MAX_WORKSPACE_RUN_TIMEOUT_SECONDS = 300
export const MAX_WORKSPACE_RUN_SCRIPT_LENGTH = 4096

export interface SafeWritablePath {
  readonly canonicalRoot: string; readonly relativePath: string; readonly absolutePath: string
  readonly segments: readonly string[]; readonly exists: boolean; readonly missingParentSegments: readonly string[]
}
export interface WorkspaceWriteInput { readonly path: string; readonly content: string; readonly create_dirs?: boolean }
export interface WorkspaceWriteResult { readonly ok: true; readonly path: string; readonly bytes_written: number; readonly created: boolean; readonly revision: string }
export interface WorkspaceEditInput { readonly path: string; readonly old_text: string; readonly new_text: string; readonly replace_all?: boolean }
export interface WorkspaceEditResult { readonly ok: true; readonly path: string; readonly replacements: number; readonly bytes_written: number; readonly revision: string }
export interface WorkspaceRunInput { readonly command?: string; readonly args?: readonly string[]; readonly script?: string; readonly cwd?: string; readonly timeout_seconds?: number }
export interface WorkspaceRunOptions { readonly signal?: AbortSignal; readonly env?: Readonly<Record<string, string | undefined>> }
export interface WorkspaceRunResult {
  readonly ok: boolean; readonly exit_code: number; readonly command: string; readonly args: readonly string[]
  readonly stdout: string; readonly stderr: string; readonly truncated: boolean; readonly duration_ms: number; readonly untrusted: true
}

const PROTECTED_ARG_SECRET_RE =
  /(?:^|[/\\=:'"~])(?:\.ssh(?=$|[/\\])|\.env(?:\.[^/\\'"\s]*)?(?=$|[/\\])|id_rsa(?:\.[^/\\'"\s]*)?(?=$|[/\\])|id_ed25519(?:\.[^/\\'"\s]*)?(?=$|[/\\]))/i

const BLOCKED_SCRIPT_PATTERNS: readonly [RegExp, string][] = [
  [/\b(?:sudo|su|doas)\b/i, 'privilege escalation (sudo/su/doas) is blocked'],
  [/\bmkfs(?:\.[a-z0-9_-]+)?\b/i, 'filesystem formatting (mkfs) is blocked'],
  [/\bdd\b[^\n]*\bof=\/dev\//i, 'raw device write (dd of=/dev/...) is blocked'],
  [/\b(?:shutdown|reboot|halt|poweroff)\b/i, 'host shutdown/reboot commands are blocked'],
  [/\brm\s+(?:(?:-[a-zA-Z]*[rR][a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*|--recursive|--force|--no-preserve-root)\s+)*\/(?:\s|$|\*|;|&&|\|\|)/, 'destructive root deletion (rm -rf /) is blocked'],
  [/:\s*\(\s*\)\s*\{/, 'fork bomb pattern is blocked'],
  [/\bgit\s+(?:(?:-C|-c|--git-dir|--work-tree)\s+\S+\s+)*push\b/i, 'git push is blocked; use Tier-D propose_risky_action (git.push)'],
  [/\b(?:npm|bun|pnpm|yarn)\s+(?:(?:--cwd|--prefix|-C)\s+\S+\s+)*publish\b/i, 'package publishing is blocked; use Tier-D propose_risky_action'],
  [/\bgh\s+release\s+create\b/i, 'gh release create is blocked; use Tier-D propose_risky_action'],
  [/(?:^|[\s/\\=:'"~])(?:\.ssh(?:\/|\\|\b)|id_rsa(?:\b|\.)|id_ed25519(?:\b|\.)|\.env(?:\b|\.[a-zA-Z0-9_-]+))/i, 'direct secret-file access (.ssh, id_rsa, id_ed25519, .env) is blocked'],
]

const BLOCKED_SHELLS: ReadonlySet<string> = new Set('sh bash zsh dash fish csh tcsh ksh ash cmd cmd.exe powershell pwsh eval exec'.split(' '))
const BLOCKED_SYS: ReadonlySet<string> = new Set('sudo su doas ssh scp sftp rsync dd mkfs fdisk diskutil shutdown reboot halt poweroff killall pkill launchctl systemctl chmod chown chgrp rm rmdir unlink shred env xargs'.split(' '))
const BLOCKED_GIT_KEYS: ReadonlySet<string> = new Set('core.hookspath core.sshcommand core.askpass core.fsmonitor core.pager core.editor credential.helper'.split(' '))
const GIT_VAL_FLAGS: ReadonlySet<string> = new Set(['-c', '-C', '--git-dir', '--work-tree', '--namespace', '--super-prefix', '--config-env'])
const PKG_MANAGERS: ReadonlySet<string> = new Set(['npm', 'bun', 'pnpm', 'yarn'])
const PKG_VAL_FLAGS: ReadonlySet<string> = new Set(['--cwd', '--prefix', '-C', '--dir', '--filter', '--workspace', '-w'])
const SAFE_ENV_KEYS = ['HOME', 'USER', 'LOGNAME', 'TMPDIR', 'LANG', 'LC_ALL', 'TERM', 'NO_COLOR', 'CI', 'BUN_INSTALL'] as const

const resolveRoot = (root: string) => resolveCanonicalDir(root, 'Workspace root must be a valid absolute path', 'Workspace root is not a directory')

function parseRelSegments(raw: string, label: string, allowRoot = false): readonly string[] {
  if (typeof raw !== 'string' || !raw.trim() || raw.length > 4096) throw new Error(`${label} must contain 1..4096 characters`)
  if (/[\0\r\n\\]/.test(raw)) throw new Error(`${label} must not contain control characters or backslashes`)
  if (isAbsolute(raw) || raw.startsWith('/') || /^[A-Za-z]:/.test(raw)) throw new Error(`${label} must be relative to the workspace root`)
  if (!allowRoot && raw.endsWith('/')) throw new Error('Workspace file path must not end with a trailing slash')
  let norm = raw
  while (norm.startsWith('./')) norm = norm.slice(2)
  if (allowRoot) while (norm.endsWith('/')) norm = norm.slice(0, -1)
  if (!norm || norm === '.') { if (allowRoot) return []; throw new Error('Workspace file path must name a file inside the workspace') }
  const segs = norm.split('/')
  if (segs.length === 0 || segs.length > 32) throw new Error(`${label} depth must be 1..32`)
  for (const s of segs) {
    if (!s || s === '.' || s === '..') throw new Error(`${label} must not contain empty, current, or parent traversal segments`)
    if (PROTECTED_PATH_SEGMENT_RE.test(s)) throw new Error(`${label} refuses protected segment '${s}'`)
  }
  return segs
}

/** Resolves and validates a writable file path strictly inside `workspaceRoot`. */
export async function resolveSafeWritableWorkspacePath(workspaceRoot: string, relativePath: string): Promise<SafeWritablePath> {
  const canonicalRoot = await resolveRoot(workspaceRoot), segments = parseRelSegments(relativePath, 'Workspace path')
  let current = canonicalRoot, deepest = canonicalRoot, exists = false, missingParentSegments: readonly string[] = []
  for (let i = 0; i < segments.length; i++) {
    const isFinal = i === segments.length - 1, prefix = segments.slice(0, i + 1).join('/')
    current = join(current, segments[i]!)
    let info: Awaited<ReturnType<typeof lstat>>
    try { info = await lstat(current) } catch (error) {
      if (isErrno(error, 'ENOENT')) {
        if (!isWithinRoot(canonicalRoot, await realpath(deepest))) throw new Error('Workspace path ancestor escaped workspace root')
        missingParentSegments = segments.slice(i, segments.length - 1); exists = false; break
      }
      throw error
    }
    if (info.isSymbolicLink()) throw new Error(`Refused symlink component '${prefix}'`)
    if (!isFinal) {
      if (!info.isDirectory()) throw new Error(`Parent path component '${prefix}' is not a directory`)
      if (!isStrictlyInsideRoot(canonicalRoot, await realpath(current))) throw new Error(`Parent directory '${prefix}' escaped workspace root`)
      deepest = current
    } else {
      if (info.isDirectory()) throw new Error(`Target path '${segments.join('/')}' is a directory, not a regular file`)
      if (!info.isFile()) throw new Error(`Target path '${segments.join('/')}' is not a regular file`)
      if (!isWithinRoot(canonicalRoot, await realpath(dirname(current)))) throw new Error('Target parent directory escaped workspace root')
      exists = true
    }
  }
  const absolutePath = join(canonicalRoot, ...segments)
  if (!isStrictlyInsideRoot(canonicalRoot, absolutePath)) throw new Error('Target path is not contained inside workspace root')
  return { canonicalRoot, relativePath: segments.join('/'), absolutePath, segments, exists, missingParentSegments }
}

async function ensureSafeParentDirs(safe: SafeWritablePath, createDirs: boolean): Promise<void> {
  if (safe.missingParentSegments.length > 0 && !createDirs) throw new Error(`Parent directory for '${safe.relativePath}' does not exist and create_dirs is false`)
  let current = safe.canonicalRoot
  for (let i = 0; i < safe.segments.length - 1; i++) {
    current = join(current, safe.segments[i]!)
    const prefix = safe.segments.slice(0, i + 1).join('/')
    try {
      const info = await lstat(current)
      if (info.isSymbolicLink()) throw new Error(`Refused symlink parent component '${prefix}'`)
      if (!info.isDirectory()) throw new Error(`Parent component '${prefix}' is not a directory`)
    } catch (error) {
      if (!isErrno(error, 'ENOENT')) throw error
      if (!createDirs) throw new Error(`Parent directory for '${safe.relativePath}' does not exist and create_dirs is false`)
      await mkdir(current)
      const created = await lstat(current)
      if (created.isSymbolicLink() || !created.isDirectory()) throw new Error(`Created parent component '${prefix}' failed symlink verification`)
    }
    if (!isStrictlyInsideRoot(safe.canonicalRoot, await realpath(current))) throw new Error(`Parent directory '${prefix}' escaped workspace root`)
  }
}

async function atomicWriteFile(safe: SafeWritablePath, content: string): Promise<{ readonly bytesWritten: number; readonly revision: string }> {
  const parentDir = dirname(safe.absolutePath), pStat = await lstat(parentDir)
  if (pStat.isSymbolicLink() || !pStat.isDirectory()) throw new Error('Target parent directory failed symlink verification')
  const parentReal = await realpath(parentDir)
  if (!isWithinRoot(safe.canonicalRoot, parentReal)) throw new Error('Target parent directory escaped workspace root')
  try {
    const existing = await lstat(safe.absolutePath)
    if (existing.isSymbolicLink() || !existing.isFile()) throw new Error(`Target '${safe.relativePath}' is not a writable regular file`)
  } catch (error) { if (!isErrno(error, 'ENOENT')) throw error }
  const encoded = Buffer.from(content, 'utf8'), tempPath = join(parentReal, `.xerxes-write-${process.pid}-${randomUUID()}.tmp`)
  const flags = fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | (typeof fsConstants.O_NOFOLLOW === 'number' ? fsConstants.O_NOFOLLOW : 0)
  const handle = await open(tempPath, flags, 0o644)
  try { await handle.writeFile(encoded); await handle.close(); await rename(tempPath, safe.absolutePath) } catch (error) {
    try { await handle.close() } catch { /* ignore */ }; try { await unlink(tempPath) } catch { /* ignore */ }; throw error
  }
  const finalStat = await lstat(safe.absolutePath)
  if (finalStat.isSymbolicLink() || !finalStat.isFile()) throw new Error(`Written target '${safe.relativePath}' failed post-write verification`)
  return { bytesWritten: encoded.byteLength, revision: formatFileRevision(finalStat) }
}

/** Direct audited workspace file write with strict symlink-safe containment and 256 KiB bound. */
export async function executeWorkspaceWrite(workspaceRoot: string, input: WorkspaceWriteInput): Promise<WorkspaceWriteResult> {
  if (typeof input.content !== 'string') throw new Error('Workspace write content must be a string')
  const bytes = Buffer.byteLength(input.content, 'utf8')
  if (bytes > MAX_WORKSPACE_WRITE_BYTES) throw new Error(`Workspace write content (${bytes} bytes) exceeds 256 KiB limit`)
  const safe = await resolveSafeWritableWorkspacePath(workspaceRoot, input.path)
  await ensureSafeParentDirs(safe, input.create_dirs !== false)
  const { bytesWritten, revision } = await atomicWriteFile(safe, input.content)
  return { ok: true, path: safe.relativePath, bytes_written: bytesWritten, created: !safe.exists, revision }
}

/** Direct audited workspace file edit with exact match checking, binary & 1 MiB refusal, and atomic commit. */
export async function executeWorkspaceEdit(workspaceRoot: string, input: WorkspaceEditInput): Promise<WorkspaceEditResult> {
  if (typeof input.old_text !== 'string' || !input.old_text) throw new Error('Workspace edit requires non-empty old_text')
  if (typeof input.new_text !== 'string') throw new Error('Workspace edit requires new_text to be a string')
  const safe = await resolveSafeWritableWorkspacePath(workspaceRoot, input.path)
  if (!safe.exists) throw new Error(`Workspace edit target '${safe.relativePath}' does not exist`)
  const info = await lstat(safe.absolutePath)
  if (info.isSymbolicLink() || !info.isFile()) throw new Error(`Workspace edit target '${safe.relativePath}' is not a regular file`)
  if (info.size > MAX_WORKSPACE_EDIT_BYTES) throw new Error(`Workspace edit target '${safe.relativePath}' exceeds 1 MiB limit`)
  const raw = new Uint8Array(await Bun.file(safe.absolutePath).arrayBuffer())
  if (raw.byteLength > MAX_WORKSPACE_EDIT_BYTES) throw new Error(`Workspace edit target '${safe.relativePath}' exceeds 1 MiB limit`)
  if (raw.includes(0)) throw new Error(`Workspace edit refused binary file '${safe.relativePath}'`)
  let original: string
  try { original = new TextDecoder('utf-8', { fatal: true }).decode(raw) } catch { throw new Error(`Workspace edit refused non-UTF-8 file '${safe.relativePath}'`) }
  let matches = 0, pos = 0, firstIdx = -1
  while (true) { const found = original.indexOf(input.old_text, pos); if (found === -1) break; if (firstIdx === -1) firstIdx = found; matches++; pos = found + input.old_text.length }
  if (matches === 0) throw new Error(`old_text was not found in '${safe.relativePath}'`)
  if (matches > 1 && input.replace_all !== true) throw new Error(`old_text matched ${matches} times in '${safe.relativePath}'; provide more context or set replace_all: true`)
  const replaceAll = input.replace_all === true
  const updated = replaceAll ? original.split(input.old_text).join(input.new_text) : `${original.slice(0, firstIdx)}${input.new_text}${original.slice(firstIdx + input.old_text.length)}`
  if (Buffer.byteLength(updated, 'utf8') > MAX_WORKSPACE_EDIT_BYTES) throw new Error(`Edited content for '${safe.relativePath}' exceeds 1 MiB limit`)
  const { bytesWritten, revision } = await atomicWriteFile(safe, updated)
  return { ok: true, path: safe.relativePath, replacements: replaceAll ? matches : 1, bytes_written: bytesWritten, revision }
}

function firstPositional(args: readonly string[], valueFlags: ReadonlySet<string>) {
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!
    if (a === '--') return { sub: args[i + 1], idx: i + 1 }
    if (a.startsWith('-')) { if (valueFlags.has(a)) i++; continue }
    return { sub: a, idx: i }
  }
  return { sub: undefined, idx: -1 }
}

/** Validates an argv-only command and argument list fail-closed against shells, destructive tools, and Tier-D mutations. */
export function validateWorkspaceRunCommand(command: string, args: readonly string[]): { readonly command: string; readonly args: readonly string[] } {
  if (typeof command !== 'string') throw new Error('command must be a string')
  const trimmed = command.trim()
  if (!trimmed || trimmed.length > 256) throw new Error('command must contain 1..256 characters')
  if (/[\0\r\n\s;|&$`()<>]/.test(trimmed)) throw new Error('command must be a single executable name (argv-only, no shell syntax)')
  const exe = basename(trimmed).toLowerCase()
  if (BLOCKED_SHELLS.has(exe)) throw new Error(`Command '${trimmed}' is blocked: execution is argv-only (shells are forbidden)`)
  if (BLOCKED_SYS.has(exe) || exe.startsWith('mkfs.')) throw new Error(`Command '${trimmed}' is blocked: destructive, privilege, or remote tools require Tier-D owner confirmation`)
  if (!Array.isArray(args) || args.length > 64) throw new Error('args accepts at most 64 entries')
  const validArgs = args.map(arg => {
    if (typeof arg !== 'string' || arg.length > 4096) throw new Error('Each argument must be a string of at most 4096 characters')
    if (/[\0\r\n]/.test(arg)) throw new Error('Command arguments must not contain NUL, CR, or LF characters')
    if (PROTECTED_ARG_SECRET_RE.test(arg)) throw new Error('Command arguments must not reference protected secret files (.env, .ssh, id_rsa, id_ed25519)')
    return arg
  })
  if (exe === 'git') {
    for (let i = 0; i < validArgs.length; i++) {
      const a = validArgs[i]!, cfg = a === '-c' ? validArgs[i + 1] : a.startsWith('-c') && a.length > 2 ? a.slice(2) : undefined
      if (cfg !== undefined) {
        const key = (cfg.split('=')[0] ?? '').trim().toLowerCase()
        if (BLOCKED_GIT_KEYS.has(key) || key.startsWith('alias.') || key.startsWith('filter.')) throw new Error(`git -c override '${key}' is blocked`)
      }
    }
    const { sub, idx } = firstPositional(validArgs, GIT_VAL_FLAGS), low = sub?.toLowerCase()
    if (low === 'push') throw new Error('git push is blocked in workspace.run; use Tier-D propose_risky_action (git.push)')
    if (low === 'config' || low === 'credential' || low === 'filter-branch') throw new Error(`git ${low} is blocked in workspace.run`)
    if (low === 'remote') { const act = validArgs[idx + 1]?.toLowerCase(); if (act && ['set-url', 'add', 'remove', 'rm', 'rename'].includes(act)) throw new Error(`git remote ${act} is blocked in workspace.run`) }
  } else if (PKG_MANAGERS.has(exe)) {
    const low = firstPositional(validArgs, PKG_VAL_FLAGS).sub?.toLowerCase()
    if (low && ['publish', 'unpublish', 'login', 'adduser'].includes(low)) throw new Error(`${exe} ${low} is blocked in workspace.run; publishing requires Tier-D propose_risky_action`)
  } else if (exe === 'gh') {
    const f = validArgs[0]?.toLowerCase(), s = validArgs[1]?.toLowerCase()
    if (f === 'release' && s && ['create', 'delete', 'upload'].includes(s)) throw new Error(`gh release ${s} is blocked in workspace.run; publishing requires Tier-D propose_risky_action`)
    if (f === 'auth' && s === 'token') throw new Error('gh auth token is blocked in workspace.run')
    if (f === 'secret' && s && ['set', 'remove', 'delete'].includes(s)) throw new Error(`gh secret ${s} is blocked in workspace.run`)
  } else if (exe === 'find') {
    const bad = validArgs.find(a => ['-exec', '-execdir', '-ok', '-okdir', '-delete'].includes(a))
    if (bad) throw new Error(`find ${bad} is blocked in workspace.run`)
  }
  return { command: trimmed, args: validArgs }
}

/** Validates and resolves an optional workspace-relative `cwd` directory strictly inside `workspaceRoot`. */
export async function resolveSafeWorkspaceCwd(workspaceRoot: string, relativeCwd?: string): Promise<string> {
  const canonicalRoot = await resolveRoot(workspaceRoot)
  if (relativeCwd === undefined) return canonicalRoot
  const segments = parseRelSegments(relativeCwd, 'Workspace cwd', true)
  if (segments.length === 0) return canonicalRoot
  let current = canonicalRoot
  for (let i = 0; i < segments.length; i++) {
    current = join(current, segments[i]!)
    const prefix = segments.slice(0, i + 1).join('/'), info = await lstat(current)
    if (info.isSymbolicLink()) throw new Error(`Workspace cwd refused symlink component '${prefix}'`)
    if (!info.isDirectory()) throw new Error(`Workspace cwd component '${prefix}' is not a directory`)
    if (!isStrictlyInsideRoot(canonicalRoot, await realpath(current))) throw new Error(`Workspace cwd '${prefix}' escaped workspace root`)
  }
  return await realpath(current)
}

/** Validates a shell `script` string fail-closed against privilege escalation, destruction, Tier-D ops, and secrets. */
export function validateWorkspaceRunScript(script: string): string {
  if (typeof script !== 'string') throw new Error('script must be a string')
  if (script.includes('\0')) throw new Error('script must not contain NUL bytes')
  const trimmed = script.trim()
  if (!trimmed || script.length > MAX_WORKSPACE_RUN_SCRIPT_LENGTH) throw new Error(`script must contain 1..${MAX_WORKSPACE_RUN_SCRIPT_LENGTH} characters`)
  for (const [pattern, reason] of BLOCKED_SCRIPT_PATTERNS) if (pattern.test(trimmed)) throw new Error(`Workspace script blocked: ${reason}`)
  return trimmed
}

/** Direct audited command or shell-script execution inside `workspaceRoot`. */
export async function executeWorkspaceRun(workspaceRoot: string, input: WorkspaceRunInput, options: WorkspaceRunOptions = {}): Promise<WorkspaceRunResult> {
  options.signal?.throwIfAborted()
  const effectiveCwd = await resolveSafeWorkspaceCwd(workspaceRoot, input.cwd)
  const hasCmd = input.command !== undefined, hasScript = input.script !== undefined
  if (hasCmd && hasScript) throw new Error('Specify either command or script, not both')
  if (!hasCmd && !hasScript) throw new Error('Either command or script is required')
  let spawnArgv: readonly string[], reportedCommand: string, reportedArgs: readonly string[]
  if (hasScript) {
    if (input.args?.length) throw new Error('args cannot be combined with script mode')
    const valid = validateWorkspaceRunScript(input.script!)
    spawnArgv = process.platform === 'darwin' ? ['/bin/zsh', '-lc', valid] : process.platform === 'win32' ? ['cmd.exe', '/c', valid] : ['/bin/sh', '-c', valid]
    reportedCommand = valid; reportedArgs = []
  } else {
    const valid = validateWorkspaceRunCommand(input.command!, input.args ?? [])
    spawnArgv = [valid.command, ...valid.args]; reportedCommand = valid.command; reportedArgs = valid.args
  }
  const timeoutSec = input.timeout_seconds ?? DEFAULT_WORKSPACE_RUN_TIMEOUT_SECONDS
  if (typeof timeoutSec !== 'number' || !Number.isFinite(timeoutSec) || timeoutSec < MIN_WORKSPACE_RUN_TIMEOUT_SECONDS || timeoutSec > MAX_WORKSPACE_RUN_TIMEOUT_SECONDS) {
    throw new Error(`timeout_seconds must be a number between ${MIN_WORKSPACE_RUN_TIMEOUT_SECONDS} and ${MAX_WORKSPACE_RUN_TIMEOUT_SECONDS}`)
  }
  const env: Record<string, string> = {}
  for (const k of SAFE_ENV_KEYS) { const v = process.env[k]; if (typeof v === 'string' && v.length > 0) env[k] = v }
  const home = env.HOME ?? process.env.HOME, parts = ['/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin']
  if (typeof home === 'string' && home.length > 0 && isAbsolute(home)) parts.unshift(join(home, '.bun', 'bin'), join(home, '.local', 'bin'))
  env.PATH = parts.join(':')
  if (options.env) for (const [k, v] of Object.entries(options.env)) if (typeof v === 'string' && (!k.startsWith('GIT_') || k === 'GIT_TERMINAL_PROMPT')) env[k] = v
  env.GIT_TERMINAL_PROMPT = '0'

  const startedAt = performance.now(), deadline = AbortSignal.timeout(Math.round(timeoutSec * 1000))
  const bounded = options.signal === undefined ? deadline : AbortSignal.any([options.signal, deadline])
  const child = Bun.spawn([...spawnArgv], { cwd: effectiveCwd, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', env })
  const kill = () => { try { child.kill('SIGKILL') } catch { /* already exited */ } }
  bounded.addEventListener('abort', kill, { once: true })
  if (bounded.aborted) kill()
  const budget: StreamBudget = { remaining: MAX_WORKSPACE_RUN_OUTPUT_BYTES, truncated: false }
  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      readBoundedStream(child.stdout, budget, { redact: true }),
      readBoundedStream(child.stderr, budget, { redact: true }),
      child.exited,
    ])
    options.signal?.throwIfAborted()
    if (deadline.aborted) throw new Error(`Command '${reportedCommand}' timed out after ${timeoutSec}s`)
    return {
      ok: exitCode === 0, exit_code: exitCode, command: reportedCommand, args: reportedArgs,
      stdout: stdout.text, stderr: stderr.text, truncated: budget.truncated, duration_ms: Math.max(0, Math.round(performance.now() - startedAt)), untrusted: true,
    }
  } finally { bounded.removeEventListener('abort', kill); if (child.exitCode === null) kill() }
}
