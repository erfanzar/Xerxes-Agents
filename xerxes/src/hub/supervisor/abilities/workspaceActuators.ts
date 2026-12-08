// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'
import { constants as fsConstants } from 'node:fs'
import { lstat, mkdir, open, realpath, rename, unlink } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, sep } from 'node:path'

import { redactString } from '../../../security/redact.js'

export const MAX_WORKSPACE_WRITE_BYTES = 256 * 1024
export const MAX_WORKSPACE_EDIT_BYTES = 1024 * 1024
export const MAX_WORKSPACE_RUN_OUTPUT_BYTES = 64 * 1024
export const DEFAULT_WORKSPACE_RUN_TIMEOUT_SECONDS = 30
export const MIN_WORKSPACE_RUN_TIMEOUT_SECONDS = 1
export const MAX_WORKSPACE_RUN_TIMEOUT_SECONDS = 300
export const MAX_WORKSPACE_RUN_SCRIPT_LENGTH = 4096

const MAX_PATH_LENGTH = 4096
const MAX_PATH_DEPTH = 32
const MAX_RUN_ARGS = 64
const MAX_RUN_ARG_LENGTH = 4096

export interface SafeWritablePath {
  readonly canonicalRoot: string
  readonly relativePath: string
  readonly absolutePath: string
  readonly segments: readonly string[]
  readonly exists: boolean
  readonly missingParentSegments: readonly string[]
}

export interface WorkspaceWriteInput {
  readonly path: string
  readonly content: string
  readonly create_dirs?: boolean
}

export interface WorkspaceWriteResult {
  readonly ok: true
  readonly path: string
  readonly bytes_written: number
  readonly created: boolean
  readonly revision: string
}

export interface WorkspaceEditInput {
  readonly path: string
  readonly old_text: string
  readonly new_text: string
  readonly replace_all?: boolean
}

export interface WorkspaceEditResult {
  readonly ok: true
  readonly path: string
  readonly replacements: number
  readonly bytes_written: number
  readonly revision: string
}

export interface WorkspaceRunInput {
  readonly command?: string
  readonly args?: readonly string[]
  readonly script?: string
  readonly cwd?: string
  readonly timeout_seconds?: number
}

export interface WorkspaceRunOptions {
  readonly signal?: AbortSignal
  readonly env?: Readonly<Record<string, string | undefined>>
}

export interface WorkspaceRunResult {
  readonly ok: boolean
  readonly exit_code: number
  readonly command: string
  readonly args: readonly string[]
  readonly stdout: string
  readonly stderr: string
  readonly truncated: boolean
  readonly duration_ms: number
  readonly untrusted: true
}

const PROTECTED_PATH_SEGMENT_RE =
  /^(?:\.git|\.ssh|\.env(?:\..+)?|credentials(?:\..+)?|id_rsa(?:\..+)?|id_ed25519(?:\..+)?)$/i

const PROTECTED_ARG_SECRET_RE =
  /(?:^|[/\\=:'"~])(?:\.ssh(?=$|[/\\])|\.env(?:\.[^/\\'"\s]*)?(?=$|[/\\])|id_rsa(?:\.[^/\\'"\s]*)?(?=$|[/\\])|id_ed25519(?:\.[^/\\'"\s]*)?(?=$|[/\\]))/i

const BLOCKED_SCRIPT_PATTERNS: ReadonlyArray<{ readonly pattern: RegExp; readonly reason: string }> = [
  { pattern: /\b(?:sudo|su|doas)\b/i, reason: 'privilege escalation (sudo/su/doas) is blocked' },
  { pattern: /\bmkfs(?:\.[a-z0-9_-]+)?\b/i, reason: 'filesystem formatting (mkfs) is blocked' },
  { pattern: /\bdd\b[^\n]*\bof=\/dev\//i, reason: 'raw device write (dd of=/dev/...) is blocked' },
  { pattern: /\b(?:shutdown|reboot|halt|poweroff)\b/i, reason: 'host shutdown/reboot commands are blocked' },
  {
    pattern:
      /\brm\s+(?:(?:-[a-zA-Z]*[rR][a-zA-Z]*|-[a-zA-Z]*f[a-zA-Z]*|--recursive|--force|--no-preserve-root)\s+)*\/(?:\s|$|\*|;|&&|\|\|)/,
    reason: 'destructive root deletion (rm -rf /) is blocked',
  },
  { pattern: /:\s*\(\s*\)\s*\{/, reason: 'fork bomb pattern is blocked' },
  {
    pattern: /\bgit\s+(?:(?:-C|-c|--git-dir|--work-tree)\s+\S+\s+)*push\b/i,
    reason: 'git push is blocked; use Tier-D propose_risky_action (git.push)',
  },
  {
    pattern: /\b(?:npm|bun|pnpm|yarn)\s+(?:(?:--cwd|--prefix|-C)\s+\S+\s+)*publish\b/i,
    reason: 'package publishing is blocked; use Tier-D propose_risky_action',
  },
  {
    pattern: /\bgh\s+release\s+create\b/i,
    reason: 'gh release create is blocked; use Tier-D propose_risky_action',
  },
  {
    pattern:
      /(?:^|[\s/\\=:'"~])(?:\.ssh(?:\/|\\|\b)|id_rsa(?:\b|\.)|id_ed25519(?:\b|\.)|\.env(?:\b|\.[a-zA-Z0-9_-]+))/i,
    reason: 'direct secret-file access (.ssh, id_rsa, id_ed25519, .env) is blocked',
  },
]

const BLOCKED_SHELLS: ReadonlySet<string> = new Set([
  'sh',
  'bash',
  'zsh',
  'dash',
  'fish',
  'csh',
  'tcsh',
  'ksh',
  'ash',
  'cmd',
  'cmd.exe',
  'powershell',
  'pwsh',
  'eval',
  'exec',
])

const BLOCKED_SYSTEM_COMMANDS: ReadonlySet<string> = new Set([
  'sudo',
  'su',
  'doas',
  'ssh',
  'scp',
  'sftp',
  'rsync',
  'dd',
  'mkfs',
  'fdisk',
  'diskutil',
  'shutdown',
  'reboot',
  'halt',
  'poweroff',
  'killall',
  'pkill',
  'launchctl',
  'systemctl',
  'chmod',
  'chown',
  'chgrp',
  'rm',
  'rmdir',
  'unlink',
  'shred',
  'env',
  'xargs',
])

const BLOCKED_GIT_CONFIG_KEYS: ReadonlySet<string> = new Set([
  'core.hookspath',
  'core.sshcommand',
  'core.askpass',
  'core.fsmonitor',
  'core.pager',
  'core.editor',
  'credential.helper',
])

const GIT_FLAGS_WITH_VALUE: ReadonlySet<string> = new Set([
  '-c',
  '-C',
  '--git-dir',
  '--work-tree',
  '--namespace',
  '--super-prefix',
  '--config-env',
])

const PACKAGE_MANAGERS: ReadonlySet<string> = new Set(['npm', 'bun', 'pnpm', 'yarn'])
const PACKAGE_MANAGER_FLAGS_WITH_VALUE: ReadonlySet<string> = new Set([
  '--cwd',
  '--prefix',
  '-C',
  '--dir',
  '--filter',
  '--workspace',
  '-w',
])

const SAFE_ENV_KEYS = ['HOME', 'USER', 'LOGNAME', 'TMPDIR', 'LANG', 'LC_ALL', 'TERM', 'NO_COLOR', 'CI', 'BUN_INSTALL'] as const

function isErrno(error: unknown, code: string): boolean {
  return typeof error === 'object' && error !== null && (error as NodeJS.ErrnoException).code === code
}

function isWithinRoot(canonicalRoot: string, candidate: string): boolean {
  if (candidate === canonicalRoot) return true
  const rel = relative(canonicalRoot, candidate)
  return rel !== '' && rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel)
}

function isStrictlyInsideRoot(canonicalRoot: string, candidate: string): boolean {
  if (candidate === canonicalRoot) return false
  return isWithinRoot(canonicalRoot, candidate)
}

function formatFileRevision(stat: { readonly ino: number; readonly size: number; readonly mtimeMs: number }): string {
  return `fs:${stat.ino}:${stat.size}:${Math.trunc(stat.mtimeMs)}`
}

async function resolveCanonicalRoot(workspaceRoot: string): Promise<string> {
  if (typeof workspaceRoot !== 'string' || workspaceRoot.trim() === '' || /[\0\r\n]/.test(workspaceRoot) || !isAbsolute(workspaceRoot)) {
    throw new Error('Workspace root must be a valid absolute path')
  }
  const canonical = await realpath(workspaceRoot)
  const info = await lstat(canonical)
  if (!info.isDirectory()) {
    throw new Error('Workspace root is not a directory')
  }
  return canonical
}

function parseRelativeWritableSegments(relativePath: string): readonly string[] {
  if (typeof relativePath !== 'string' || relativePath.trim() === '' || relativePath.length > MAX_PATH_LENGTH) {
    throw new Error(`Workspace path must contain 1..${MAX_PATH_LENGTH} characters`)
  }
  if (/[\0\r\n\\]/.test(relativePath)) {
    throw new Error('Workspace path must not contain control characters or backslashes')
  }
  if (isAbsolute(relativePath) || relativePath.startsWith('/') || /^[A-Za-z]:/.test(relativePath)) {
    throw new Error('Workspace path must be relative to the workspace root')
  }
  if (relativePath.endsWith('/')) {
    throw new Error('Workspace file path must not end with a trailing slash')
  }

  let normalized = relativePath
  while (normalized.startsWith('./')) {
    normalized = normalized.slice(2)
  }
  if (normalized === '' || normalized === '.') {
    throw new Error('Workspace file path must name a file inside the workspace')
  }

  const segments = normalized.split('/')
  if (segments.length === 0 || segments.length > MAX_PATH_DEPTH) {
    throw new Error(`Workspace path depth must be 1..${MAX_PATH_DEPTH}`)
  }
  for (const segment of segments) {
    if (segment === '' || segment === '.' || segment === '..') {
      throw new Error('Workspace path must not contain empty, current, or parent traversal segments')
    }
    if (PROTECTED_PATH_SEGMENT_RE.test(segment)) {
      throw new Error(`Workspace path refuses protected segment '${segment}'`)
    }
  }
  return segments
}

/**
 * Resolves and validates a writable file path strictly inside `workspaceRoot`.
 * Rejects absolute paths, `..` traversal, protected segments (`.git`, `.env*`, `.ssh`, `credentials*`,
 * `id_rsa`, `id_ed25519`), and any symlink component along the path or escaping `workspaceRoot`.
 */
export async function resolveSafeWritableWorkspacePath(
  workspaceRoot: string,
  relativePath: string,
): Promise<SafeWritablePath> {
  const canonicalRoot = await resolveCanonicalRoot(workspaceRoot)
  const segments = parseRelativeWritableSegments(relativePath)

  let current = canonicalRoot
  let deepestExisting = canonicalRoot
  let exists = false
  let missingParentSegments: readonly string[] = []

  for (let index = 0; index < segments.length; index++) {
    const segment = segments[index]!
    const isFinal = index === segments.length - 1
    current = join(current, segment)

    let info: Awaited<ReturnType<typeof lstat>>
    try {
      info = await lstat(current)
    } catch (error) {
      if (isErrno(error, 'ENOENT')) {
        const ancestorReal = await realpath(deepestExisting)
        if (!isWithinRoot(canonicalRoot, ancestorReal)) {
          throw new Error('Workspace path ancestor escaped workspace root')
        }
        missingParentSegments = segments.slice(index, segments.length - 1)
        exists = false
        break
      }
      throw error
    }

    if (info.isSymbolicLink()) {
      throw new Error(`Refused symlink component '${segments.slice(0, index + 1).join('/')}'`)
    }

    if (!isFinal) {
      if (!info.isDirectory()) {
        throw new Error(`Parent path component '${segments.slice(0, index + 1).join('/')}' is not a directory`)
      }
      const stepReal = await realpath(current)
      if (!isStrictlyInsideRoot(canonicalRoot, stepReal)) {
        throw new Error(`Parent directory '${segments.slice(0, index + 1).join('/')}' escaped workspace root`)
      }
      deepestExisting = current
    } else {
      if (info.isDirectory()) {
        throw new Error(`Target path '${segments.join('/')}' is a directory, not a regular file`)
      }
      if (!info.isFile()) {
        throw new Error(`Target path '${segments.join('/')}' is not a regular file`)
      }
      const parentReal = await realpath(dirname(current))
      if (!isWithinRoot(canonicalRoot, parentReal)) {
        throw new Error('Target parent directory escaped workspace root')
      }
      exists = true
    }
  }

  const absolutePath = join(canonicalRoot, ...segments)
  if (!isStrictlyInsideRoot(canonicalRoot, absolutePath)) {
    throw new Error('Target path is not contained inside workspace root')
  }

  return {
    canonicalRoot,
    relativePath: segments.join('/'),
    absolutePath,
    segments,
    exists,
    missingParentSegments,
  }
}

async function ensureSafeParentDirs(safe: SafeWritablePath, createDirs: boolean): Promise<void> {
  if (safe.missingParentSegments.length > 0 && !createDirs) {
    throw new Error(`Parent directory for '${safe.relativePath}' does not exist and create_dirs is false`)
  }
  let current = safe.canonicalRoot
  for (let index = 0; index < safe.segments.length - 1; index++) {
    const segment = safe.segments[index]!
    current = join(current, segment)
    try {
      const info = await lstat(current)
      if (info.isSymbolicLink()) {
        throw new Error(`Refused symlink parent component '${safe.segments.slice(0, index + 1).join('/')}'`)
      }
      if (!info.isDirectory()) {
        throw new Error(`Parent component '${safe.segments.slice(0, index + 1).join('/')}' is not a directory`)
      }
    } catch (error) {
      if (!isErrno(error, 'ENOENT')) throw error
      if (!createDirs) {
        throw new Error(`Parent directory for '${safe.relativePath}' does not exist and create_dirs is false`)
      }
      await mkdir(current)
      const createdInfo = await lstat(current)
      if (createdInfo.isSymbolicLink() || !createdInfo.isDirectory()) {
        throw new Error(`Created parent component '${safe.segments.slice(0, index + 1).join('/')}' failed symlink verification`)
      }
    }
    const stepReal = await realpath(current)
    if (!isStrictlyInsideRoot(safe.canonicalRoot, stepReal)) {
      throw new Error(`Parent directory '${safe.segments.slice(0, index + 1).join('/')}' escaped workspace root`)
    }
  }
}

async function atomicWriteFile(safe: SafeWritablePath, content: string): Promise<{ readonly bytesWritten: number; readonly revision: string }> {
  const parentDir = dirname(safe.absolutePath)
  const parentStat = await lstat(parentDir)
  if (parentStat.isSymbolicLink() || !parentStat.isDirectory()) {
    throw new Error('Target parent directory failed symlink verification')
  }
  const parentReal = await realpath(parentDir)
  if (!isWithinRoot(safe.canonicalRoot, parentReal)) {
    throw new Error('Target parent directory escaped workspace root')
  }

  // Re-verify existing target is not a symlink before replacing.
  try {
    const existing = await lstat(safe.absolutePath)
    if (existing.isSymbolicLink() || !existing.isFile()) {
      throw new Error(`Target '${safe.relativePath}' is not a writable regular file`)
    }
  } catch (error) {
    if (!isErrno(error, 'ENOENT')) throw error
  }

  const encoded = Buffer.from(content, 'utf8')
  const tempPath = join(parentReal, `.xerxes-write-${process.pid}-${randomUUID()}.tmp`)
  const flags =
    fsConstants.O_WRONLY |
    fsConstants.O_CREAT |
    fsConstants.O_EXCL |
    (typeof fsConstants.O_NOFOLLOW === 'number' ? fsConstants.O_NOFOLLOW : 0)

  const handle = await open(tempPath, flags, 0o644)
  try {
    await handle.writeFile(encoded)
    await handle.close()
    await rename(tempPath, safe.absolutePath)
  } catch (error) {
    try { await handle.close() } catch { /* already closed */ }
    try { await unlink(tempPath) } catch { /* already removed */ }
    throw error
  }

  const finalStat = await lstat(safe.absolutePath)
  if (finalStat.isSymbolicLink() || !finalStat.isFile()) {
    throw new Error(`Written target '${safe.relativePath}' failed post-write verification`)
  }
  return {
    bytesWritten: encoded.byteLength,
    revision: formatFileRevision(finalStat),
  }
}

/**
 * Direct audited workspace file write with strict symlink-safe containment,
 * 256 KiB bound, optional safe parent directory creation, and atomic temp+rename commit.
 */
export async function executeWorkspaceWrite(
  workspaceRoot: string,
  input: WorkspaceWriteInput,
): Promise<WorkspaceWriteResult> {
  if (typeof input.content !== 'string') {
    throw new Error('Workspace write content must be a string')
  }
  const bytes = Buffer.byteLength(input.content, 'utf8')
  if (bytes > MAX_WORKSPACE_WRITE_BYTES) {
    throw new Error(`Workspace write content (${bytes} bytes) exceeds 256 KiB limit`)
  }

  const safe = await resolveSafeWritableWorkspacePath(workspaceRoot, input.path)
  await ensureSafeParentDirs(safe, input.create_dirs !== false)
  const { bytesWritten, revision } = await atomicWriteFile(safe, input.content)

  return {
    ok: true,
    path: safe.relativePath,
    bytes_written: bytesWritten,
    created: !safe.exists,
    revision,
  }
}

function countOccurrences(haystack: string, needle: string): number {
  let count = 0
  let offset = 0
  while (true) {
    const found = haystack.indexOf(needle, offset)
    if (found === -1) break
    count += 1
    offset = found + needle.length
  }
  return count
}

function replaceOnceLiteral(haystack: string, needle: string, replacement: string): string {
  const index = haystack.indexOf(needle)
  if (index === -1) return haystack
  return `${haystack.slice(0, index)}${replacement}${haystack.slice(index + needle.length)}`
}

/**
 * Direct audited workspace file edit with exact match checking, binary & 1 MiB refusal,
 * optional `replace_all`, and atomic temp+rename commit.
 */
export async function executeWorkspaceEdit(
  workspaceRoot: string,
  input: WorkspaceEditInput,
): Promise<WorkspaceEditResult> {
  if (typeof input.old_text !== 'string' || input.old_text.length === 0) {
    throw new Error('Workspace edit requires non-empty old_text')
  }
  if (typeof input.new_text !== 'string') {
    throw new Error('Workspace edit requires new_text to be a string')
  }

  const safe = await resolveSafeWritableWorkspacePath(workspaceRoot, input.path)
  if (!safe.exists) {
    throw new Error(`Workspace edit target '${safe.relativePath}' does not exist`)
  }

  const info = await lstat(safe.absolutePath)
  if (info.isSymbolicLink() || !info.isFile()) {
    throw new Error(`Workspace edit target '${safe.relativePath}' is not a regular file`)
  }
  if (info.size > MAX_WORKSPACE_EDIT_BYTES) {
    throw new Error(`Workspace edit target '${safe.relativePath}' exceeds 1 MiB limit`)
  }

  const rawBytes = new Uint8Array(await Bun.file(safe.absolutePath).arrayBuffer())
  if (rawBytes.byteLength > MAX_WORKSPACE_EDIT_BYTES) {
    throw new Error(`Workspace edit target '${safe.relativePath}' exceeds 1 MiB limit`)
  }
  if (rawBytes.includes(0)) {
    throw new Error(`Workspace edit refused binary file '${safe.relativePath}'`)
  }

  let original: string
  try {
    original = new TextDecoder('utf-8', { fatal: true }).decode(rawBytes)
  } catch {
    throw new Error(`Workspace edit refused non-UTF-8 file '${safe.relativePath}'`)
  }

  const matches = countOccurrences(original, input.old_text)
  if (matches === 0) {
    throw new Error(`old_text was not found in '${safe.relativePath}'`)
  }
  if (matches > 1 && input.replace_all !== true) {
    throw new Error(
      `old_text matched ${matches} times in '${safe.relativePath}'; provide more context or set replace_all: true`,
    )
  }

  const replaceAll = input.replace_all === true
  const updated = replaceAll
    ? original.split(input.old_text).join(input.new_text)
    : replaceOnceLiteral(original, input.old_text, input.new_text)

  const updatedBytes = Buffer.byteLength(updated, 'utf8')
  if (updatedBytes > MAX_WORKSPACE_EDIT_BYTES) {
    throw new Error(`Edited content for '${safe.relativePath}' exceeds 1 MiB limit`)
  }

  const { bytesWritten, revision } = await atomicWriteFile(safe, updated)
  return {
    ok: true,
    path: safe.relativePath,
    replacements: replaceAll ? matches : 1,
    bytes_written: bytesWritten,
    revision,
  }
}

function firstPositionalAfterFlags(
  args: readonly string[],
  flagsWithValue: ReadonlySet<string>,
): { readonly subcommand: string | undefined; readonly index: number } {
  for (let index = 0; index < args.length; index++) {
    const arg = args[index]!
    if (arg === '--') {
      const next = args[index + 1]
      return { subcommand: next, index: index + 1 }
    }
    if (arg.startsWith('-')) {
      if (flagsWithValue.has(arg)) {
        index += 1
      }
      continue
    }
    return { subcommand: arg, index }
  }
  return { subcommand: undefined, index: -1 }
}

/** Validates an argv-only command and argument list fail-closed against shells, destructive tools, and Tier-D mutations. */
export function validateWorkspaceRunCommand(command: string, args: readonly string[]): { readonly command: string; readonly args: readonly string[] } {
  if (typeof command !== 'string') throw new Error('command must be a string')
  const trimmedCommand = command.trim()
  if (trimmedCommand === '' || trimmedCommand.length > 256) {
    throw new Error('command must contain 1..256 characters')
  }
  if (/[\0\r\n\s;|&$`()<>]/.test(trimmedCommand)) {
    throw new Error('command must be a single executable name (argv-only, no shell syntax)')
  }

  const exe = basename(trimmedCommand).toLowerCase()
  if (BLOCKED_SHELLS.has(exe)) {
    throw new Error(`Command '${trimmedCommand}' is blocked: execution is argv-only (shells are forbidden)`)
  }
  if (BLOCKED_SYSTEM_COMMANDS.has(exe) || exe.startsWith('mkfs.')) {
    throw new Error(
      `Command '${trimmedCommand}' is blocked: destructive, privilege, or remote tools require Tier-D owner confirmation`,
    )
  }

  if (!Array.isArray(args) || args.length > MAX_RUN_ARGS) {
    throw new Error(`args accepts at most ${MAX_RUN_ARGS} entries`)
  }
  const validatedArgs: string[] = []
  for (const arg of args) {
    if (typeof arg !== 'string' || arg.length > MAX_RUN_ARG_LENGTH) {
      throw new Error(`Each argument must be a string of at most ${MAX_RUN_ARG_LENGTH} characters`)
    }
    if (/[\0\r\n]/.test(arg)) {
      throw new Error('Command arguments must not contain NUL, CR, or LF characters')
    }
    if (PROTECTED_ARG_SECRET_RE.test(arg)) {
      throw new Error('Command arguments must not reference protected secret files (.env, .ssh, id_rsa, id_ed25519)')
    }
    validatedArgs.push(arg)
  }

  if (exe === 'git') {
    // Reject dangerous `-c` config overrides before subcommand resolution.
    for (let index = 0; index < validatedArgs.length; index++) {
      const arg = validatedArgs[index]!
      let configAssignment: string | undefined
      if (arg === '-c') {
        configAssignment = validatedArgs[index + 1]
      } else if (arg.startsWith('-c') && arg.length > 2) {
        configAssignment = arg.slice(2)
      }
      if (configAssignment !== undefined) {
        const key = (configAssignment.split('=')[0] ?? '').trim().toLowerCase()
        if (BLOCKED_GIT_CONFIG_KEYS.has(key) || key.startsWith('alias.') || key.startsWith('filter.')) {
          throw new Error(`git -c override '${key}' is blocked`)
        }
      }
    }
    const { subcommand, index } = firstPositionalAfterFlags(validatedArgs, GIT_FLAGS_WITH_VALUE)
    const lowerSub = subcommand?.toLowerCase()
    if (lowerSub === 'push') {
      throw new Error('git push is blocked in workspace.run; use Tier-D propose_risky_action (git.push)')
    }
    if (lowerSub === 'config' || lowerSub === 'credential' || lowerSub === 'filter-branch') {
      throw new Error(`git ${lowerSub} is blocked in workspace.run`)
    }
    if (lowerSub === 'remote') {
      const subAction = validatedArgs[index + 1]?.toLowerCase()
      if (subAction === 'set-url' || subAction === 'add' || subAction === 'remove' || subAction === 'rm' || subAction === 'rename') {
        throw new Error(`git remote ${subAction} is blocked in workspace.run`)
      }
    }
  }

  if (PACKAGE_MANAGERS.has(exe)) {
    const { subcommand } = firstPositionalAfterFlags(validatedArgs, PACKAGE_MANAGER_FLAGS_WITH_VALUE)
    const lowerSub = subcommand?.toLowerCase()
    if (lowerSub === 'publish' || lowerSub === 'unpublish' || lowerSub === 'login' || lowerSub === 'adduser') {
      throw new Error(`${exe} ${lowerSub} is blocked in workspace.run; publishing requires Tier-D propose_risky_action`)
    }
  }

  if (exe === 'gh') {
    const first = validatedArgs[0]?.toLowerCase()
    const second = validatedArgs[1]?.toLowerCase()
    if (first === 'release' && (second === 'create' || second === 'delete' || second === 'upload')) {
      throw new Error(`gh release ${second} is blocked in workspace.run; publishing requires Tier-D propose_risky_action`)
    }
    if (first === 'auth' && second === 'token') {
      throw new Error('gh auth token is blocked in workspace.run')
    }
    if (first === 'secret' && (second === 'set' || second === 'remove' || second === 'delete')) {
      throw new Error(`gh secret ${second} is blocked in workspace.run`)
    }
  }

  if (exe === 'find') {
    for (const arg of validatedArgs) {
      if (arg === '-exec' || arg === '-execdir' || arg === '-ok' || arg === '-okdir' || arg === '-delete') {
        throw new Error(`find ${arg} is blocked in workspace.run`)
      }
    }
  }

  return { command: trimmedCommand, args: validatedArgs }
}

function buildSafeRunEnv(overrideEnv?: Readonly<Record<string, string | undefined>>): Record<string, string> {
  const env: Record<string, string> = {}
  for (const key of SAFE_ENV_KEYS) {
    const value = process.env[key]
    if (typeof value === 'string' && value.length > 0) env[key] = value
  }
  const home = env.HOME ?? process.env.HOME
  const pathParts = ['/opt/homebrew/bin', '/usr/local/bin', '/usr/bin', '/bin', '/usr/sbin', '/sbin']
  if (typeof home === 'string' && home.length > 0 && isAbsolute(home)) {
    pathParts.unshift(join(home, '.local', 'bin'))
    pathParts.unshift(join(home, '.bun', 'bin'))
  }
  env.PATH = pathParts.join(':')

  if (overrideEnv !== undefined) {
    for (const [key, value] of Object.entries(overrideEnv)) {
      if (typeof value !== 'string') continue
      if (key.startsWith('GIT_') && key !== 'GIT_TERMINAL_PROMPT') continue
      env[key] = value
    }
  }
  env.GIT_TERMINAL_PROMPT = '0'
  return env
}

/**
 * Validates and resolves an optional workspace-relative `cwd` directory strictly inside `workspaceRoot`.
 * Must resolve to an existing non-symlink directory inside `workspaceRoot`, rejecting `..`,
 * absolute paths, symlinks, `.git`, `.ssh`, and secret paths.
 */
export async function resolveSafeWorkspaceCwd(
  workspaceRoot: string,
  relativeCwd?: string,
): Promise<string> {
  const canonicalRoot = await resolveCanonicalRoot(workspaceRoot)
  if (relativeCwd === undefined) return canonicalRoot
  if (typeof relativeCwd !== 'string' || relativeCwd.trim() === '' || relativeCwd.length > MAX_PATH_LENGTH) {
    throw new Error(`Workspace cwd must contain 1..${MAX_PATH_LENGTH} characters`)
  }
  if (/[\0\r\n\\]/.test(relativeCwd)) {
    throw new Error('Workspace cwd must not contain control characters or backslashes')
  }
  if (isAbsolute(relativeCwd) || relativeCwd.startsWith('/') || /^[A-Za-z]:/.test(relativeCwd)) {
    throw new Error('Workspace cwd must be relative to the workspace root')
  }

  let normalized = relativeCwd
  while (normalized.startsWith('./')) normalized = normalized.slice(2)
  while (normalized.endsWith('/')) normalized = normalized.slice(0, -1)
  if (normalized === '' || normalized === '.') return canonicalRoot

  const segments = normalized.split('/')
  if (segments.length === 0 || segments.length > MAX_PATH_DEPTH) {
    throw new Error(`Workspace cwd depth must be 1..${MAX_PATH_DEPTH}`)
  }
  for (const segment of segments) {
    if (segment === '' || segment === '.' || segment === '..') {
      throw new Error('Workspace cwd must not contain empty, current, or parent traversal segments')
    }
    if (PROTECTED_PATH_SEGMENT_RE.test(segment)) {
      throw new Error(`Workspace cwd refuses protected segment '${segment}'`)
    }
  }

  let current = canonicalRoot
  for (let index = 0; index < segments.length; index++) {
    const segment = segments[index]!
    current = join(current, segment)
    const info = await lstat(current)
    if (info.isSymbolicLink()) {
      throw new Error(`Workspace cwd refused symlink component '${segments.slice(0, index + 1).join('/')}'`)
    }
    if (!info.isDirectory()) {
      throw new Error(`Workspace cwd component '${segments.slice(0, index + 1).join('/')}' is not a directory`)
    }
    const stepReal = await realpath(current)
    if (!isStrictlyInsideRoot(canonicalRoot, stepReal)) {
      throw new Error(`Workspace cwd '${segments.slice(0, index + 1).join('/')}' escaped workspace root`)
    }
  }

  return await realpath(current)
}

/**
 * Validates a shell `script` string fail-closed against privilege escalation,
 * system destruction, Tier-D push/publish operations, and direct secret-file reads.
 */
export function validateWorkspaceRunScript(script: string): string {
  if (typeof script !== 'string') throw new Error('script must be a string')
  if (script.includes('\0')) throw new Error('script must not contain NUL bytes')
  const trimmed = script.trim()
  if (trimmed.length < 1 || script.length > MAX_WORKSPACE_RUN_SCRIPT_LENGTH) {
    throw new Error(`script must contain 1..${MAX_WORKSPACE_RUN_SCRIPT_LENGTH} characters`)
  }
  for (const rule of BLOCKED_SCRIPT_PATTERNS) {
    if (rule.pattern.test(trimmed)) {
      throw new Error(`Workspace script blocked: ${rule.reason}`)
    }
  }
  return trimmed
}

function shellSpawnArgv(script: string): readonly string[] {
  if (process.platform === 'darwin') return ['/bin/zsh', '-lc', script]
  if (process.platform === 'win32') return ['cmd.exe', '/c', script]
  return ['/bin/sh', '-c', script]
}

/**
 * Direct audited command or shell-script execution inside `workspaceRoot` (or an optional safe relative `cwd`).
 * Supports either argv-only `{ command, args? }` OR guarded shell `{ script }` (mutually exclusive),
 * enforces strict fail-closed blocklists, caps combined output to 64 KiB with secret redaction,
 * and enforces timeout (`1..300` s, default `30` s) + caller `AbortSignal` cancellation.
 */
export async function executeWorkspaceRun(
  workspaceRoot: string,
  input: WorkspaceRunInput,
  options: WorkspaceRunOptions = {},
): Promise<WorkspaceRunResult> {
  options.signal?.throwIfAborted()
  const effectiveCwd = await resolveSafeWorkspaceCwd(workspaceRoot, input.cwd)

  const hasCommand = input.command !== undefined
  const hasScript = input.script !== undefined
  if (hasCommand && hasScript) {
    throw new Error('Specify either command or script, not both')
  }
  if (!hasCommand && !hasScript) {
    throw new Error('Either command or script is required')
  }

  let spawnArgv: readonly string[]
  let reportedCommand: string
  let reportedArgs: readonly string[]

  if (hasScript) {
    if (input.args !== undefined && input.args.length > 0) {
      throw new Error('args cannot be combined with script mode')
    }
    const validatedScript = validateWorkspaceRunScript(input.script!)
    spawnArgv = shellSpawnArgv(validatedScript)
    reportedCommand = validatedScript
    reportedArgs = []
  } else {
    const validated = validateWorkspaceRunCommand(input.command!, input.args ?? [])
    spawnArgv = [validated.command, ...validated.args]
    reportedCommand = validated.command
    reportedArgs = validated.args
  }

  const timeoutSeconds = input.timeout_seconds ?? DEFAULT_WORKSPACE_RUN_TIMEOUT_SECONDS
  if (
    typeof timeoutSeconds !== 'number' ||
    !Number.isFinite(timeoutSeconds) ||
    timeoutSeconds < MIN_WORKSPACE_RUN_TIMEOUT_SECONDS ||
    timeoutSeconds > MAX_WORKSPACE_RUN_TIMEOUT_SECONDS
  ) {
    throw new Error(
      `timeout_seconds must be a number between ${MIN_WORKSPACE_RUN_TIMEOUT_SECONDS} and ${MAX_WORKSPACE_RUN_TIMEOUT_SECONDS}`,
    )
  }

  const startedAt = performance.now()
  const deadline = AbortSignal.timeout(Math.round(timeoutSeconds * 1000))
  const bounded = options.signal === undefined ? deadline : AbortSignal.any([options.signal, deadline])

  const child = Bun.spawn([...spawnArgv], {
    cwd: effectiveCwd,
    stdin: 'ignore',
    stdout: 'pipe',
    stderr: 'pipe',
    env: buildSafeRunEnv(options.env),
  })

  const killChild = () => {
    try { child.kill('SIGKILL') } catch { /* process may already have exited */ }
  }
  bounded.addEventListener('abort', killChild, { once: true })
  if (bounded.aborted) killChild()

  let remainingBytes = MAX_WORKSPACE_RUN_OUTPUT_BYTES
  let truncated = false

  const consume = async (stream: ReadableStream<Uint8Array>): Promise<string> => {
    const chunks: Uint8Array[] = []
    const reader = stream.getReader()
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        if (remainingBytes > 0) {
          const take = Math.min(remainingBytes, value.byteLength)
          if (take > 0) {
            chunks.push(value.subarray(0, take))
            remainingBytes -= take
          }
          if (value.byteLength > take) truncated = true
        } else if (value.byteLength > 0) {
          truncated = true
        }
      }
    } finally {
      reader.releaseLock()
    }
    return redactString(Buffer.concat(chunks).toString('utf8'))
  }

  try {
    const [stdout, stderr, exitCode] = await Promise.all([
      consume(child.stdout),
      consume(child.stderr),
      child.exited,
    ])
    if (options.signal?.aborted) {
      options.signal.throwIfAborted()
    }
    if (deadline.aborted) {
      throw new Error(`Command '${reportedCommand}' timed out after ${timeoutSeconds}s`)
    }
    const durationMs = Math.max(0, Math.round(performance.now() - startedAt))
    return {
      ok: exitCode === 0,
      exit_code: exitCode,
      command: reportedCommand,
      args: reportedArgs,
      stdout,
      stderr,
      truncated,
      duration_ms: durationMs,
      untrusted: true,
    }
  } finally {
    bounded.removeEventListener('abort', killChild)
    if (child.exitCode === null) killChild()
  }
}
