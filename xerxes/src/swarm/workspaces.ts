// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { cp, mkdir, mkdtemp, readdir, readFile, realpath, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, isAbsolute, join, posix, relative, resolve } from 'node:path'

import { ValidationError } from '../core/errors.js'
import { xerxesHome } from '../daemon/paths.js'
import type {
  SwarmWorkspaceAllocation, SwarmWorkspaceCleanupRequest, SwarmWorkspaceCreateRequest,
  SwarmWorkspacePatchApplyRequest, SwarmWorkspacePatchInspection, SwarmWorkspacePatchInspectRequest, SwarmWorkspacePort,
} from './types.js'

const gitWorktreeLocks = new Map<string, Promise<void>>()
const CONFLICT_MARKER_LINE_REGEX = /^(?:<{7}(?:\s|$)|={7}\s*$|>{7}(?:\s|$)|\|{7}(?:\s|$))/m
const ADDED_CONFLICT_MARKER_LINE_REGEX = /^\+(?!\+\+\s)(?:<{7}(?:\s|$)|={7}\s*$|>{7}(?:\s|$)|\|{7}(?:\s|$))/m
const STRIPPED_GIT_ENV_KEYS = [
  'GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE',
  'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES', 'GIT_PREFIX',
] as const

async function withWorktreeLock<T>(lockKey: string, task: () => Promise<T>): Promise<T> {
  const pending = (gitWorktreeLocks.get(lockKey) ?? Promise.resolve()).then(task, task)
  const settled = pending.then(() => undefined, () => undefined)
  gitWorktreeLocks.set(lockKey, settled)
  try { return await pending }
  finally { if (gitWorktreeLocks.get(lockKey) === settled) gitWorktreeLocks.delete(lockKey) }
}

function sanitizedGitEnv(): Record<string, string | undefined> {
  const env: Record<string, string | undefined> = { ...Bun.env, GIT_OPTIONAL_LOCKS: '0' }
  for (const key of STRIPPED_GIT_ENV_KEYS) delete env[key]
  return env
}

async function runGitRaw(
  args: readonly string[], cwd: string, signal?: AbortSignal,
): Promise<{ readonly exitCode: number; readonly stdout: string; readonly stderr: string }> {
  signal?.throwIfAborted()
  const timeout = AbortSignal.timeout(60_000)
  const proc = Bun.spawn(['git', '-c', 'core.hooksPath=/dev/null', ...args], {
    cwd, env: sanitizedGitEnv(), stdout: 'pipe', stderr: 'pipe',
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  })
  const [exitCode, stdout, stderr] = await Promise.all([proc.exited, new Response(proc.stdout).text(), new Response(proc.stderr).text()])
  return { exitCode, stdout, stderr: stderr.trim() }
}

async function runGit(args: readonly string[], cwd: string, signal?: AbortSignal) {
  const r = await runGitRaw(args, cwd, signal)
  return { exitCode: r.exitCode, stdout: r.stdout.trim(), stderr: r.stderr }
}

const ensureTrailingNewline = (text: string): string => (!text ? '' : text.endsWith('\n') ? text : `${text}\n`)
const normalizeRelPosix = (v: string): string => v.replaceAll('\\', '/').replace(/^\.\//, '')
const parseNullPaths = (raw: string): string[] => raw ? raw.split('\0').filter(Boolean).map(normalizeRelPosix) : []

function parseNumstat(raw: string, nullDelimited: boolean): { insertions: number; deletions: number } {
  let insertions = 0, deletions = 0
  if (!raw) return { insertions, deletions }
  for (const rec of nullDelimited ? raw.split('\0') : raw.split(/\r?\n/)) {
    if (!rec) continue
    const [rawIns, rawDel] = rec.split('\t')
    const ins = rawIns && rawIns !== '-' ? Number.parseInt(rawIns, 10) : 0
    const del = rawDel && rawDel !== '-' ? Number.parseInt(rawDel, 10) : 0
    if (Number.isFinite(ins) && ins > 0) insertions += ins
    if (Number.isFinite(del) && del > 0) deletions += del
  }
  return { insertions, deletions }
}

function validateSafeRelativePatchPath(rawPath: string): void {
  const cleaned = rawPath.replaceAll('\\', '/')
  if (!cleaned || cleaned === '/dev/null') return
  const stripped = cleaned.startsWith('a/') || cleaned.startsWith('b/') ? cleaned.slice(2) : cleaned
  if (!stripped || isAbsolute(stripped) || stripped.startsWith('/')) {
    throw new ValidationError('patchText', `unsafe absolute path in candidate patch: "${rawPath}"`, rawPath)
  }
  const normalized = posix.normalize(stripped)
  if (normalized === '..' || normalized.startsWith('../') || normalized.includes('/../')) {
    throw new ValidationError('patchText', `path traversal in candidate patch: "${rawPath}"`, rawPath)
  }
  if (normalized.split('/').includes('.git')) {
    throw new ValidationError('patchText', `candidate patch cannot target .git metadata: "${rawPath}"`, rawPath)
  }
}

export function assertSafePatchPaths(patchText: string): void {
  for (const line of patchText.split(/\r?\n/)) {
    if (line.startsWith('diff --git ')) {
      const m = /^diff --git "?a\/([^"\t\r\n]+)"? "?b\/([^"\t\r\n]+)"?$/.exec(line)
      if (m?.[1]) validateSafeRelativePatchPath(m[1])
      if (m?.[2]) validateSafeRelativePatchPath(m[2])
    } else if (line.startsWith('--- ') || line.startsWith('+++ ')) {
      const rawTarget = line.slice(4).split('\t')[0]?.trim().replace(/^"|"$/g, '') ?? ''
      if (rawTarget && rawTarget !== '/dev/null') validateSafeRelativePatchPath(rawTarget)
    }
  }
}

export const hasConflictMarkersInText = (content: string): boolean =>
  Boolean(content) && !content.includes('\0') && CONFLICT_MARKER_LINE_REGEX.test(content)

async function detectConflictMarkers(workspacePath: string, changedFiles: readonly string[], patchText: string): Promise<boolean> {
  if (patchText && ADDED_CONFLICT_MARKER_LINE_REGEX.test(patchText)) return true
  for (const relPath of changedFiles) {
    validateSafeRelativePatchPath(relPath)
    try { if (hasConflictMarkersInText(await readFile(join(workspacePath, relPath), 'utf8'))) return true }
    catch { /* deleted/unreadable; patchText already inspected */ }
  }
  return false
}

async function withTempPatchFile<T>(patchText: string, task: (patchFilePath: string) => Promise<T>): Promise<T> {
  const tempDir = await mkdtemp(join(tmpdir(), 'xerxes-swarm-patch-'))
  const patchFilePath = join(tempDir, 'candidate.patch')
  try {
    await writeFile(patchFilePath, ensureTrailingNewline(patchText), { encoding: 'utf8', mode: 0o600 })
    return await task(patchFilePath)
  } finally { await rm(tempDir, { recursive: true, force: true }).catch(() => undefined) }
}

const resolveReal = (p: string): Promise<string> => realpath(resolve(p)).catch(() => resolve(p))

export async function checkWorkspacePatchApplicable(request: SwarmWorkspacePatchApplyRequest): Promise<boolean> {
  if (!request.patchText.trim()) return false
  try { assertSafePatchPaths(request.patchText) } catch { return false }
  const target = await resolveReal(request.targetDir)
  return withTempPatchFile(request.patchText, async p => (await runGit(['apply', '--check', '--binary', p], target, request.signal)).exitCode === 0)
}

export async function applyWorkspacePatch(request: SwarmWorkspacePatchApplyRequest): Promise<void> {
  if (!request.patchText.trim()) throw new ValidationError('patchText', 'cannot apply an empty patch')
  assertSafePatchPaths(request.patchText)
  const target = await resolveReal(request.targetDir)
  await withTempPatchFile(request.patchText, async (p) => {
    const check = await runGit(['apply', '--check', '--binary', p], target, request.signal)
    if (check.exitCode !== 0) {
      throw new ValidationError('patchText', `candidate patch failed git apply --check in "${target}": ${check.stderr || `exit ${check.exitCode}`}`)
    }
    const applied = await runGit(['apply', '--binary', p], target, request.signal)
    if (applied.exitCode !== 0) {
      throw new ValidationError('patchText', `candidate patch failed git apply in "${target}": ${applied.stderr || `exit ${applied.exitCode}`}`)
    }
  })
}

async function resolveBaseHeadInGitWorkspace(
  workspacePath: string, baseDir: string, mode: 'share' | 'branch', explicitBaseHead: string | undefined, signal: AbortSignal | undefined,
): Promise<string | undefined> {
  const commitExists = async (rev: string): Promise<string | undefined> => {
    const clean = rev.trim()
    if (!clean) return undefined
    const r = await runGit(['rev-parse', '--verify', `${clean}^{commit}`], workspacePath, signal)
    return r.exitCode === 0 && r.stdout ? r.stdout : undefined
  }
  if (explicitBaseHead) { const v = await commitExists(explicitBaseHead); if (v) return v }
  if (mode === 'branch') { const v = await commitExists('origin/HEAD'); if (v) return v }
  const parent = await runGit(['rev-parse', '--verify', 'HEAD'], baseDir, signal)
  if (parent.exitCode === 0 && parent.stdout) { const v = await commitExists(parent.stdout); if (v) return v }
  return commitExists('HEAD')
}

async function walkNonGitFiles(rootDir: string, currentDir = rootDir, acc: string[] = []): Promise<string[]> {
  for (const e of await readdir(currentDir, { withFileTypes: true })) {
    if (e.name === '.git' || e.name === 'node_modules') continue
    const full = join(currentDir, e.name)
    if (e.isDirectory()) await walkNonGitFiles(rootDir, full, acc)
    else if (e.isFile()) acc.push(normalizeRelPosix(relative(rootDir, full)))
  }
  return acc
}

function rewriteNoIndexHeaderPaths(rawDiff: string, relPath: string): string {
  const rewritten = rawDiff.split('\n').map(line =>
    line.startsWith('diff --git ') ? `diff --git a/${relPath} b/${relPath}`
    : line.startsWith('--- ') && !line.startsWith('--- /dev/null') ? `--- a/${relPath}`
    : line.startsWith('+++ ') && !line.startsWith('+++ /dev/null') ? `+++ b/${relPath}`
    : line)
  return ensureTrailingNewline(rewritten.join('\n').trimEnd())
}

async function diffNoIndexPair(cwd: string, left: string, right: string, signal?: AbortSignal) {
  const [diffRes, statRes] = await Promise.all([
    runGitRaw(['diff', '--binary', '--full-index', '--no-index', '--', left, right], cwd, signal),
    runGit(['diff', '--numstat', '--no-index', '--', left, right], cwd, signal),
  ])
  return { diffRes, stats: parseNumstat(statRes.stdout, false) }
}

async function inspectNonGitDirectoryDiff(baseDir: string, workspacePath: string, targetDir: string, signal?: AbortSignal): Promise<SwarmWorkspacePatchInspection> {
  const [baseFiles, workFiles] = await Promise.all([walkNonGitFiles(baseDir), walkNonGitFiles(workspacePath)])
  const baseSet = new Set(baseFiles), workSet = new Set(workFiles)
  const changedFiles: string[] = [], patchChunks: string[] = []
  let insertions = 0, deletions = 0

  for (const relPath of [...new Set([...baseFiles, ...workFiles])].sort()) {
    const inBase = baseSet.has(relPath), inWork = workSet.has(relPath)
    let cwd = workspacePath, left = '/dev/null', right = relPath, rewrite = false
    if (inBase && !inWork) { cwd = baseDir; left = relPath; right = '/dev/null' }
    else if (inBase && inWork) {
      const [b, w] = await Promise.all([readFile(join(baseDir, relPath)), readFile(join(workspacePath, relPath))])
      if (b.equals(w)) continue
      left = join(baseDir, relPath); right = join(workspacePath, relPath); rewrite = true
    }
    const { diffRes, stats } = await diffNoIndexPair(cwd, left, right, signal)
    changedFiles.push(relPath); insertions += stats.insertions; deletions += stats.deletions
    if (diffRes.stdout) patchChunks.push(rewrite ? rewriteNoIndexHeaderPaths(diffRes.stdout, relPath) : ensureTrailingNewline(diffRes.stdout))
  }

  const patchText = patchChunks.join('')
  const hasConflictMarkers = await detectConflictMarkers(workspacePath, changedFiles, patchText)
  const applicable = changedFiles.length > 0 && patchText.trim().length > 0
    ? await checkWorkspacePatchApplicable({ patchText, targetDir, ...(signal === undefined ? {} : { signal }) }) : false
  return { changedFiles, insertions, deletions, patchText, cleanWorkingTree: changedFiles.length === 0, hasConflictMarkers, applicable }
}

export async function inspectIsolatedWorkspacePatch(request: SwarmWorkspacePatchInspectRequest): Promise<SwarmWorkspacePatchInspection> {
  if (request.mode === 'inherit') {
    throw new ValidationError('workspace', `cannot inspect isolated candidate patch for "${request.memberName}" because its workspace mode is "inherit"; use "share" or "branch"`, request.mode)
  }
  const [resolvedBase, resolvedWork, resolvedTarget] = await Promise.all([
    resolveReal(request.baseDir), resolveReal(request.workspacePath), resolveReal(request.targetDir ?? request.baseDir),
  ])
  const insideGit = await runGit(['rev-parse', '--is-inside-work-tree'], resolvedWork, request.signal)
  if (insideGit.exitCode !== 0 || insideGit.stdout !== 'true') {
    return inspectNonGitDirectoryDiff(resolvedBase, resolvedWork, resolvedTarget, request.signal)
  }
  const [baseHead, headRes] = await Promise.all([
    resolveBaseHeadInGitWorkspace(resolvedWork, resolvedBase, request.mode, request.baseHead, request.signal),
    runGit(['rev-parse', '--verify', 'HEAD'], resolvedWork, request.signal),
  ])
  const head = headRes.exitCode === 0 && headRes.stdout ? headRes.stdout : undefined
  const baseRef = baseHead ?? 'HEAD'

  const [statusRes, trackedNamesRes, trackedStatRes, trackedDiffRes, untrackedRes] = await Promise.all([
    runGit(['status', '--porcelain', '--untracked-files=normal'], resolvedWork, request.signal),
    runGitRaw(['diff', '--no-renames', '--name-only', '-z', baseRef], resolvedWork, request.signal),
    runGitRaw(['diff', '--no-renames', '--numstat', '-z', baseRef], resolvedWork, request.signal),
    runGitRaw(['diff', '--no-renames', '--binary', '--full-index', baseRef], resolvedWork, request.signal),
    runGitRaw(['ls-files', '--others', '--exclude-standard', '-z'], resolvedWork, request.signal),
  ])
  if (trackedDiffRes.exitCode !== 0) {
    throw new Error(`Failed to inspect git diff in workspace "${resolvedWork}": ${trackedDiffRes.stderr || `exit ${trackedDiffRes.exitCode}`}`)
  }

  const trackedFiles = parseNullPaths(trackedNamesRes.stdout)
  const trackedSet = new Set(trackedFiles)
  const untrackedFiles = parseNullPaths(untrackedRes.stdout).filter(p => !trackedSet.has(p)).sort()
  let { insertions, deletions } = parseNumstat(trackedStatRes.stdout, true)
  const patchChunks: string[] = trackedDiffRes.stdout.trim().length > 0 ? [ensureTrailingNewline(trackedDiffRes.stdout)] : []

  for (const relPath of untrackedFiles) {
    const { diffRes, stats } = await diffNoIndexPair(resolvedWork, '/dev/null', relPath, request.signal)
    if (diffRes.exitCode > 1) {
      throw new Error(`Failed to diff untracked file "${relPath}" in "${resolvedWork}": ${diffRes.stderr || `exit ${diffRes.exitCode}`}`)
    }
    insertions += stats.insertions; deletions += stats.deletions
    if (diffRes.stdout.length > 0) patchChunks.push(ensureTrailingNewline(diffRes.stdout))
  }

  const changedFiles = [...new Set([...trackedFiles, ...untrackedFiles])].sort()
  const patchText = patchChunks.join('')
  const hasConflictMarkers = await detectConflictMarkers(resolvedWork, changedFiles, patchText)
  const applicable = changedFiles.length > 0 && patchText.trim().length > 0
    ? await checkWorkspacePatchApplicable({ patchText, targetDir: resolvedTarget, ...(request.signal === undefined ? {} : { signal: request.signal }) }) : false
  return {
    ...(baseHead === undefined ? {} : { baseHead }), ...(head === undefined ? {} : { head }),
    changedFiles, insertions, deletions, patchText,
    cleanWorkingTree: statusRes.exitCode === 0 && statusRes.stdout.length === 0,
    hasConflictMarkers, applicable,
  }
}

export interface WorkspaceAllocationLayout {
  readonly shareRootFor: (canonicalCommon: string) => string
  readonly branchRootFor: (baseDir: string) => string
  readonly hashLength?: number
}

export async function allocateSwarmWorkspace(
  request: SwarmWorkspaceCreateRequest,
  layout: WorkspaceAllocationLayout,
): Promise<SwarmWorkspaceAllocation> {
  const baseDir = resolve(request.baseDir)
  if (request.mode === 'inherit') return { mode: 'inherit', path: baseDir }
  const scopeHash = createHash('sha256').update(`${baseDir}\u0000${request.sessionId}`, 'utf8').digest('hex').slice(0, layout.hashLength ?? 16)
  const token = crypto.randomUUID().slice(0, 8)

  if (request.mode === 'share') {
    const [commonProbe, headProbe] = await Promise.all([
      runGit(['rev-parse', '--path-format=absolute', '--git-common-dir'], baseDir, request.signal),
      runGit(['rev-parse', '--verify', 'HEAD'], baseDir, request.signal),
    ])
    if (commonProbe.exitCode !== 0 || !commonProbe.stdout) {
      throw new Error(`Cannot allocate "share" git worktree for "${request.memberName}": "${baseDir}" is not a Git repository (${commonProbe.stderr || 'git rev-parse failed'})`)
    }
    const canonicalCommon = await resolveReal(commonProbe.stdout)
    const targetPath = join(layout.shareRootFor(canonicalCommon), scopeHash, `share-${request.memberName}-${token}`)
    await mkdir(dirname(targetPath), { recursive: true, mode: 0o700 })
    await withWorktreeLock(canonicalCommon, async () => {
      const added = await runGit(['worktree', 'add', '--detach', targetPath, 'HEAD'], baseDir, request.signal)
      if (added.exitCode !== 0) {
        throw new Error(`Failed to create "share" git worktree for "${request.memberName}": ${added.stderr || `exit ${added.exitCode}`}`)
      }
    })
    const resolvedPath = await resolveReal(targetPath)
    const baseHead = headProbe.exitCode === 0 && headProbe.stdout ? headProbe.stdout : undefined
    return { mode: 'share', path: resolvedPath, handle_id: canonicalCommon, ...(baseHead === undefined ? {} : { base_head: baseHead }) }
  }

  const branchRoot = resolve(layout.branchRootFor(baseDir))
  const targetPath = join(branchRoot, scopeHash, `branch-${request.memberName}-${token}`)
  await mkdir(dirname(targetPath), { recursive: true, mode: 0o700 })
  const gitProbe = await runGit(['rev-parse', '--is-inside-work-tree'], baseDir, request.signal)
  if (gitProbe.exitCode === 0 && gitProbe.stdout === 'true') {
    const cloned = await runGit(['clone', '--local', '--quiet', baseDir, targetPath], baseDir, request.signal)
    if (cloned.exitCode === 0) {
      const resolvedPath = await resolveReal(targetPath)
      const headProbe = await runGit(['rev-parse', '--verify', 'HEAD'], resolvedPath, request.signal)
      return { mode: 'branch', path: resolvedPath, ...(headProbe.exitCode === 0 && headProbe.stdout ? { base_head: headProbe.stdout } : {}) }
    }
  }
  await cp(baseDir, targetPath, {
    recursive: true,
    filter: (src) => {
      const s = resolve(src)
      return s !== branchRoot && !s.startsWith(`${branchRoot}/`) && !s.startsWith(`${branchRoot}\\`)
    },
  })
  return { mode: 'branch', path: await resolveReal(targetPath) }
}

export async function cleanupSwarmWorkspace(request: SwarmWorkspaceCleanupRequest): Promise<void> {
  if (request.mode === 'inherit') return
  const baseDir = resolve(request.baseDir), targetPath = resolve(request.workspacePath)
  if (!targetPath || targetPath === baseDir) return
  if (request.mode === 'share') {
    await withWorktreeLock(request.handleId ?? baseDir, async () => {
      await runGit(['worktree', 'remove', '--force', targetPath], baseDir).catch(() => undefined)
      await rm(targetPath, { recursive: true, force: true }).catch(() => undefined)
      await runGit(['worktree', 'prune'], baseDir).catch(() => undefined)
    })
    return
  }
  await rm(targetPath, { recursive: true, force: true }).catch(() => undefined)
}

export interface DefaultSwarmWorkspaceOptions { readonly rootDir?: string }

export function createDefaultSwarmWorkspacePort(options: DefaultSwarmWorkspaceOptions = {}): SwarmWorkspacePort {
  const rootBase = resolve(options.rootDir ?? join(xerxesHome(), 'swarm-workspaces'))
  const layout: WorkspaceAllocationLayout = { shareRootFor: () => rootBase, branchRootFor: () => rootBase, hashLength: 16 }
  return {
    createWorkspace: req => allocateSwarmWorkspace(req, layout),
    cleanupWorkspace: req => cleanupSwarmWorkspace(req),
    inspectWorkspacePatch: req => inspectIsolatedWorkspacePatch(req),
    checkPatchApplicable: req => checkWorkspacePatchApplicable(req),
    applyPatchToWorkspace: req => applyWorkspacePatch(req),
  }
}
