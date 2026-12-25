// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { copyFile, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'

import { GIT_NO_HOOKS_ARGS, sanitizedGitEnv } from '../core/git.js'
import { errorMessage } from '../core/parse.js'
import { assertNotLocalOnly } from '../runtime/localOnly.js'
import { isValidRepoRelativePath, parseUnifiedDiff, readBoundedStream, type DiffLine } from './gitDiff.js'

export type ScmFileStatus = 'M' | 'A' | 'D' | 'R' | 'C' | 'T' | 'U' | '?'
export interface ScmFile { readonly path: string; readonly origPath?: string; readonly status: ScmFileStatus }
export interface ScmStatus {
  readonly root: string; readonly branch: string | null; readonly detached: boolean; readonly hasHead: boolean
  readonly upstream: string | null; readonly ahead: number; readonly behind: number
  readonly staged: readonly ScmFile[]; readonly unstaged: readonly ScmFile[]
  readonly untracked: readonly ScmFile[]; readonly conflicts: readonly ScmFile[]
  readonly truncated: boolean
  readonly counts: { readonly staged: number; readonly unstaged: number; readonly untracked: number; readonly conflicts: number }
  readonly lines?: { readonly added: number; readonly removed: number }
}
export interface ScmComparison { readonly base: string; readonly added: number; readonly removed: number }
export interface ScmBranch { readonly name: string; readonly current: boolean; readonly upstream: string | null; readonly updated: string }
export interface ScmCommit { readonly hash: string; readonly short: string; readonly subject: string; readonly author: string; readonly when: string }
export interface ScmCommitDetail extends ScmCommit { readonly body: string; readonly date: string; readonly parents: number }
export interface ScmRunOutput { readonly code: number; readonly stdout: string; readonly stderr: string }
export interface ScmRunOptions { readonly timeoutMs?: number; readonly env?: Readonly<Record<string, string>> }
export type ScmRunner = (args: readonly string[], cwd: string, options?: ScmRunOptions) => Promise<ScmRunOutput>
export interface CommitContext { readonly stat: string; readonly files: string; readonly diff: string; readonly truncated: boolean; readonly recentSubjects: readonly string[] }

const LOCAL_TIMEOUT_MS = 20_000, REMOTE_TIMEOUT_MS = 120_000, MAX_OUTPUT_BYTES = 8 * 1024 * 1024, MAX_FILES_PER_GROUP = 2000
const XY_STATUS = new Set<string>(['M', 'A', 'D', 'R', 'C', 'T', 'U'])

export const defaultScmRunner: ScmRunner = async (args, cwd, options = {}) => {
  const proc = Bun.spawn(['git', ...GIT_NO_HOOKS_ARGS, ...args], {
    cwd, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe',
    env: sanitizedGitEnv(process.env, {
      GIT_ASKPASS: process.env.GIT_ASKPASS ?? '', SSH_ASKPASS: process.env.SSH_ASKPASS ?? '',
      GCM_INTERACTIVE: 'never', GIT_SSH_COMMAND: process.env.GIT_SSH_COMMAND ?? 'ssh -o BatchMode=yes',
      LC_ALL: 'C', ...options.env,
    }),
  })
  let timedOut = false
  const timer = setTimeout(() => { timedOut = true; proc.kill() }, options.timeoutMs ?? LOCAL_TIMEOUT_MS)
  timer.unref?.()
  try {
    const [stdout, stderr, code] = await Promise.all([readBoundedStream(proc.stdout, MAX_OUTPUT_BYTES), readBoundedStream(proc.stderr, MAX_OUTPUT_BYTES), proc.exited])
    return timedOut ? { code: 124, stdout, stderr: `git ${args[0] ?? ''} timed out` } : { code, stdout, stderr }
  } finally { clearTimeout(timer) }
}

export class ScmError extends Error {}

const failure = (output: ScmRunOutput, fallback: string): ScmError =>
  new ScmError((output.stderr.trim() || output.stdout.trim()).split('\n').filter(Boolean).slice(-4).join('\n') || fallback)

export function assertScmHash(hash: unknown): string {
  if (typeof hash !== 'string' || !/^[0-9a-f]{7,64}$/i.test(hash)) throw new ScmError('Choose a commit by its hash')
  return hash
}

export function assertScmPath(path: unknown): string {
  if (!isValidRepoRelativePath(path)) throw new ScmError('Choose a repository-relative file path without parent traversal')
  return path
}

export function assertScmPaths(paths: unknown): string[] {
  if (!Array.isArray(paths) || paths.length === 0) throw new ScmError('Choose at least one file')
  if (paths.length > 5000) throw new ScmError('Too many files in one request')
  return paths.map(assertScmPath)
}

export function parseNameStatus(stdout: string): ScmFile[] {
  const parts = stdout.split('\0'), files: ScmFile[] = []
  for (let i = 0; i < parts.length; i += 1) {
    const code = parts[i]
    if (!code) continue
    const kind = code[0]!
    if (kind === 'R' || kind === 'C') {
      const origPath = parts[i + 1] ?? '', path = parts[i + 2] ?? ''
      i += 2; if (path) files.push({ path, origPath, status: kind })
    } else {
      const path = parts[i + 1] ?? ''
      i += 1; if (path) files.push({ path, status: (XY_STATUS.has(kind) ? kind : 'M') as ScmFileStatus })
    }
  }
  return files
}

export function parseScmStatus(stdout: string, root: string, maxPerGroup = MAX_FILES_PER_GROUP): ScmStatus {
  const entries = stdout.split('\0')
  let branch: string | null = null, detached = false, hasHead = true, upstream: string | null = null, ahead = 0, behind = 0
  const staged: ScmFile[] = [], unstaged: ScmFile[] = [], untracked: ScmFile[] = [], conflicts: ScmFile[] = []
  const counts = { staged: 0, unstaged: 0, untracked: 0, conflicts: 0 }
  const add = (group: ScmFile[], key: keyof typeof counts, file: ScmFile) => { counts[key] += 1; if (group.length < maxPerGroup) group.push(file) }
  const splitFields = (entry: string, n: number) => {
    const head: string[] = []; let rest = entry
    for (let i = 0; i < n; i += 1) { const s = rest.indexOf(' '); if (s < 0) return { head: [...head, rest], rest: '' }; head.push(rest.slice(0, s)); rest = rest.slice(s + 1) }
    return { head, rest }
  }
  const toStatus = (c: string): ScmFileStatus => (XY_STATUS.has(c) ? c : 'M') as ScmFileStatus

  for (let i = 0; i < entries.length; i += 1) {
    const entry = entries[i]!
    if (!entry) continue
    if (entry.startsWith('# ')) {
      const [, key, ...val] = entry.split(' '), text = val.join(' ')
      if (key === 'branch.oid') hasHead = text !== '(initial)'
      else if (key === 'branch.head') { detached = text === '(detached)'; branch = detached ? null : text }
      else if (key === 'branch.upstream') upstream = text
      else if (key === 'branch.ab') { const m = /^\+(\d+) -(\d+)$/.exec(text); if (m) { ahead = Number(m[1]); behind = Number(m[2]) } }
      continue
    }
    const type = entry[0]
    if (type === '?') add(untracked, 'untracked', { path: entry.slice(2), status: '?' })
    else if (type === 'u') add(conflicts, 'conflicts', { path: splitFields(entry, 10).rest, status: 'U' })
    else if (type === '1' || type === '2') {
      const { head, rest } = splitFields(entry, type === '1' ? 8 : 9), xy = head[1] ?? '..', x = xy[0] ?? '.', y = xy[1] ?? '.'
      const origPath = type === '2' ? entries[++i] : undefined
      if (x !== '.') add(staged, 'staged', { path: rest, status: toStatus(x), ...(origPath && (x === 'R' || x === 'C') ? { origPath } : {}) })
      if (y !== '.') add(unstaged, 'unstaged', { path: rest, status: toStatus(y), ...(origPath && (y === 'R' || y === 'C') ? { origPath } : {}) })
    }
  }
  const truncated = counts.staged > staged.length || counts.unstaged > unstaged.length || counts.untracked > untracked.length || counts.conflicts > conflicts.length
  return { root, branch, detached, hasHead, upstream, ahead, behind, staged, unstaged, untracked, conflicts, truncated, counts }
}

export function parseNumstat(stdout: string): { added: number; removed: number } {
  let added = 0, removed = 0
  for (const entry of stdout.split('\0')) {
    const m = /^(\d+|-)\t(\d+|-)\t/.exec(entry)
    if (m) { if (m[1] !== '-') added += Number(m[1]); if (m[2] !== '-') removed += Number(m[2]) }
  }
  return { added, removed }
}

const locks = new Map<string, Promise<unknown>>()
function serialized<T>(root: string, work: () => Promise<T>): Promise<T> {
  const next = (locks.get(root) ?? Promise.resolve()).catch(() => {}).then(work)
  const settled = next.catch(() => {})
  locks.set(root, settled)
  void settled.then(() => { if (locks.get(root) === settled) locks.delete(root) })
  return next
}

export class GitScm {
  private constructor(readonly root: string, private readonly run: ScmRunner) {}

  static async open(cwd: string, run: ScmRunner = defaultScmRunner): Promise<GitScm | null> {
    let top: ScmRunOutput
    try { top = await run(['rev-parse', '--show-toplevel'], cwd) }
    catch (error) { throw new ScmError(`Could not run git: ${errorMessage(error)}`) }
    const root = top.code === 0 ? top.stdout.trim() : ''
    return root ? new GitScm(root, run) : null
  }

  private async git(args: readonly string[], fallback: string, options?: ScmRunOptions): Promise<string> {
    const out = await this.run(args, this.root, options)
    if (out.code !== 0) throw failure(out, fallback)
    return out.stdout
  }

  private mutate<T>(work: () => Promise<T>): Promise<T> { return serialized(this.root, work) }
  private async hasHead(): Promise<boolean> { return (await this.run(['rev-parse', '--verify', '-q', 'HEAD'], this.root)).code === 0 }

  async status(): Promise<ScmStatus> {
    const stdout = await this.git(['--no-optional-locks', 'status', '--porcelain=v2', '-z', '--branch', '--untracked-files=all'], 'git status failed')
    const status = parseScmStatus(stdout, this.root)
    if (!status.hasHead) return status
    const numstat = await this.git(['--no-optional-locks', 'diff', '--numstat', '-z', '--no-renames', '--no-ext-diff', 'HEAD', '--'], 'git diff --numstat failed')
    return { ...status, lines: parseNumstat(numstat) }
  }

  /** Tracked changes since this branch left the remote's default branch, committed or not. Null without a remote base. */
  async baseDiff(): Promise<ScmComparison | null> {
    if (!(await this.hasHead())) return null
    const head = await this.run(['symbolic-ref', '--quiet', '--short', 'refs/remotes/origin/HEAD'], this.root)
    for (const base of [...(head.code === 0 ? [head.stdout.trim()] : []), 'origin/main', 'origin/master']) {
      const fork = await this.run(['merge-base', `refs/remotes/${base}`, 'HEAD'], this.root)
      if (fork.code !== 0) continue
      const numstat = await this.git(['--no-optional-locks', 'diff', '--numstat', '-z', '--no-renames', '--no-ext-diff', fork.stdout.trim(), '--'], 'git diff --numstat failed')
      return { base, ...parseNumstat(numstat) }
    }
    return null
  }

  async diff(path: string, options: { staged?: boolean; untracked?: boolean } = {}): Promise<{ lines: readonly DiffLine[]; truncated: boolean }> {
    assertScmPath(path)
    const args = options.untracked
      ? ['diff', '--no-index', '--no-color', '--no-ext-diff', '--', '/dev/null', path]
      : ['--literal-pathspecs', 'diff', '--no-color', '--no-ext-diff', ...(options.staged ? ['--cached'] : []), '--', path]
    const out = await this.run(args, this.root)
    if (out.code !== 0 && !(options.untracked && out.code === 1)) throw failure(out, 'git diff failed')
    const { lines, truncated } = parseUnifiedDiff(out.stdout)
    return { lines, truncated }
  }

  async showCommit(hash: string): Promise<{ commit: ScmCommitDetail; files: ScmFile[] }> {
    assertScmHash(hash)
    const [meta, tree] = await Promise.all([
      this.git(['log', '-1', '--format=%H%x1f%h%x1f%s%x1f%an%x1f%cr%x1f%aD%x1f%P%x1f%b', hash, '--'], 'Could not read the commit'),
      this.git(['diff-tree', '-r', '-z', '--root', '-M', '--no-commit-id', '--name-status', '-m', '--first-parent', hash], "Could not list the commit's files"),
    ])
    const [full = '', short = '', subject = '', author = '', when = '', date = '', parents = '', body = ''] = meta.replace(/\n$/, '').split('\x1f')
    return { commit: { hash: full, short, subject, author, when, date, body: body.trim(), parents: parents.split(' ').filter(Boolean).length }, files: parseNameStatus(tree) }
  }

  async commitDiff(hash: string, path: string, origPath?: string): Promise<{ lines: readonly DiffLine[]; truncated: boolean }> {
    assertScmHash(hash); assertScmPath(path); if (origPath !== undefined) assertScmPath(origPath)
    const stdout = await this.git(['--literal-pathspecs', 'show', '--no-color', '--no-ext-diff', '--format=', '-M', '-m', '--first-parent', hash, '--', ...(origPath ? [origPath] : []), path], 'git show failed')
    const { lines, truncated } = parseUnifiedDiff(stdout)
    return { lines, truncated }
  }

  stage(paths: readonly string[]): Promise<void> { return this.mutate(async () => { await this.git(['--literal-pathspecs', 'add', '-A', '--', ...paths], 'Could not stage') }) }
  stageAll(): Promise<void> { return this.mutate(async () => { await this.git(['add', '-A'], 'Could not stage all changes') }) }

  async unstage(paths: readonly string[]): Promise<void> {
    const hasHead = await this.hasHead()
    return this.mutate(async () => {
      await this.git(hasHead ? ['--literal-pathspecs', 'restore', '--staged', '--', ...paths] : ['--literal-pathspecs', 'rm', '--cached', '-r', '-q', '--', ...paths], 'Could not unstage')
    })
  }

  async unstageAll(): Promise<void> {
    const hasHead = await this.hasHead()
    return this.mutate(async () => { await this.git(hasHead ? ['reset', '-q'] : ['rm', '--cached', '-r', '-q', '.'], 'Could not unstage all changes') })
  }

  async discard(paths: readonly string[]): Promise<void> {
    const untracked = new Set((await this.status()).untracked.map(f => f.path))
    const tracked = paths.filter(p => !untracked.has(p)), fresh = paths.filter(p => untracked.has(p))
    return this.mutate(async () => {
      if (tracked.length) await this.git(['--literal-pathspecs', 'restore', '--worktree', '--', ...tracked], 'Could not discard changes')
      if (fresh.length) await this.git(['--literal-pathspecs', 'clean', '-f', '-q', '--', ...fresh], 'Could not delete untracked files')
    })
  }

  async commit(message: string, options: { amend?: boolean; all?: boolean } = {}): Promise<ScmCommit> {
    const text = message.replace(/\r\n/g, '\n').trim()
    if (!text && !options.amend) throw new ScmError('Write a commit message first')
    return this.mutate(async () => {
      if (options.all) await this.git(['add', '-A'], 'Could not stage all changes')
      await this.git(['commit', '-q', ...(options.amend ? ['--amend'] : []), ...(text ? ['-m', text] : ['--no-edit'])], 'Commit failed')
      const [commit] = await this.logUnlocked(1)
      if (!commit) throw new ScmError('Committed, but the new commit could not be read back')
      return commit
    })
  }

  async branches(): Promise<ScmBranch[]> {
    const stdout = await this.git(['for-each-ref', '--sort=-committerdate', '--format=%(refname:short)%1f%(HEAD)%1f%(upstream:short)%1f%(committerdate:relative)', 'refs/heads'], 'Could not list branches')
    return stdout.split('\n').filter(Boolean).map(line => {
      const [name = '', head = '', upstream = '', updated = ''] = line.split('\x1f')
      return { name, current: head === '*', upstream: upstream || null, updated }
    })
  }

  async switchBranch(name: string, options: { create?: boolean } = {}): Promise<void> {
    const check = await this.run(['check-ref-format', '--branch', name], this.root)
    if (check.code !== 0 || name.startsWith('-')) throw new ScmError(`“${name}” is not a valid branch name`)
    return this.mutate(async () => { await this.git(['switch', ...(options.create ? ['-c'] : []), name], options.create ? 'Could not create the branch' : 'Could not switch branches') })
  }

  log(limit = 20): Promise<ScmCommit[]> { return this.logUnlocked(limit) }

  private async logUnlocked(limit: number): Promise<ScmCommit[]> {
    if (!(await this.hasHead())) return []
    const stdout = await this.git(['log', `-n${Math.max(1, Math.min(200, Math.trunc(limit)))}`, '--format=%H%x1f%h%x1f%s%x1f%an%x1f%cr'], 'Could not read history')
    return stdout.split('\n').filter(Boolean).map(line => {
      const [hash = '', short = '', subject = '', author = '', when = ''] = line.split('\x1f')
      return { hash, short, subject, author, when }
    })
  }

  fetch(): Promise<void> { return this.mutate(async () => { assertNotLocalOnly('git fetch'); await this.git(['fetch', '--prune'], 'Fetch failed', { timeoutMs: REMOTE_TIMEOUT_MS }) }) }
  pull(): Promise<void> { return this.mutate(async () => { assertNotLocalOnly('git pull'); await this.git(['pull', '--ff-only'], 'Pull failed', { timeoutMs: REMOTE_TIMEOUT_MS }) }) }

  async push(): Promise<void> {
    assertNotLocalOnly('git push')
    const current = await this.status()
    if (current.detached || !current.branch) throw new ScmError('Check out a branch before pushing')
    let remote: string | null = null
    if (!current.upstream) {
      const remotes = (await this.git(['remote'], 'Could not list remotes')).split('\n').filter(Boolean)
      if (!remotes.length) throw new ScmError('This repository has no remote to push to')
      remote = remotes.includes('origin') ? 'origin' : remotes[0]!
    }
    const branch = current.branch
    return this.mutate(async () => { await this.git(remote ? ['push', '-u', remote, branch] : ['push'], 'Push failed', { timeoutMs: REMOTE_TIMEOUT_MS }) })
  }

  async commitContext(maxDiffBytes = 80_000): Promise<CommitContext> {
    const indexPath = resolve(this.root, (await this.git(['rev-parse', '--git-path', 'index'], 'Could not locate the index')).trim())
    const scratch = await mkdtemp(join(tmpdir(), 'xerxes-scm-')), env = { GIT_INDEX_FILE: join(scratch, 'index') }
    try {
      await copyFile(indexPath, env.GIT_INDEX_FILE).catch(() => {})
      await this.git(['add', '-A'], 'Could not read the changes', { env })
      const [statOut, filesOut, full, recent] = await Promise.all([
        this.git(['diff', '--cached', '--no-color', '--stat=100'], 'git diff failed', { env }),
        this.git(['diff', '--cached', '--no-color', '--name-status', '-M'], 'git diff failed', { env }),
        this.git(['diff', '--cached', '--no-color', '--no-ext-diff', '-M', '-D', '-U2'], 'git diff failed', { env }),
        this.logUnlocked(12),
      ])
      const fullBytes = Buffer.from(full, 'utf8'), truncated = fullBytes.length > maxDiffBytes
      let end = maxDiffBytes
      if (truncated) while (end > 0 && (fullBytes[end]! & 0xc0) === 0x80) end -= 1
      return { stat: statOut.trim(), files: filesOut.trim(), diff: truncated ? fullBytes.subarray(0, end).toString('utf8') : full, truncated, recentSubjects: recent.map(c => c.subject) }
    } finally { await rm(scratch, { recursive: true, force: true }) }
  }
}

export function commitMessagePrompt(context: CommitContext): string {
  const style = context.recentSubjects.length
    ? `Recent commit subjects in this repository, newest first. Match their convention for the subject line (prefix, scope, tense, casing):\n${context.recentSubjects.map(s => `- ${s}`).join('\n')}`
    : 'Use a concise imperative subject line (e.g. "Fix token refresh race").'
  return [
    'Write a detailed git commit message for the change below. A reviewer reading only this message, months from now, should understand what changed and why without opening the diff.',
    '', style, '', 'Format:',
    '- Line 1: the subject, at most 72 characters, no trailing period. Name the actual change, not the activity ("remove retired TUI state modules", not "update files").',
    '- Line 2: blank.',
    '- Then an opening paragraph of 1-3 sentences: what the change does as a whole and why, as far as the diff shows it.',
    '- Then a blank line and a bulleted list ("- ") of the distinct changes, grouped by area or module. Each bullet names the concrete thing that changed — the function, command, type, config key, file or behavior — and what happened to it. Group related files into one bullet instead of listing files mechanically.',
    '- Call out anything a reviewer must know: behavior changes, removed or renamed APIs, new dependencies, schema or config changes, and tests added, removed or changed.',
    '- Scale to the change: a small fix gets 1-3 bullets, a large change 5-12. Only a truly trivial one-line change may omit the body.',
    '- Wrap body lines at 72 characters.', '', 'Rules:',
    '- Describe only what the diff and file list show. Do not invent motivation, tickets, benchmarks or co-authors; if the reason is not visible, describe the effect instead.',
    '- If the diff below is truncated, use the full file list and stat to cover the files it does not show.',
    '- Reply with the commit message only: no quotes, no code fences, no preamble.', '',
    'Changed files (name-status; everything this commit will include):', context.files || '(none listed)', '',
    'Stat:', context.stat || '(no stat)', '',
    `Diff${context.truncated ? ' (truncated — see the file list above for the rest)' : ''}:`, context.diff,
  ].join('\n')
}

export function cleanCommitMessage(text: string): string {
  let body = text.replace(/\r\n/g, '\n').trim()
  const fenced = /^```[\w-]*\n([\s\S]*?)\n```$/.exec(body)
  if (fenced) body = fenced[1]!.trim()
  body = body.replace(/^(?:commit message|message)\s*:\s*/i, '')
  if (/^(["'`]).*\1$/s.test(body) && !body.slice(1, -1).includes(body[0]!)) body = body.slice(1, -1).trim()
  return body.replace(/\n{3,}/g, '\n\n')
}
