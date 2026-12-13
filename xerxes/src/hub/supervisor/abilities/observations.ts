// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdtemp, mkdir, realpath, rm, statfs, symlink, utimes } from 'node:fs/promises'
import { freemem, loadavg, tmpdir, totalmem, uptime } from 'node:os'
import { isAbsolute, join, relative } from 'node:path'

import { AnchoredWorkspaceFiles, OversizedObservationFile } from './anchoredFiles.js'
import { boundedAbort, formatFileRevision, readBoundedStream, requireInt, type StreamBudget } from './storeUtils.js'

const MAX_BYTES = 64 * 1024, DIFF_STAT_MAX = 8 * 1024, DIFF_PATCH_MAX = 40 * 1024
const ARTIFACT_READ_MAX = 48 * 1024, JSON_BUDGET = 56 * 1024
const EMPTY_SHA1 = '4b825dc642cb6eb9a060e54bf8d69288fbee4904'
const EMPTY_SHA256 = '6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321'
const WIDTHS: ReadonlySet<number> = new Set([390, 768, 1280, 1440])
const PRIVATE = /(^|[/\\])(?:\.git|node_modules|\.env(?:\.[^/\\]*)?|\.ssh|credentials(?:\.[^/\\]*)?|id_rsa|id_ed25519)(?:$|[/\\])/i
const GIT_EXCLUDES: readonly string[] = ['.env*', 'credentials*', 'id_rsa*', 'id_ed25519*', '.ssh/**', '.git/**', 'node_modules/**']
  .map(p => `:(exclude,glob,icase)**/${p}`)
const SAFE_GIT_BASE: readonly string[] = [
  'git', '--no-pager', '-c', 'core.fsmonitor=false', '-c', 'protocol.allow=never',
  '-c', 'core.sshCommand=/usr/bin/false', '-c', 'core.askPass=/usr/bin/false', '-c', 'credential.helper=',
]
const SCRUBBED_GIT_ENV = {
  PATH: '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin', GIT_CONFIG_NOSYSTEM: '1', GIT_CONFIG_GLOBAL: '/dev/null',
  GIT_TERMINAL_PROMPT: '0', GIT_OPTIONAL_LOCKS: '0', GIT_NO_LAZY_FETCH: '1', GIT_ALLOW_PROTOCOL: '',
  GIT_SSH_COMMAND: '/usr/bin/false', GIT_ASKPASS: '/usr/bin/false', LC_ALL: 'C',
}

export interface ObservationHosts {
  readonly github?: (view: 'issues' | 'prs' | 'ci', signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly screenshot?: (width: number, signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
  readonly accelerators?: (signal?: AbortSignal) => Promise<Readonly<Record<string, unknown>>>
}

/** Fixed read-only argv only. No shell, pager, repository hooks, external diff or textconv. */
async function readCommand(argv: readonly string[], cwd: string, signal?: AbortSignal, allowNoMatch = false, maxBytes = MAX_BYTES) {
  signal?.throwIfAborted()
  const bounded = boundedAbort(signal, 5000)
  const proc = Bun.spawn([...argv], { cwd, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', env: SCRUBBED_GIT_ENV })
  const abort = () => { proc.kill('SIGKILL') }
  bounded.addEventListener('abort', abort, { once: true })
  if (bounded.aborted) abort()
  const budget: StreamBudget = { remaining: Math.max(1, Math.min(MAX_BYTES, maxBytes)), truncated: false }
  try {
    const [stdout, , exit] = await Promise.all([
      readBoundedStream(proc.stdout, budget, { onTruncate: abort }),
      readBoundedStream(proc.stderr, budget, { onTruncate: abort }),
      proc.exited,
    ])
    bounded.throwIfAborted()
    if (exit !== 0 && !(allowNoMatch && exit === 1) && !budget.truncated) {
      throw new Error(`Read command failed (${exit}); repository or host diagnostics were withheld to avoid exposing credentials`)
    }
    return { text: stdout.text, truncated: budget.truncated }
  } finally {
    bounded.removeEventListener('abort', abort)
    if (proc.exitCode === null) proc.kill('SIGKILL')
  }
}

function fitJson(text: string, overheadBytes: number, budget = JSON_BUDGET): { text: string; trimmed: boolean } {
  const allowed = Math.max(0, budget - overheadBytes)
  if (Buffer.byteLength(JSON.stringify(text)) <= allowed) return { text, trimmed: false }
  let lo = 0, hi = text.length
  while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (Buffer.byteLength(JSON.stringify(text.slice(0, mid))) <= allowed) lo = mid; else hi = mid - 1 }
  return { text: text.slice(0, lo), trimmed: true }
}

/** Workspace-local SEE implementation. Observations never grant mutation authority. */
export class WorkspaceObservations {
  private readonly files: AnchoredWorkspaceFiles
  constructor(private readonly root: string, private readonly hosts: ObservationHosts = {}) { this.files = new AnchoredWorkspaceFiles(root) }

  private path(p: string): string {
    if (p === '' || p.length > 4096 || /[\0\r\n]/.test(p)) throw new Error('Invalid workspace path')
    if (isAbsolute(p)) throw new Error('Workspace path must be relative to the workspace root (use "." for the root directory)')
    if (PRIVATE.test(p)) throw new Error('Refused workspace path (secrets require owner confirmation)')
    return p
  }

  private async fileRevision(safePath: string): Promise<string | undefined> {
    try { const info = await lstat(join(await realpath(this.root), safePath)); return info.isFile() && !info.isSymbolicLink() ? formatFileRevision(info) : undefined } catch { return undefined }
  }

  private async walkAnchored(
    startDir: string, maxDepth: number, signal: AbortSignal | undefined,
    shouldStop: () => boolean, onEntry: (child: string, kind: 'directory' | 'file') => Promise<boolean> | boolean,
  ): Promise<boolean> {
    let truncated = false
    const visit = async (dir: string, depth: number): Promise<void> => {
      signal?.throwIfAborted()
      if (depth > maxDepth || shouldStop()) { truncated = true; return }
      for (const e of (await this.files.list(this.path(dir))).sort((a, b) => a.name.localeCompare(b.name))) {
        signal?.throwIfAborted()
        if (shouldStop()) { truncated = true; return }
        const child = dir === '.' ? e.name : `${dir}/${e.name}`
        if (PRIVATE.test(child) || e.kind === 'symlink') continue
        if (e.kind === 'directory') { if (await onEntry(child, 'directory')) await visit(child, depth + 1); else { truncated = true; return } }
        else if (e.kind === 'file' && !(await onEntry(child, 'file'))) { truncated = true; return }
      }
    }
    await visit(startDir, 0)
    return truncated
  }

  async read(path: string, offset = 0, maxBytes = MAX_BYTES) {
    requireInt(offset, 0, Number.MAX_SAFE_INTEGER, 'offset'); requireInt(maxBytes, 1, MAX_BYTES, 'max_bytes')
    const safePath = this.path(path), { bytes, totalBytes } = await this.files.read(safePath, offset, maxBytes)
    if (bytes.includes(0)) throw new Error('Refused binary file')
    const revision = await this.fileRevision(safePath)
    return { text: new TextDecoder().decode(bytes), offset, next_offset: offset + bytes.length < totalBytes ? offset + bytes.length : null, total_bytes: totalBytes, ...(revision ? { revision } : {}), untrusted: true }
  }

  async list(path = '.', offset = 0, limit = 200) {
    requireInt(offset, 0, Number.MAX_SAFE_INTEGER, 'offset'); requireInt(limit, 1, 200, 'limit')
    const entries = (await this.files.list(this.path(path))).filter(e => !PRIVATE.test(e.name)).sort((a, b) => a.name.localeCompare(b.name))
    return { entries: entries.slice(offset, offset + limit), next_offset: offset + limit < entries.length ? offset + limit : null, untrusted: true }
  }

  async search(query: string, offset = 0, limit = 100, signal?: AbortSignal) {
    if (!query.trim() || query.length > 256) throw new Error('query must contain 1..256 characters')
    requireInt(offset, 0, 10000, 'offset'); requireInt(limit, 1, 100, 'limit')
    const hits: { path: string; line: number; text: string }[] = []
    let files = 0, scanned = 0, matched = 0, extraTrunc = false
    const walkTrunc = await this.walkAnchored('.', 20, signal, () => files >= 1000 || scanned >= 8 * 1024 * 1024 || hits.length > limit, async (child, kind) => {
      if (kind !== 'file') return true
      files++
      let opened: Awaited<ReturnType<AnchoredWorkspaceFiles['read']>>
      try { opened = await this.files.read(this.path(child), 0, Math.min(MAX_BYTES, 8 * 1024 * 1024 - scanned)) } catch (e) {
        if (e instanceof OversizedObservationFile) { extraTrunc = true; return true }; throw e
      }
      scanned += opened.bytes.length
      if (opened.totalBytes > opened.bytes.length) { extraTrunc = true; return true }
      if (opened.bytes.includes(0)) return true
      const lines = new TextDecoder().decode(opened.bytes).split('\n')
      for (let i = 0; i < lines.length; i++) {
        if (!lines[i]!.includes(query)) continue
        if (matched++ >= offset) hits.push({ path: child, line: i + 1, text: lines[i]!.slice(0, 500) })
        if (hits.length > limit) return false
      }
      return true
    })
    return { hits: hits.slice(0, limit), next_offset: hits.length > limit ? offset + limit : null, truncated: walkTrunc || extraTrunc, scanned_files: files, untrusted: true }
  }

  async glob(pattern: string, limit = 100, signal?: AbortSignal) {
    signal?.throwIfAborted()
    const norm = typeof pattern === 'string' ? pattern.trim() : ''
    if (!norm || norm.length > 256 || /[\0\r\n\\]/.test(norm)) throw new Error('glob pattern must contain 1..256 single-line POSIX characters')
    if (isAbsolute(norm) || norm.startsWith('/') || /^[A-Za-z]:/.test(norm)) throw new Error('glob pattern must be relative to the workspace root')
    if (norm.split('/').some(s => s === '..')) throw new Error('glob pattern must not contain parent directory traversal (..)')
    requireInt(limit, 1, 200, 'limit')
    let matcher: Bun.Glob
    try { matcher = new Bun.Glob(norm) } catch { throw new Error('Invalid glob pattern') }
    const found: string[] = []
    let scanned = 0
    let truncated = await this.walkAnchored('.', 20, signal, () => scanned >= 4_000 || found.length > limit, (child, kind) => {
      scanned++; if (kind === 'file' && matcher.match(child)) { found.push(child); if (found.length > limit) return false }; return true
    })
    const matches: string[] = []
    let used = Buffer.byteLength(JSON.stringify({ pattern: norm, matches: [], truncated: true, total_scanned: scanned, untrusted: true }), 'utf8')
    for (const item of found.slice(0, limit).sort((a, b) => a.localeCompare(b))) {
      const bytes = Buffer.byteLength(JSON.stringify(item), 'utf8') + 2
      if (used + bytes > JSON_BUDGET) { truncated = true; break }
      used += bytes; matches.push(item)
    }
    return { pattern: norm, matches, truncated: truncated || found.length > limit, total_scanned: scanned, untrusted: true }
  }

  private async withSafeGit<T>(
    signal: AbortSignal | undefined,
    run: (ctx: { readonly gitDir: string; readonly workTree: string; readonly cwd: string; readonly subtree: string; readonly emptyWorkTree: string; readonly format: 'sha1' | 'sha256'; readonly hasHead: boolean; readonly headSha: string | null }) => Promise<T>,
  ): Promise<T> {
    const root = await realpath(this.root)
    const cfg = await readCommand([...SAFE_GIT_BASE, 'config', '--no-includes', '--null', '--name-only', '--get-regexp', '^(filter\\..*|include\\..*|includeif\\..*)$'], root, signal, true)
    if (cfg.truncated || cfg.text !== '') throw new Error('Git observation refused unsafe repository configuration (filters/includes)')
    const meta = await readCommand([...SAFE_GIT_BASE, 'rev-parse', '--path-format=absolute', '--show-toplevel', '--absolute-git-dir', '--git-common-dir', '--show-object-format'], root, signal)
    const parts = meta.text.trim().split('\n'), [top, gitDirSrc, commonDir, format] = parts
    if (meta.truncated || parts.length !== 4 || !top || !gitDirSrc || !commonDir || (format !== 'sha1' && format !== 'sha256')) throw new Error('Git repository identity is unavailable')
    const subtree = relative(top, root)
    if (isAbsolute(subtree) || subtree === '..' || subtree.startsWith('../')) throw new Error('Workspace is outside its Git repository')
    const rev = (await readCommand([...SAFE_GIT_BASE, 'rev-parse', '--verify', '--quiet', 'HEAD'], root, signal, true)).text.trim()
    if (rev && !/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(rev)) throw new Error('Invalid Git HEAD identity')
    const temporary = await mkdtemp(join(tmpdir(), 'xerxes-git-observation-'))
    const gitDir = join(temporary, 'git'), emptyWorkTree = join(temporary, 'worktree')
    try {
      await mkdir(join(gitDir, 'refs'), { recursive: true })
      await mkdir(subtree ? join(emptyWorkTree, subtree) : emptyWorkTree, { recursive: true })
      await symlink(join(commonDir, 'objects'), join(gitDir, 'objects'), 'dir')
      await Bun.write(join(gitDir, 'HEAD'), rev ? `${rev}\n` : 'ref: refs/heads/unborn\n')
      await Bun.write(join(gitDir, 'config'), `[core]\nrepositoryformatversion = ${format === 'sha256' ? 1 : 0}\nbare = false\n${format === 'sha256' ? '[extensions]\nobjectformat = sha256\n' : ''}`)
      const indexPath = join(gitDirSrc, 'index'), index = Bun.file(indexPath)
      if (await index.exists()) {
        const st = await lstat(indexPath)
        if (st.size > 64 * 1024 * 1024) throw new Error('Git index exceeds observation budget')
        const copied = join(gitDir, 'index'), writer = Bun.file(copied).writer(), reader = index.stream().getReader()
        let bytes = 0
        try {
          while (true) {
            signal?.throwIfAborted()
            const chunk = await reader.read()
            if (chunk.done) break
            if ((bytes += chunk.value.byteLength) > 64 * 1024 * 1024) throw new Error('Git index exceeds observation budget')
            writer.write(chunk.value)
          }
        } finally { try { await reader.cancel() } finally { reader.releaseLock(); await writer.end() } }
        await utimes(copied, st.atime, new Date(Math.floor(st.mtimeMs)))
      }
      return await run({ gitDir, workTree: top, cwd: subtree ? join(top, subtree) : top, subtree, emptyWorkTree, format, hasHead: rev !== '', headSha: rev || null })
    } finally { await rm(temporary, { recursive: true, force: true }) }
  }

  async git(view: 'status' | 'log' | 'diff', signal?: AbortSignal) {
    const args = view === 'status' ? ['status', '--short', '--untracked-files=no', '--', '.']
      : view === 'log' ? ['log', '-30', '--format=%h %s', '--', '.']
        : view === 'diff' ? ['diff', '--no-ext-diff', '--no-textconv', '--', '.', ...GIT_EXCLUDES] : undefined
    if (!args) throw new Error('Unknown git observation')
    return await this.withSafeGit(signal, async ({ gitDir, workTree, cwd, headSha }) => {
      const result = await readCommand([...SAFE_GIT_BASE, `--git-dir=${gitDir}`, `--work-tree=${workTree}`, ...args], cwd, signal)
      return { ...result, ...(headSha ? { head_sha: headSha } : {}), untrusted: true }
    })
  }

  async diff(scope: 'working' | 'staged' | 'head' = 'working', signal?: AbortSignal) {
    if (scope !== 'working' && scope !== 'staged' && scope !== 'head') throw new Error('Unknown git diff scope; use working, staged or head')
    return await this.withSafeGit(signal, async ({ gitDir, workTree, cwd, subtree, emptyWorkTree, format, hasHead }) => {
      const wt = scope === 'staged' ? emptyWorkTree : workTree
      const effCwd = scope === 'staged' ? (subtree ? join(emptyWorkTree, subtree) : emptyWorkTree) : cwd
      const base = [...SAFE_GIT_BASE, `--git-dir=${gitDir}`, `--work-tree=${wt}`, 'diff']
      const scopeArgs = scope === 'staged' ? ['--cached'] : scope === 'head' ? [hasHead ? 'HEAD' : (format === 'sha256' ? EMPTY_SHA256 : EMPTY_SHA1)] : []
      const tail = ['--no-ext-diff', '--no-textconv', ...scopeArgs, '--', '.', ...GIT_EXCLUDES]
      const [statRes, patchRes] = await Promise.all([
        readCommand([...base, '--stat', ...tail], effCwd, signal, false, DIFF_STAT_MAX),
        readCommand([...base, ...tail], effCwd, signal, false, DIFF_PATCH_MAX),
      ])
      const statFit = fitJson(statRes.text, 512, DIFF_STAT_MAX + 1024)
      const patchFit = fitJson(patchRes.text, Buffer.byteLength(JSON.stringify({ scope, stat: statFit.text, patch: '', truncated: true, untrusted: true })))
      return { scope, stat: statFit.text, patch: patchFit.text, truncated: statRes.truncated || patchRes.truncated || statFit.trimmed || patchFit.trimmed, untrusted: true }
    })
  }

  private async collectArtifacts(dir: string, limit: number, entries: { path: string; kind: 'file' }[], state: { visited: number; truncated: boolean }) {
    if (await this.walkAnchored(dir, 10, undefined, () => state.visited >= 500 || entries.length > limit, (child, kind) => {
      state.visited++; if (kind === 'file') { entries.push({ path: child, kind: 'file' }); if (entries.length > limit) return false }; return true
    })) state.truncated = true
  }

  async artifacts(subpath?: string, limit = 50) {
    requireInt(limit, 1, 100, 'limit')
    const state = { visited: 0, truncated: false }, entries: { path: string; kind: 'file' }[] = []
    if (!subpath || subpath === '.') {
      const rootEntries = await this.files.list('.'), roots: string[] = []
      if (rootEntries.some(e => e.name === '.xerxes' && e.kind === 'directory') && (await this.files.list('.xerxes')).some(e => e.name === 'artifacts' && e.kind === 'directory')) roots.push('.xerxes/artifacts')
      if (rootEntries.some(e => e.name === 'docs' && e.kind === 'directory')) roots.push('docs')
      for (const dir of roots) { if (entries.length > limit || state.visited >= 500) { state.truncated = true; break }; await this.collectArtifacts(dir, limit, entries, state) }
      return { mode: 'list' as const, entries: entries.slice(0, limit), truncated: state.truncated || entries.length > limit, untrusted: true }
    }
    const safePath = this.path(subpath.length > 1 && subpath.endsWith('/') ? subpath.slice(0, -1) : subpath)
    if (safePath.includes('\\') || safePath.split('/').some(p => !p || p === '.' || p === '..')) throw new Error('Invalid artifacts subpath')
    if (safePath !== '.xerxes/artifacts' && !safePath.startsWith('.xerxes/artifacts/') && safePath !== 'docs' && !safePath.startsWith('docs/')) {
      throw new Error('Artifacts observation is restricted to .xerxes/artifacts and docs/')
    }
    if (safePath === '.xerxes/artifacts' || safePath === 'docs') {
      await this.collectArtifacts(safePath, limit, entries, state)
      return { mode: 'list' as const, subpath: safePath, entries: entries.slice(0, limit), truncated: state.truncated || entries.length > limit, untrusted: true }
    }
    try {
      const { bytes, totalBytes } = await this.files.read(safePath, 0, ARTIFACT_READ_MAX)
      if (bytes.includes(0)) throw new Error('Refused binary file')
      const fitted = fitJson(new TextDecoder().decode(bytes), Buffer.byteLength(JSON.stringify({ mode: 'read', path: safePath, text: '', total_bytes: totalBytes, truncated: true, untrusted: true })))
      return { mode: 'read' as const, path: safePath, text: fitted.text, total_bytes: totalBytes, truncated: bytes.length < totalBytes || fitted.trimmed, untrusted: true }
    } catch (error) {
      if (error instanceof OversizedObservationFile) throw error
      if (error instanceof Error && error.message === 'Only regular, non-hardlinked anchored files can be read') {
        try { await this.collectArtifacts(safePath, limit, entries, state) } catch { throw error }
        return { mode: 'list' as const, subpath: safePath, entries: entries.slice(0, limit), truncated: state.truncated || entries.length > limit, untrusted: true }
      }
      throw error
    }
  }

  async health(signal?: AbortSignal, view: 'all' | 'disk' = 'all') {
    signal?.throwIfAborted()
    const disk = await statfs(await realpath(this.root)), diskResult = { available_bytes: disk.bavail * disk.bsize, total_bytes: disk.blocks * disk.bsize }
    if (view === 'disk') return { disk: diskResult, untrusted: true }
    const processes = await readCommand(['/bin/ps', '-eo', 'pid,pcpu,pmem,comm'], this.root, signal, false, 32 * 1024)
    return {
      disk: diskResult, memory: { available_bytes: freemem(), total_bytes: totalmem() }, load: loadavg(), uptime_seconds: uptime(), processes,
      accelerators: this.hosts.accelerators ? await this.hosts.accelerators(signal) : { available: false, reason: 'No GPU/TPU observation host configured' }, untrusted: true,
    }
  }

  async github(view: 'issues' | 'prs' | 'ci', signal?: AbortSignal) {
    if (!['issues', 'prs', 'ci'].includes(view)) throw new Error('Unknown GitHub observation')
    if (!this.hosts.github) throw new Error('GitHub read host is not configured for this workspace')
    return await this.hosts.github(view, signal)
  }

  async screenshot(width: number, signal?: AbortSignal) {
    if (!WIDTHS.has(width)) throw new Error('Unsupported Xerxes screenshot width; use 390, 768, 1280 or 1440')
    if (!this.hosts.screenshot) throw new Error('Xerxes UI screenshot host is not configured for this workspace')
    return await this.hosts.screenshot(width, signal)
  }
}
