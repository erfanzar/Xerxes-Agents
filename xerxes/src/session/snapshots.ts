// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { readFileSync, statSync } from 'node:fs'
import { chmod, lstat, mkdir, open, readFile, rename, rm, stat, writeFile } from 'node:fs/promises'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'

import { xerxesHome } from '../daemon/paths.js'

const GIT_COMMAND_TIMEOUT_MS = 30_000
const REPOSITORY_LOCK_STALE_MS = 60_000
const REPOSITORY_LOCK_WAIT_MS = 2
const LEGACY_RECORD_FIELDS = 5
const MAX_RECORDS_CACHE = 128
const MAX_ENSURED_REPOS = 128

const repositoryOperations = new Map<string, Promise<void>>()
const recordsCache = new Map<string, { readonly mtimeMs: number; readonly size: number; readonly ino: number; readonly records: readonly SnapshotRecord[] }>()
const ensuredRepos = new Set<string>()

const SHADOW_EXCLUDE_PATTERNS = [
  '.xerxes/snapshots/**', '.env*', '*.pem', '*.key', '*credentials*', '*secret*',
  'id_rsa*', '.ssh/**', '.npmrc', '.netrc', '*.p12', '*.keystore', 'kubeconfig*',
] as const

export interface SnapshotRecord {
  readonly commitSha: string; readonly createdAt: string; readonly id: string; readonly label: string
  readonly sessionId?: string; readonly turnIndex?: number; readonly workspaceDir: string
}
export interface SnapshotRestoreAttempt {
  readonly id: string; readonly targetId: string; readonly backupId: string; readonly path: string | null
  readonly phase: 'prepared' | 'completed' | 'failed' | 'recovered' | 'reverted'; readonly updatedAt: string; readonly error?: string
}
export interface SnapshotLink { readonly sessionId?: string; readonly turnIndex?: number }
export interface SnapshotManagerOptions { readonly shadowRoot?: string }
export interface SnapshotPruneOptions { readonly keep?: number }
export interface SnapshotRestoreResult { readonly path: string; readonly previous: SnapshotRecord; readonly snapshot: SnapshotRecord }

export class SnapshotManager {
  readonly workspaceDirectory: string
  private readonly recordsPath: string
  private readonly shadowRoot: string

  constructor(workspaceDirectory: string, options: SnapshotManagerOptions = {}) {
    this.workspaceDirectory = resolve(workspaceDirectory)
    this.shadowRoot = resolve(options.shadowRoot ?? join(xerxesHome(), 'snapshots'))
    this.recordsPath = join(this.shadowDirectory, '_records.txt')
  }

  get shadowDirectory(): string {
    return join(this.shadowRoot, createHash('sha1').update(this.workspaceDirectory).digest('hex').slice(0, 12))
  }

  get(ref: string): SnapshotRecord | undefined {
    if (!ref) return undefined
    const records = this.list()
    const exact = records.find(r => r.id === ref || r.label === ref)
    if (exact || ref.length < 4) return exact
    const matches = records.filter(r => r.commitSha.startsWith(ref))
    if (matches.length > 1) throw new Error(`ambiguous snapshot ref: ${ref} matches ${matches.length} snapshots`)
    return matches[0]
  }

  list(): SnapshotRecord[] {
    const info = statSync(this.recordsPath, { throwIfNoEntry: false })
    if (!info) { recordsCache.delete(this.recordsPath); return [] }
    const cached = recordsCache.get(this.recordsPath)
    if (cached && cached.mtimeMs === info.mtimeMs && cached.size === info.size && cached.ino === info.ino) return [...cached.records]
    const records = parseRecordText(readFileSync(this.recordsPath, 'utf8'))
    cacheRecords(this.recordsPath, { mtimeMs: info.mtimeMs, size: info.size, ino: info.ino, records })
    return [...records]
  }

  listForSession(sessionId: string): SnapshotRecord[] { return sessionId ? this.list().filter(r => r.sessionId === sessionId) : [] }
  getForTurn(sessionId: string, turnIndex: number): SnapshotRecord | undefined { return this.listForSession(sessionId).filter(r => r.turnIndex === turnIndex).at(-1) }
  async prune(options: SnapshotPruneOptions = {}): Promise<number> { return this.serializeRepositoryOperation(() => this.pruneUnlocked(options)) }
  async reset(): Promise<void> { await this.serializeRepositoryOperation(() => this.resetUnlocked()) }
  async rollback(ref: string, revision?: string): Promise<SnapshotRecord> { return this.serializeRepositoryOperation(() => this.rollbackUnlocked(ref, revision)) }
  async snapshot(label = '', link: SnapshotLink = {}): Promise<SnapshotRecord> { return this.serializeRepositoryOperation(() => this.snapshotUnlocked(label, link)) }
  async restoreFile(ref: string, filePath: string, revision?: string): Promise<SnapshotRestoreResult> { return this.serializeRepositoryOperation(() => this.restoreFileUnlocked(ref, filePath, revision)) }
  async diff(ref: string, reverse = false): Promise<string> { return (await this.preview(ref, reverse)).diff }
  async runGit(args: readonly string[]): Promise<string> { return this.serializeRepositoryOperation(() => this.runGitUnlocked(args)) }

  private async pruneUnlocked(options: SnapshotPruneOptions): Promise<number> {
    const keep = options.keep ?? 100
    if (!Number.isInteger(keep) || keep < 0) throw new RangeError('keep must be a non-negative integer')
    const records = this.list()
    if (records.length <= keep) return 0
    const pinned = new Set((await this.restoreAttempts()).filter(a => a.phase === 'prepared' || a.phase === 'failed').flatMap(a => [a.targetId, a.backupId]))
    const ordinary = new Set((keep === 0 ? [] : records.slice(-keep)).map(r => r.id))
    const retained = records.filter(r => ordinary.has(r.id) || pinned.has(r.id))
    if (retained.length === 0) { await this.resetUnlocked(); return records.length }
    const rewritten: SnapshotRecord[] = []
    let parent: string | undefined
    for (const r of retained) {
      const tree = (await this.runGitUnlocked(['rev-parse', `${r.commitSha}^{tree}`])).trim()
      parent = (await this.runGitUnlocked(['commit-tree', tree, '-m', r.label || `snapshot-${r.createdAt}`, ...(parent ? ['-p', parent] : [])])).trim()
      rewritten.push({ ...r, commitSha: parent })
    }
    if (parent) await this.runGitUnlocked(['update-ref', 'HEAD', parent])
    await this.runGitUnlocked(['reflog', 'expire', '--expire=now', '--all']).catch(() => '')
    await this.runGitUnlocked(['gc', '--prune=now', '--quiet'])
    await this.writeTextAtomically(this.recordsPath, rewritten.map(recordLine).join('\n'))
    return records.length - retained.length
  }

  private async resetUnlocked(): Promise<void> {
    recordsCache.delete(this.recordsPath)
    for (const k of ensuredRepos) if (k.startsWith(`${this.shadowDirectory}\0`)) ensuredRepos.delete(k)
    await rm(this.shadowDirectory, { recursive: true, force: true })
  }

  private async rollbackUnlocked(ref: string, revision?: string): Promise<SnapshotRecord> {
    const record = this.get(ref)
    if (!record) throw new Error(`snapshot not found: ${ref}`)
    await this.ensureRepository()
    await this.preflightRestorePaths((await this.runGitUnlocked(['ls-tree', '-r', '--name-only', '-z', record.commitSha])).split('\0').filter(Boolean))
    const previous = await this.snapshotUnlocked(`pre-rollback:${record.id}`)
    if (revision !== undefined) {
      const tree = (await this.runGitUnlocked(['rev-parse', `${previous.commitSha}^{tree}`])).trim()
      if (revision !== restoreRevision(record.commitSha, tree)) {
        throw new Error('Snapshot preview is stale or belongs to another target; preview again before restoring. Workspace files were not changed.')
      }
    }
    const removed = (await this.runGitUnlocked(['diff', '--name-only', '--no-renames', '--diff-filter=D', '-z', previous.commitSha, record.commitSha, '--', '.'])).split('\0').filter(Boolean)
    await this.preflightRestorePaths(removed)
    await this.withRestoreAttempt(record, previous, null, async () => {
      await this.runGitUnlocked(['read-tree', record.commitSha])
      await this.runGitUnlocked(['checkout-index', '-f', '-a'])
      for (const p of removed) {
        const cur = await lstat(join(this.workspaceDirectory, this.workspaceRelativePath(p))).catch(e => hasErrorCode(e, 'ENOENT') ? undefined : Promise.reject(e))
        if (!cur) continue
        if (cur.isDirectory()) throw new Error(`Restore cleanup refused a directory at ${p}; backup ${previous.id} preserves the prior files`)
        await this.runGitUnlocked(['clean', '-f', '--', `:(literal)${p}`])
      }
    })
    return record
  }

  private async snapshotUnlocked(label = '', link: SnapshotLink = {}): Promise<SnapshotRecord> {
    await this.ensureRepository()
    await this.runGitUnlocked(['add', '-A'])
    await this.runGitUnlocked(['commit', '--allow-empty', '-m', label || `snapshot-${new Date().toISOString()}`])
    const commitSha = (await this.runGitUnlocked(['rev-parse', 'HEAD'])).trim()
    const turn = link.turnIndex
    const record: SnapshotRecord = {
      id: randomUUID().replaceAll('-', '').slice(0, 12), label, commitSha,
      createdAt: new Date().toISOString(), workspaceDir: this.workspaceDirectory,
      ...(link.sessionId ? { sessionId: link.sessionId } : {}),
      ...(turn !== undefined && Number.isInteger(turn) && turn >= 0 ? { turnIndex: turn } : {}),
    }
    const existing = await readFile(this.recordsPath, 'utf8').catch(e => hasErrorCode(e, 'ENOENT') ? '' : Promise.reject(e))
    await this.writeTextAtomically(this.recordsPath, `${existing}${existing && !existing.endsWith('\n') ? '\n' : ''}${recordLine(record)}\n`)
    return record
  }

  private async restoreFileUnlocked(ref: string, filePath: string, revision?: string): Promise<SnapshotRestoreResult> {
    const record = this.get(ref)
    if (!record) throw new Error(`snapshot not found: ${ref}`)
    const path = this.workspaceRelativePath(filePath)
    await this.ensureRepository()
    const targetEntry = await this.fileEntry(record.commitSha, path)
    if (!targetEntry && revision === undefined) throw new Error(`snapshot ${record.id} does not track ${path}`)
    await this.preflightRestorePaths([path])
    const previous = await this.snapshotUnlocked(`pre-restore:${record.id}`)
    if (revision !== undefined) {
      const currentEntry = await this.fileEntry(previous.commitSha, path)
      if (revision !== fileRestoreRevision(record.commitSha, path, currentEntry)) throw new Error('Snapshot file preview is stale; preview this file again. Workspace files were not changed.')
      if (!targetEntry && !currentEntry) throw new Error('File is absent from both captured trees')
    }
    await this.withRestoreAttempt(record, previous, path, async () => {
      if (targetEntry) await this.runGitUnlocked(['checkout', record.commitSha, '--', `:(literal)${path}`])
      else {
        await this.preflightRestorePaths([path])
        await rm(join(this.workspaceDirectory, path), { force: true })
        await this.runGitUnlocked(['update-index', '--force-remove', '--', path])
      }
    })
    return { path, previous, snapshot: record }
  }

  async preview(ref: string, reverse = true, filePath?: string): Promise<{ snapshot: SnapshotRecord; revision: string; diff: string; files: string[]; action?: 'restore' | 'remove' }> {
    return this.serializeRepositoryOperation(async () => {
      const record = this.get(ref)
      if (!record) throw new Error(`snapshot not found: ${ref}`)
      await this.ensureRepository()
      const index = join(this.shadowDirectory, `preview-${randomUUID()}.index`)
      try {
        await this.runGitUnlocked(['read-tree', 'HEAD'], index)
        await this.runGitUnlocked(['add', '-A'], index)
        const tree = (await this.runGitUnlocked(['write-tree'], index)).trim()
        const path = filePath === undefined ? undefined : this.workspaceRelativePath(filePath)
        const files = (await this.runGitUnlocked(['diff', '--no-renames', '--name-only', '-z', record.commitSha, tree, '--', '.'], index)).split('\0').filter(Boolean)
        const targetEntry = path === undefined ? undefined : await this.fileEntry(record.commitSha, path)
        const currentEntry = path === undefined ? undefined : await this.fileEntry(tree, path)
        if (path !== undefined && !targetEntry && !currentEntry) throw new Error('File is absent from both captured trees')
        const diff = await this.runGitUnlocked([
          'diff', '--no-ext-diff', '--no-textconv', '--no-renames', '--binary', ...(reverse ? ['-R'] : []),
          record.commitSha, tree, '--', path === undefined ? '.' : `:(literal)${path}`,
        ], index, 2 * 1024 * 1024)
        return {
          snapshot: record,
          revision: path === undefined ? restoreRevision(record.commitSha, tree) : fileRestoreRevision(record.commitSha, path, currentEntry!),
          diff, files, ...(path === undefined ? {} : { action: targetEntry ? 'restore' as const : 'remove' as const }),
        }
      } finally { await rm(index, { force: true }); await rm(`${index}.lock`, { force: true }) }
    })
  }

  async restoreAttempts(): Promise<SnapshotRestoreAttempt[]> {
    const filename = join(this.shadowDirectory, '_restore-attempts.json')
    const info = await stat(filename).catch(e => hasErrorCode(e, 'ENOENT') ? undefined : Promise.reject(e))
    if (!info) return []
    if (info.size > 512_000) throw new Error('Restore recovery journal exceeds its size limit')
    const parsed: unknown = JSON.parse(await readFile(filename, 'utf8'))
    if (!Array.isArray(parsed) || parsed.length > 256) throw new Error('Invalid restore recovery journal')
    return parsed.map((v: unknown) => {
      if (!v || typeof v !== 'object') throw new Error('Invalid restore recovery record')
      const r = v as Record<string, unknown>
      if (typeof r.id !== 'string' || typeof r.targetId !== 'string' || typeof r.backupId !== 'string' || typeof r.updatedAt !== 'string'
        || (r.path !== null && typeof r.path !== 'string') || !['prepared', 'completed', 'failed', 'recovered', 'reverted'].includes(String(r.phase))
        || (r.error !== undefined && typeof r.error !== 'string')) throw new Error('Invalid restore recovery record')
      return r as unknown as SnapshotRestoreAttempt
    })
  }

  private async saveRestoreAttempts(rows: SnapshotRestoreAttempt[]): Promise<void> {
    const filename = join(this.shadowDirectory, '_restore-attempts.json'), tmp = `${filename}.${randomUUID()}`, body = JSON.stringify(rows)
    if (rows.length > 256 || Buffer.byteLength(body) > 512_000) throw new Error('Restore recovery journal exceeds its size limit')
    try {
      const file = await open(tmp, 'wx', 0o600)
      try { await file.writeFile(body); await file.sync() } finally { await file.close() }
      await rename(tmp, filename)
      if (process.platform !== 'win32') { const dir = await open(this.shadowDirectory, 'r'); try { await dir.sync() } finally { await dir.close() } }
    } finally { await rm(tmp, { force: true }) }
  }

  private async withRestoreAttempt(target: SnapshotRecord, backup: SnapshotRecord, path: string | null, mutation: () => Promise<void>): Promise<void> {
    const history = await this.restoreAttempts()
    const unresolved = history.filter(r => r.phase === 'prepared' || r.phase === 'failed')
    const recovering = unresolved.some(r => r.backupId === target.id && (path === null || r.path === path))
    if (unresolved.length >= 128 && !recovering) throw new Error('Too many unresolved restore attempts; review recovery records before restoring')
    const pending = recovering ? unresolved.filter(r => r.targetId !== target.id || r.path !== path) : unresolved
    const completed = history.filter(r => r.phase === 'completed' || r.phase === 'recovered' || r.phase === 'reverted')
    const keepCompleted = Math.max(0, Math.min(100, 255 - pending.length))
    const rows = [...(keepCompleted ? completed.slice(-keepCompleted) : []), ...pending]
    const attempt: SnapshotRestoreAttempt = { id: randomUUID(), targetId: target.id, backupId: backup.id, path, phase: 'prepared', updatedAt: new Date().toISOString() }
    await this.saveRestoreAttempts([...rows, attempt])
    try {
      await mutation()
      const now = new Date().toISOString()
      await this.saveRestoreAttempts([
        ...rows.map(r => r.backupId === target.id && (path === null || r.path === path) ? { ...r, phase: 'recovered' as const, updatedAt: now } : r),
        { ...attempt, phase: 'completed', updatedAt: now },
      ])
    } catch (cause) {
      const msg = cause instanceof Error ? cause.message : String(cause)
      let recoveryError = ''
      try {
        const conflicts = await this.reverseFailedRestore(target, backup, path)
        if (conflicts.length) recoveryError = `${conflicts.length} file(s) need review: ${conflicts.slice(0, 20).join(', ')}`
      } catch (e) { recoveryError = e instanceof Error ? e.message : String(e) }
      const detail = recoveryError ? `${msg}; automatic reversal incomplete: ${recoveryError}` : `${msg}; original captured files restored automatically`
      try { await this.saveRestoreAttempts([...rows, { ...attempt, phase: recoveryError ? 'failed' : 'reverted', updatedAt: new Date().toISOString(), error: detail.slice(0, 2000) }]) }
      catch (je) { throw new AggregateError([cause, je], `Restore outcome uncertain; backup ${backup.id}, attempt ${attempt.id}. Recovery journal update also failed.`) }
      throw new Error(`Restore failed; ${recoveryError ? 'workspace may be partially changed' : 'original captured files restored automatically'}. Review backup ${backup.id} (attempt ${attempt.id}): ${detail}`, { cause })
    }
  }

  private async reverseFailedRestore(target: SnapshotRecord, backup: SnapshotRecord, path: string | null): Promise<string[]> {
    const paths = path === null ? (await this.runGitUnlocked(['diff', '--name-only', '--no-renames', '-z', backup.commitSha, target.commitSha, '--', '.'])).split('\0').filter(Boolean) : [path]
    const index = join(this.shadowDirectory, `reversal-${randomUUID()}.index`), conflicts: string[] = [], deadline = Date.now() + 10_000
    try {
      for (const candidate of paths) {
        if (Date.now() > deadline) { conflicts.push(candidate); continue }
        try {
          await this.preflightRestorePaths([candidate])
          const before = await this.fileEntry(backup.commitSha, candidate)
          const intended = await this.fileEntry(target.commitSha, candidate)
          const current = await this.currentFileEntry(backup.commitSha, candidate, index)
          if (current === before) continue
          if (current !== intended) { conflicts.push(candidate); continue }
          await this.preflightRestorePaths([candidate])
          if (before) await this.runGitUnlocked(['checkout', backup.commitSha, '--', `:(literal)${candidate}`])
          else { await rm(join(this.workspaceDirectory, candidate), { force: true }); await this.runGitUnlocked(['update-index', '--force-remove', '--', candidate]) }
          if (await this.currentFileEntry(backup.commitSha, candidate, index) !== before) conflicts.push(candidate)
        } catch { conflicts.push(candidate) }
      }
      return conflicts
    } finally { await rm(index, { force: true }); await rm(`${index}.lock`, { force: true }) }
  }

  private async currentFileEntry(base: string, path: string, index: string): Promise<string> {
    if (!(await lstat(join(this.workspaceDirectory, path)).catch(e => hasErrorCode(e, 'ENOENT') ? undefined : Promise.reject(e)))) return ''
    await this.runGitUnlocked(['read-tree', base], index)
    await this.runGitUnlocked(['add', '-A', '--', `:(literal)${path}`], index)
    return this.fileEntry((await this.runGitUnlocked(['write-tree'], index)).trim(), path)
  }

  private async fileEntry(tree: string, path: string): Promise<string> {
    const entry = await this.runGitUnlocked(['ls-tree', '-z', tree, '--', `:(literal)${path}`])
    if (entry && !/^(100644|100755|120000) blob /.test(entry)) throw new Error('Selected snapshot path is not a file or symlink')
    return entry
  }

  private async runGitUnlocked(args: readonly string[], indexFile?: string, maxOutputBytes?: number): Promise<string> {
    const env: Record<string, string | undefined> = { ...process.env }
    for (const k of Object.keys(env)) if (k.startsWith('GIT_')) delete env[k]
    if (indexFile !== undefined) env.GIT_INDEX_FILE = indexFile
    env.GIT_DIR = join(this.shadowDirectory, '.git'); env.GIT_WORK_TREE = this.workspaceDirectory
    env.GIT_AUTHOR_NAME = env.GIT_COMMITTER_NAME = 'xerxes-snapshot'
    env.GIT_AUTHOR_EMAIL = env.GIT_COMMITTER_EMAIL = 'snapshots@xerxes'
    return runGitProcess(args, { ...(maxOutputBytes === undefined ? {} : { maxOutputBytes }), cwd: this.workspaceDirectory, env })
  }

  private async serializeRepositoryOperation<T>(operation: () => Promise<T>): Promise<T> {
    const key = this.shadowDirectory, previous = repositoryOperations.get(key) ?? Promise.resolve()
    let release!: () => void
    const current = new Promise<void>(r => { release = r })
    repositoryOperations.set(key, current)
    await previous.catch(() => undefined)
    try { return await withRepositoryLock(`${key}.lock`, operation) } finally { release(); if (repositoryOperations.get(key) === current) repositoryOperations.delete(key) }
  }

  private async preflightRestorePaths(paths: readonly string[]): Promise<void> {
    const checkedParents = new Set<string>()
    for (const path of paths) {
      const parts = path.split('/')
      if (isAbsolute(path) || parts.some(p => !p || p === '.' || p === '..')) throw new Error(`Unsafe snapshot path: ${path}`)
      let cur = this.workspaceDirectory
      for (let i = 0; i < parts.length; i += 1) {
        cur = join(cur, parts[i]!)
        const leaf = i === parts.length - 1
        if (!leaf && checkedParents.has(cur)) continue
        const info = await lstat(cur).catch(e => hasErrorCode(e, 'ENOENT') ? undefined : Promise.reject(e))
        if (!info) break
        if (!leaf && !info.isDirectory()) throw new Error(`Restore refused: ancestor of ${path} is not a real directory. Workspace files were not changed.`)
        if (leaf && !info.isFile() && !info.isSymbolicLink()) throw new Error(`Restore refused: ${path} is a directory or special file. Workspace files were not changed.`)
        if (!leaf) checkedParents.add(cur)
      }
    }
  }

  private workspaceRelativePath(candidate: string): string {
    if (!candidate.trim()) throw new Error('a file path is required')
    const rel = relative(this.workspaceDirectory, resolve(this.workspaceDirectory, candidate))
    if (!rel || rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) throw new Error(`path escapes the snapshot workspace: ${candidate}`)
    return rel.split(sep).join('/')
  }

  private async ensureRepository(): Promise<void> {
    const gitDir = join(this.shadowDirectory, '.git')
    const cacheKey = `${this.shadowDirectory}\0${this.workspaceDirectory}\0${this.shadowRoot}\0${xerxesHome()}`
    if (ensuredRepos.has(cacheKey) && (await stat(gitDir).catch(() => undefined))?.isDirectory()) return
    if (!(await stat(gitDir).catch(() => undefined))?.isDirectory()) {
      await mkdir(this.shadowDirectory, { recursive: true, mode: 0o700 })
      await chmod(this.shadowDirectory, 0o700)
      await runGitProcess(['init', '--bare', '--quiet', '--initial-branch', 'main', gitDir], { cwd: this.workspaceDirectory, env: { ...process.env } })
    }
    const infoDir = join(gitDir, 'info'), excludePath = join(infoDir, 'exclude')
    await mkdir(infoDir, { recursive: true })
    const existing = await readFile(excludePath, 'utf8').catch(e => hasErrorCode(e, 'ENOENT') ? '' : Promise.reject(e))
    const present = new Set(existing.split(/\r?\n/))
    const statePatterns = [this.shadowRoot, xerxesHome()].flatMap(root => {
      const rel = relative(this.workspaceDirectory, root)
      return !rel || rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel) ? [] : [`/${rel.split(sep).join('/').replace(/[\\*?\[\]]/gu, '\\$&')}/`]
    })
    const missing = [...SHADOW_EXCLUDE_PATTERNS, ...statePatterns].filter(p => !present.has(p))
    if (missing.length > 0) await writeFile(excludePath, `${existing}${existing && !existing.endsWith('\n') ? '\n' : ''}${missing.join('\n')}\n`, 'utf8')
    if (ensuredRepos.size >= MAX_ENSURED_REPOS) { const oldest = ensuredRepos.keys().next().value; if (oldest !== undefined) ensuredRepos.delete(oldest) }
    ensuredRepos.add(cacheKey)
  }

  private async writeTextAtomically(path: string, content: string): Promise<void> {
    await mkdir(dirname(path), { recursive: true })
    const tmp = `${path}.${process.pid}.${randomUUID()}.tmp`
    try { await writeFile(tmp, content, 'utf8'); await rename(tmp, path) }
    catch (error) { await rm(tmp, { force: true }); throw error }
    const info = await stat(path).catch(() => undefined)
    if (info) cacheRecords(path, { mtimeMs: info.mtimeMs, size: info.size, ino: info.ino, records: parseRecordText(content) })
    else recordsCache.delete(path)
  }
}

function cacheRecords(path: string, entry: { readonly mtimeMs: number; readonly size: number; readonly ino: number; readonly records: readonly SnapshotRecord[] }): void {
  recordsCache.delete(path); recordsCache.set(path, entry)
  if (recordsCache.size > MAX_RECORDS_CACHE) { const oldest = recordsCache.keys().next().value; if (oldest !== undefined) recordsCache.delete(oldest) }
}

function parseRecordText(text: string): SnapshotRecord[] {
  const out: SnapshotRecord[] = []
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim()) continue
    const parts = line.split('\t')
    if (parts.length < LEGACY_RECORD_FIELDS) continue
    const [id, label, commitSha, createdAt, workspaceDir, sessionId, turnIndex] = parts
    if (!id || label === undefined || !commitSha || !createdAt || !workspaceDir) continue
    const parsed = turnIndex && turnIndex.trim() !== '' ? Number(turnIndex) : Number.NaN
    const turn = Number.isInteger(parsed) && parsed >= 0 ? parsed : undefined
    out.push({ id, label, commitSha, createdAt, workspaceDir, ...(sessionId ? { sessionId } : {}), ...(turn === undefined ? {} : { turnIndex: turn }) })
  }
  return out
}

const recordLine = (r: SnapshotRecord): string =>
  [r.id, r.label, r.commitSha, r.createdAt, r.workspaceDir, r.sessionId ?? '', r.turnIndex === undefined ? '' : String(r.turnIndex)]
    .map(f => f.replaceAll(/[\t\r\n]/g, ' ')).join('\t')

async function withRepositoryLock<T>(path: string, operation: () => Promise<T>): Promise<T> {
  await mkdir(dirname(path), { recursive: true, mode: 0o700 })
  let handle: Awaited<ReturnType<typeof open>>
  for (;;) {
    try { handle = await open(path, 'wx', 0o600); break } catch (e) {
      if (!hasErrorCode(e, 'EEXIST')) throw e
      await recoverStaleRepositoryLock(path)
      await Bun.sleep(REPOSITORY_LOCK_WAIT_MS)
    }
  }
  try { await handle.writeFile(`${process.pid}\n`, 'utf8'); return await operation() }
  finally { await handle.close(); await rm(path, { force: true }) }
}

async function recoverStaleRepositoryLock(path: string): Promise<void> {
  let lockStat: Awaited<ReturnType<typeof stat>>, pid: number
  try { lockStat = await stat(path); pid = Number.parseInt((await readFile(path, 'utf8')).trim(), 10) } catch { return }
  if (Number.isSafeInteger(pid) && pid > 0) {
    try { process.kill(pid, 0); return } catch (e) { if (!hasErrorCode(e, 'ESRCH')) return }
  } else if (Date.now() - lockStat.mtimeMs < REPOSITORY_LOCK_STALE_MS) return
  const abandoned = `${path}.stale-${process.pid}-${randomUUID()}`
  try { await rename(path, abandoned); await rm(abandoned, { force: true }) }
  catch (e) { if (!hasErrorCode(e, 'ENOENT')) throw e }
}

const hasErrorCode = (e: unknown, code: string): boolean =>
  typeof e === 'object' && e !== null && 'code' in e && (e as { readonly code?: unknown }).code === code

function runGitProcess(
  args: readonly string[],
  options: { readonly cwd: string; readonly env: Record<string, string | undefined>; readonly maxOutputBytes?: number },
): Promise<string> {
  return new Promise((resolveOut, reject) => {
    const child = spawn('git', [...args], { cwd: options.cwd, env: options.env, stdio: ['ignore', 'pipe', 'pipe'] })
    const outLimit = options.maxOutputBytes ?? 16 * 1024 * 1024, errLimit = 64 * 1024
    const outChunks: Buffer[] = [], errChunks: Buffer[] = []
    let outSize = 0, errSize = 0, settled = false, timedOut = false
    let exitCode: number | null | undefined, outEnded = false, errEnded = false
    const fail = (err: Error): void => {
      if (settled) return
      settled = true; clearTimeout(timer); child.kill('SIGKILL'); reject(err)
    }
    const maybeFinish = (): void => {
      if (settled || exitCode === undefined || !outEnded || !errEnded) return
      settled = true; clearTimeout(timer)
      if (timedOut) return reject(new Error(`git ${args.join(' ')} timed out after ${GIT_COMMAND_TIMEOUT_MS}ms`))
      if (exitCode !== 0) return reject(new Error(`git ${args.join(' ')} failed (exit ${exitCode}): ${Buffer.concat(errChunks, errSize).toString('utf8').trim()}`))
      resolveOut(Buffer.concat(outChunks, outSize).toString('utf8'))
    }
    const timer = setTimeout(() => { timedOut = true; fail(new Error(`git ${args.join(' ')} timed out after ${GIT_COMMAND_TIMEOUT_MS}ms`)) }, GIT_COMMAND_TIMEOUT_MS)
    timer.unref?.()
    child.stdout.on('data', (chunk: Buffer) => {
      outSize += chunk.byteLength
      if (outSize > outLimit) fail(new Error(`git output exceeded ${outLimit} bytes; narrow the snapshot changes before retrying`))
      else outChunks.push(chunk)
    })
    child.stderr.on('data', (chunk: Buffer) => {
      errSize += chunk.byteLength
      if (errSize > errLimit) fail(new Error(`git output exceeded ${errLimit} bytes; narrow the snapshot changes before retrying`))
      else errChunks.push(chunk)
    })
    child.stdout.on('end', () => { outEnded = true; maybeFinish() })
    child.stderr.on('end', () => { errEnded = true; maybeFinish() })
    child.on('error', err => fail(err))
    child.on('close', code => { exitCode = code; maybeFinish() })
  })
}

const restoreRevision = (target: string, current: string): string => createHash('sha256').update(`${target}:${current}`).digest('hex')
const fileRestoreRevision = (target: string, path: string, current: string): string => createHash('sha256').update(JSON.stringify([target, path, current])).digest('hex')
