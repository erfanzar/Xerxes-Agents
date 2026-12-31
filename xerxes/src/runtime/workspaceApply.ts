// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomUUID } from 'node:crypto'
import { constants } from 'node:fs'
import { chmod, lstat, link, mkdir, open, readdir, readlink, realpath, rename, symlink, unlink } from 'node:fs/promises'
import { hostname } from 'node:os'
import { dirname, isAbsolute, join } from 'node:path'
import { isRecord } from '../core/parse.js'
import { openTunedSqlite } from '../core/sqlite.js'

export type WorkspaceGit = (args: readonly string[], cwd?: string, env?: Record<string, string>, raw?: boolean) => Promise<string>
export interface WorkspaceApplyResult { id: string; status: 'applied'; destination: string; backupPath: string }
export interface WorkspaceIntegrationRecord { id: string; backupPath: string; destination?: string; status?: IntegrationRecord['status']; paths?: string[]; error?: string }
interface FileState { path: string; kind: 'missing' | 'file' | 'symlink'; hash?: string; mode?: number; target?: string }
interface CapturedFile { state: FileState; bytes?: Uint8Array }
interface IntegrationRecord { id: string; reviewId: string; destination: string; head: string; original: FileState[]; expected: FileState[]; status: 'preparing' | 'abandoned' | 'prepared' | 'applied' | 'needs-recovery' | 'rolled-back' }

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/, SHA256 = /^[0-9a-f]{64}$/
const STATUSES = new Set<string>(['preparing', 'abandoned', 'prepared', 'applied', 'needs-recovery', 'rolled-back']), TERMINAL = new Set<string>(['applied', 'rolled-back', 'abandoned']), MAX_BACKUP = 64 * 1024 * 1024
const hash = (v: string | Uint8Array): string => createHash('sha256').update(v).digest('hex')
const missing = (e: unknown): boolean => (e as NodeJS.ErrnoException).code === 'ENOENT'
const lstatOrNull = (p: string) => lstat(p).catch(e => { if (missing(e)) return null; throw e })
const stateId = (destination: string, head: string, files: readonly CapturedFile[]): string => hash(JSON.stringify({ destination, head, files: files.map(f => f.state) }))

async function safePath(root: string, path: string): Promise<string> {
  const parts = path.split('/')
  if (isAbsolute(path) || path.includes('\\') || parts.some(p => !p || p === '.' || p === '..' || p.toLowerCase() === '.git' || p.includes(':'))) throw new Error('Unsupported integration path: ' + path)
  let parent = root
  for (const part of parts.slice(0, -1)) { const info = await lstatOrNull((parent = join(parent, part))); if (info && !info.isDirectory()) throw new Error('Integration path has a non-directory ancestor: ' + path) }
  return join(root, ...parts)
}

async function capture(root: string, paths: readonly string[]): Promise<CapturedFile[]> {
  let bytes = 0; const result: CapturedFile[] = []
  for (const path of paths) {
    const target = await safePath(root, path), info = await lstatOrNull(target)
    if (!info) { result.push({ state: { path, kind: 'missing' } }); continue }
    if (info.isSymbolicLink()) { result.push({ state: { path, kind: 'symlink', target: await readlink(target) } }); continue }
    if (!info.isFile() || info.nlink > 1) throw new Error('Integration requires an ordinary file without hard links: ' + path)
    const file = await open(target, constants.O_RDONLY | constants.O_NOFOLLOW), chunks: Uint8Array[] = []
    try {
      for (;;) { const buf = new Uint8Array(65536), { bytesRead } = await file.read(buf); if (!bytesRead) break; if ((bytes += bytesRead) > MAX_BACKUP) throw new Error('Integration backup exceeds 64 MiB'); chunks.push(buf.subarray(0, bytesRead)) }
    } finally { await file.close() }
    const content = Buffer.concat(chunks)
    result.push({ state: { path, kind: 'file', hash: hash(content), mode: info.mode & 0o777 }, bytes: content })
  }
  return result
}

async function durableWrite(path: string, bytes: string | Uint8Array): Promise<void> { await Bun.write(path, bytes, { mode: 0o600 }); const f = await open(path, 'r'); try { await f.sync() } finally { await f.close() } }
async function syncDir(path: string): Promise<void> { if (process.platform !== 'win32') { const d = await open(path, 'r'); try { await d.sync() } finally { await d.close() } } }
async function writeRecord(dir: string, value: unknown): Promise<void> { const tmp = join(dir, 'record-' + randomUUID() + '.tmp'); await durableWrite(tmp, JSON.stringify(value)); await rename(tmp, join(dir, 'record.json')); await syncDir(dir) }
async function publishLock(dir: string, lockPath: string, owner: unknown): Promise<void> {
  const cand = join(dir, 'lock-owner-' + randomUUID() + '.json'); await durableWrite(cand, JSON.stringify(owner))
  try { await link(cand, lockPath) } catch (e) { await unlink(cand); throw e }
  await unlink(cand); await syncDir(dirname(lockPath))
}

export async function inspectDestination(git: WorkspaceGit, destination: string, patch: string) {
  const root = await realpath(destination), head = await git(['rev-parse', 'HEAD'], root)
  const rawPaths = (await git(['apply', '--numstat', '-z', patch], root, {}, true)).split('\0').filter(Boolean).map(e => { const m = e.match(/^(?:\d+|-)\t(?:\d+|-)\t([\s\S]+)$/); if (!m) throw new Error('Unsupported integration patch record'); return m[1]! })
  if (!rawPaths.length || rawPaths.length > 1000) throw new Error('Integration requires between 1 and 1000 changed paths')
  const paths = [...new Set(rawPaths)].sort(), files = await capture(root, paths)
  return { destination: root, head, paths, files, state: stateId(root, head, files) }
}

async function readPrivateFile(path: string, limit: number, lockRecord = false): Promise<Buffer> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
  try {
    const info = await file.stat()
    if (!info.isFile() || (!lockRecord && info.nlink !== 1) || info.size > limit) throw new Error('Invalid integration artifact: ' + path)
    const bytes = Buffer.alloc(info.size + 1); let offset = 0
    while (offset < bytes.length) { const { bytesRead } = await file.read(bytes, offset, bytes.length - offset); if (!bytesRead) break; offset += bytesRead }
    if (offset !== info.size) throw new Error('Integration artifact changed while reading: ' + path)
    return bytes.subarray(0, offset)
  } finally { await file.close() }
}

async function readIntegration(storage: string, id: string, destination: string, verifyBackups = true) {
  if (!UUID.test(id)) throw new Error('Invalid integration id')
  const directory = join(storage, 'integration-' + id)
  if (await realpath(directory) !== directory) throw new Error('Integration artifact directory is redirected')
  const row: unknown = JSON.parse((await readPrivateFile(join(directory, 'record.json'), 1024 * 1024)).toString())
  if (!isRecord(row)) throw new Error('Invalid integration record')
  const root = await realpath(destination)
  if (row.id !== id || row.destination !== root || typeof row.reviewId !== 'string' || !SHA256.test(row.reviewId) || typeof row.head !== 'string' || !/^[0-9a-f]{40,64}$/.test(row.head) || !STATUSES.has(String(row.status))) throw new Error('Invalid integration ownership or state')
  const untouched = row.status === 'preparing' || row.status === 'abandoned'
  for (const key of ['original', 'expected'] as const) {
    const states = row[key]; if (!Array.isArray(states) || (untouched ? states.length !== 0 : !states.length) || states.length > 1000) throw new Error('Invalid integration file states')
    const seen = new Set<string>()
    for (const s of states) {
      if (!isRecord(s) || typeof s.path !== 'string' || seen.has(s.path)) throw new Error('Invalid integration file state')
      await safePath(root, s.path); seen.add(s.path)
      if (s.kind === 'file') { if (typeof s.hash !== 'string' || !SHA256.test(s.hash) || typeof s.mode !== 'number' || !Number.isInteger(s.mode) || s.mode < 0 || s.mode > 0o777) throw new Error('Invalid integration file fingerprint') }
      else if (s.kind === 'symlink') { if (typeof s.target !== 'string' || s.target.includes('\0')) throw new Error('Invalid integration link') }
      else if (s.kind !== 'missing') throw new Error('Invalid integration file kind')
    }
  }
  const record = row as unknown as IntegrationRecord
  if (record.original.length !== record.expected.length || record.original.some((s, i) => s.path !== record.expected[i]!.path)) throw new Error('Integration paths do not match')
  let size = 0; const original: CapturedFile[] = []
  for (const [index, state] of record.original.entries()) {
    if (!verifyBackups) { original.push({ state }); continue }
    const bytes = state.kind === 'file' ? await readPrivateFile(join(directory, `original-${index}`), MAX_BACKUP - size) : undefined
    if (bytes) { size += bytes.length; if (hash(bytes) !== state.hash) throw new Error('Integration backup checksum mismatch: ' + state.path) }
    original.push(bytes ? { state, bytes } : { state })
  }
  return { directory, record, original }
}

export async function inspectWorkspaceIntegration(git: WorkspaceGit, storage: string, destination: string, id: string) {
  const { record, directory } = await readIntegration(storage, id, destination), currentHead = await git(['rev-parse', 'HEAD'], record.destination), terminal = TERMINAL.has(record.status)
  const files: Array<{ path: string; action: 'preserve' | 'restore' | 'unchanged' | 'conflict'; reason: string }> = []
  for (const [index, before] of record.original.entries()) {
    if (terminal) { files.push({ path: before.path, action: 'preserve', reason: 'Operation completed; recovery only releases its lock' }); continue }
    if (currentHead !== record.head) { files.push({ path: before.path, action: 'conflict', reason: 'Destination HEAD changed' }); continue }
    try {
      const cur = JSON.stringify((await capture(record.destination, [before.path]))[0]!.state)
      const action = cur === JSON.stringify(before) ? 'unchanged' : cur === JSON.stringify(record.expected[index]) ? 'restore' : 'conflict'
      files.push({ path: before.path, action, reason: action === 'unchanged' ? 'Already matches original' : action === 'restore' ? 'Matches prepared result' : 'Contains newer or different content' })
    } catch (error) { files.push({ path: before.path, action: 'conflict', reason: String(error) }) }
  }
  return { id, destination: record.destination, status: record.status, backupPath: directory, files, checkedAt: new Date().toISOString(), headChanged: currentHead !== record.head }
}

export async function listWorkspaceIntegrations(storage: string, destination: string, after?: string) {
  if (after !== undefined && !UUID.test(after)) throw new Error('Invalid integration cursor')
  const entries = await readdir(storage).catch(e => { if (missing(e)) return []; throw e })
  if (entries.length > 4096) throw new Error('Workspace artifact inventory exceeds 4096 entries')
  const ids = entries.filter(n => n.startsWith('integration-') && UUID.test(n.slice(12))).map(n => n.slice(12)).sort().filter(id => after === undefined || id > after)
  const records: WorkspaceIntegrationRecord[] = []
  for (const id of ids.slice(0, 100)) {
    const backupPath = join(storage, 'integration-' + id)
    try { const { record } = await readIntegration(storage, id, destination, false); records.push({ id, backupPath, destination: record.destination, status: record.status, paths: record.original.map(f => f.path) }) }
    catch (error) { records.push({ id, backupPath, error: String(error) }) }
  }
  return { records, ...(ids.length > 100 ? { next: ids[99]! } : {}) }
}

async function restoreOriginal(git: WorkspaceGit, destination: string, head: string, original: readonly CapturedFile[], expected: readonly FileState[]): Promise<string[]> {
  const conflicts: string[] = [], headChanged = await git(['rev-parse', 'HEAD'], destination).then(v => v !== head).catch(() => true)
  for (const [index, before] of original.entries()) {
    if (headChanged) { conflicts.push(before.state.path); continue }
    try {
      const cur = JSON.stringify((await capture(destination, [before.state.path]))[0]!.state)
      if (cur === JSON.stringify(before.state)) continue
      if (cur !== JSON.stringify(expected[index])) { conflicts.push(before.state.path); continue }
      const target = await safePath(destination, before.state.path)
      if (before.state.kind === 'missing') await unlink(target)
      else {
        await mkdir(dirname(target), { recursive: true })
        const tmp = join(dirname(target), '.xerxes-restore-' + randomUUID())
        if (before.state.kind === 'file') { await durableWrite(tmp, before.bytes!); await chmod(tmp, before.state.mode!) } else await symlink(before.state.target!, tmp)
        await rename(tmp, target)
      }
      await syncDir(dirname(target))
    } catch { conflicts.push(before.state.path) }
  }
  return conflicts
}

export async function recoverWorkspaceApply(options: { git: WorkspaceGit; destination: string; storage: string; id: string }) {
  await readIntegration(options.storage, options.id, options.destination)
  const lockPath = join(options.storage, 'integration.lock')
  if (await lstatOrNull(join(options.storage, 'integration-recovery.lock'))) throw new Error('Legacy recovery guard requires owner inspection before migration')
  const guardPath = join(options.storage, 'integration-recovery.sqlite')
  const gf = await open(guardPath, constants.O_RDWR | constants.O_CREAT | constants.O_NOFOLLOW | constants.O_NONBLOCK, 0o600)
  try { const info = await gf.stat(); if (!info.isFile() || info.nlink !== 1) throw new Error('Invalid recovery guard file') } finally { await gf.close() }
  const guard = openTunedSqlite(guardPath, { create: true, busyTimeoutMs: 0, wal: false })
  try { guard.exec('BEGIN IMMEDIATE') } catch (error) { guard.close(); throw new Error('Another recovery is active or its guard is unavailable', { cause: error }) }
  let owned = false; const token = randomUUID()
  try {
    const held = await readPrivateFile(lockPath, 4096, true).catch(e => { if (missing(e)) return null; throw e })
    if (held) {
      const owner = JSON.parse(held.toString()) as { id?: unknown; pid?: unknown; host?: unknown }
      if (owner.id !== options.id || owner.host !== hostname() || typeof owner.pid !== 'number' || !Number.isSafeInteger(owner.pid) || owner.pid <= 0) throw new Error('Integration lock owner cannot be verified')
      try { process.kill(owner.pid, 0); throw new Error('Integration owner is still running') } catch (e) { if ((e as NodeJS.ErrnoException).code !== 'ESRCH') throw e }
      const tmp = join(options.storage, 'recovery-owner-' + token)
      await durableWrite(tmp, JSON.stringify({ id: options.id, token, pid: process.pid, host: hostname() })); await rename(tmp, lockPath)
    } else await publishLock(join(options.storage, 'integration-' + options.id), lockPath, { id: options.id, token, pid: process.pid, host: hostname() })
    owned = true
    const { directory, record, original } = await readIntegration(options.storage, options.id, options.destination)
    if (record.status === 'applied' || record.status === 'rolled-back') return { id: options.id, status: record.status, conflicts: [], backupPath: directory }
    if (record.status === 'preparing' || record.status === 'abandoned') { await writeRecord(directory, { ...record, status: 'abandoned', recoveredAt: new Date().toISOString() }); return { id: options.id, status: 'abandoned', conflicts: [], backupPath: directory } }
    const conflicts = await restoreOriginal(options.git, record.destination, record.head, original, record.expected), status = conflicts.length ? 'needs-recovery' : 'rolled-back'
    await writeRecord(directory, { ...record, status, conflicts, recoveredAt: new Date().toISOString() })
    return { id: options.id, status, conflicts, backupPath: directory }
  } finally {
    try { if (owned) { if ((JSON.parse((await readPrivateFile(lockPath, 4096, true)).toString()) as { token?: unknown }).token !== token) throw new Error('Recovery lock ownership changed'); await unlink(lockPath); await syncDir(options.storage) } }
    finally { guard.close() }
  }
}

export async function applyWorkspacePatch(options: { git: WorkspaceGit; destination: string; storage: string; patch: string; destinationState: string; reviewId: string }): Promise<WorkspaceApplyResult> {
  const { git } = options, id = randomUUID(), directory = join(options.storage, 'integration-' + id)
  if (!SHA256.test(options.reviewId) || !SHA256.test(options.destinationState)) throw new Error('Invalid checked integration identity')
  const destination = await realpath(options.destination), head = await git(['rev-parse', 'HEAD'], destination)
  await mkdir(directory, { mode: 0o700 })
  await writeRecord(directory, { id, reviewId: options.reviewId, destination, head, original: [], expected: [], status: 'preparing', at: new Date().toISOString() })
  await syncDir(options.storage)
  const lockPath = join(options.storage, 'integration.lock')
  await publishLock(directory, lockPath, { id, pid: process.pid, host: hostname() }).catch(error => { throw new Error('Workspace integration is locked; inspect any interrupted integration before retrying', { cause: error }) })
  try {
    if ((await readIntegration(options.storage, id, destination)).record.status !== 'preparing') throw new Error('Integration preparation was already recovered; check again')
    const patch = join(directory, 'changes.patch'); await durableWrite(patch, options.patch)
    const original = await inspectDestination(git, options.destination, patch)
    if (original.state !== options.destinationState) throw new Error('Destination changed since integration check; check again')
    await git(['apply', '--check', '--whitespace=nowarn', patch], original.destination)
    const stage = join(directory, 'stage'); await mkdir(stage, { mode: 0o700 })
    for (const [index, file] of original.files.entries()) {
      if (file.state.kind === 'missing') continue
      const target = await safePath(stage, file.state.path); await mkdir(dirname(target), { recursive: true })
      if (file.state.kind === 'file') { await durableWrite(join(directory, `original-${index}`), file.bytes!); await Bun.write(target, file.bytes!); await chmod(target, file.state.mode!) }
      else await symlink(file.state.target!, target)
    }
    await git(['-c', 'init.templateDir=', 'init', stage], original.destination); await git(['apply', '--whitespace=nowarn', patch], stage)
    const expected = await capture(stage, original.paths)
    const record = { id, reviewId: options.reviewId, destination: original.destination, head: original.head, original: original.files.map(f => f.state), expected: expected.map(f => f.state), status: 'prepared', at: new Date().toISOString() }
    await writeRecord(directory, record)
    if ((await Bun.file(lockPath).json()).id !== id) throw new Error('Integration lock ownership changed')
    if ((await inspectDestination(git, original.destination, patch)).state !== original.state) throw new Error('Destination changed during preparation; no files applied')
    try {
      await git(['apply', '--whitespace=nowarn', patch], original.destination)
      const actual = await capture(original.destination, original.paths)
      if (JSON.stringify(actual.map(f => f.state)) !== JSON.stringify(expected.map(f => f.state))) throw new Error('Destination differs from the prepared result')
      if (await git(['rev-parse', 'HEAD'], original.destination) !== original.head) throw new Error('Destination HEAD changed during integration')
      for (const file of actual) { const p = await safePath(original.destination, file.state.path); if (file.state.kind === 'file') { const h = await open(p, constants.O_RDONLY | constants.O_NOFOLLOW); try { await h.sync() } finally { await h.close() } }
        // Git removes a folder along with its last file.
        let folder = dirname(p)
        while (folder !== original.destination && !await lstat(folder).catch(error => { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return undefined; throw error })) folder = dirname(folder)
        await syncDir(folder) }
      await writeRecord(directory, { ...record, status: 'applied' })
      return { id, status: 'applied', destination: original.destination, backupPath: directory }
    } catch (failure) {
      const conflicts = await restoreOriginal(git, original.destination, original.head, original.files, expected.map(f => f.state)), status = conflicts.length ? 'needs-recovery' : 'rolled-back'
      await writeRecord(directory, { ...record, status, conflicts, error: String(failure) })
      throw new Error(`Integration failed (${status}); backup: ${directory}${conflicts.length ? '; preserve concurrent changes in: ' + conflicts.join(', ') : ''}`, { cause: failure })
    }
  } finally {
    if (((await Bun.file(lockPath).json()) as { id?: string }).id !== id) throw new Error('Integration lock ownership changed; preserving the current lock')
    await unlink(lockPath)
  }
}
