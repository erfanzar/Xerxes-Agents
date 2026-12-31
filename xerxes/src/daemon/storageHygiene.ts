// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, open, readdir, readFile, rename, rm, stat, utimes } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'
import { DaemonTranscriptStore, looksLikeSessionId } from '../session/daemonTranscript.js'

export interface StorageHygieneOptions {
  readonly homeDir: string; readonly sessionsDir?: string; readonly maxSessionsPerPass?: number
  readonly maxPrecompactPerPass?: number; readonly swapKeepCount?: number; readonly logRetentionDays?: number
  readonly orphanToolResultsAgeDays?: number; readonly nowMs?: number
  /** Sessions currently loaded by the daemon: their tool-result files are never deleted. */
  readonly loadedSessionIds?: Iterable<string>
  /** Total size above which stale tool-result directories of unloaded sessions are reclaimed, oldest first. */
  readonly toolResultsMaxBytes?: number
  /** Only directories untouched for at least this many days are eligible for size-based reclaiming. */
  readonly toolResultsMinAgeDays?: number
}
export interface StorageHygieneReport {
  readonly transcriptsCompacted: number; readonly precompactCompressed: number; readonly swapFilesPruned: number
  readonly logsPruned: number; readonly orphanToolResultDirsPruned: number; readonly staleToolResultDirsPruned: number
  readonly bytesBefore: number; readonly bytesAfter: number; readonly bytesSaved: number
}

const MAX_EXITS_LOG_BYTES = 256 * 1024, DAY_MS = 24 * 60 * 60 * 1000
export const DEFAULT_TOOL_RESULTS_MAX_BYTES = 1024 * 1024 * 1024
export const DEFAULT_TOOL_RESULTS_MIN_AGE_DAYS = 30
const statOrNone = (p: string) => stat(p).catch(() => undefined)

async function atomicWriteBytes(path: string, bytes: Uint8Array): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  const tmp = resolve(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
  try {
    const handle = await open(tmp, 'w')
    try { await handle.writeFile(bytes); await handle.sync() } finally { await handle.close() }
    await rename(tmp, path)
  } catch (error) { await rm(tmp, { force: true }); throw error }
}

async function dirSizeBytes(dir: string): Promise<number> {
  let total = 0
  for (const entry of await readdir(dir, { withFileTypes: true }).catch(() => [])) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) total += await dirSizeBytes(full)
    else if (entry.isFile()) total += (await statOrNone(full))?.size ?? 0
  }
  return total
}

const ARCHIVE_FRAME_BYTES = 4 * 1024 * 1024

async function compressPrecompactArchive(path: string): Promise<{ before: number; after: number; compressed: boolean }> {
  const info = await statOrNone(path)
  if (!info?.isFile() || info.size < 4096) return { before: info?.size ?? 0, after: info?.size ?? 0, compressed: false }
  const unchanged = { before: info.size, after: info.size, compressed: false }
  // zstd frames concatenate, so newer records go behind the ones already compressed.
  const older = await readFile(`${path}.zst`).catch((error: NodeJS.ErrnoException) => { if (error.code === 'ENOENT') return undefined; throw error })
  const frames: Uint8Array[] = [], source = Bun.file(path)
  for (let at = 0; at < info.size; at += ARCHIVE_FRAME_BYTES) {
    frames.push(await Bun.zstdCompress(await source.slice(at, Math.min(at + ARCHIVE_FRAME_BYTES, info.size)).bytes(), { level: 3 }))
  }
  const added = frames.reduce((sum, f) => sum + f.byteLength, 0)
  if (added >= info.size) return unchanged
  // A chat that archived more in the meantime keeps its plain file for the next pass.
  const grew = async (): Promise<boolean> => (await statOrNone(path))?.size !== info.size
  if (await grew()) return unchanged
  await atomicWriteBytes(`${path}.zst`, Buffer.concat(older ? [older, ...frames] : frames))
  await utimes(`${path}.zst`, new Date(info.atimeMs), new Date(info.mtimeMs)).catch(() => undefined)
  if (!await grew()) await rm(path, { force: true })
  return { before: info.size, after: added, compressed: true }
}

export async function runStorageHygiene(options: StorageHygieneOptions): Promise<StorageHygieneReport> {
  const nowMs = options.nowMs ?? Date.now(), sessionsDir = options.sessionsDir ?? join(options.homeDir, 'sessions')
  const maxSessions = options.maxSessionsPerPass ?? 64, maxPrecompact = options.maxPrecompactPerPass ?? 32
  const swapKeep = options.swapKeepCount ?? 2, logRetentionMs = (options.logRetentionDays ?? 14) * DAY_MS
  const orphanAgeMs = (options.orphanToolResultsAgeDays ?? 7) * DAY_MS
  const loaded = new Set(options.loadedSessionIds ?? [])
  let transcriptsCompacted = 0, precompactCompressed = 0, swapFilesPruned = 0, logsPruned = 0, orphanToolResultDirsPruned = 0, staleToolResultDirsPruned = 0, bytesBefore = 0, bytesAfter = 0

  const store = new DaemonTranscriptStore({ directory: sessionsDir, compressSnapshots: true, reclaimCoveredJournal: true })
  const sessionFiles = await readdir(sessionsDir).catch(() => [] as string[]), sessionFileSet = new Set(sessionFiles)
  const knownSessionIds = new Set<string>()
  const compactCandidates: { sessionId: string; size: number }[] = [], precompactFiles: { path: string; size: number }[] = []

  for (const name of sessionFiles) {
    if (name.endsWith('.json.zst')) {
      const id = basename(name, '.json.zst'); if (looksLikeSessionId(id)) knownSessionIds.add(id)
    } else if (name.endsWith('.json')) {
      const id = basename(name, '.json'); if (!looksLikeSessionId(id)) continue
      knownSessionIds.add(id)
      const info = await statOrNone(join(sessionsDir, name))
      if (info?.isFile()) compactCandidates.push({ sessionId: id, size: info.size })
    } else if (name.endsWith('.precompact.jsonl')) {
      const full = join(sessionsDir, name), info = await statOrNone(full)
      if (info?.isFile() && info.size >= 4096) precompactFiles.push({ path: full, size: info.size })
    } else if (name.endsWith('.jsonl') && !name.endsWith('.metadata.jsonl')) {
      const id = basename(name, '.jsonl'); if (!looksLikeSessionId(id)) continue
      knownSessionIds.add(id)
      if (sessionFileSet.has(`${id}.json.zst`) && !sessionFileSet.has(`${id}.json`)) {
        const info = await statOrNone(join(sessionsDir, name))
        if (info?.isFile() && info.size > 0) compactCandidates.push({ sessionId: id, size: info.size })
      }
    }
  }

  for (const c of compactCandidates.sort((a, b) => b.size - a.size).slice(0, maxSessions)) {
    try {
      const res = await store.compactTranscriptOnDisk(c.sessionId)
      if (res.compacted) { transcriptsCompacted += 1; bytesBefore += res.bytesBefore; bytesAfter += res.bytesAfter }
    } catch { /* skip locked or unreadable */ }
  }
  for (const entry of precompactFiles.sort((a, b) => b.size - a.size).slice(0, maxPrecompact)) {
    try {
      const res = await compressPrecompactArchive(entry.path)
      if (res.compressed) { precompactCompressed += 1; bytesBefore += res.before; bytesAfter += res.after }
    } catch { /* leave original archive untouched */ }
  }

  const swapDir = join(options.homeDir, 'swap'), vsixFiles: { path: string; mtimeMs: number; size: number }[] = []
  for (const name of await readdir(swapDir).catch(() => [] as string[])) {
    if (!name.endsWith('.vsix')) continue
    const full = join(swapDir, name), info = await statOrNone(full)
    if (info?.isFile()) vsixFiles.push({ path: full, mtimeMs: info.mtimeMs, size: info.size })
  }
  for (const stale of vsixFiles.sort((a, b) => b.mtimeMs - a.mtimeMs).slice(swapKeep)) {
    bytesBefore += stale.size; await rm(stale.path, { force: true }).catch(() => undefined); swapFilesPruned += 1
  }

  const logsDir = join(options.homeDir, 'daemon', 'logs')
  for (const name of await readdir(logsDir).catch(() => [] as string[])) {
    if (!/^daemon-\d{4}-\d{2}-\d{2}\.jsonl$/.test(name)) continue
    const full = join(logsDir, name), info = await statOrNone(full)
    if (info?.isFile() && nowMs - info.mtimeMs > logRetentionMs) { bytesBefore += info.size; await rm(full, { force: true }).catch(() => undefined); logsPruned += 1 }
  }
  const exitsLog = join(options.homeDir, 'daemon', 'exits.jsonl'), exitsInfo = await statOrNone(exitsLog)
  if (exitsInfo?.isFile() && exitsInfo.size > MAX_EXITS_LOG_BYTES) {
    try {
      const buf = await readFile(exitsLog), tailStart = Math.max(0, buf.byteLength - MAX_EXITS_LOG_BYTES), nl = buf.indexOf(0x0a, tailStart)
      const trimmed = nl >= 0 && nl + 1 < buf.byteLength ? buf.subarray(nl + 1) : buf.subarray(tailStart)
      await atomicWriteBytes(exitsLog, trimmed); bytesBefore += exitsInfo.size; bytesAfter += trimmed.byteLength; logsPruned += 1
    } catch { /* ignore concurrent writes */ }
  }

  const toolResultsDir = join(options.homeDir, 'tool-results')
  for (const entry of await readdir(toolResultsDir, { withFileTypes: true }).catch(() => [])) {
    if (!entry.isDirectory() || !looksLikeSessionId(entry.name) || knownSessionIds.has(entry.name) || loaded.has(entry.name)) continue
    const full = join(toolResultsDir, entry.name), info = await statOrNone(full)
    if (!info || nowMs - info.mtimeMs < orphanAgeMs) continue
    bytesBefore += await dirSizeBytes(full); await rm(full, { recursive: true, force: true }).catch(() => undefined); orphanToolResultDirsPruned += 1
  }

  // Size cap: reclaim old directories of sessions that are not loaded, oldest first, until under the cap.
  const maxBytes = options.toolResultsMaxBytes ?? DEFAULT_TOOL_RESULTS_MAX_BYTES
  const minAgeMs = (options.toolResultsMinAgeDays ?? DEFAULT_TOOL_RESULTS_MIN_AGE_DAYS) * DAY_MS
  const candidates: { path: string; size: number; mtimeMs: number }[] = []
  let totalBytes = 0
  for (const entry of await readdir(toolResultsDir, { withFileTypes: true }).catch(() => [])) {
    if (!entry.isDirectory()) continue
    const full = join(toolResultsDir, entry.name), info = await statOrNone(full), size = await dirSizeBytes(full)
    totalBytes += size
    if (info && looksLikeSessionId(entry.name) && !loaded.has(entry.name) && nowMs - info.mtimeMs >= minAgeMs) candidates.push({ path: full, size, mtimeMs: info.mtimeMs })
  }
  for (const c of candidates.sort((a, b) => a.mtimeMs - b.mtimeMs)) {
    if (totalBytes <= maxBytes) break
    await rm(c.path, { recursive: true, force: true }).catch(() => undefined)
    totalBytes -= c.size; bytesBefore += c.size; staleToolResultDirsPruned += 1
  }
  return { transcriptsCompacted, precompactCompressed, swapFilesPruned, logsPruned, orphanToolResultDirsPruned, staleToolResultDirsPruned, bytesBefore, bytesAfter, bytesSaved: Math.max(0, bytesBefore - bytesAfter) }
}
