// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Bounded, lossless on-disk storage hygiene for `~/.xerxes/`.
 *
 * Shrinks disk usage without slowing down interactive sessions:
 *   1. Compacts legacy uncompressed `<id>.json` transcripts to Zstd-3
 *      `<id>.json.zst` (with an uncompressed RFC 8878 skippable header) and
 *      reclaims fully-covered `<id>.jsonl` crash journals.
 *   2. Compresses legacy `<id>.precompact.jsonl` archives to
 *      `<id>.precompact.jsonl.zst` (transparently read by ArchiveHistory).
 *   3. Prunes old `~/.xerxes/swap/*.vsix` installers (keeping the newest 2).
 *   4. Prunes rotated `~/.xerxes/daemon/logs/daemon-YYYY-MM-DD.jsonl` older
 *      than 14 days and caps `exits.jsonl` to 256 KiB.
 *   5. Prunes orphaned `~/.xerxes/tool-results/<id>/` directories for deleted
 *      sessions older than 7 days.
 */

import { mkdir, open, readdir, readFile, rename, rm, stat, utimes } from 'node:fs/promises'
import { basename, dirname, join, resolve } from 'node:path'

import { DaemonTranscriptStore, looksLikeSessionId } from '../session/daemonTranscript.js'

export interface StorageHygieneOptions {
  readonly homeDir: string
  readonly sessionsDir?: string
  readonly maxSessionsPerPass?: number
  readonly maxPrecompactPerPass?: number
  readonly swapKeepCount?: number
  readonly logRetentionDays?: number
  readonly orphanToolResultsAgeDays?: number
  readonly nowMs?: number
}

export interface StorageHygieneReport {
  readonly transcriptsCompacted: number
  readonly precompactCompressed: number
  readonly swapFilesPruned: number
  readonly logsPruned: number
  readonly orphanToolResultDirsPruned: number
  readonly bytesBefore: number
  readonly bytesAfter: number
  readonly bytesSaved: number
}

const DEFAULT_MAX_SESSIONS_PER_PASS = 64
const DEFAULT_MAX_PRECOMPACT_PER_PASS = 32
const DEFAULT_SWAP_KEEP = 2
const DEFAULT_LOG_RETENTION_DAYS = 14
const DEFAULT_ORPHAN_TOOL_RESULTS_AGE_DAYS = 7
const MAX_EXITS_LOG_BYTES = 256 * 1024
const DAY_MS = 24 * 60 * 60 * 1000

async function atomicWriteBytes(path: string, bytes: Uint8Array): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  const tmp = resolve(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
  try {
    const handle = await open(tmp, 'w')
    try {
      await handle.writeFile(bytes)
      await handle.sync()
    } finally {
      await handle.close()
    }
    await rename(tmp, path)
  } catch (error) {
    await rm(tmp, { force: true })
    throw error
  }
}

async function dirSizeBytes(dir: string): Promise<number> {
  let total = 0
  const entries = await readdir(dir, { withFileTypes: true }).catch(() => [])
  for (const entry of entries) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) {
      total += await dirSizeBytes(full)
    } else if (entry.isFile()) {
      const info = await stat(full).catch(() => undefined)
      total += info?.size ?? 0
    }
  }
  return total
}

async function compressPrecompactArchive(path: string): Promise<{ before: number; after: number; compressed: boolean }> {
  const info = await stat(path).catch(() => undefined)
  if (!info?.isFile() || info.size < 4096) return { before: info?.size ?? 0, after: info?.size ?? 0, compressed: false }
  const zstPath = `${path}.zst`
  const existingZst = await stat(zstPath).catch(() => undefined)
  if (existingZst?.isFile()) {
    // Already compressed; do not clobber if a live append created a new plain file.
    return { before: info.size, after: info.size, compressed: false }
  }
  const raw = await readFile(path)
  const compressed = Bun.zstdCompressSync(raw, { level: 3 })
  if (compressed.byteLength >= raw.byteLength) {
    return { before: info.size, after: info.size, compressed: false }
  }
  await atomicWriteBytes(zstPath, compressed)
  await utimes(zstPath, new Date(info.atimeMs), new Date(info.mtimeMs)).catch(() => undefined)
  await rm(path, { force: true })
  return { before: info.size, after: compressed.byteLength, compressed: true }
}

/** Run one bounded, lossless storage hygiene pass on a Xerxes home directory. */
export async function runStorageHygiene(options: StorageHygieneOptions): Promise<StorageHygieneReport> {
  const nowMs = options.nowMs ?? Date.now()
  const sessionsDir = options.sessionsDir ?? join(options.homeDir, 'sessions')
  const maxSessions = options.maxSessionsPerPass ?? DEFAULT_MAX_SESSIONS_PER_PASS
  const maxPrecompact = options.maxPrecompactPerPass ?? DEFAULT_MAX_PRECOMPACT_PER_PASS
  const swapKeep = options.swapKeepCount ?? DEFAULT_SWAP_KEEP
  const logRetentionMs = (options.logRetentionDays ?? DEFAULT_LOG_RETENTION_DAYS) * DAY_MS
  const orphanAgeMs = (options.orphanToolResultsAgeDays ?? DEFAULT_ORPHAN_TOOL_RESULTS_AGE_DAYS) * DAY_MS

  let transcriptsCompacted = 0
  let precompactCompressed = 0
  let swapFilesPruned = 0
  let logsPruned = 0
  let orphanToolResultDirsPruned = 0
  let bytesBefore = 0
  let bytesAfter = 0

  // 1. Compact legacy `.json` transcripts and reclaim fully-covered `.jsonl` crash journals.
  const store = new DaemonTranscriptStore({
    directory: sessionsDir,
    compressSnapshots: true,
    reclaimCoveredJournal: true,
  })
  const sessionFiles = await readdir(sessionsDir).catch(() => [] as string[])
  const knownSessionIds = new Set<string>()
  const compactCandidates: Array<{ sessionId: string; size: number }> = []
  const precompactFiles: Array<{ path: string; size: number }> = []

  for (const name of sessionFiles) {
    if (name.endsWith('.json.zst')) {
      const id = basename(name, '.json.zst')
      if (looksLikeSessionId(id)) knownSessionIds.add(id)
    } else if (name.endsWith('.json')) {
      const id = basename(name, '.json')
      if (looksLikeSessionId(id)) {
        knownSessionIds.add(id)
        const info = await stat(join(sessionsDir, name)).catch(() => undefined)
        if (info?.isFile()) compactCandidates.push({ sessionId: id, size: info.size })
      }
    } else if (name.endsWith('.precompact.jsonl')) {
      const info = await stat(join(sessionsDir, name)).catch(() => undefined)
      if (info?.isFile() && info.size >= 4096) {
        precompactFiles.push({ path: join(sessionsDir, name), size: info.size })
      }
    } else if (name.endsWith('.jsonl') && !name.endsWith('.metadata.jsonl')) {
      const id = basename(name, '.jsonl')
      if (looksLikeSessionId(id)) {
        knownSessionIds.add(id)
        // Also queue `.json.zst` sessions that still have an unreclaimed covered `.jsonl`.
        if (sessionFiles.includes(`${id}.json.zst`) && !sessionFiles.includes(`${id}.json`)) {
          const info = await stat(join(sessionsDir, name)).catch(() => undefined)
          if (info?.isFile() && info.size > 0) compactCandidates.push({ sessionId: id, size: info.size })
        }
      }
    }
  }

  // Largest files first so a single bounded pass reclaims the biggest bloat immediately.
  compactCandidates.sort((a, b) => b.size - a.size)
  for (const candidate of compactCandidates.slice(0, maxSessions)) {
    try {
      const res = await store.compactTranscriptOnDisk(candidate.sessionId)
      if (res.compacted) {
        transcriptsCompacted += 1
        bytesBefore += res.bytesBefore
        bytesAfter += res.bytesAfter
      }
    } catch {
      // Skip locked or unreadable files safely.
    }
  }

  // 2. Compress legacy `.precompact.jsonl` archives -> `.precompact.jsonl.zst`.
  precompactFiles.sort((a, b) => b.size - a.size)
  for (const entry of precompactFiles.slice(0, maxPrecompact)) {
    try {
      const res = await compressPrecompactArchive(entry.path)
      if (res.compressed) {
        precompactCompressed += 1
        bytesBefore += res.before
        bytesAfter += res.after
      }
    } catch {
      // Non-fatal; leave original archive untouched.
    }
  }

  // 3. Prune old swap `.vsix` installers (keep latest `swapKeep`).
  const swapDir = join(options.homeDir, 'swap')
  const swapEntries = await readdir(swapDir).catch(() => [] as string[])
  const vsixFiles: Array<{ path: string; mtimeMs: number; size: number }> = []
  for (const name of swapEntries) {
    if (!name.endsWith('.vsix')) continue
    const full = join(swapDir, name)
    const info = await stat(full).catch(() => undefined)
    if (info?.isFile()) vsixFiles.push({ path: full, mtimeMs: info.mtimeMs, size: info.size })
  }
  vsixFiles.sort((a, b) => b.mtimeMs - a.mtimeMs)
  for (const stale of vsixFiles.slice(swapKeep)) {
    bytesBefore += stale.size
    await rm(stale.path, { force: true }).catch(() => undefined)
    swapFilesPruned += 1
  }

  // 4. Prune old daemon daily logs (> logRetentionDays) and cap exits.jsonl.
  const logsDir = join(options.homeDir, 'daemon', 'logs')
  const logEntries = await readdir(logsDir).catch(() => [] as string[])
  for (const name of logEntries) {
    if (!/^daemon-\d{4}-\d{2}-\d{2}\.jsonl$/.test(name)) continue
    const full = join(logsDir, name)
    const info = await stat(full).catch(() => undefined)
    if (info?.isFile() && nowMs - info.mtimeMs > logRetentionMs) {
      bytesBefore += info.size
      await rm(full, { force: true }).catch(() => undefined)
      logsPruned += 1
    }
  }
  const exitsLog = join(options.homeDir, 'daemon', 'exits.jsonl')
  const exitsInfo = await stat(exitsLog).catch(() => undefined)
  if (exitsInfo?.isFile() && exitsInfo.size > MAX_EXITS_LOG_BYTES) {
    try {
      const buf = await readFile(exitsLog)
      const tailStart = Math.max(0, buf.byteLength - MAX_EXITS_LOG_BYTES)
      const nl = buf.indexOf(0x0a, tailStart)
      const trimmed = nl >= 0 && nl + 1 < buf.byteLength ? buf.subarray(nl + 1) : buf.subarray(tailStart)
      await atomicWriteBytes(exitsLog, trimmed)
      bytesBefore += exitsInfo.size
      bytesAfter += trimmed.byteLength
      logsPruned += 1
    } catch {
      // Ignore concurrent write errors.
    }
  }

  // 5. Prune orphaned tool-results/<sessionId>/ directories for deleted sessions.
  const toolResultsDir = join(options.homeDir, 'tool-results')
  const trEntries = await readdir(toolResultsDir, { withFileTypes: true }).catch(() => [])
  for (const entry of trEntries) {
    if (!entry.isDirectory() || !looksLikeSessionId(entry.name)) continue
    if (knownSessionIds.has(entry.name)) continue
    const full = join(toolResultsDir, entry.name)
    const info = await stat(full).catch(() => undefined)
    if (!info || nowMs - info.mtimeMs < orphanAgeMs) continue
    const dirBytes = await dirSizeBytes(full)
    bytesBefore += dirBytes
    await rm(full, { recursive: true, force: true }).catch(() => undefined)
    orphanToolResultDirsPruned += 1
  }

  return {
    transcriptsCompacted,
    precompactCompressed,
    swapFilesPruned,
    logsPruned,
    orphanToolResultDirsPruned,
    bytesBefore,
    bytesAfter,
    bytesSaved: Math.max(0, bytesBefore - bytesAfter),
  }
}
