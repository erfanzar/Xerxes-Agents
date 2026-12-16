// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac, randomBytes, randomUUID } from 'node:crypto'
import { lstat, mkdir, readFile, realpath, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { TERMINAL_PHASES, type SwapJournal, type SwapPhase } from './swapTransaction.js'

/** Fixed, owner-only locations under XERXES_HOME. Nothing here is model- or URL-supplied. */
export const updateDirectory = (home: string): string => join(home, 'app-update')
export const updateJournalPath = (home: string): string => join(updateDirectory(home), 'journal.json')
export const updateStagingRoot = (home: string): string => join(updateDirectory(home), 'staged')
export const updateHelperDirectory = (home: string, txId: string): string => join(updateDirectory(home), 'helper', txId)
export const updateLogPath = (home: string): string => join(updateDirectory(home), 'helper.log')
/** Written by the relaunched Desktop app; read by the helper as the desktop half of the health check. */
export const desktopHealthPath = (home: string): string => join(updateDirectory(home), 'desktop-health.json')

const PHASES: ReadonlySet<string> = new Set<SwapPhase>(['prepared', 'waiting_quit', 'moved_old', 'staged_new', 'installed_new', 'launched', 'committing', 'healthy', 'rolling_back', 'restoring', 'reopening', 'rolled_back', 'failed', 'aborted'])
const TX_RE = /^[A-Za-z0-9-]{8,64}$/

/** Strict parse; anything unexpected is treated as "no journal" by readers and refused by writers. */
export function parseJournal(raw: unknown): SwapJournal | undefined {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined
  const r = raw as Record<string, unknown>
  const str = (k: string) => typeof r[k] === 'string' && (r[k] as string).length > 0 && (r[k] as string).length <= 4096
  const num = (k: string) => typeof r[k] === 'number' && Number.isFinite(r[k])
  if (r.version !== 1 || !str('id') || !TX_RE.test(r.id as string) || !str('revision') || typeof r.phase !== 'string' || !PHASES.has(r.phase)) return undefined
  for (const k of ['installedPath', 'candidatePath', 'installedDigest', 'candidateDigest', 'installedBuildId', 'candidateBuildId']) if (!str(k)) return undefined
  if (typeof r.rollbackUsed !== 'boolean' || !num('startedAt') || !num('updatedAt')) return undefined
  const hash = (v: unknown): v is string => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v)
  const node = (v: unknown): v is string => typeof v === 'string' && /^\d+:\d+$/.test(v)
  const build = (v: unknown): v is string => typeof v === 'string' && /^[a-f0-9]{16,64}$/.test(v)
  if (!hash(r.helperSha256) || !hash(r.installedDigest) || !hash(r.candidateDigest) || !node(r.installedNode) ||
      !build(r.installedBuildId) || !build(r.candidateBuildId) || !/^appupd:[a-f0-9]{40}$/.test(String(r.revision)) ||
      (r.incomingNode !== undefined && !node(r.incomingNode))) return undefined
  const prev = r.previous
  let previous: SwapJournal['previous']
  if (prev !== undefined) {
    if (!prev || typeof prev !== 'object' || !('id' in prev) || typeof prev.id !== 'string' || !TX_RE.test(prev.id) || prev.id === r.id ||
        !('digest' in prev) || !hash(prev.digest) || !('node' in prev) || !node(prev.node) || !('build' in prev) || !build(prev.build)) return undefined
    previous = { id: prev.id, digest: prev.digest, node: prev.node, build: prev.build }
  }
  return {
    installedNode: r.installedNode, helperSha256: r.helperSha256, ...(r.incomingNode ? { incomingNode: r.incomingNode } : {}),
    ...(previous ? { previous } : {}),
    version: 1, id: r.id as string, revision: r.revision as string, installedPath: r.installedPath as string, candidatePath: r.candidatePath as string,
    installedDigest: r.installedDigest as string, candidateDigest: r.candidateDigest as string, installedBuildId: r.installedBuildId as string,
    candidateBuildId: r.candidateBuildId as string, phase: r.phase as SwapPhase, rollbackUsed: r.rollbackUsed, startedAt: r.startedAt as number, updatedAt: r.updatedAt as number,
    ...(typeof r.outcome === 'string' ? { outcome: r.outcome.slice(0, 200) } : {}), ...(typeof r.error === 'string' ? { error: r.error.slice(0, 800) } : {}),
    ...(num('reportedAt') ? { reportedAt: r.reportedAt as number } : {}),
  }
}

export interface JournalStore { begin(journal: SwapJournal): Promise<void>; read(): Promise<SwapJournal | undefined>; write(journal: SwapJournal): Promise<void> }

/** Local owner is the trust boundary. A journal alone is never authorization.
 * Only begin (after Confirm) establishes a new transaction. The independent,
 * owner-private checkpoint binds the complete current state, including phase.
 * A torn pair, stale replay or legacy journal requires manual review. */
export function fileJournalStore(path: string): JournalStore {
  const dir = dirname(path), receipt = join(dir, 'owner.checkpoint')
  // Keep the one-transaction owner seal separate from staged files, mutable
  // journal and helper scratch. Only a fresh Confirm rotates this private nonce.
  const sealPath = join(dirname(dir), 'app-update-owner.seal')
  const identity = (j: SwapJournal) => JSON.stringify([j.id, j.revision, j.startedAt, j.helperSha256, j.installedNode,
    j.installedPath, j.installedBuildId, j.installedDigest, j.candidatePath, j.candidateBuildId, j.candidateDigest,
    j.previous && [j.previous.id, j.previous.build, j.previous.digest, j.previous.node]])
  const checksum = (raw: string, seal: string) => createHmac('sha256', seal).update(raw).digest('hex')
  const missing = (e: unknown) => e instanceof Error && 'code' in e && e.code === 'ENOENT'
  async function checkDir() {
    const s = await lstat(dir)
    const home = await lstat(dirname(dir))
    if (!home.isDirectory() || home.uid !== process.getuid?.() || (home.mode & 0o022) || !s.isDirectory() || s.uid !== process.getuid?.() || (s.mode & 0o022) || await realpath(dir) !== dir) throw new Error('Unsafe update directory')
  }
  async function load(p: string) {
    const s = await lstat(p).catch(e => { if (!missing(e)) throw e })
    if (!s) return undefined
    if (!s.isFile() || s.nlink !== 1 || s.uid !== process.getuid?.() || (s.mode & 0o077) || s.size > 32768) throw new Error('Unsafe update record')
    return readFile(p, 'utf8')
  }
  async function read() {
    try { await checkDir() } catch (e) { if (missing(e)) return undefined; throw e }
    const raw = await load(path), pin = await load(receipt), seal = await load(sealPath)
    if (raw === undefined && pin === undefined && seal === undefined) return undefined
    if (!raw || !seal || checksum(raw, seal) !== pin) throw new Error('Missing or inconsistent owner checkpoint')
    const j = parseJournal(JSON.parse(raw))
    if (!j || seal.slice(65) !== identity(j)) throw new Error('Invalid update journal or owner binding')
    return j
  }
  async function save(j: SwapJournal, begin: boolean) {
    if (!parseJournal(j)) throw new Error('Invalid update record')
    await mkdir(dir, { recursive: true, mode: 0o700 }); await checkDir()
    const lock = `${path}.lock`
    await writeFile(lock, '', { flag: 'wx', mode: 0o600 })
    try {
      const old = await read()
      if (begin ? j.phase !== 'prepared' || (old && (!TERMINAL_PHASES.has(old.phase) || old.phase === 'failed' || old.id === j.id))
        : !old || identity(old) !== identity(j) || (old.incomingNode && old.incomingNode !== j.incomingNode) ||
          (TERMINAL_PHASES.has(old.phase) && (old.phase !== j.phase || old.reportedAt !== undefined || !j.reportedAt))) throw new Error('Update transaction changed')
      const raw = `${JSON.stringify(j)}\n`
      const seal = begin ? `${randomBytes(32).toString('hex')}:${identity(j)}` : await load(sealPath)
      if (!seal || seal.slice(65) !== identity(j)) throw new Error('Missing owner binding')
      const records: [string, string][] = [[path, raw], [receipt, checksum(raw, seal)]]
      if (begin) records.unshift([sealPath, seal])
      for (const [target, text] of records) {
        const tmp = `${target}.${randomUUID()}.tmp`
        await writeFile(tmp, text, { flag: 'wx', mode: 0o600 })
        await rename(tmp, target)
      }
    } finally { await rm(lock) }
  }
  return { read, begin: j => save(j, true), write: j => save(j, false) }
}

export interface UpdateReport { readonly id: string; readonly phase: SwapPhase; readonly outcome: string; readonly from: string; readonly to: string; readonly error?: string }

/** Returns the finished transaction once, then marks it reported. Unfinished journals are left to the helper. */
export async function takeUpdateReport(store: JournalStore, now: () => number = Date.now): Promise<UpdateReport | undefined> {
  const j = await store.read()
  if (!j || !TERMINAL_PHASES.has(j.phase) || j.reportedAt !== undefined) return undefined
  await store.write({ ...j, reportedAt: now() })
  return { id: j.id, phase: j.phase, outcome: j.outcome ?? j.phase, from: j.installedBuildId, to: j.candidateBuildId, ...(j.error ? { error: j.error } : {}) }
}

export function describeUpdateReport(r: UpdateReport): string {
  const from = r.from.slice(0, 8), to = r.to.slice(0, 8)
  if (r.phase === 'healthy') return `Update finished: Xerxes Agents now runs build ${to} (was ${from}). The new app and runtime reported healthy.`
  if (r.phase === 'rolled_back') return `Update to build ${to} did not start correctly, so Xerxes restored build ${from} and reopened it.${r.error ? ` Reason: ${r.error.slice(0, 300)}` : ''}`
  if (r.phase === 'aborted') return `Update to build ${to} was not applied (${r.outcome.replaceAll('_', ' ')}). Build ${from} is unchanged.${r.error ? ` ${r.error.slice(0, 300)}` : ''}`
  return `Update to build ${to} failed and needs your attention (${r.outcome.replaceAll('_', ' ')}). ${r.error ? r.error.slice(0, 400) : ''} Check /Applications/Xerxes Agents.app before opening it.`
}
