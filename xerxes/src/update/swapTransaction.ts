// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { basename, dirname, join } from 'node:path'
import type { ManagedRollback } from './appUpdate.js'

export type SwapPhase = 'prepared' | 'waiting_quit' | 'staged_new' | 'moved_old' | 'installed_new' | 'launched'
  | 'committing' | 'healthy' | 'rolling_back' | 'restoring' | 'reopening' | 'rolled_back' | 'failed' | 'aborted'
export const TERMINAL_PHASES: ReadonlySet<SwapPhase> = new Set(['healthy', 'rolled_back', 'failed', 'aborted'])

export interface SwapJournal {
  readonly version: 1; readonly id: string; readonly revision: string
  readonly installedPath: string; readonly candidatePath: string
  readonly installedDigest: string; readonly candidateDigest: string
  readonly installedBuildId: string; readonly candidateBuildId: string
  readonly installedNode: string; readonly helperSha256: string; readonly incomingNode?: string; readonly previous?: ManagedRollback
  readonly phase: SwapPhase; readonly rollbackUsed: boolean
  readonly startedAt: number; readonly updatedAt: number
  readonly outcome?: string; readonly error?: string; readonly reportedAt?: number
}
export interface HealthReport { readonly desktopBuildId?: string; readonly runtimeBuildId?: string; readonly ok: boolean }
export interface SwapPorts {
  readJournal(): Promise<SwapJournal | undefined>
  writeJournal(journal: SwapJournal): Promise<void>
  exists(path: string): Promise<boolean>
  node(path: string): Promise<string>
  rename(from: string, to: string): Promise<void>
  copyBundle(from: string, to: string): Promise<void>
  remove(path: string): Promise<void>
  digest(path: string): Promise<string>
  appRunning(appPath: string): Promise<boolean>
  launch(appPath: string): Promise<void>
  terminate(appPath: string): Promise<void>
  stopRuntime(build: string): Promise<boolean>
  health(signal: AbortSignal): Promise<HealthReport>
  sleep(ms: number): Promise<void>
  now(): number
}
export interface SwapLimits { readonly quitTimeoutMs: number; readonly healthTimeoutMs: number; readonly pollMs: number }
export const DEFAULT_SWAP_LIMITS: SwapLimits = { quitTimeoutMs: 120_000, healthTimeoutMs: 90_000, pollMs: 500 }
const sibling = (j: Pick<SwapJournal, 'installedPath' | 'id'>, kind: string) => join(dirname(j.installedPath), `.${basename(j.installedPath)}.${kind}-${j.id}`)
export const rollbackPath = (j: Pick<SwapJournal, 'installedPath' | 'id'>): string => sibling(j, 'rollback')
export const incomingPath = (j: SwapJournal): string => sibling(j, 'incoming')
export const failedPath = (j: SwapJournal): string => sibling(j, 'failed')
export const previousPath = (j: SwapJournal): string | undefined => j.previous && rollbackPath({ installedPath: j.installedPath, id: j.previous.id })
export interface SwapResult { readonly phase: SwapPhase; readonly outcome: string; readonly journal: SwapJournal }
const errText = (e: unknown): string => (e instanceof Error ? e.message : String(e)).slice(0, 400)

async function step(p: SwapPorts, j: SwapJournal, patch: Partial<SwapJournal>) {
  const next = { ...j, ...patch, updatedAt: p.now() }
  await p.writeJournal(next)
  return next
}
async function finish(p: SwapPorts, j: SwapJournal, phase: SwapPhase, outcome: string, error?: string): Promise<SwapResult> {
  return { phase, outcome, journal: await step(p, j, { phase, outcome, ...(error ? { error } : {}) }) }
}
async function waitFor(p: SwapPorts, timeout: number, interval: number, done: () => Promise<boolean>) {
  const deadline = p.now() + timeout
  do {
    if (await done()) return p.now() <= deadline
    await p.sleep(interval)
  } while (p.now() < deadline)
  return false
}
async function healthy(p: SwapPorts, build: string, limits: SwapLimits) {
  return waitFor(p, limits.healthTimeoutMs, limits.pollMs, async () => {
    try {
      const h = await p.health(AbortSignal.timeout(Math.min(limits.healthTimeoutMs, 3000)))
      return h.ok && h.desktopBuildId === build && h.runtimeBuildId === build
    } catch { return false }
  })
}
async function verify(p: SwapPorts, path: string, digest: string, node?: string) {
  if (await p.digest(path) !== digest || (node && await p.node(path) !== node)) throw new Error(`Unconfirmed bundle at ${path}`)
}
async function cleanup(p: SwapPorts, j: SwapJournal, path: string) {
  if (!(await p.exists(path))) return
  if (!j.incomingNode) throw new Error('Unidentified temporary bundle; manual review required')
  await verify(p, path, j.candidateDigest, j.incomingNode)
  await p.remove(path)
}
async function commit(p: SwapPorts, j: SwapJournal, recovered = false) {
  await verify(p, j.installedPath, j.candidateDigest, j.incomingNode)
  await verify(p, rollbackPath(j), j.installedDigest, j.installedNode)
  const prior = previousPath(j)
  if (prior && j.previous) {
    const previous = j.previous
    if (j.phase !== 'committing') {
      await verify(p, prior, j.previous.digest, j.previous.node)
      j = await step(p, j, { phase: 'committing' })
    }
    if (await p.exists(prior)) {
      await verify(p, prior, previous.digest, previous.node)
      await p.remove(prior)
    }
  }
  return finish(p, j, 'healthy', recovered ? 'updated_after_recovery' : 'updated')
}

/** Never retry an uncertain stop or launch. Restoring is entered only after
 * positive idle + exit evidence, or before the candidate was ever started. */
async function rollback(p: SwapPorts, j: SwapJournal, reason: string, limits: SwapLimits): Promise<SwapResult> {
  const app = j.installedPath, old = rollbackPath(j), failed = failedPath(j)
  if (j.phase === 'launched') j = await step(p, j, { phase: 'rolling_back', rollbackUsed: true, error: reason })
  try {
    if (j.phase === 'rolling_back') {
      await verify(p, old, j.installedDigest, j.installedNode)
      await verify(p, app, j.candidateDigest, j.incomingNode)
      if (!await p.stopRuntime(j.candidateBuildId)) throw new Error('Candidate runtime idle or exit not confirmed')
      if (await p.appRunning(app)) await p.terminate(app)
      if (await p.appRunning(app)) throw new Error('Candidate did not quit')
    }
    if (j.phase !== 'reopening') {
      if (j.phase !== 'restoring') j = await step(p, j, { phase: 'restoring', rollbackUsed: true, error: reason })
      if (await p.exists(old)) {
        await verify(p, old, j.installedDigest, j.installedNode)
        if (await p.exists(app)) {
          if (await p.exists(failed) || await p.exists(incomingPath(j))) throw new Error('Ambiguous candidate copies')
          await verify(p, app, j.candidateDigest, j.incomingNode)
          await p.rename(app, failed)
        }
        await p.rename(old, app)
      }
      await verify(p, app, j.installedDigest, j.installedNode)
      await cleanup(p, j, incomingPath(j)); await cleanup(p, j, failed)
      j = await step(p, j, { phase: 'reopening' })
      if (!await p.appRunning(app)) await p.launch(app)
    }
    if (!await healthy(p, j.installedBuildId, limits)) throw new Error('Restored Desktop and runtime did not both report the previous build')
    await verify(p, app, j.installedDigest, j.installedNode)
    return finish(p, j, 'rolled_back', 'restored_previous')
  } catch (e) { return finish(p, j, 'failed', 'rollback_failed', `${reason}; ${errText(e)}`) }
}

async function abort(p: SwapPorts, j: SwapJournal, outcome: string, reopen: boolean, error?: string) {
  try {
    // Record that the old app never moved before deleting the verified copy;
    // a staged/move-intent layout must otherwise contain exactly one copy.
    if (j.incomingNode) {
      await verify(p, j.installedPath, j.installedDigest, j.installedNode)
      if (await p.exists(rollbackPath(j))) throw new Error('Uncertain move; refusing cleanup')
      j = await step(p, j, { phase: 'waiting_quit' })
    }
    if (j.incomingNode) await cleanup(p, j, incomingPath(j))
    if (reopen && !await p.appRunning(j.installedPath)) {
      await verify(p, j.installedPath, j.installedDigest, j.installedNode)
      await p.launch(j.installedPath)
    }
  } catch (e) { return finish(p, j, 'failed', 'abort_failed', errText(e)) }
  return finish(p, j, 'aborted', outcome, error)
}

export async function runSwap(p: SwapPorts, prepared: SwapJournal, limits = DEFAULT_SWAP_LIMITS, cancelled = () => false): Promise<SwapResult> {
  const existing = await p.readJournal()
  if (prepared.phase !== 'prepared' || (existing && (existing.id !== prepared.id || existing.phase !== 'prepared' || existing.revision !== prepared.revision))) throw new Error('Unconfirmed or unfinished transaction')
  let j = await step(p, prepared, {})
  const app = j.installedPath, copy = incomingPath(j), old = rollbackPath(j)
  if (cancelled()) return abort(p, j, 'cancelled', false)
  if (await p.digest(app) !== j.installedDigest) return abort(p, j, 'installed_changed', false)
  if (await p.digest(j.candidatePath) !== j.candidateDigest) return abort(p, j, 'candidate_changed', false)
  j = await step(p, j, { phase: 'waiting_quit' })
  if (!await waitFor(p, limits.quitTimeoutMs, limits.pollMs, async () => !await p.appRunning(app))) return abort(p, j, 'app_did_not_quit', false)
  if (cancelled()) return abort(p, j, 'cancelled', true)
  if (!await p.stopRuntime(j.installedBuildId).catch(() => false)) return abort(p, j, 'runtime_busy', true)
  for (const path of [old, copy, failedPath(j)]) if (await p.exists(path)) return abort(p, j, 'leftover_paths', false)
  try {
    await p.copyBundle(j.candidatePath, copy)
    await verify(p, copy, j.candidateDigest)
    await verify(p, app, j.installedDigest, j.installedNode)
    await verify(p, j.candidatePath, j.candidateDigest)
  } catch (e) { return finish(p, j, 'failed', 'copy_failed', errText(e)) }
  j = await step(p, j, { phase: 'staged_new', incomingNode: await p.node(copy) })
  if (cancelled()) return abort(p, j, 'cancelled', true)
  j = await step(p, j, { phase: 'moved_old' })
  try { await p.rename(app, old) } catch (e) { return abort(p, j, 'move_old_failed', true, errText(e)) }
  j = await step(p, j, { phase: 'installed_new' })
  try { await p.rename(copy, app) } catch (e) { return rollback(p, j, errText(e), limits) }
  j = await step(p, j, { phase: 'launched' })
  try { await p.launch(app) } catch (e) { return rollback(p, j, errText(e), limits) }
  if (!await healthy(p, j.candidateBuildId, limits)) return rollback(p, j, 'Candidate health check failed', limits)
  return commit(p, j)
}

export async function recoverSwap(p: SwapPorts, limits = DEFAULT_SWAP_LIMITS): Promise<SwapResult | undefined> {
  const j = await p.readJournal()
  if (!j || TERMINAL_PHASES.has(j.phase)) return undefined
  if (['prepared', 'waiting_quit', 'staged_new'].includes(j.phase)) return abort(p, j, 'interrupted_before_swap', true)
  if (j.phase === 'launched' || j.phase === 'committing') {
    await verify(p, j.installedPath, j.candidateDigest, j.incomingNode)
    if (await healthy(p, j.candidateBuildId, limits)) return commit(p, j, true)
    if (j.phase === 'committing') return finish(p, j, 'failed', 'interrupted_commit')
  }
  return rollback(p, j, `Interrupted at ${j.phase}`, limits)
}
