// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute } from 'node:path'
import { parseFactoryRun } from '../client/factory.js'
import { parseFactoryBoard, type FactoryBoardRow } from '../client/factoryBoard.js'
import { isRecord } from '../core/parse.js'
import { COLLAB_KEY, peekCollabState } from './collaboration.js'
import type { DaemonRuntime } from './runtime.js'

export { FACTORY_BOARD_LIMIT } from '../client/factoryBoard.js'

// Active bridges and swarms are server state, not persisted metadata. Apply the
// same additional check to board, insights and prerequisite lookups.
const FACTORY_NAMES_LIMIT = 200
interface FactoryVisibility { visible(id: string): boolean; busy(id: string): boolean }
const visibility = new WeakMap<DaemonRuntime, FactoryVisibility>()
// Keep overlap fingerprints with the private cached projection, not in the
// serialized board. Only return paths already present in the caller's patch.
const touched = new WeakMap<FactoryBoardRow, Set<string>>()
function* patchHeaders(diff: string) {
  for (const [, header] of diff.matchAll(/(?:^|\n)diff --git ([^\n]+)/g)) {
    if (!header) continue
    const fingerprint = new Bun.CryptoHasher('sha256').update(header).digest('hex')
    // --no-renames yields two equal-length paths, including embedded spaces.
    const name = header.startsWith('a/') ? header.slice(2, Math.floor(header.length / 2)) : header
    yield { fingerprint, name: name.slice(0, 1024) }
  }
}

export async function factoryOverlaps(runtime: DaemonRuntime, cwd: string, sessionId: string, diff: string): Promise<string[]> {
  const peers = (await factoryWorkspaceRows(runtime, cwd)).filter(row => row.sessionId !== sessionId && row.status !== 'applied' && row.status !== 'stopped')
  const shared: string[] = []
  for (const { fingerprint, name } of patchHeaders(diff)) {
    if (peers.some(row => touched.get(row)?.has(fingerprint))) shared.push(name)
    if (shared.length === 20) break
  }
  return shared
}

export function bindFactoryVisibility(runtime: DaemonRuntime, checks: FactoryVisibility): void {
  visibility.set(runtime, checks)
}

export function privateFactoryThread(cwd: string, key: string, metadata: Readonly<Record<string, unknown>>): boolean {
  if (!key.trim() || /^(?:channel|cron|schedule|background|subagent|swarm|hub|superagent|acp|factory):/i.test(key.trim())
    || (metadata.project_root !== undefined && metadata.project_root !== cwd)
    || (metadata.session_kind !== undefined && metadata.session_kind !== 'main')
    || (metadata.shared !== undefined && metadata.shared !== false)
    || ['channel', 'channel_id', 'parent_session_id', 'subagent_id', 'local_provider_binding', 'local_provider_profile', 'hub', 'hub_id', 'swarm_id']
      .some(field => Object.hasOwn(metadata, field))) return false
  const binding = metadata.acp_binding
  if (binding !== undefined && (!isRecord(binding) || binding.agent_id !== 'xerxes' || binding.transport !== 'native')) return false
  if (!Object.hasOwn(metadata, COLLAB_KEY)) return true
  const state = peekCollabState(metadata)
  return !!state && state.shared === false && Array.isArray(state.participants) && !state.participants.length
    && (state.owner === undefined || state.owner === 'local')
}

/** Pure projection. Do not call pipeline.snapshot: it recovers interrupted jobs by mutating their checkpoint. */
export function projectFactoryRow(cwd: string, sessionId: string, key: string, metadata: Readonly<Record<string, unknown>>, checkpoint: unknown, busy = false): FactoryBoardRow | undefined {
  if (!isRecord(checkpoint) || !privateFactoryThread(cwd, key, metadata) || typeof checkpoint.route !== 'string') return
  let route: unknown
  try { route = JSON.parse(checkpoint.route) } catch { return }
  if (!Array.isArray(route) || route[0] !== cwd) return
  const run = parseFactoryRun(checkpoint.run)
  if (!run || run.sessionId !== sessionId) return
  // A checkpoint cannot confer liveness. Mirror recovery for display only,
  // retaining the saved revision and time so polling never reorders old jobs.
  const interrupted = !busy && (run.status === 'running' || run.status === 'applying' || run.status === 'queued')
  const status = interrupted ? (run.status === 'queued' ? 'paused' : 'blocked') : run.status
  let stats = run.stats
  if (interrupted && stats) {
    const { estimatedUsd: _estimate, ...usage } = stats
    stats = { ...usage, complete: false }
  }
  const manual = metadata.title_derived !== true && typeof metadata.title === 'string' ? metadata.title.trim() : ''
  const title = manual && manual !== 'Darius Immortals' ? manual.slice(0, 160) : run.title ?? 'Darius Immortals'
  const checks = run.brief?.checks ?? []
  const passed = checks.filter((check, i) => run.evidence[i]?.exitCode === 0 && run.evidence[i]?.command === check.command).length
  // A replacement patch has no reviews until its own verification round begins.
  const round = run.stage === 'brief' || run.stage === 'build' ? undefined : run.rounds?.at(-1)
  const row = parseFactoryBoard([{
    id: run.id, sessionId, title, stage: run.stage, status, revision: run.revision, updatedAt: run.updatedAt,
    startedAt: run.startedAt, message: '', repairs: run.repairs, waitingFor: run.waitingFor, passed, total: checks.length,
    reviewsDone: round?.verdicts.length ?? 0, reviewsTotal: round?.required.length ?? 0,
    stats, issues: run.issues, workflowVersion: run.workflow?.version, handoffAt: run.handoffAt,
  }])?.[0]
  if (row && run.diff && status !== 'stopped' && status !== 'applied') {
    const paths = new Set<string>()
    for (const { fingerprint } of patchHeaders(run.diff)) {
      paths.add(fingerprint)
      if (paths.size >= 1000) break
    }
    touched.set(row, paths)
  }
  return row
}

export async function factoryWorkspaceRows(runtime: DaemonRuntime, cwd: string): Promise<FactoryBoardRow[]> {
  if (!isAbsolute(cwd)) return []
  // A live thread on either side of the I/O shadows its old private snapshot,
  // even if it became ineligible or was evicted while the read was in flight.
  const live = new Set(runtime.listSessions().map(session => session.id))
  const saved = await runtime.listSavedFactoryRows?.(cwd, live) ?? []
  const checks = visibility.get(runtime)
  const rows = new Map<string, FactoryBoardRow>()
  for (const row of saved) if (!live.has(row.sessionId)) rows.set(row.sessionId, row)
  for (const session of runtime.listSessions()) {
    rows.delete(session.id)
    if (session.cwd !== cwd) continue
    const row = projectFactoryRow(cwd, session.id, session.sessionKey, session.metadata, session.extra.factory_v1, checks?.busy(session.id))
    if (row) rows.set(session.id, row)
  }
  return [...rows.values()].filter(row => !checks || checks.visible(row.sessionId))
    .sort((a, b) => b.updatedAt - a.updatedAt || a.sessionId.localeCompare(b.sessionId))
}

/** The private name of every job, for the owner's own thread list. The shared lists only say "Darius Immortals". */
export async function factoryNames(runtime: DaemonRuntime): Promise<Record<string, string>> {
  const sessions = runtime.listSessions(), checks = visibility.get(runtime)
  const rows = await runtime.listSavedFactoryRows?.(undefined, new Set(sessions.map(session => session.id))) ?? []
  for (const session of sessions) {
    const row = projectFactoryRow(session.cwd, session.id, session.sessionKey, session.metadata, session.extra.factory_v1)
    if (row) rows.push(row)
  }
  return Object.fromEntries(rows.filter(row => !checks || checks.visible(row.sessionId))
    .sort((a, b) => b.updatedAt - a.updatedAt).slice(0, FACTORY_NAMES_LIMIT).map(row => [row.sessionId, row.title]))
}

export async function factoryPrerequisite(runtime: DaemonRuntime, cwd: string, id: string): Promise<'applied' | 'waiting' | 'missing'> {
  const jobs = (await factoryWorkspaceRows(runtime, cwd)).filter(row => row.id === id)
  return jobs.length !== 1 ? 'missing' : jobs[0]?.status === 'applied' ? 'applied' : 'waiting'
}
