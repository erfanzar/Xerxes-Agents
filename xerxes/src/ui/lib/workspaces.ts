// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { compactObj, rec } from '../../client/wireSchema.js'
import type { GatewayRpc } from '../app/interfaces.js'

export interface WorkspaceRecord { id: string; taskId: string; path: string; branch: string; error?: string }
export interface WorkspaceReview extends WorkspaceRecord { setup?: string; reviewId?: string; base: string; head: string; snapshotTree?: string; status: string; diff: string }
export interface WorkspaceApplyCheck { message: string; destination: string; destinationState?: string }
export interface WorkspaceIntegration { id: string; backupPath: string; destination: string; status: string; paths: string[]; error: string }

const errOf = (r: Readonly<Record<string, unknown>>, fallback: string) => new Error(typeof r.error === 'string' ? r.error : fallback)

function record(value: unknown): WorkspaceRecord {
  const row = rec(value)
  if (typeof row.id !== 'string' || typeof row.path !== 'string' || typeof row.branch !== 'string') throw new Error('Invalid workspace record')
  return { id: row.id, path: row.path, branch: row.branch, taskId: typeof row.taskId === 'string' ? row.taskId : 'Unavailable record', ...(typeof row.error === 'string' ? { error: row.error } : {}) }
}

export async function listWorkspaces(rpc: GatewayRpc, after?: string) {
  const res = rec(await rpc('workspace.list', after ? { after } : {})), inv = rec(res.inventory)
  if (res.ok !== true || !Array.isArray(inv.records)) throw errOf(res, 'Workspace inventory unavailable')
  return { records: inv.records.map(record), next: typeof inv.next === 'string' ? inv.next : undefined }
}

export async function inspectWorkspace(rpc: GatewayRpc, id: string): Promise<WorkspaceReview> {
  const res = rec(await rpc('workspace.inspect', { workspace_id: id }))
  if (res.ok !== true) throw errOf(res, 'Workspace review unavailable')
  const d = rec(res.review), row = record(d)
  if (row.id !== id || typeof d.base !== 'string' || typeof d.head !== 'string' || typeof d.diff !== 'string' || typeof d.status !== 'string') throw new Error('Invalid workspace review')
  return { ...row, ...compactObj({ setup: typeof d.setup === 'string' ? d.setup : undefined, reviewId: typeof d.reviewId === 'string' ? d.reviewId : undefined, snapshotTree: typeof d.snapshotTree === 'string' ? d.snapshotTree : undefined }), base: d.base, head: d.head, diff: d.diff, status: d.status }
}

export async function checkWorkspaceApply(rpc: GatewayRpc, review: WorkspaceReview): Promise<WorkspaceApplyCheck> {
  if (!review.reviewId) throw new Error('This daemon cannot bind integration checks to a review; update it first')
  const res = rec(await rpc('workspace.checkApply', { workspace_id: review.id, review_id: review.reviewId })), chk = rec(res.check)
  if (res.ok !== true || chk.reviewId !== review.reviewId || typeof chk.canApply !== 'boolean' || typeof chk.destination !== 'string') throw errOf(res, 'Invalid integration check')
  return { destination: chk.destination, ...(chk.canApply && typeof chk.destinationState === 'string' && /^[a-f0-9]{64}$/.test(chk.destinationState) ? { destinationState: chk.destinationState } : {}), message: chk.canApply ? `Patch applies cleanly to ${chk.destination} at check time. No files changed.` : `Cannot apply: ${typeof chk.error === 'string' ? chk.error : 'integration check failed'}` }
}

export async function applyWorkspaceReview(rpc: GatewayRpc, review: WorkspaceReview, check: WorkspaceApplyCheck): Promise<string> {
  if (!review.reviewId || !check.destinationState) throw new Error('Check the current review before applying')
  const res = rec(await rpc('workspace.apply', { workspace_id: review.id, review_id: review.reviewId, destination_state: check.destinationState, confirm: true })), int = rec(res.integration)
  if (res.ok !== true || int.status !== 'applied' || int.destination !== check.destination || typeof int.backupPath !== 'string') throw errOf(res, 'Apply result unavailable; inspect the destination before retrying')
  return `Applied to ${int.destination}. Backup: ${int.backupPath}`
}

export async function inspectWorkspaceIntegration(rpc: GatewayRpc, id: string) {
  const res = rec(await rpc('workspace.integration.inspect', { integration_id: id })), insp = rec(res.inspection)
  if (res.ok !== true || insp.id !== id || !Array.isArray(insp.files)) throw errOf(res, 'Recovery inspection unavailable')
  return insp.files.map(v => {
    const f = rec(v)
    if (typeof f.path !== 'string' || typeof f.reason !== 'string' || !['preserve', 'restore', 'unchanged', 'conflict'].includes(String(f.action))) throw new Error('Invalid recovery file state')
    return { path: f.path, action: String(f.action), reason: f.reason }
  })
}

export async function listWorkspaceIntegrations(rpc: GatewayRpc, after?: string) {
  const res = rec(await rpc('workspace.integrations', after ? { after } : {})), inv = rec(res.inventory)
  if (res.ok !== true || !Array.isArray(inv.records)) throw errOf(res, 'Integration inventory unavailable')
  return {
    records: inv.records.map(v => {
      const r = rec(v)
      if (typeof r.id !== 'string' || typeof r.backupPath !== 'string') throw new Error('Invalid integration record')
      return { id: r.id, backupPath: r.backupPath, destination: typeof r.destination === 'string' ? r.destination : '', status: typeof r.status === 'string' ? r.status : 'unavailable', error: typeof r.error === 'string' ? r.error : '', paths: Array.isArray(r.paths) ? r.paths.filter((p): p is string => typeof p === 'string') : [] }
    }),
    next: typeof inv.next === 'string' ? inv.next : undefined,
  }
}

export async function recoverWorkspaceIntegration(rpc: GatewayRpc, id: string) {
  const res = rec(await rpc('workspace.recover', { integration_id: id, confirm: true })), r = rec(res.recovery)
  if (res.ok !== true || r.id !== id || !['abandoned', 'applied', 'rolled-back', 'needs-recovery'].includes(String(r.status)) || !Array.isArray(r.conflicts)) throw errOf(res, 'Recovery result unavailable; inspect before retrying')
  if (r.status === 'abandoned') return 'Incomplete preparation abandoned. No destination files changed.'
  if (r.status === 'applied') return 'Completed apply preserved; leftover lock released.'
  return r.status === 'rolled-back' ? 'Original files restored.' : `Concurrent edits preserved. Still needs recovery: ${r.conflicts.join(', ')}`
}
