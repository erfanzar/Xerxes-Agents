// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import type { GatewayRpc } from '../app/interfaces.js'
import type { SubagentStatus } from '../types.js'

export interface SubagentRetryAgent {
  readonly closed?: boolean; readonly error?: string; readonly history_session_id?: string
  readonly id?: string; readonly name?: string; readonly prompt_profile?: string
  readonly status?: string; readonly title?: string; readonly updated_at?: string
}
export interface SubagentRetryResponse { readonly agent?: SubagentRetryAgent; readonly error?: string; readonly ok?: boolean }

const ACTIVE_STATUSES: ReadonlySet<SubagentStatus> = new Set(['queued', 'running'])
const FAILED_STATUSES: ReadonlySet<SubagentStatus> = new Set(['error', 'failed', 'interrupted', 'timeout'])

export const subagentRetryable = (status: SubagentStatus): boolean => !ACTIVE_STATUSES.has(status)
export const subagentFailed = (status: SubagentStatus): boolean => FAILED_STATUSES.has(status)

export async function retrySubagent(rpc: GatewayRpc, task: string, message?: string): Promise<SubagentRetryResponse> {
  return (await rpc<SubagentRetryResponse>('subagent.retry', { task, ...(message?.trim() ? { message: message.trim() } : {}) }))
    ?? { ok: false, error: 'no response from the daemon' }
}
