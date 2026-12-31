// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { AsyncLocalStorage } from 'node:async_hooks'

import { isRecord } from '../core/parse.js'
import type { ToolExecutionContext } from '../executors/toolRegistry.js'
import { isHostedToolName } from '../tools/mcpTools.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import type { GoogleRequest } from './googleTools.js'

/** Every native Google tool. Keep in lockstep with registerGoogleTools (asserted by tests). */
export const GOOGLE_TOOL_NAMES: ReadonlySet<string> = Object.freeze(new Set([
  'gmail_search', 'gmail_read', 'gmail_draft', 'gmail_send', 'calendar_list', 'calendar_create', 'calendar_update', 'calendar_delete',
]))
export const isGoogleToolName = (name: string): boolean => GOOGLE_TOOL_NAMES.has(name)
export const isPrivateToolName = (name: string): boolean => isGoogleToolName(name) || isHostedToolName(name)

// Fixed literals: refusals never echo arguments, account data or provider text.
export const GOOGLE_DELEGATION_REFUSAL = 'Google tools are available only to the main agent of a private, local Xerxes Desktop chat. Delegated agents, swarm workers and side questions cannot use them.'
export const GOOGLE_INELIGIBLE_REFUSAL = 'Google tools require a private, local Xerxes Desktop chat with network access.'
export const GOOGLE_FORK_REFUSAL = 'This history contains private connector data, so it cannot be forked into a swarm worker. Add the worker without fork and brief it explicitly.'
export const GOOGLE_SIDE_QUESTION_NOTICE = 'The session transcript is withheld from this side question because it contains private connector data.'
/** Session metadata key set once a Google request is attempted; it survives compaction of the transcript. */
export const GOOGLE_DATA_METADATA_KEY = 'google_data_used'
export const CONNECTOR_DATA_METADATA_KEY = 'hosted_connector_data_used'

export type DelegatedKind = 'subagent' | 'resumed-subagent' | 'swarm-worker' | 'side-question'
export interface DelegatedCaller { readonly kind: DelegatedKind }

// Host-owned and set only by the delegation hosts. Tools, models and RPC params cannot set or clear it.
const delegatedScope = new AsyncLocalStorage<DelegatedCaller>()

export const delegatedCaller = (): DelegatedCaller | undefined => delegatedScope.getStore()

export function runAsDelegate<T>(kind: DelegatedKind, operation: () => T): T {
  return delegatedScope.run(Object.freeze({ kind }), operation)
}

/** Drives an event stream so every step (and every tool it dispatches) runs inside the delegated scope. */
export async function* iterateAsDelegate<T>(kind: DelegatedKind, source: AsyncIterable<T>): AsyncGenerator<T> {
  const caller: DelegatedCaller = Object.freeze({ kind })
  const iterator = delegatedScope.run(caller, () => source[Symbol.asyncIterator]())
  try {
    for (;;) {
      const next = await delegatedScope.run(caller, () => iterator.next())
      if (next.done) return
      yield next.value
    }
  } finally {
    await delegatedScope.run(caller, () => iterator.return?.())
  }
}

export const delegatedMetadata = (metadata: Readonly<Record<string, unknown>>): boolean =>
  !!metadata.swarmWorkerSessionId || !!metadata.swarmMember || !!metadata.swarmSessionId || metadata.sideQuestion === true
  || metadata.session_kind === 'subagent' || !!metadata.subagent_id || !!metadata.subagent_handle_id || !!metadata.parent_session_id

/** Dispatch-time check. Runs before argument parsing, credential lookup or any provider request. */
export function assertGoogleCallerAllowed(context?: Pick<ToolExecutionContext, 'metadata'>): void {
  if (delegatedCaller() || (context !== undefined && delegatedMetadata(context.metadata))) throw new Error(GOOGLE_DELEGATION_REFUSAL)
}

export const withoutGoogleTools = <T extends ToolDefinition>(tools: readonly T[]): T[] => tools.filter(t => !isPrivateToolName(t.function.name))

export interface GoogleRequestGate {
  readonly accounts: { request(service: 'gmail' | 'calendar', path: string, init?: RequestInit): Promise<unknown> } | undefined
  readonly localOnly: () => boolean
  readonly eligible: (sessionId: string) => boolean
}

/** The daemon's Google transport: delegated callers are refused before the account (and its Keychain token) is touched. */
export function gatedGoogleRequest(gate: GoogleRequestGate): GoogleRequest {
  return (service, path, init, sessionId) => {
    if (delegatedCaller()) throw new Error(GOOGLE_DELEGATION_REFUSAL)
    if (!gate.accounts || gate.localOnly() || !sessionId || !gate.eligible(sessionId)) throw new Error(GOOGLE_INELIGIBLE_REFUSAL)
    return gate.accounts.request(service, path, init)
  }
}

function callName(call: unknown): string | undefined {
  if (!isRecord(call)) return undefined
  if (isRecord(call.function) && typeof call.function.name === 'string') return call.function.name
  return typeof call.name === 'string' ? call.name : undefined
}

/**
 * True when a history may hold private Google data: the sticky metadata marker, an execution record (both survive
 * compaction) or a Google call/result message. Assistant prose can paraphrase results, so callers refuse or drop the
 * whole history instead of redacting individual messages.
 */
export function transcriptHasGoogleData(messages: readonly unknown[], executions: readonly unknown[] = [], metadata: Readonly<Record<string, unknown>> = {}): boolean {
  if (metadata[GOOGLE_DATA_METADATA_KEY] === true || metadata[CONNECTOR_DATA_METADATA_KEY] === true) return true
  for (const message of messages) {
    if (!isRecord(message)) continue
    if (message.role === 'tool' && typeof message.name === 'string' && isPrivateToolName(message.name)) return true
    if (Array.isArray(message.tool_calls) && message.tool_calls.some(call => { const n = callName(call); return n !== undefined && isPrivateToolName(n) })) return true
  }
  return executions.some(record => isRecord(record) && typeof record.name === 'string' && isPrivateToolName(record.name))
}
