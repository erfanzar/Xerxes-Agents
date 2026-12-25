// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import { isRecord } from '../core/parse.js'
import type { DataTrust, OutboundGate, OutboundRequestSummary } from '../security/boundaryTypes.js'
import { boundaryPermissionPort, DataBoundary, parseDataBoundaryConfig, type BoundaryPermissionPort } from '../security/dataBoundary.js'
import { DisclosureLog } from '../security/disclosureLog.js'
import type { JsonObject } from '../types/toolCalls.js'
import type { OutboundGateContext } from './outboundGate.js'

export interface BoundarySession {
  readonly id?: string; readonly cwd: string; readonly model?: string; readonly metadata: Record<string, unknown>
  readonly messages?: readonly object[]
}
export interface SessionBoundaryOptions<S extends BoundarySession> {
  readonly runtime: () => Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly trustOf: (session: S) => DataTrust; readonly registry?: BoundaryRegistry
}
export interface OutboundGateFactoryOptions<S extends BoundarySession> {
  readonly runtime: () => Record<string, unknown>; readonly env?: Record<string, string | undefined>
  readonly routeOf: (session: S, model: string) => { readonly trust: DataTrust; readonly provider: string }
  readonly approve?: (summary: OutboundRequestSummary, signal?: AbortSignal) => Promise<boolean>; readonly log?: DisclosureLog
}

export class BoundaryRegistry {
  private readonly entries = new Map<string, { readonly key: string; readonly boundary: DataBoundary }>()
  boundaryFor(root: string, runtime: Record<string, unknown>, env: Record<string, string | undefined> = process.env): DataBoundary | undefined {
    const key = resolve(root), config = parseDataBoundaryConfig(runtime, env, { root: key })
    if (config.mode === 'off') return undefined
    const settings = JSON.stringify(config)
    let entry = this.entries.get(key)
    if (entry === undefined || entry.key !== settings) {
      entry = { key: settings, boundary: new DataBoundary(config, key) }
      this.entries.set(key, entry)
    }
    return entry.boundary
  }
}

/** Tools that have another agent read for the chat; what it read is not in the chat's own calls. */
const DELEGATING_TOOLS = new Set(['AgentTool', 'SpawnAgents', 'TaskCreateTool', 'SendMessageTool', 'ResetAgent', 'HandoffTool', 'Workflow'])

/**
 * What a chat on a local model read earlier still counts after a restart, and when it read it in Local, where no
 * boundary runs: its past calls go through the boundary once, as they would have then.
 */
function recallReads(boundary: DataBoundary, session: BoundarySession, agentId: string): void {
  if (session.metadata.last_compaction !== undefined) { boundary.markTainted(agentId, 'an earlier part of the chat was summarized'); return }
  for (const message of session.messages ?? []) {
    const calls = (message as { readonly tool_calls?: unknown }).tool_calls
    if (!Array.isArray(calls)) continue
    for (const call of calls) {
      const fn: unknown = isRecord(call) ? call.function : undefined
      if (!isRecord(fn) || typeof fn.name !== 'string') continue
      if (DELEGATING_TOOLS.has(fn.name)) boundary.markTainted(agentId, `${fn.name} worked for the chat`)
      else boundary.toolVerdict({ function: { name: fn.name, arguments: callArguments(fn.arguments) } }, { trust: 'local', agentId })
    }
  }
}

function callArguments(value: unknown): JsonObject {
  if (isRecord(value)) return value as JsonObject
  if (typeof value !== 'string') return {}
  try { const parsed: unknown = JSON.parse(value); return isRecord(parsed) ? parsed as JsonObject : {} } catch { return {} }
}

export function createSessionBoundaryFactory<S extends BoundarySession>(options: SessionBoundaryOptions<S>): (session: S) => BoundaryPermissionPort | undefined {
  const registry = options.registry ?? new BoundaryRegistry(), recalled = new WeakMap<DataBoundary, Set<string>>()
  return session => {
    const boundary = registry.boundaryFor(session.cwd, options.runtime(), options.env ?? process.env)
    if (boundary === undefined) return undefined
    let trust: DataTrust = 'cloud'
    try { trust = options.trustOf(session) } catch { /* fail closed as cloud */ }
    const port = boundaryPermissionPort(boundary, () => trust)
    if (session.id === undefined) return port
    // Every chat of a folder runs as the same few agents, so what a chat read is kept under the chat's own name.
    const chat = `chat:${session.id}`
    if (trust === 'local') {
      const done = recalled.get(boundary) ?? new Set<string>()
      if (!done.has(chat)) recallReads(boundary, session, chat)
      recalled.set(boundary, done.add(chat))
    }
    return {
      ...port, reason: call => port.reason(call, chat),
      toolDisposition: call => {
        const disposition = port.toolDisposition(call, chat)
        if (trust === 'local' && DELEGATING_TOOLS.has(call.function.name)) boundary.markTainted(chat, `${call.function.name} worked for the chat`)
        return disposition
      },
    }
  }
}

export function createOutboundGateFactory<S extends BoundarySession>(options: OutboundGateFactoryOptions<S>): (session: S, model: string) => OutboundGateContext | undefined {
  const gates = new Map<string, { readonly key: string; readonly gate: OutboundGate }>()
  let log = options.log
  return (session, model) => {
    const root = resolve(session.cwd), config = parseDataBoundaryConfig(options.runtime(), options.env ?? process.env, { root })
    if (config.mode === 'off') return undefined
    const key = JSON.stringify(config)
    let entry = gates.get(root)
    if (entry === undefined || entry.key !== key) {
      log ??= new DisclosureLog()
      entry = { key, gate: new DataBoundary(config, root).outboundGate({ approve: options.approve ?? (async () => false), log }) }
      gates.set(root, entry)
    }
    let route: { readonly trust: DataTrust; readonly provider: string } = { trust: 'cloud', provider: model }
    try { route = options.routeOf(session, model) } catch { /* fail closed as cloud */ }
    return { gate: entry.gate, trust: route.trust, provider: route.provider, purpose: 'turn', ...(session.id === undefined ? {} : { sessionId: session.id }) }
  }
}
