// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import type { DataTrust, OutboundGate, OutboundRequestSummary } from '../security/boundaryTypes.js'
import { boundaryPermissionPort, DataBoundary, parseDataBoundaryConfig, type BoundaryPermissionPort } from '../security/dataBoundary.js'
import { DisclosureLog } from '../security/disclosureLog.js'
import type { OutboundGateContext } from './outboundGate.js'

export interface BoundarySession { readonly id?: string; readonly cwd: string; readonly model?: string; readonly metadata: Record<string, unknown> }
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

export function createSessionBoundaryFactory<S extends BoundarySession>(options: SessionBoundaryOptions<S>): (session: S) => BoundaryPermissionPort | undefined {
  const registry = options.registry ?? new BoundaryRegistry()
  return session => {
    const boundary = registry.boundaryFor(session.cwd, options.runtime(), options.env ?? process.env)
    if (boundary === undefined) return undefined
    let trust: DataTrust = 'cloud'
    try { trust = options.trustOf(session) } catch { /* fail closed as cloud */ }
    return boundaryPermissionPort(boundary, () => trust)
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
