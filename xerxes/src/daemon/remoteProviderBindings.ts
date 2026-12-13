// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'
import type { LlmClient } from '../llms/client.js'
import { LocalRelayClient } from '../llms/localRelayClient.js'
import { parseLocalProviderCapabilities, type LocalProviderCapabilities } from '../protocol/localProviderCapabilities.js'
import { LocalProviderRelayError, type RelayFailureCode } from '../security/localProviderRelay.js'
import { MAX_RELAY_DELTA_BYTES, type ProviderRelayRequest } from '../security/providerRelayProtocol.js'

export const LOCAL_PROVIDER_BINDING = 'local_provider_binding'
interface Session { id: string; cwd: string; metadata: Record<string, unknown> }
export interface LocalProviderSelection { source: string; profile: string; model: string; capabilities?: LocalProviderCapabilities; alternatives?: readonly LocalProviderSelection[] }
interface Marker extends LocalProviderSelection { version: 1; binding: string; workspace: string; alternatives?: readonly Marker[] }
export interface RemoteProviderRequest { binding: string; request_id: string; frame: ProviderRelayRequest }
interface Pending { settle(value: unknown): void; reject(error: Error): void }
interface Binding { restorable?: boolean; alternatives?: Binding[]; owner: object; marker: Marker; pending: Map<string, Pending>; streams: Set<string>; send: (request: RemoteProviderRequest) => boolean }

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const validField = (v: unknown): v is string => typeof v === 'string' && v.trim() !== '' && v.length <= 512 && !/[\x00-\x1f\x7f]/.test(v)
const hexId = (): string => randomBytes(16).toString('hex')
const relayErr = (code: RelayFailureCode, restorable?: boolean) => new LocalProviderRelayError(code, restorable ? { restorable: true } : undefined)

export function localProviderLabel(metadata: Record<string, unknown>): string {
  if (!Object.hasOwn(metadata, LOCAL_PROVIDER_BINDING)) return ''
  const m = metadata[LOCAL_PROVIDER_BINDING]
  const profile = typeof metadata.local_provider_profile === 'string' ? metadata.local_provider_profile : isObj(m) ? m.profile : undefined
  return typeof profile === 'string' && profile.length <= 512 && !/[\x00-\x1f\x7f]/.test(profile)
    ? `Local provider: ${profile} · requires local access` : 'Local provider required · review access'
}

export function localProviderCapabilities(metadata: Record<string, unknown>, model: string): LocalProviderCapabilities | undefined {
  const m = localProviderSelections(metadata).find(r => r.model === model && (!metadata.local_provider_profile || r.profile === metadata.local_provider_profile))
  if (!m) return undefined
  try { return parseLocalProviderCapabilities('capabilities' in m ? m.capabilities : undefined, model) } catch { return undefined }
}

export function localProviderSelections(metadata: Record<string, unknown>): readonly LocalProviderSelection[] {
  const raw = metadata[LOCAL_PROVIDER_BINDING]
  if (!isObj(raw)) return []
  return [raw, ...(Array.isArray(raw.alternatives) ? raw.alternatives.slice(0, 31) : [])].flatMap(v => {
    if (!isObj(v) || typeof v.source !== 'string' || typeof v.profile !== 'string' || typeof v.model !== 'string') return []
    try { const capabilities = parseLocalProviderCapabilities(v.capabilities, v.model); return [{ source: v.source, profile: v.profile, model: v.model, ...(capabilities ? { capabilities } : {}) }] }
    catch { return [] }
  })
}

export class RemoteProviderBindings {
  private readonly bindings = new Map<string, Binding>()
  private readonly restorable = new Set<string>()
  constructor(private readonly timeoutMs = 60_000) {}

  bind(owner: object, session: Session, selection: LocalProviderSelection, send: Binding['send'], options: { restorable?: boolean } = {}): Marker {
    if (selection.alternatives !== undefined && (!Array.isArray(selection.alternatives) || selection.alternatives.length > 31)) throw relayErr('invalid_request')
    const markers = [selection, ...(selection.alternatives ?? [])].map((c, i): Marker => {
      if (!c || (i > 0 && c.alternatives !== undefined) || ![c.source, c.profile, c.model].every(validField)) throw relayErr('invalid_request')
      let capabilities: LocalProviderCapabilities | undefined
      try { capabilities = parseLocalProviderCapabilities(c.capabilities, c.model) } catch { throw relayErr('invalid_request') }
      return { version: 1, binding: hexId(), workspace: session.cwd, source: c.source, profile: c.profile, model: c.model, ...(capabilities ? { capabilities } : {}) }
    })
    if (new Set(markers.map(m => JSON.stringify([m.profile, m.model]))).size !== markers.length) throw relayErr('invalid_request')
    const old = this.bindings.get(session.id)
    if (old && old.owner !== owner) throw relayErr('grant_unavailable')
    if ((old && this.group(old).some(r => r.pending.size)) || (!old && this.bindings.size >= 128)) throw relayErr('concurrency_limit')
    const routes = markers.map(marker => ({ owner, marker, pending: new Map<string, Pending>(), streams: new Set<string>(), send }))
    const primary: Binding = routes[0]!
    if (routes.length > 1) { primary.alternatives = routes.slice(1); primary.marker.alternatives = markers.slice(1) }
    if (old) for (const r of this.group(old)) this.cancelStreams(r)
    primary.restorable = options.restorable === true
    this.bindings.set(session.id, primary); this.restorable.delete(session.id)
    session.metadata[LOCAL_PROVIDER_BINDING] = structuredClone(primary.marker)
    session.metadata.local_provider_profile = primary.marker.profile
    return structuredClone(primary.marker)
  }

  client(session: Session, model: string, explicitProfile?: string): LlmClient | undefined {
    const res = this.resolveRoute(session, model, explicitProfile)
    return res ? this.makeClient(session.id, res.binding, res.selected) : undefined
  }

  sourceClient(session: Session, model: string, explicitProfile?: string): { llm: LlmClient; route: string; profile: string } | undefined {
    const res = this.resolveRoute(session, model, explicitProfile)
    if (!res) return undefined
    return { llm: this.makeClient(session.id, res.binding, res.selected), route: createHash('sha256').update(JSON.stringify(res.selected.marker)).digest('hex'), profile: res.selected.marker.profile }
  }

  reply(owner: object, bindingId: unknown, requestId: unknown, value: unknown): void {
    const binding = [...this.bindings.values()].flatMap(b => this.group(b)).find(b => b.marker.binding === bindingId && b.owner === owner)
    const pending = typeof requestId === 'string' ? binding?.pending.get(requestId) : undefined
    if (!pending) throw relayErr('grant_unavailable')
    try { if (Buffer.byteLength(JSON.stringify(value)) > MAX_RELAY_DELTA_BYTES + 4096) throw 0 }
    catch { pending.reject(relayErr('provider_failed')); return }
    pending.settle(value)
  }

  lost(session: Session): boolean { return Object.hasOwn(session.metadata, LOCAL_PROVIDER_BINDING) && !this.bindings.has(session.id) }

  useRemote(session: Session): void {
    const b = this.bindings.get(session.id)
    if (b && this.group(b).some(r => r.pending.size || r.streams.size)) throw relayErr('concurrency_limit')
    this.bindings.delete(session.id); this.restorable.delete(session.id)
    delete session.metadata[LOCAL_PROVIDER_BINDING]; delete session.metadata.local_provider_profile
  }

  disconnect(owner: object): void {
    for (const [id, b] of this.bindings) if (b.owner === owner) {
      this.bindings.delete(id)
      if (b.restorable) this.restorable.add(id)
      while (this.restorable.size > 1024) this.restorable.delete(this.restorable.values().next().value!)
      for (const r of this.group(b)) { this.cancelStreams(r); for (const p of [...r.pending.values()]) p.reject(relayErr('grant_unavailable', b.restorable === true)) }
    }
  }

  close(): void { for (const b of [...this.bindings.values()]) this.disconnect(b.owner) }

  private makeClient(sessionId: string, binding: Binding, selected: Binding): LlmClient {
    return new LocalRelayClient((frame, signal) => {
      const cur = this.bindings.get(sessionId)
      if (!cur) return Promise.reject(relayErr('grant_unavailable', this.restorable.has(sessionId)))
      const route = cur === binding ? selected : this.group(cur).find(i => i.marker.profile === selected.marker.profile && i.marker.model === selected.marker.model)
      return route ? this.call(route, frame, signal) : Promise.reject(relayErr('route_changed'))
    })
  }

  private resolveRoute(session: Session, model: string, explicitProfile?: string): { binding: Binding; selected: Binding } | undefined {
    if (!Object.hasOwn(session.metadata, LOCAL_PROVIDER_BINDING)) return undefined
    const binding = this.bindings.get(session.id), marker = session.metadata[LOCAL_PROVIDER_BINDING]
    if (!binding || !isObj(marker) || marker.binding !== binding.marker.binding || session.cwd !== binding.marker.workspace) throw relayErr('grant_unavailable')
    const candidates = this.group(binding).filter(r => r.marker.model === model)
    const preferred = explicitProfile ?? (typeof session.metadata.local_provider_profile === 'string' ? session.metadata.local_provider_profile : binding.marker.profile)
    const selected = candidates.find(r => r.marker.profile === preferred) ?? (!explicitProfile && candidates.length === 1 ? candidates[0] : undefined)
    if (!selected) throw relayErr('route_mismatch')
    return { binding, selected }
  }

  private group(b: Binding): Binding[] { return [b, ...(b.alternatives ?? [])] }
  private cancelStreams(b: Binding): void {
    for (const id of b.streams) { try { b.send({ binding: b.marker.binding, request_id: hexId(), frame: { op: 'cancel', id } }) } catch { /* Closed. */ } }
    b.streams.clear()
  }

  private call(b: Binding, frame: ProviderRelayRequest, signal?: AbortSignal): Promise<unknown> {
    if (signal?.aborted) return Promise.reject(relayErr('cancelled'))
    if (b.pending.size >= 16 || (frame.op === 'next' && !b.streams.has(frame.id) && b.streams.size >= 16)) return Promise.reject(relayErr('concurrency_limit'))
    if (frame.op === 'cancel') b.streams.delete(frame.id); else b.streams.add(frame.id)
    const id = hexId()
    return new Promise((resolve, reject) => {
      const failUnavail = () => finish(undefined, relayErr('grant_unavailable', b.restorable === true))
      const cancel = () => finish(undefined, relayErr('cancelled'))
      const finish = (value: unknown, error?: Error) => {
        if (!b.pending.delete(id)) return
        clearTimeout(timer); signal?.removeEventListener('abort', cancel)
        if (isObj(value) && ('error' in value || value.done === true)) b.streams.delete(frame.id)
        if (error) reject(error); else resolve(value)
      }
      const timer = setTimeout(failUnavail, this.timeoutMs); timer.unref?.()
      b.pending.set(id, { settle: v => finish(v), reject: e => finish(undefined, e) })
      signal?.addEventListener('abort', cancel, { once: true })
      if (signal?.aborted) { cancel(); return }
      try { if (!b.send({ binding: b.marker.binding, request_id: id, frame })) failUnavail() } catch { failUnavail() }
    })
  }
}
