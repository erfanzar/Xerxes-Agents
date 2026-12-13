// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { rec } from '../../client/wireSchema.js'
import { shareableLocalProfiles, type ShareableLocalProfile } from '../../protocol/shareableLocalProfiles.js'
import { GatewayClient } from '../gatewayClient.js'
import { createLocalProviderBroker, requestLocalProviderBroker, type LocalProviderBroker } from './localProviderBroker.js'
import type { PreparedRemoteWorkspace, RemoteWorkspacePreparation } from './machineHandoff.js'

export { shareableLocalProfiles, type ShareableLocalProfile } from '../../protocol/shareableLocalProfiles.js'

type Rpc = (method: string, params: Record<string, unknown>) => Promise<unknown>
export interface RemoteTaskReview {
  readonly destination: string; readonly workspace: string; readonly sessionId: string
  readonly remoteModel: string; readonly remoteProfile: string; readonly localRequirement: string
  readonly running: boolean; readonly localBindingSupported: boolean; readonly localBundleSupported?: boolean
  readonly profiles: readonly ShareableLocalProfile[]; readonly inventoryError: string
}
export type RemoteTaskDecision = { readonly kind: 'remote' } | {
  readonly kind: 'local'; readonly profile: string; readonly profiles?: readonly string[]
  readonly durationMinutes: number; readonly maxRequests: number; readonly maxOutputTokens: number | null
  readonly maxConcurrent: number; readonly consentProviderControlledOutput: boolean
}

const label = (v: unknown, max = 512): string => (typeof v === 'string' && v.length <= max && !/[\x00-\x1f\x7f]/.test(v) ? v : '')
const failure = () => new Error('Remote task setup failed. Review the connection and selected provider before retrying.')

export async function prepareRemoteTask(
  remote: RemoteWorkspacePreparation,
  localRpc: Rpc,
  review: (value: RemoteTaskReview, signal: AbortSignal) => Promise<RemoteTaskDecision>,
): Promise<PreparedRemoteWorkspace> {
  remote.signal.throwIfAborted()
  const lifetime = new AbortController(), signal = AbortSignal.any([remote.signal, lifetime.signal])
  const brokers: LocalProviderBroker[] = [], routes = new Map<string, LocalProviderBroker>()
  let closing: Promise<void> | undefined
  const gateway = new GatewayClient({
    externalSocketPath: remote.socketPath, projectDir: remote.projectDir,
    providerRelay: (id, frame, abort) => routes.has(id) ? requestLocalProviderBroker(routes.get(id)!.path, frame, abort) : Promise.resolve({ error: 'grant_unavailable' }),
  })
  const close = (): Promise<void> => (closing ??= Promise.resolve().then(async () => {
    lifetime.abort(); gateway.close(); await Promise.all(brokers.map(b => b.close())); routes.clear()
  }))
  const abort = () => { void close().catch(() => {}) }
  signal.addEventListener('abort', abort, { once: true })
  gateway.on('event', ev => { if (ev.type === 'gateway.closed') abort() })
  try {
    await gateway.start(); signal.throwIfAborted()
    const session = rec(await gateway.request(remote.resumeSessionId ? 'session.resume' : 'session.create', remote.resumeSessionId ? { session_id: remote.resumeSessionId, history_limit: 0 } : {}))
    const sessionId = label(session.session_id)
    if (!/^[a-zA-Z0-9_-]{1,128}$/.test(sessionId) || (remote.resumeSessionId && sessionId !== remote.resumeSessionId)) throw failure()
    const status = rec(await gateway.request('session.status', { history_limit: 0, structured: true }))
    const current = rec(status.session), info = rec(session.info), sessionKey = label(current.key)
    if (current.cwd !== remote.projectDir || !sessionKey) throw failure()
    let profiles: readonly ShareableLocalProfile[] = [], inventoryError = ''
    try { profiles = shareableLocalProfiles(await localRpc('provider.relay.inventory', {})) }
    catch { inventoryError = 'Local provider inventory unavailable. Configure a local profile with /provider, or use remote setup.' }
    signal.throwIfAborted()
    const input: RemoteTaskReview = Object.freeze({
      destination: remote.machine.target, workspace: remote.projectDir, sessionId,
      remoteModel: label(current.model), remoteProfile: label(current.profile_name), localRequirement: label(current.local_provider_label, 600),
      running: current.status !== 'idle', localBindingSupported: info.remote_provider_binding_supported === true,
      localBundleSupported: info.remote_provider_bundle_supported === true, profiles, inventoryError,
    })
    const decision = await review(input, signal)
    signal.throwIfAborted()
    if (decision.kind === 'local') {
      const names = decision.profiles ?? [decision.profile]
      if (!Array.isArray(names) || !names.length || names.length > 32 || new Set(names).size !== names.length || !names.includes(decision.profile) || (names.length > 1 && !input.localBundleSupported)) throw failure()
      const selected = [decision.profile, ...names.filter(n => n !== decision.profile)].map(n => profiles.find(p => p.name === n))
      const inRange = (v: unknown, lo: number, hi: number) => typeof v === 'number' && Number.isSafeInteger(v) && v >= lo && v <= hi
      if (!input.localBindingSupported || input.running || selected.some(p => !p?.supported)
        || !inRange(decision.durationMinutes, 1, 480) || !inRange(decision.maxRequests, 1, 10000) || !inRange(decision.maxConcurrent, 1, 16)
        || selected.some(p => p!.providerControlledOutput ? !decision.consentProviderControlledOutput : !inRange(decision.maxOutputTokens, 1, 1_000_000))) throw failure()
      const expiresAt = Date.now() + decision.durationMinutes * 60_000, selections = []
      for (const p of selected) {
        signal.throwIfAborted()
        const broker = await createLocalProviderBroker(localRpc, {
          consent: true, destination: input.destination, workspace: input.workspace, profile: p!.name, model: p!.model,
          expires_at: expiresAt, max_requests: decision.maxRequests, max_output_tokens: p!.providerControlledOutput ? null : decision.maxOutputTokens,
          max_concurrent: decision.maxConcurrent, ...(p!.providerControlledOutput ? { consent_provider_controlled_output: true } : {}),
        }, signal)
        brokers.push(broker)
        selections.push({ source: 'local workstation (this SSH window)', profile: p!.name, model: p!.model, ...(broker.capabilities ? { capabilities: broker.capabilities } : {}) })
      }
      signal.throwIfAborted()
      const bound = rec(await gateway.request('provider.remote.bind', { consent: true, ...selections[0], ...(selections.length > 1 ? { alternatives: selections.slice(1) } : {}) }))
      const marker = rec(bound.binding), markers = [marker, ...(Array.isArray(marker.alternatives) ? marker.alternatives.map(rec) : [])]
      if (bound.ok !== true || markers.length !== selected.length) throw failure()
      for (const [idx, cur] of markers.entries()) {
        if (cur.workspace !== input.workspace || cur.model !== selected[idx]!.model || cur.profile !== selected[idx]!.name
          || typeof cur.binding !== 'string' || !/^[a-f0-9]{32}$/.test(cur.binding) || routes.has(cur.binding)) throw failure()
        routes.set(cur.binding, brokers[idx]!)
      }
    }
    signal.throwIfAborted()
    return { sessionId, sessionKey, close }
  } catch { await close(); throw failure() }
}
