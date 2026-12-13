// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Renderer-side Hub cockpit IPC adapter providing `SocketFactory` and `ensureSession` without holding credentials. */

import type { SessionCheck, SocketFactory, SocketHandlers } from '../../client/hubConnection.js'
import { isPlainObject } from '../../client/wireSchema.js'
import type { CockpitAction, CockpitFailure, CockpitProgress, CockpitReplyMap, HubSocketEvent } from '../hubShared.js'
import type { XerxesBridge } from './types.js'

export interface CockpitApi {
  call(action: string, params?: Record<string, unknown>): Promise<unknown>
  onSocket(handler: (event: HubSocketEvent) => void): () => void
  onProgress(handler: (progress: CockpitProgress) => void): () => void
}

export function cockpitApiFrom(bridge: XerxesBridge | undefined): CockpitApi | undefined {
  if (!bridge?.hubCockpit || !bridge.onHubSocket || !bridge.onHubProgress) return undefined
  return { call: (a, p) => bridge.hubCockpit!(a, p), onSocket: h => bridge.onHubSocket!(h), onProgress: h => bridge.onHubProgress!(h) }
}

export const windowCockpitApi = (): CockpitApi | undefined => (typeof window === 'undefined' ? undefined : cockpitApiFrom(window.xerxes))

export type CockpitReply<A extends CockpitAction> = ({ readonly ok: true } & CockpitReplyMap[A]) | CockpitFailure

export async function cockpitCall<A extends CockpitAction>(api: CockpitApi, action: A, params: Record<string, unknown> = {}): Promise<CockpitReply<A>> {
  let value: unknown
  try { value = await api.call(action, params) }
  catch (err) { return { ok: false, code: 'cli_failed', message: err instanceof Error ? err.message.slice(0, 300) : 'The desktop could not reach its Hub service.' } }
  if (isPlainObject(value)) {
    if (value.ok === true) return value as unknown as CockpitReply<A>
    if (value.ok === false && typeof value.code === 'string' && typeof value.message === 'string') return value as unknown as CockpitFailure
  }
  return { ok: false, code: 'bad_output', message: 'The desktop answered with something this page cannot read.' }
}

function randomSocketId(): string {
  const bytes = new Uint8Array(12)
  globalThis.crypto.getRandomValues(bytes)
  return `hs${Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('')}`
}

export interface CockpitSockets { readonly factory: SocketFactory; dispose(): void }

export function createCockpitSockets(api: CockpitApi, newId: () => string = randomSocketId): CockpitSockets {
  const live = new Map<string, SocketHandlers>()
  let stop: (() => void) | undefined
  const finish = (id: string, code: number, reason: string): void => { const h = live.get(id); if (h) { live.delete(id); h.close(code, reason) } }
  const route = (ev: HubSocketEvent): void => {
    const h = live.get(ev.id)
    if (!h) return
    if (ev.type === 'open') h.open()
    else if (ev.type === 'message') h.message(ev.data)
    else if (ev.type === 'binary') h.binary()
    else if (ev.type === 'error') h.error()
    else if (ev.type === 'close') finish(ev.id, ev.code, ev.reason)
  }
  const factory: SocketFactory = (_url, handlers) => {
    stop ??= api.onSocket(route)
    const id = newId()
    live.set(id, handlers)
    void cockpitCall(api, 'socket.open', { id }).then(r => { if (!r.ok) finish(id, 1006, r.message) })
    return {
      send: data => { void cockpitCall(api, 'socket.send', { id, data }).then(r => { if (!r.ok) finish(id, 1006, r.message) }) },
      close: (code, reason) => {
        void cockpitCall(api, 'socket.close', { id, ...(code === undefined ? {} : { code }), ...(reason === undefined ? {} : { reason }) })
          .then(r => { if (!r.ok) finish(id, code ?? 1000, reason ?? '') })
      },
    }
  }
  return { factory, dispose() { stop?.(); stop = undefined; live.clear() } }
}

export const cockpitEnsureSession = (api: CockpitApi): (() => Promise<SessionCheck>) => async () => {
  const r = await cockpitCall(api, 'signin')
  return r.ok ? 'ok' : r.denied === true ? 'denied' : 'unavailable'
}

export const HUB_CHANGED_EVENT = 'xerxes:hub-changed'
