// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { BridgeTransport } from '../desktop/bridgeApi.js'
import { hostFrame, type InvokeFrame } from './messages.js'

export interface WebviewApi { postMessage(message: unknown): void }

export function webviewTransport(api: WebviewApi, events: Pick<Window, 'addEventListener'>, zoom: (factor: number) => void): BridgeTransport {
  let next = 1
  const pending = new Map<number, { resolve(value: unknown): void; reject(error: Error): void }>()
  const listeners = new Map<string, Set<(value: unknown) => void>>()
  events.addEventListener('message', (event: Event) => {
    const frame = hostFrame((event as MessageEvent).data)
    if (!frame) return
    if (frame.kind === 'result') {
      const w = pending.get(frame.id)
      if (!w) return
      pending.delete(frame.id)
      if (frame.ok) w.resolve(frame.value)
      else w.reject(new Error(frame.error))
      return
    }
    for (const fn of [...(listeners.get(frame.channel) ?? [])]) {
      try { fn(frame.value) } catch { /* isolate listener faults */ }
    }
  })
  return {
    invoke: (channel, ...args) => new Promise((resolve, reject) => {
      const id = next++
      pending.set(id, { resolve, reject })
      try { api.postMessage({ kind: 'invoke', id, channel, args } satisfies InvokeFrame) }
      catch (err) { pending.delete(id); reject(err instanceof Error ? err : new Error(String(err))) }
    }),
    on(channel, listener) {
      let set = listeners.get(channel)
      if (!set) { set = new Set(); listeners.set(channel, set) }
      set.add(listener)
      return () => { set.delete(listener); if (set.size === 0 && listeners.get(channel) === set) listeners.delete(channel) }
    },
    setZoomFactor: zoom,
  }
}
