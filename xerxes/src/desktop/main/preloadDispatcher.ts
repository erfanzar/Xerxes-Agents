// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Shared IPC channel multiplexer for Electron preload (unpacks `daemon:event-batch`). */

import { DAEMON_EVENT_BATCH_CHANNEL, DAEMON_EVENT_CHANNEL } from './ipcEventBatcher.js'

export interface IpcRendererLike {
  on(channel: string, listener: (_event: unknown, value: unknown) => void): void
  removeListener(channel: string, listener: (_event: unknown, value: unknown) => void): void
}
export interface ChannelDispatcher {
  on(channel: string, listener: (value: unknown) => void): () => void
  bindingCount(): number
}

export function createChannelDispatcher(ipc: IpcRendererLike): ChannelDispatcher {
  const listenersByChannel = new Map<string, Set<(value: unknown) => void>>()
  const bindings = new Map<string, (_event: unknown, value: unknown) => void>()

  const dispatch = (channel: string, value: unknown): void => {
    const set = listenersByChannel.get(channel)
    if (!set?.size) return
    for (const listener of [...set]) { try { listener(value) } catch {} }
  }
  const bind = (channel: string, handler: (_event: unknown, value: unknown) => void): void => {
    if (!bindings.has(channel)) { bindings.set(channel, handler); ipc.on(channel, handler) }
  }
  const unbind = (channel: string): void => {
    const h = bindings.get(channel)
    if (h) { bindings.delete(channel); ipc.removeListener(channel, h) }
  }

  return {
    on(channel, listener) {
      let set = listenersByChannel.get(channel)
      if (!set) { set = new Set(); listenersByChannel.set(channel, set) }
      set.add(listener)
      bind(channel, (_e, v) => dispatch(channel, v))
      if (channel === DAEMON_EVENT_CHANNEL) {
        bind(DAEMON_EVENT_BATCH_CHANNEL, (_e, v) => { if (Array.isArray(v)) for (const f of v) dispatch(DAEMON_EVENT_CHANNEL, f) })
      }
      let active = true
      return () => {
        if (!active) return
        active = false
        listenersByChannel.get(channel)?.delete(listener)
        if (listenersByChannel.get(channel)?.size) return
        listenersByChannel.delete(channel); unbind(channel)
        if (channel === DAEMON_EVENT_CHANNEL) unbind(DAEMON_EVENT_BATCH_CHANNEL)
      }
    },
    bindingCount: () => bindings.size,
  }
}
