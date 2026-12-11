// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ipcMain, type WebContents } from 'electron'
import { SUPERAGENT_ALLOWED_METHODS, SUPERAGENT_CALL_CHANNEL, SUPERAGENT_EVENT_CHANNEL } from '../bridgeApi.js'
import { WindowConnections, isAllowedRendererDaemonMethod } from "./windowRoutes.js"
import type { DaemonRpc } from './daemon.js'
import { DAEMON_EVENT_BATCH_CHANNEL, DaemonEventBatcher } from './ipcEventBatcher.js'

const connections = new WindowConnections<DaemonRpc>()
const results = new Map<number, (method: string, result: Record<string, unknown>) => void>()
const batchers = new Map<number, { readonly batcher: DaemonEventBatcher; readonly cleanup: () => void }>()
const superagentTargets = new Map<number, WebContents>()
const superagentObservers = new Map<number, (type: string, payload: Record<string, unknown>) => void>()
let registered = false
let superagentRegistered = false
let superagentDaemonGetter: (() => DaemonRpc) | null = null
let superagentSubscribedDaemon: DaemonRpc | null = null
let superagentForwardListener: ((type: string, payload: Record<string, unknown>) => void) | null = null

function ensureSuperagentEventSubscription(daemon: DaemonRpc): void {
  if (superagentSubscribedDaemon === daemon) return
  if (superagentSubscribedDaemon && superagentForwardListener) {
    superagentSubscribedDaemon.offEvent(superagentForwardListener)
  }
  const listener = (type: string, payload: Record<string, unknown>) => {
    if (type !== 'superagent_event') return
    for (const [id, target] of [...superagentTargets]) {
      if (target.isDestroyed()) {
        superagentTargets.delete(id)
        superagentObservers.delete(id)
        continue
      }
      superagentObservers.get(id)?.(type, payload)
      target.send(SUPERAGENT_EVENT_CHANNEL, { type, payload })
    }
  }
  superagentSubscribedDaemon = daemon
  superagentForwardListener = listener
  daemon.onEvent(listener)
}

/**
 * Bind a renderer view to the always-local Mac Superagent daemon so opening
 * Superagent from any local or SSH remote tab uses this Mac's history, models,
 * Dots, Watches, and Inbox.
 */
export function registerSuperagentBridge(
  target: WebContents,
  getLocalDaemon: () => DaemonRpc,
  observer?: (type: string, payload: Record<string, unknown>) => void,
): void {
  superagentDaemonGetter = getLocalDaemon
  if (!superagentRegistered) {
    superagentRegistered = true
    ipcMain.handle(SUPERAGENT_CALL_CHANNEL, (_event, method: unknown, params: unknown) => {
      if (typeof method !== 'string' || !SUPERAGENT_ALLOWED_METHODS.has(method)) {
        throw new TypeError(`invalid superagent rpc method: ${String(method).slice(0, 32)}`)
      }
      if (params !== undefined && params !== null && (typeof params !== 'object' || Array.isArray(params))) {
        throw new TypeError('params must be an object')
      }
      const getter = superagentDaemonGetter
      if (!getter) throw new Error('Local Superagent daemon is unavailable')
      const localDaemon = getter()
      ensureSuperagentEventSubscription(localDaemon)
      return localDaemon.call(method, (params ?? {}) as Record<string, unknown>)
    })
  }
  if (observer) superagentObservers.set(target.id, observer)
  else superagentObservers.delete(target.id)
  if (!superagentTargets.has(target.id)) {
    superagentTargets.set(target.id, target)
    target.once('destroyed', () => {
      superagentTargets.delete(target.id)
      superagentObservers.delete(target.id)
    })
  }
}

/** Remove only this renderer's event subscription. The caller owns its connection. */
export function detachDaemon(id: number): void {
  const entry = batchers.get(id)
  if (entry) {
    batchers.delete(id)
    entry.cleanup()
    entry.batcher.dispose()
  }
  connections.detach(id)
  results.delete(id)
}

/** Calls and events stay inside the workspace window that owns the connection. */
export function registerDaemonBridge(target: WebContents, daemon?: DaemonRpc, observer?: (type: string, payload: Record<string, unknown>) => void, resultObserver?: (method: string, result: Record<string, unknown>) => void): void {
  if (!registered) {
    registered = true
    ipcMain.handle('daemon:call', (event, method: unknown, params: unknown) => {
      const name = isAllowedRendererDaemonMethod(method) ? method : ''
      if (!name) throw new TypeError(`invalid rpc method: ${String(method).slice(0, 32)}`)
      if (params !== undefined && params !== null && (typeof params !== 'object' || Array.isArray(params))) throw new TypeError('params must be an object')
      const current = connections.get(event.sender.id)
      if (!current) throw new Error('Choose a workspace folder before using runtime features')
      const flushSender = () => {
        if (connections.get(event.sender.id) === current) batchers.get(event.sender.id)?.batcher.flush()
      }
      if (name === 'desktop.restartRuntime') {
        return current.restartRuntime((params as Record<string, unknown> | undefined)?.allow_legacy === true, (params as Record<string, unknown> | undefined)?.force === true)
          .then(result => { flushSender(); return result }, error => { flushSender(); throw error })
      }
      return current.call(name, (params ?? {}) as Record<string, unknown>).then(result => {
        // Flush any buffered daemon events emitted during this RPC before the
        // IPC reply reaches the renderer so steer_input/status_update/text_part
        // frames preserve strict wire ordering relative to RPC replies.
        flushSender()
        if (connections.get(event.sender.id) === current) results.get(event.sender.id)?.(name, result)
        return result
      }, error => {
        flushSender()
        throw error
      })
    })
  }
  detachDaemon(target.id)
  if (!daemon) return
  if (resultObserver) results.set(target.id, resultObserver)
  const batcher = new DaemonEventBatcher({
    sendSingle(type, payload) {
      if (!target.isDestroyed()) target.send('daemon:event', { type, payload })
    },
    sendBatch(frames) {
      if (!target.isDestroyed()) target.send(DAEMON_EVENT_BATCH_CHANNEL, frames)
    },
  })
  const onDestroyed = () => {
    if (batchers.get(target.id)?.batcher === batcher) detachDaemon(target.id)
  }
  target.once('destroyed', onDestroyed)
  batchers.set(target.id, {
    batcher,
    cleanup: () => {
      if (!target.isDestroyed()) target.removeListener('destroyed', onDestroyed)
    },
  })
  const forward = (type: string, payload: Record<string, unknown>) => {
    if (target.isDestroyed()) return
    observer?.(type, payload)
    batcher.push(type, payload)
  }
  connections.attach(target.id, daemon, forward)
}
