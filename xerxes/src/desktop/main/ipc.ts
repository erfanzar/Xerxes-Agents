// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ipcMain, type WebContents } from 'electron'
import { SUPERAGENT_ALLOWED_METHODS, SUPERAGENT_CALL_CHANNEL, SUPERAGENT_EVENT_CHANNEL } from '../bridgeApi.js'
import { WindowConnections, isAllowedRendererDaemonMethod } from './windowRoutes.js'
import type { DaemonRpc } from './daemon.js'
import { DAEMON_EVENT_BATCH_CHANNEL, DaemonEventBatcher } from './ipcEventBatcher.js'

type EventObserver = (type: string, payload: Record<string, unknown>) => void

const connections = new WindowConnections<DaemonRpc>()
const profileWindows = new Map<number, () => DaemonRpc>()
type ResultObserver = (method: string, result: Record<string, unknown>) => void
type BeginFactoryMutation = (action: unknown) => (() => void) | undefined
const results = new Map<number, { observe: ResultObserver; beginFactory: BeginFactoryMutation | undefined }>()
const batchers = new Map<number, { readonly batcher: DaemonEventBatcher; readonly cleanup: () => void }>()
const superagentTargets = new Map<number, WebContents>()
const superagentObservers = new Map<number, EventObserver>()
let registered = false, superagentRegistered = false
let superagentDaemonGetter: (() => DaemonRpc) | null = null
let superagentSubscribedDaemon: DaemonRpc | null = null
let superagentForwardListener: EventObserver | null = null

const assertParamsObject = (params: unknown) => {
  if (params !== undefined && params !== null && (typeof params !== 'object' || Array.isArray(params))) {
    throw new TypeError('params must be an object')
  }
}

function ensureSuperagentEventSubscription(daemon: DaemonRpc): void {
  if (superagentSubscribedDaemon === daemon) return
  if (superagentSubscribedDaemon && superagentForwardListener) superagentSubscribedDaemon.offEvent(superagentForwardListener)
  const listener: EventObserver = (type, payload) => {
    if (type !== 'superagent_event') return
    for (const [id, target] of [...superagentTargets]) {
      if (target.isDestroyed()) { superagentTargets.delete(id); superagentObservers.delete(id); continue }
      superagentObservers.get(id)?.(type, payload)
      target.send(SUPERAGENT_EVENT_CHANNEL, { type, payload })
    }
  }
  superagentSubscribedDaemon = daemon; superagentForwardListener = listener; daemon.onEvent(listener)
}

/** Bind a renderer view to the always-local Superagent daemon. */
export function registerSuperagentBridge(target: WebContents, getLocalDaemon: () => DaemonRpc, observer?: EventObserver): void {
  superagentDaemonGetter = getLocalDaemon
  if (!superagentRegistered) {
    superagentRegistered = true
    ipcMain.handle(SUPERAGENT_CALL_CHANNEL, (_event, method: unknown, params: unknown) => {
      if (typeof method !== 'string' || !SUPERAGENT_ALLOWED_METHODS.has(method)) throw new TypeError(`invalid superagent rpc method: ${String(method).slice(0, 32)}`)
      assertParamsObject(params)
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
    target.once('destroyed', () => { superagentTargets.delete(target.id); superagentObservers.delete(target.id) })
  }
}

/** Remove only this renderer's event subscription. The caller owns its connection. */
export function detachDaemon(id: number): void {
  const entry = batchers.get(id)
  if (entry) { batchers.delete(id); entry.cleanup(); entry.batcher.dispose() }
  connections.detach(id); results.delete(id); profileWindows.delete(id)
}

/** Calls and events stay inside the workspace window that owns the connection. */
export function registerDaemonBridge(
  target: WebContents, daemon?: DaemonRpc, observer?: EventObserver,
  resultObserver?: ResultObserver,
  localSettings?: () => DaemonRpc,
  beginFactory?: BeginFactoryMutation,
): void {
  if (!registered) {
    registered = true
    ipcMain.handle('daemon:call', (event, method: unknown, params: unknown) => {
      const name = isAllowedRendererDaemonMethod(method) ? method : ''
      if (!name) throw new TypeError(`invalid rpc method: ${String(method).slice(0, 32)}`)
      assertParamsObject(params)
      if (name.startsWith('factory.') && event.senderFrame !== event.sender.mainFrame) throw new Error('Darius Immortals requires the main Desktop window.')
      if (name === 'mcp.connectors' && event.senderFrame !== event.sender.mainFrame) throw new Error('Plugin connections require the main Desktop window.')
      if (name === 'mcp.google' && event.senderFrame !== event.sender.mainFrame) throw new Error('Google settings require the main Desktop window.')
      if (name.startsWith('personalization.') && event.senderFrame !== event.sender.mainFrame) throw new Error('Personalization requires the main Desktop window.')
      if (name.startsWith('personalization.') && (params as Record<string, unknown> | null)?.global === true) {
        const owner = profileWindows.get(event.sender.id)
        if (!owner) throw new Error('Personalization requires a local Desktop window.')
        return owner().call(name, params as Record<string, unknown>)
      }
      const current = connections.get(event.sender.id)
      if (!current) throw new Error('Choose a workspace folder before using runtime features')
      const flush = () => { if (connections.get(event.sender.id) === current) batchers.get(event.sender.id)?.batcher.flush() }
      if (name === 'desktop.restartRuntime') {
        const p = params as Record<string, unknown> | undefined
        return current.restartRuntime(p?.allow_legacy === true, p?.force === true).then(r => { flush(); return r }, e => { flush(); throw e })
      }
      const args = (params ?? {}) as Record<string, unknown>
      const release = name === 'factory.run' ? results.get(event.sender.id)?.beginFactory?.(args.action) : undefined
      const call = current.call(name, args).then(r => {
        flush()
        if (connections.get(event.sender.id) === current) results.get(event.sender.id)?.observe(name, r)
        return r
      }, e => { flush(); throw e })
      return release ? call.finally(release) : call
    })
  }
  detachDaemon(target.id)
  if (localSettings) profileWindows.set(target.id, localSettings)
  if (!daemon) return
  if (resultObserver) results.set(target.id, { observe: resultObserver, beginFactory })
  const batcher = new DaemonEventBatcher({
    sendSingle(type, payload) { if (!target.isDestroyed()) target.send('daemon:event', { type, payload }) },
    sendBatch(frames) { if (!target.isDestroyed()) target.send(DAEMON_EVENT_BATCH_CHANNEL, frames) },
  })
  const onDestroyed = () => { if (batchers.get(target.id)?.batcher === batcher) detachDaemon(target.id) }
  target.once('destroyed', onDestroyed)
  batchers.set(target.id, { batcher, cleanup: () => { if (!target.isDestroyed()) target.removeListener('destroyed', onDestroyed) } })
  connections.attach(target.id, daemon, (type, payload) => { if (!target.isDestroyed()) { observer?.(type, payload); batcher.push(type, payload) } })
}
