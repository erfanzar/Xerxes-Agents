// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { cleanFolder, sameRemote } from './contextNavigation.js'
import type { RemoteConnection, RemoteTarget } from './remote.js'

export type RemoteTunnelOpener = (machine: RemoteTarget, signal: AbortSignal, onFailure: (error: Error) => void) => Promise<RemoteConnection>

interface SharedPending<T> { readonly controller: AbortController; waiters: number; readonly promise: Promise<T> }
interface SharedTunnelEntry {
  readonly target: string; machine: RemoteTarget; connection: RemoteConnection
  refs: number; failed: boolean; closing: boolean
  readonly failureListeners: Set<(error: Error) => void>
  reconnecting: SharedPending<void> | null; generation: number
}

async function awaitShared<T>(pending: SharedPending<T>, signal: AbortSignal): Promise<T> {
  pending.waiters += 1
  let detached = false
  const onAbort = (): void => {
    if (detached) return
    detached = true
    pending.waiters = Math.max(0, pending.waiters - 1)
    if (pending.waiters === 0) pending.controller.abort()
  }
  signal.addEventListener('abort', onAbort, { once: true })
  try {
    return await Promise.race([
      pending.promise,
      new Promise<never>((_r, reject) => {
        if (signal.aborted) { reject(new Error('Remote connection cancelled')); return }
        signal.addEventListener('abort', () => reject(new Error('Remote connection cancelled')), { once: true })
      }),
    ])
  } finally {
    signal.removeEventListener('abort', onAbort)
    if (!detached) { detached = true; pending.waiters = Math.max(0, pending.waiters - 1) }
  }
}

/** Ref-counted SSH tunnel pool keyed by SSH host (`machine.target`). */
export class SharedRemoteTunnelPool {
  private readonly entries = new Map<string, SharedTunnelEntry>()
  private readonly openings = new Map<string, SharedPending<SharedTunnelEntry>>()

  get activeHosts(): number { return this.entries.size }

  private failEntry(entry: SharedTunnelEntry, error: Error): void {
    if (entry.failed || entry.closing) return
    entry.failed = true
    if (this.entries.get(entry.target) === entry) this.entries.delete(entry.target)
    for (const listener of [...entry.failureListeners]) { try { listener(error) } catch { /* ignore */ } }
  }

  async acquire(machine: RemoteTarget, signal: AbortSignal, onFailure: (error: Error) => void, opener: RemoteTunnelOpener): Promise<RemoteConnection> {
    signal.throwIfAborted()
    const target = machine.target
    const existing = this.entries.get(target)
    if (existing && !existing.failed && !existing.closing) return this.leaseFrom(existing, machine, onFailure, opener)

    let pending = this.openings.get(target)
    if (!pending) {
      const controller = new AbortController()
      const created: SharedPending<SharedTunnelEntry> = {
        controller, waiters: 0,
        promise: (async () => {
          const failureListeners = new Set<(error: Error) => void>()
          let entryRef: SharedTunnelEntry | undefined
          const connection = await opener(machine, controller.signal, err => { if (entryRef) this.failEntry(entryRef, err) })
          if (controller.signal.aborted) { await connection.close().catch(() => undefined); throw new Error('Remote connection cancelled') }
          const entry: SharedTunnelEntry = { target, machine, connection, refs: 0, failed: false, closing: false, failureListeners, reconnecting: null, generation: 1 }
          entryRef = entry; this.entries.set(target, entry)
          return entry
        })().finally(() => { if (this.openings.get(target) === created) this.openings.delete(target) }),
      }
      this.openings.set(target, created); pending = created
    }

    let resolved: SharedTunnelEntry | null = null
    try {
      resolved = await awaitShared(pending, signal)
      signal.throwIfAborted()
      return this.leaseFrom(resolved, machine, onFailure, opener)
    } finally {
      if (resolved && resolved.refs === 0 && pending.waiters === 0 && !resolved.closing) {
        resolved.closing = true
        if (this.entries.get(target) === resolved) this.entries.delete(target)
        void resolved.connection.close().catch(() => undefined)
      }
    }
  }

  private leaseFrom(entry: SharedTunnelEntry, machine: RemoteTarget, onFailure: (error: Error) => void, opener: RemoteTunnelOpener): RemoteConnection {
    entry.refs += 1; entry.failureListeners.add(onFailure)
    const leasedGeneration = entry.generation
    let released = false
    const resolvedProjectDir = sameRemote(entry.machine, machine) ? entry.connection.projectDir : cleanFolder(machine.workspacePath)
    return {
      get socketPath() { return entry.connection.socketPath },
      get projectDir() { return sameRemote(entry.machine, machine) ? entry.connection.projectDir : resolvedProjectDir },
      get expectedBuildId() { return entry.connection.expectedBuildId },
      set expectedBuildId(v: string | undefined) { entry.connection.expectedBuildId = v },
      update: (force = false) => entry.connection.update(force),
      reconnect: async (retrySignal, retryFailure) => {
        retrySignal.throwIfAborted()
        const current = this.entries.get(entry.target)
        if (current && current !== entry && !current.failed && !current.closing) return this.leaseFrom(current, machine, retryFailure, opener)
        if (current === entry && !entry.failed && !entry.closing && entry.generation > leasedGeneration) return this.leaseFrom(entry, machine, retryFailure, opener)
        let pending = entry.reconnecting
        if (!pending) {
          const controller = new AbortController()
          const created: SharedPending<void> = {
            controller, waiters: 0,
            promise: (async () => {
              const prev = entry.connection
              const replacement = await prev.reconnect(controller.signal, err => { if (entry.connection === replacement) this.failEntry(entry, err) })
              if (controller.signal.aborted) { await replacement.close().catch(() => undefined); throw new Error('Remote connection cancelled') }
              entry.connection = replacement; entry.failed = false; entry.generation += 1
              if (!entry.closing) this.entries.set(entry.target, entry)
              await prev.close().catch(() => undefined)
            })().finally(() => { if (entry.reconnecting === created) entry.reconnecting = null }),
          }
          entry.reconnecting = created; pending = created
        }
        await awaitShared(pending, retrySignal)
        retrySignal.throwIfAborted()
        const active = this.entries.get(entry.target)
        return active && !active.failed && !active.closing ? this.leaseFrom(active, machine, retryFailure, opener) : this.acquire(machine, retrySignal, retryFailure, opener)
      },
      close: async () => {
        if (released) return
        released = true; entry.failureListeners.delete(onFailure)
        entry.refs = Math.max(0, entry.refs - 1)
        if (entry.refs === 0 && !entry.closing) {
          entry.closing = true
          if (this.entries.get(entry.target) === entry) this.entries.delete(entry.target)
          await entry.connection.close().catch(() => undefined)
        }
      },
    }
  }

  async closeAll(): Promise<void> {
    for (const pending of this.openings.values()) pending.controller.abort()
    this.openings.clear()
    const current = [...this.entries.values()]
    this.entries.clear()
    await Promise.all(current.map(e => {
      e.closing = true; e.reconnecting?.controller.abort(); e.failureListeners.clear()
      return e.connection.close().catch(() => undefined)
    }))
  }
}
