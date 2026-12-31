// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

interface Ticket { readonly limit: number; admit(): void }
interface Lane { used: number; waiting: Ticket[] }

/** Live capabilities only. The private checkpoint owns the backlog; reopening a
 * checkpoint never reconstructs a ticket or authorizes dispatch. */
export class FactoryQueue {
  private readonly lanes = new Map<string, Lane>()

  async acquire(key: string, limit: number, signal: AbortSignal): Promise<() => void> {
    signal.throwIfAborted()
    const lane = this.lanes.get(key) ?? { used: 0, waiting: [] }
    this.lanes.set(key, lane)
    const drain = () => {
      while (lane.waiting.length && lane.used < lane.waiting[0]!.limit) {
        lane.used++
        lane.waiting.shift()!.admit()
      }
      if (!lane.used && !lane.waiting.length) this.lanes.delete(key)
    }
    await new Promise<void>((resolve, reject) => {
      const ticket = { limit, admit() { signal.removeEventListener('abort', cancel); resolve() } }
      const cancel = () => {
        lane.waiting.splice(lane.waiting.indexOf(ticket), 1)
        reject(signal.reason); drain()
      }
      signal.addEventListener('abort', cancel, { once: true })
      lane.waiting.push(ticket); drain()
    })
    let returned = false
    return () => {
      if (!returned) { returned = true; lane.used--; drain() }
    }
  }
}
