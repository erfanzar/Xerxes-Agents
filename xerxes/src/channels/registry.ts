// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Channel, InboundHandler } from './base.js'
import type { ChannelMessage } from './types.js'

export type ChannelLifecycleOperation = 'start' | 'stop'
export const CHANNEL_LIFECYCLE_FAILURE_LIMIT = 100
export interface ChannelLifecycleFailure { readonly channel: string; readonly error: unknown; readonly operation: ChannelLifecycleOperation }
export interface ChannelRegistryOptions { readonly onFailure?: (failure: ChannelLifecycleFailure) => void }

export class UnknownChannelError extends Error {
  readonly channel: string
  constructor(channel: string) { super(`unknown channel '${channel}'`); this.name = new.target.name; this.channel = channel }
}

/** Named collection of channels with serialized lifecycle bookkeeping and failure isolation. */
export class ChannelRegistry {
  private readonly channels = new Map<string, Channel>()
  private readonly failures: ChannelLifecycleFailure[] = []
  private handler: InboundHandler | undefined
  private lifecycle: Promise<void> = Promise.resolve()
  private readonly onFailure: ((failure: ChannelLifecycleFailure) => void) | undefined
  private readonly started = new Map<string, Channel>()

  constructor(options: ChannelRegistryOptions = {}) { this.onFailure = options.onFailure }

  register(name: string, channel: Channel): Promise<void> {
    if (!this.started.has(name)) { this.channels.set(name, channel); return Promise.resolve() }
    return this.enqueue(async () => {
      const cur = this.started.get(name)
      if (cur) await this.stopOne(name, cur, true)
      this.channels.set(name, channel)
    })
  }

  async unregister(name: string): Promise<void> {
    this.channels.delete(name)
    await this.enqueue(async () => { const r = this.started.get(name); if (r) await this.stopOne(name, r, false) })
  }

  get(name: string): Channel | undefined { return this.channels.get(name) }
  all(): Map<string, Channel> { return new Map(this.channels) }
  names(): string[] { return [...this.channels.keys()] }
  startedNames(): string[] { return [...this.started.keys()] }
  isStarted(name: string): boolean { return this.started.has(name) }
  setHandler(handler: InboundHandler): void { this.handler = handler }
  hasHandler(): boolean { return this.handler !== undefined }
  lifecycleFailures(): readonly ChannelLifecycleFailure[] { return [...this.failures] }

  clearLifecycleFailures(name?: string): void {
    if (name === undefined) { this.failures.length = 0; return }
    let w = 0
    for (const f of this.failures) if (f.channel !== name) this.failures[w++] = f
    this.failures.length = w
  }

  start(name: string): Promise<void> { return this.enqueue(() => this.startOne(name, this.requireChannel(name), this.requireHandler('start'), true)) }
  stop(name: string): Promise<void> { return this.enqueue(() => this.stopOne(name, this.requireChannel(name), true)) }
  startAll(): Promise<void> {
    return this.enqueue(async () => {
      const handler = this.requireHandler('startAll')
      for (const [name, ch] of [...this.channels]) await this.startOne(name, ch, handler, false)
    })
  }
  stopAll(): Promise<void> { return this.enqueue(async () => { for (const [n, ch] of [...this.started]) await this.stopOne(n, ch, false) }) }
  async send(message: ChannelMessage): Promise<void> { await this.requireChannel(message.channel).send(message) }

  private enqueue(op: () => Promise<void>): Promise<void> {
    const pending = this.lifecycle.then(op, op)
    this.lifecycle = pending.then(() => undefined, () => undefined)
    return pending
  }

  private requireChannel(name: string): Channel {
    const ch = this.channels.get(name)
    if (!ch) throw new UnknownChannelError(name)
    return ch
  }

  private requireHandler(op: 'start' | 'startAll'): InboundHandler {
    if (!this.handler) {
      throw new Error(op === 'startAll'
        ? 'ChannelRegistry.setHandler must be called before startAll()'
        : 'ChannelRegistry.setHandler must be called before starting a channel')
    }
    return this.handler
  }

  private async startOne(name: string, channel: Channel, handler: InboundHandler, propagate: boolean): Promise<void> {
    const running = this.started.get(name)
    if (running === channel) return
    if (running) {
      try { await running.stop(); this.started.delete(name) } catch (error) {
        this.report({ channel: name, error, operation: 'stop' })
        if (propagate) throw error
        return
      }
    }
    try { await channel.start(handler); this.started.set(name, channel) } catch (error) {
      this.report({ channel: name, error, operation: 'start' })
      if (propagate) throw error
    }
  }

  private async stopOne(name: string, channel: Channel, propagate: boolean): Promise<void> {
    try { await channel.stop(); this.started.delete(name) } catch (error) {
      this.report({ channel: name, error, operation: 'stop' })
      if (propagate) throw error
    }
  }

  private report(failure: ChannelLifecycleFailure): void {
    this.failures.push(failure)
    if (this.failures.length > CHANNEL_LIFECYCLE_FAILURE_LIMIT) this.failures.splice(0, this.failures.length - CHANNEL_LIFECYCLE_FAILURE_LIMIT)
    try { this.onFailure?.(failure) } catch { /* isolate callback */ }
  }
}

export async function gatherInbound(...registries: readonly ChannelRegistry[]): Promise<void> {
  await Promise.all(registries.map(r => r.startAll()))
}
