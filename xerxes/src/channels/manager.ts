// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Channel, InboundHandler } from './base.js'
import { ChannelRegistry, UnknownChannelError, type ChannelLifecycleOperation } from './registry.js'
import type { ChannelMessage } from './types.js'
import { errMsg } from './webhookRelay.js'

export interface ManagedChannelStatus {
  readonly adapterName: string; readonly enabled: boolean; readonly lastError?: string
  readonly lastOperation?: ChannelLifecycleOperation; readonly name: string
}
export interface ChannelManagerOptions {
  readonly channels?: Iterable<readonly [string, Channel]>
  readonly onInbound?: InboundHandler
  readonly registry?: ChannelRegistry
}

export class ChannelNotConfiguredError extends Error {
  readonly channel: string
  constructor(channel: string) { super(`channel '${channel}' is not configured`); this.name = new.target.name; this.channel = channel }
}

export class ChannelInboundHandlerUnavailableError extends Error {
  constructor() { super('channel inbound handler is not configured by the host'); this.name = new.target.name }
}

/** Host-owned channel lifecycle boundary for the Bun daemon. */
export class ChannelManager {
  readonly registry: ChannelRegistry
  private inboundConfigured: boolean

  constructor(options: ChannelManagerOptions = {}) {
    this.registry = options.registry ?? new ChannelRegistry()
    this.inboundConfigured = options.onInbound !== undefined || this.registry.hasHandler()
    if (options.onInbound !== undefined) this.registry.setHandler(options.onInbound)
    for (const [name, channel] of options.channels ?? []) this.register(name, channel)
  }

  get hasConfiguredChannels(): boolean { return this.registry.names().length > 0 }
  setInboundHandler(handler: InboundHandler): void { this.registry.setHandler(handler); this.inboundConfigured = true }

  register(name: string, channel: Channel): Promise<void> {
    const norm = name.trim()
    if (!norm) throw new TypeError('channel name must not be empty')
    return this.registry.register(norm, channel)
  }

  list(): readonly ManagedChannelStatus[] {
    return this.registry.names().sort((a, b) => a.localeCompare(b)).flatMap(n => { const s = this.status(n); return s ? [s] : [] })
  }

  status(name: string): ManagedChannelStatus | undefined {
    const norm = name.trim(), channel = this.registry.get(norm)
    if (!channel) return undefined
    const f = this.registry.lifecycleFailures().findLast(x => x.channel === norm)
    return {
      name: norm, adapterName: channel.name, enabled: this.registry.isStarted(norm),
      ...(f ? { lastOperation: f.operation, lastError: errMsg(f.error) } : {}),
    }
  }

  async enable(name: string): Promise<ManagedChannelStatus> {
    const norm = this.requireConfigured(name)
    if (!this.inboundConfigured) throw new ChannelInboundHandlerUnavailableError()
    const wasStarted = this.registry.isStarted(norm)
    await this.registry.start(norm)
    if (!wasStarted) this.registry.clearLifecycleFailures(norm)
    return this.requireStatus(norm)
  }

  async disable(name: string): Promise<ManagedChannelStatus> {
    const norm = this.requireConfigured(name)
    if (this.registry.isStarted(norm)) { await this.registry.stop(norm); this.registry.clearLifecycleFailures(norm) }
    return this.requireStatus(norm)
  }

  async stopAll(): Promise<void> { await this.registry.stopAll() }
  async send(message: ChannelMessage): Promise<void> { await this.registry.send(message) }

  private requireConfigured(name: string): string {
    const norm = name.trim()
    if (!norm || !this.registry.get(norm)) throw new ChannelNotConfiguredError(norm || name)
    return norm
  }

  private requireStatus(name: string): ManagedChannelStatus {
    const status = this.status(name)
    if (!status) throw new UnknownChannelError(name)
    return status
  }
}
