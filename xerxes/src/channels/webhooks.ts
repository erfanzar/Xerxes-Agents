// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { Channel, InboundHandler } from './base.js'
import { ChannelTurnDeliveryError } from './turnRouter.js'
import type { ChannelMessage } from './types.js'

export type WebhookHeaders = Readonly<Record<string, string>>
export interface WebhookResponse { readonly body: string; readonly headers?: Readonly<Record<string, string>>; readonly status: number }
export interface WebhookAcceptance extends WebhookResponse { readonly settled?: Promise<WebhookResponse> }
export interface WebhookCapableChannel extends Channel { handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> }
export type WebhookHandler = (headers: WebhookHeaders, body: Uint8Array) => Promise<WebhookResponse>
export type WebhookFailureSource = 'dispatcher' | 'inbound_handler' | 'parse'
export const WEBHOOK_FAILURE_LIMIT = 100
export const WEBHOOK_DELIVERY_DEDUP_LIMIT = 1_000
export interface WebhookFailure { readonly channel: string; readonly error: unknown; readonly source: WebhookFailureSource }
export interface WebhookDispatcherOptions { readonly onFailure?: (failure: WebhookFailure) => void }
export interface WebhookChannelOptions { readonly onFailure?: (failure: WebhookFailure) => void }

/** Route raw HTTP callbacks to named channel handlers with error containment. */
export class WebhookDispatcher {
  private readonly failures: WebhookFailure[] = []
  private readonly handlers = new Map<string, WebhookHandler>()
  private readonly onFailure: ((failure: WebhookFailure) => void) | undefined

  constructor(options: WebhookDispatcherOptions = {}) { this.onFailure = options.onFailure }
  register(name: string, handler: WebhookHandler): void { this.handlers.set(name, handler) }
  registerChannel(channel: WebhookCapableChannel): void { this.register(channel.name, (h, b) => channel.handleWebhook(h, b)) }
  unregister(name: string): void { this.handlers.delete(name) }
  names(): string[] { return [...this.handlers.keys()] }
  failuresSnapshot(): readonly WebhookFailure[] { return [...this.failures] }
  clearFailures(): void { this.failures.length = 0 }

  async dispatch(name: string, headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> {
    const handler = this.handlers.get(name)
    if (!handler) return { status: 404, body: `unknown channel '${name}'` }
    try { return await handler(headers, body) } catch (error) {
      this.failures.push({ channel: name, error, source: 'dispatcher' })
      if (this.failures.length > WEBHOOK_FAILURE_LIMIT) this.failures.splice(0, this.failures.length - WEBHOOK_FAILURE_LIMIT)
      try { this.onFailure?.({ channel: name, error, source: 'dispatcher' }) } catch { /* isolate callback */ }
      return { status: 500, body: '' }
    }
  }
}

type WebhookDeliveryOutcome = 'completed_delivery_failure' | 'delivered' | 'retryable_failure'

/** Base class for channels whose inbound transport is an HTTP webhook. */
export abstract class WebhookChannel implements WebhookCapableChannel {
  abstract readonly name: string
  private readonly deliveredPlatformIds = new Map<string, true>()
  private handler: InboundHandler | undefined
  private readonly onFailure: ((failure: WebhookFailure) => void) | undefined

  constructor(options: WebhookChannelOptions = {}) { this.onFailure = options.onFailure }
  async start(onInbound: InboundHandler): Promise<void> { this.handler = onInbound }
  async stop(): Promise<void> { this.handler = undefined }
  async send(message: ChannelMessage): Promise<void> { await this.sendOutbound(message) }

  async handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> {
    const prepared = await this.prepare(headers, body)
    if ('status' in prepared) return prepared
    let failed = false
    for (const msg of prepared.messages) if (this.reserve(msg) && (await this.deliver(msg))) failed = true
    return { status: failed ? 500 : 200, body: 'ok' }
  }

  protected async acceptWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookAcceptance> {
    const prepared = await this.prepare(headers, body)
    if ('status' in prepared) return prepared
    const deliveries = prepared.messages.filter(m => this.reserve(m)).map(m => this.deliver(m))
    return { status: 200, body: 'accepted', settled: Promise.all(deliveries).then(f => ({ status: f.some(Boolean) ? 500 : 200, body: 'ok' })) }
  }

  protected deliveryKey(message: ChannelMessage): string | undefined {
    return message.platformMessageId ? `${message.roomId ?? ''} ${message.platformMessageId}` : undefined
  }

  protected async dispatchInbound(message: ChannelMessage): Promise<WebhookDeliveryOutcome> {
    if (!this.handler) return 'retryable_failure'
    try { await this.handler(message); return 'delivered' } catch (error) {
      this.report({ channel: this.name, error, source: 'inbound_handler' })
      return error instanceof ChannelTurnDeliveryError ? 'completed_delivery_failure' : 'retryable_failure'
    }
  }

  protected abstract parseInbound(headers: WebhookHeaders, body: Uint8Array): Promise<readonly ChannelMessage[]> | readonly ChannelMessage[]
  protected abstract sendOutbound(message: ChannelMessage): Promise<void>

  private async prepare(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse | { readonly messages: readonly ChannelMessage[] }> {
    if (!this.handler) return { status: 503, body: 'channel not started' }
    try { return { messages: await this.parseInbound(headers, body) } } catch (error) {
      this.report({ channel: this.name, error, source: 'parse' })
      return { status: 400, body: 'invalid payload' }
    }
  }

  private async deliver(message: ChannelMessage): Promise<boolean> {
    const outcome = await this.dispatchInbound(message)
    if (outcome === 'retryable_failure') {
      const key = this.deliveryKey(message)
      if (key !== undefined) this.deliveredPlatformIds.delete(key)
      return true
    }
    return outcome === 'completed_delivery_failure'
  }

  private reserve(message: ChannelMessage): boolean {
    const key = this.deliveryKey(message)
    if (key === undefined) return true
    if (this.deliveredPlatformIds.has(key)) return false
    this.deliveredPlatformIds.set(key, true)
    while (this.deliveredPlatformIds.size > WEBHOOK_DELIVERY_DEDUP_LIMIT) {
      const oldest = this.deliveredPlatformIds.keys().next()
      if (oldest.done === true) break
      this.deliveredPlatformIds.delete(oldest.value)
    }
    return true
  }

  private report(failure: WebhookFailure): void {
    try { this.onFailure?.(failure) } catch { /* isolate callback */ }
  }
}

/** Decode a webhook body as an object, rejecting malformed JSON. */
export function parseJsonBody(body: Uint8Array): Record<string, unknown> {
  if (!body.byteLength) return {}
  try {
    const value: unknown = JSON.parse(new TextDecoder().decode(body))
    return typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
  } catch (error) { throw new TypeError('invalid JSON webhook payload', { cause: error }) }
}
