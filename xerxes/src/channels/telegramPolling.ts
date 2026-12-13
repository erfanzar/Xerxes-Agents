// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { TelegramUpdatesOptions } from './telegram.js'
import { isRecord, nonNegativeInteger, positiveInteger, sleepUntilAbort } from './webhookRelay.js'
import type { WebhookAcceptance, WebhookHeaders, WebhookResponse } from './webhooks.js'

export interface TelegramPollingChannel {
  getUpdates(options?: TelegramUpdatesOptions): Promise<Readonly<Record<string, unknown>>>
  handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse>
  ingestPolledUpdate?(body: Uint8Array): Promise<WebhookAcceptance>
}

export interface TelegramPollingLoopOptions {
  readonly channel: TelegramPollingChannel
  readonly maxUpdateAttempts?: number
  readonly onError?: (error: unknown) => void
  readonly retryDelay?: number
  readonly timeout?: number
}

/** Abortable Telegram Bot API long-poll lifecycle with bounded dead-letter containment. */
export class TelegramPollingLoop {
  private readonly abort = new AbortController()
  private backoffStep = 0
  private readonly channel: TelegramPollingChannel
  private readonly done: Promise<void>
  private readonly maxUpdateAttempts: number
  private readonly onError: ((error: unknown) => void) | undefined
  private readonly retryDelay: number
  private readonly timeout: number
  private readonly updateFailures = new Map<number, number>()

  constructor(options: TelegramPollingLoopOptions) {
    this.channel = options.channel
    this.onError = options.onError
    this.retryDelay = nonNegativeInteger(options.retryDelay ?? 2_000, 'retryDelay')
    this.timeout = nonNegativeInteger(options.timeout ?? 30, 'timeout')
    this.maxUpdateAttempts = positiveInteger(options.maxUpdateAttempts ?? 5, 'maxUpdateAttempts')
    this.done = this.poll()
  }

  get stopped(): boolean { return this.abort.signal.aborted }
  async stop(): Promise<void> { this.abort.abort(); await this.done }

  private async poll(): Promise<void> {
    let offset: number | undefined
    while (!this.abort.signal.aborted) {
      try {
        const res = await this.channel.getUpdates({
          timeout: this.timeout, signal: this.abort.signal, ...(offset === undefined ? {} : { offset }),
        })
        for (const update of Array.isArray(res.result) ? res.result.filter(isRecord) : []) {
          if (this.abort.signal.aborted) return
          const updateId = typeof update.update_id === 'number' && Number.isInteger(update.update_id) ? update.update_id : undefined
          const body = new TextEncoder().encode(JSON.stringify(update))
          const delivered: WebhookAcceptance = await (this.channel.ingestPolledUpdate
            ? this.channel.ingestPolledUpdate(body)
            : this.channel.handleWebhook({}, body))
          if (delivered.settled) this.watchTurn(updateId, delivered.settled)
          if (delivered.status >= 400) {
            const attempts = this.registerFailure(updateId, delivered.status)
            if (attempts !== 0) {
              throw new Error(attempts < 0
                ? `Telegram update without an update_id failed delivery (${delivered.status}) and cannot be acknowledged; retrying`
                : `Telegram update ${updateId} delivery failed (${delivered.status}); retrying (attempt ${attempts} of ${this.maxUpdateAttempts})`)
            }
          }
          if (updateId !== undefined) { offset = updateId + 1; this.updateFailures.delete(updateId) }
        }
        this.backoffStep = 0
      } catch (error) {
        if (this.abort.signal.aborted) return
        this.report(error)
        await sleepUntilAbort(Math.min(this.retryDelay * 2 ** Math.min(this.backoffStep++, 30), 30_000), this.abort.signal)
      }
    }
  }

  private registerFailure(updateId: number | undefined, status: number): number {
    if (updateId === undefined) return -1
    const attempts = (this.updateFailures.get(updateId) ?? 0) + 1
    if (attempts < this.maxUpdateAttempts) { this.updateFailures.set(updateId, attempts); return attempts }
    this.updateFailures.delete(updateId)
    this.report(new Error(`Telegram polling dead-lettered update_id ${updateId} after ${attempts} failed delivery attempts (last status ${status}); advancing past it`))
    return 0
  }

  private watchTurn(updateId: number | undefined, settled: Promise<WebhookResponse>): void {
    const label = updateId === undefined ? 'without an update_id' : String(updateId)
    settled.then(
      o => { if (o.status >= 400) this.report(new Error(`Telegram update ${label} failed while handling its turn (${o.status})`)) },
      err => this.report(err),
    )
  }

  private report(error: unknown): void { try { this.onError?.(error) } catch { /* isolate callback */ } }
}
