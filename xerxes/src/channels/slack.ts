// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'

import { scanContextContent } from '../security/promptScanner.js'
import { postJson, type ChannelFetch } from './http.js'
import { recordValue } from './relay.js'
import { createChannelMessage, MessageDirection, type ChannelMessage } from './types.js'
import { fetchOpt, isRecord, stringOrEmpty } from './webhookRelay.js'
import { constantTimeEqualStrings, webhookHeaderValue } from './webhookSignatures.js'
import { parseJsonBody, WebhookChannel, type WebhookHeaders, type WebhookResponse } from './webhooks.js'

export interface SlackAccessToken { readonly accessToken: string }
export interface SlackTokenProvider { getValidToken(installId: string): SlackAccessToken | undefined | Promise<SlackAccessToken | undefined> }
export interface SlackChannelOptions {
  readonly botToken?: string; readonly fetchImplementation?: ChannelFetch; readonly installId?: string
  readonly now?: () => number; readonly requireSignature?: boolean; readonly signingSecret?: string
  readonly tokenProvider?: SlackTokenProvider
}
export interface SlackSignatureOptions { readonly maxSkewSeconds?: number; readonly now?: () => number }

/** Verify Slack Events API HMAC signatures against the untouched request body. */
export function verifySlackSignature(
  signingSecret: string,
  headers: WebhookHeaders,
  body: Uint8Array,
  options: SlackSignatureOptions = {},
): boolean {
  if (!signingSecret) return false
  const ts = webhookHeaderValue(headers, 'x-slack-request-timestamp')
  const supplied = webhookHeaderValue(headers, 'x-slack-signature')
  if (!ts || !supplied || !/^\d{1,16}$/.test(ts)) return false
  const tsSec = Number(ts)
  if (!Number.isSafeInteger(tsSec)) return false
  const maxSkew = options.maxSkewSeconds ?? 300
  if (!Number.isFinite(maxSkew) || maxSkew < 0) throw new RangeError('Slack signature maxSkewSeconds must be non-negative')
  if (Math.abs((options.now ?? (() => Date.now() / 1000))() - tsSec) > maxSkew) return false
  const signed = Buffer.concat([Buffer.from(`v0:${ts}:`, 'utf8'), Buffer.from(body)])
  return constantTimeEqualStrings(`v0=${createHmac('sha256', signingSecret).update(signed).digest('hex')}`, supplied)
}

/** Slack Events API adapter with optional per-workspace OAuth token resolution. */
export class SlackChannel extends WebhookChannel {
  readonly name = 'slack'
  private readonly botToken: string
  private readonly fetchImplementation: ChannelFetch | undefined
  private readonly installId: string
  private readonly now: () => number
  private readonly requireSignature: boolean
  private readonly signingSecret: string
  private readonly tokenProvider: SlackTokenProvider | undefined

  constructor(options: SlackChannelOptions = {}) {
    super()
    this.botToken = options.botToken ?? ''
    this.fetchImplementation = options.fetchImplementation
    this.installId = options.installId ?? 'default'
    this.now = options.now ?? (() => Date.now() / 1000)
    this.requireSignature = options.requireSignature ?? true
    this.signingSecret = options.signingSecret ?? ''
    this.tokenProvider = options.tokenProvider
  }

  override async handleWebhook(headers: WebhookHeaders, body: Uint8Array): Promise<WebhookResponse> {
    if (!this.sigValid(headers, body)) return { status: 200, body: 'ok' }
    const p = parseJsonBody(body)
    if (p.type === 'url_verification') {
      return { status: 200, body: typeof p.challenge === 'string' ? p.challenge : '', headers: { 'content-type': 'text/plain; charset=utf-8' } }
    }
    return super.handleWebhook(headers, body)
  }

  protected parseInbound(headers: WebhookHeaders, body: Uint8Array): readonly ChannelMessage[] {
    if (!this.sigValid(headers, body)) return []
    const p = parseJsonBody(body)
    if (p.type === 'url_verification') return []
    const ev = recordValue(p.event)
    if ((ev.type !== 'message' && ev.type !== 'app_mention') || ev.bot_id !== undefined || ev.subtype !== undefined) return []
    const teamId = this.signingSecret || this.botToken ? stringOrEmpty(p.team_id) : ''
    return [createChannelMessage({
      channel: this.name, text: scanContextContent(stringOrEmpty(ev.text), 'slack:inbound'),
      direction: MessageDirection.INBOUND, channelUserId: stringOrEmpty(ev.user), roomId: stringOrEmpty(ev.channel),
      platformMessageId: stringOrEmpty(ev.ts),
      metadata: { team_id: teamId, thread_ts: stringOrEmpty(ev.thread_ts), verified_install_id: teamId },
    })]
  }

  protected async sendOutbound(message: ChannelMessage): Promise<void> {
    if (!message.roomId) throw new TypeError('Slack outbound messages require roomId')
    const installId = typeof message.metadata.verified_install_id === 'string' && message.metadata.verified_install_id ? message.metadata.verified_install_id : undefined
    const token = this.botToken || (await this.tokenProvider?.getValidToken(installId ?? this.installId))?.accessToken
    if (!token) throw new Error('Slack bot token unavailable')
    const res = await postJson<unknown>('https://slack.com/api/chat.postMessage', {
      body: { channel: message.roomId, text: message.text, ...(message.replyTo ? { thread_ts: message.replyTo } : {}) },
      headers: { Authorization: `Bearer ${token}` }, ...fetchOpt(this.fetchImplementation),
    })
    if (isRecord(res) && res.ok === false) {
      throw new Error(`Slack chat.postMessage failed${typeof res.error === 'string' && res.error ? `: ${res.error}` : ''}`)
    }
  }

  private sigValid(headers: WebhookHeaders, body: Uint8Array): boolean {
    return this.signingSecret ? verifySlackSignature(this.signingSecret, headers, body, { now: this.now }) : !this.requireSignature
  }
}
