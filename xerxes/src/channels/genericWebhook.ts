// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChannelFetch } from './http.js'
import type { ChannelMessage } from './types.js'
import { fetchOpt, isRecord, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'
import { parseJsonBody, type WebhookHeaders } from './webhooks.js'

export interface GenericWebhookRequest {
  readonly body: Uint8Array
  readonly headers: WebhookHeaders
  readonly json: Readonly<Record<string, unknown>>
}

export type GenericInboundParser = (request: GenericWebhookRequest) => readonly ChannelMessage[] | Promise<readonly ChannelMessage[]>
export type GenericOutboundSender = (message: ChannelMessage) => Promise<void> | void

export interface GenericWebhookChannelOptions {
  readonly fetchImplementation?: ChannelFetch
  readonly name: string
  readonly outboundHeaders?: Readonly<Record<string, string>>
  readonly outboundUrl?: string
  readonly parseInbound?: GenericInboundParser
  readonly sendOutbound?: GenericOutboundSender
  readonly serializeOutbound?: (message: ChannelMessage) => unknown
}

/** Configurable HTTP-webhook channel for integrations without a dedicated adapter. */
export class GenericWebhookChannel extends WebhookRelayAdapter {
  constructor(options: GenericWebhookChannelOptions) {
    if (!options.name.trim()) throw new TypeError('generic webhook channel name must not be empty')
    const name = options.name
    const outboundHeaders = { ...options.outboundHeaders }
    const serialize = options.serializeOutbound ?? (m => ({
      text: m.text, channel: m.channel, room_id: m.roomId ?? null, reply_to: m.replyTo ?? null, metadata: { ...m.metadata },
    }))
    super({
      name, ...fetchOpt(options.fetchImplementation),
      parse: async (headers, body) => {
        const json = parseJsonBody(body)
        if (options.parseInbound) {
          return (await options.parseInbound({ body, headers, json })).map(m => ({
            ...m, channel: name, attachments: m.attachments.map(a => ({ ...a })), metadata: { ...m.metadata },
          }))
        }
        return (Array.isArray(json.messages) ? json.messages : [json]).flatMap(c => {
          if (!isRecord(c) || typeof c.text !== 'string') return []
          const opt = (k: string): string | undefined => (typeof c[k] === 'string' && c[k] ? c[k] : undefined)
          const userId = opt('user_id'), channelUserId = opt('channel_user_id'), roomId = opt('room_id')
          const replyTo = opt('reply_to'), platformMessageId = opt('platform_message_id')
          return [relayInboundMessage(name, c.text, {
            ...(userId ? { userId } : {}), ...(channelUserId ? { channelUserId } : {}), ...(roomId ? { roomId } : {}),
            ...(replyTo ? { replyTo } : {}), ...(platformMessageId ? { platformMessageId } : {}),
            attachments: Array.isArray(c.attachments) ? c.attachments.filter(isRecord).map(a => ({ ...a })) : [],
            metadata: isRecord(c.metadata) ? { ...c.metadata } : {},
          })]
        })
      },
      send: async message => {
        if (options.sendOutbound) { await options.sendOutbound(message); return }
        if (!options.outboundUrl) throw new Error(`generic webhook channel '${name}' has no outbound sender`)
        return { url: options.outboundUrl, body: serialize(message), headers: outboundHeaders }
      },
    })
  }
}
