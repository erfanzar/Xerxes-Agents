// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { recordValue, resolveAccessToken, stringValue, urlWithQuery, type ChannelAccessTokenProvider, type RelayChannelTransport } from './relay.js'
import { bearerHeader, fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'
import { parseJsonBody } from './webhooks.js'

export const FEISHU_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['encrypted event payload decryption', 'persistent WebSocket event delivery'],
}

export interface FeishuChannelOptions {
  readonly apiBaseUrl?: string
  readonly fetchImplementation?: ChannelFetch
  readonly tenantAccessToken?: string
  readonly tokenProvider?: ChannelAccessTokenProvider
}

/** Feishu/Lark webhook relay and `im/v1/messages` text sender. */
export class FeishuChannel extends WebhookRelayAdapter {
  override readonly transport = FEISHU_TRANSPORT

  constructor(options: FeishuChannelOptions = {}) {
    const apiBaseUrl = options.apiBaseUrl ?? 'https://open.feishu.cn/'
    const staticToken = options.tenantAccessToken ?? ''
    super({
      name: 'feishu', transport: FEISHU_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      beforeWebhook: (_h, body) => {
        const p = parseJsonBody(body)
        return p.type === 'url_verification'
          ? { status: 200, body: stringValue(p.challenge), headers: { 'content-type': 'text/plain; charset=utf-8' } }
          : undefined
      },
      parseJson: payload => {
        if (payload.type === 'url_verification') return undefined
        const event = recordValue(payload.event), msg = recordValue(event.message)
        const raw = stringValue(msg.content)
        let text = ''
        if (raw) { try { text = stringValue(recordValue(JSON.parse(raw)).text) } catch { text = raw } }
        return text ? relayInboundMessage('feishu', text, {
          channelUserId: stringValue(recordValue(recordValue(event.sender).sender_id).open_id),
          roomId: stringValue(msg.chat_id),
          platformMessageId: stringValue(msg.message_id),
          metadata: { message_type: stringValue(msg.message_type) },
        }) : undefined
      },
      send: async message => {
        if (!message.roomId) throw new TypeError('Feishu outbound messages require roomId')
        const token = await resolveAccessToken(staticToken, options.tokenProvider, 'Feishu')
        return {
          url: urlWithQuery(providerUrl(apiBaseUrl, 'open-apis/im/v1/messages'), 'receive_id_type', 'chat_id'),
          body: { receive_id: message.roomId, msg_type: 'text', content: JSON.stringify({ text: message.text }) },
          headers: bearerHeader(token), provider: 'Feishu', errorField: 'code',
        }
      },
    })
  }
}
