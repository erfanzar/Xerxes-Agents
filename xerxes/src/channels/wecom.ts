// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { resolveAccessToken, stringValue, urlWithQuery, type ChannelAccessTokenProvider, type RelayChannelTransport } from './relay.js'
import { fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const WECOM_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['encrypted XML callback decryption', 'persistent callback connections'],
}

export interface WeComChannelOptions {
  readonly accessToken?: string
  readonly agentId: string | number
  readonly apiBaseUrl?: string
  readonly fetchImplementation?: ChannelFetch
  readonly tokenProvider?: ChannelAccessTokenProvider
}

/** WeCom JSON-webhook relay and enterprise message API adapter. */
export class WeComChannel extends WebhookRelayAdapter {
  override readonly transport = WECOM_TRANSPORT

  constructor(options: WeComChannelOptions) {
    if (`${options.agentId}`.trim() === '') throw new TypeError('WeCom agentId must not be empty')
    const apiBaseUrl = options.apiBaseUrl ?? 'https://qyapi.weixin.qq.com/'
    const staticToken = options.accessToken ?? ''
    super({
      name: 'wecom', transport: WECOM_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: p => {
        const text = stringValue(p.Content) || stringValue(p.content)
        if (!text) return undefined
        const sender = stringValue(p.FromUserName) || stringValue(p.from_user)
        return relayInboundMessage('wecom', text, {
          channelUserId: sender, roomId: sender,
          platformMessageId: stringValue(p.MsgId) || stringValue(p.msg_id),
          metadata: { event: stringValue(p.Event) || stringValue(p.event) },
        })
      },
      send: async message => {
        const recipient = message.channelUserId ?? message.roomId
        if (!recipient) throw new TypeError('WeCom outbound messages require channelUserId or roomId')
        const token = await resolveAccessToken(staticToken, options.tokenProvider, 'WeCom')
        return {
          url: urlWithQuery(providerUrl(apiBaseUrl, 'cgi-bin/message/send'), 'access_token', token),
          body: { touser: recipient, msgtype: 'text', agentid: options.agentId, text: { content: message.text } },
          provider: 'WeCom', errorField: 'errcode',
        }
      },
    })
  }
}
