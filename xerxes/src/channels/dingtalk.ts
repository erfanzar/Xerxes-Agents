// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ChannelFetch } from './http.js'
import { recordValue, requiredOption, stringValue, type RelayChannelTransport } from './relay.js'
import { fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const DINGTALK_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'incoming-webhook',
  unsupported: ['DingTalk stream-mode connections', 'incoming webhook signature verification'],
}

export interface DingTalkChannelOptions { readonly fetchImplementation?: ChannelFetch; readonly webhookUrl: string }

/** DingTalk outgoing-webhook relay and incoming-webhook sender. */
export class DingTalkChannel extends WebhookRelayAdapter {
  override readonly transport = DINGTALK_TRANSPORT

  constructor(options: DingTalkChannelOptions) {
    const webhookUrl = requiredOption(options.webhookUrl, 'DingTalk webhookUrl')
    super({
      name: 'dingtalk', transport: DINGTALK_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: payload => {
        const text = Object.keys(payload).length ? (stringValue(recordValue(payload.text).content) || stringValue(payload.content)) : ''
        return text ? relayInboundMessage('dingtalk', text, {
          channelUserId: stringValue(payload.senderId) || stringValue(payload.senderStaffId),
          roomId: stringValue(payload.conversationId),
          platformMessageId: stringValue(payload.msgId),
          metadata: { sender_nick: stringValue(payload.senderNick) },
        }) : undefined
      },
      send: message => ({ url: webhookUrl, body: { msgtype: 'text', text: { content: message.text } }, provider: 'DingTalk', errorField: 'errcode' }),
    })
  }
}
