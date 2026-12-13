// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { requiredOption, stringValue, type RelayChannelTransport } from './relay.js'
import { bearerHeader, fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const MATTERMOST_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['Mattermost WebSocket and post polling transports'],
}

export interface MattermostChannelOptions { readonly baseUrl: string; readonly botToken: string; readonly fetchImplementation?: ChannelFetch }

/** Mattermost outgoing-webhook relay and v4 REST sender. */
export class MattermostChannel extends WebhookRelayAdapter {
  override readonly transport = MATTERMOST_TRANSPORT

  constructor(options: MattermostChannelOptions) {
    const baseUrl = requiredOption(options.baseUrl, 'Mattermost baseUrl')
    const botToken = requiredOption(options.botToken, 'Mattermost botToken')
    super({
      name: 'mattermost', transport: MATTERMOST_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: p => (Object.keys(p).length ? relayInboundMessage('mattermost', stringValue(p.text), {
        channelUserId: stringValue(p.user_id),
        roomId: stringValue(p.channel_id),
        platformMessageId: stringValue(p.post_id),
        metadata: { team_id: stringValue(p.team_id) },
      }) : undefined),
      send: message => {
        if (!message.roomId) throw new TypeError('Mattermost outbound messages require roomId')
        return {
          url: providerUrl(baseUrl, 'api/v4/posts'),
          body: { channel_id: message.roomId, message: message.text, ...(message.replyTo ? { root_id: message.replyTo } : {}) },
          headers: bearerHeader(botToken),
        }
      },
    })
  }
}
