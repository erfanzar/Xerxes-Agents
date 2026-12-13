// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { arrayValue, outboundDestination, recordValue, requiredOption, stringValue, urlWithQuery, type RelayChannelTransport } from './relay.js'
import { fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const BLUEBUBBLES_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['BlueBubbles persistent event socket', 'attachment-only message delivery'],
}

export interface BlueBubblesChannelOptions { readonly fetchImplementation?: ChannelFetch; readonly password: string; readonly serverUrl: string }

/** Self-hosted BlueBubbles iMessage webhook relay and REST sender. */
export class BlueBubblesChannel extends WebhookRelayAdapter {
  override readonly transport = BLUEBUBBLES_TRANSPORT

  constructor(options: BlueBubblesChannelOptions) {
    const password = requiredOption(options.password, 'BlueBubbles password')
    const serverUrl = requiredOption(options.serverUrl, 'BlueBubbles serverUrl')
    super({
      name: 'bluebubbles', transport: BLUEBUBBLES_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: payload => {
        const data = Object.keys(recordValue(payload.data)).length ? recordValue(payload.data) : payload
        if (data.isFromMe === true) return undefined
        const text = stringValue(data.text) || stringValue(data.body)
        if (!text) return undefined
        const chats = arrayValue(data.chats)
        const chat = chats.length ? recordValue(chats[0]) : recordValue(data.chat)
        return relayInboundMessage('bluebubbles', text, {
          channelUserId: stringValue(recordValue(data.handle).address),
          roomId: stringValue(chat.guid),
          platformMessageId: stringValue(data.guid),
          metadata: { is_from_me: false },
        })
      },
      send: message => ({
        url: urlWithQuery(providerUrl(serverUrl, 'api/v1/message/text'), 'password', password),
        body: { chatGuid: outboundDestination(message, 'BlueBubbles'), message: message.text, method: 'private-api' },
      }),
    })
  }
}
