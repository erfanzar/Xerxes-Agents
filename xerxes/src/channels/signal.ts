// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { outboundDestination, recordValue, requiredOption, stringValue, type RelayChannelTransport } from './relay.js'
import { fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const SIGNAL_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['signal-cli receive loop', 'Signal WebSocket and attachment transports'],
}

export interface SignalChannelOptions { readonly fetchImplementation?: ChannelFetch; readonly restBaseUrl: string; readonly senderNumber: string }

/** Webhook/API adapter for a self-hosted Signal REST bridge. */
export class SignalChannel extends WebhookRelayAdapter {
  override readonly transport = SIGNAL_TRANSPORT

  constructor(options: SignalChannelOptions) {
    const restBaseUrl = requiredOption(options.restBaseUrl, 'Signal restBaseUrl')
    const senderNumber = requiredOption(options.senderNumber, 'Signal senderNumber')
    super({
      name: 'signal', transport: SIGNAL_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: payload => {
        const env = Object.keys(recordValue(payload.envelope)).length ? recordValue(payload.envelope) : payload
        const text = stringValue(recordValue(env.dataMessage).message) || stringValue(recordValue(env.message).message) || stringValue(env.message)
        if (!text) return undefined
        const sender = stringValue(env.sourceNumber) || stringValue(env.source)
        return relayInboundMessage('signal', text, {
          channelUserId: sender, roomId: sender, platformMessageId: stringValue(env.timestamp),
          metadata: { source_name: stringValue(env.sourceName) },
        })
      },
      send: message => ({
        url: providerUrl(restBaseUrl, 'v2/send'),
        body: { number: senderNumber, recipients: [outboundDestination(message, 'Signal')], message: message.text },
      }),
    })
  }
}
