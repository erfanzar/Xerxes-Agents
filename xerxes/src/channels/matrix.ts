// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { arrayValue, outboundDestination, recordValue, requiredOption, stringValue, type RelayChannelTransport } from './relay.js'
import { bearerHeader, fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const MATRIX_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['Matrix /sync polling', 'Matrix sliding-sync and persistent client connections'],
}

export interface MatrixChannelOptions {
  readonly accessToken: string
  readonly fetchImplementation?: ChannelFetch
  readonly homeserverUrl: string
  readonly transactionId?: () => string
}

/** Matrix room-event webhook relay with an idempotent client-server API sender. */
export class MatrixChannel extends WebhookRelayAdapter {
  override readonly transport = MATRIX_TRANSPORT

  constructor(options: MatrixChannelOptions) {
    const accessToken = requiredOption(options.accessToken, 'Matrix accessToken')
    const homeserverUrl = requiredOption(options.homeserverUrl, 'Matrix homeserverUrl')
    const nextTxnId = options.transactionId ?? (() => `xerxes-${crypto.randomUUID()}`)
    super({
      name: 'matrix', transport: MATRIX_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: payload => {
        const events = arrayValue(payload.events)
        return (events.length ? events : [payload]).flatMap(c => {
          const ev = recordValue(c)
          if (ev.type !== 'm.room.message') return []
          const content = recordValue(ev.content)
          return [relayInboundMessage('matrix', stringValue(content.body), {
            channelUserId: stringValue(ev.sender),
            roomId: stringValue(ev.room_id),
            platformMessageId: stringValue(ev.event_id),
            metadata: { msgtype: stringValue(content.msgtype) },
          })]
        })
      },
      send: message => {
        const roomId = outboundDestination(message, 'Matrix')
        const txnId = nextTxnId()
        if (!txnId) throw new Error('Matrix transactionId provider returned an empty id')
        return {
          method: 'PUT',
          url: providerUrl(homeserverUrl, `_matrix/client/v3/rooms/${encodeURIComponent(roomId)}/send/m.room.message/${encodeURIComponent(txnId)}`),
          body: { msgtype: 'm.text', body: message.text },
          headers: bearerHeader(accessToken),
        }
      },
    })
  }
}
