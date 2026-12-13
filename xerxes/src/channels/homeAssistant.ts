// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { providerUrl, type ChannelFetch } from './http.js'
import { recordValue, requiredOption, stringValue, type RelayChannelTransport } from './relay.js'
import { bearerHeader, fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'

export const HOME_ASSISTANT_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['Home Assistant WebSocket event subscriptions', 'configured notify-platform delivery'],
}

export interface HomeAssistantChannelOptions {
  readonly accessToken: string
  readonly baseUrl: string
  readonly fetchImplementation?: ChannelFetch
  readonly notificationTitle?: string
}

/** Home Assistant conversation-webhook relay and persistent notification sender. */
export class HomeAssistantChannel extends WebhookRelayAdapter {
  override readonly transport = HOME_ASSISTANT_TRANSPORT

  constructor(options: HomeAssistantChannelOptions) {
    const accessToken = requiredOption(options.accessToken, 'Home Assistant accessToken')
    const baseUrl = requiredOption(options.baseUrl, 'Home Assistant baseUrl')
    const title = options.notificationTitle ?? 'Xerxes'
    super({
      name: 'home_assistant', transport: HOME_ASSISTANT_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      parseJson: payload => {
        const text = stringValue(payload.text) || stringValue(recordValue(payload.input).text) || stringValue(payload.message)
        return text ? relayInboundMessage('home_assistant', text, {
          channelUserId: stringValue(payload.user_id),
          roomId: stringValue(payload.conversation_id),
          platformMessageId: stringValue(payload.event_id),
          metadata: { language: stringValue(payload.language) || 'en' },
        }) : undefined
      },
      send: message => ({
        url: providerUrl(baseUrl, 'api/services/persistent_notification/create'),
        body: { title, message: message.text, notification_id: message.messageId },
        headers: bearerHeader(accessToken),
      }),
    })
  }
}
