// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'

import { providerUrl, type ChannelFetch } from './http.js'
import { arrayValue, outboundDestination, recordValue, requiredOption, stringValue, type RelayChannelTransport } from './relay.js'
import type { ChannelMessage } from './types.js'
import { bearerHeader, fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'
import { constantTimeEqualStrings, webhookHeaderValue } from './webhookSignatures.js'
import type { WebhookHeaders } from './webhooks.js'

const PREFIX = 'sha256='
const UNVERIFIED_WARNING = 'WhatsApp webhook signature verification is DISABLED: set the "app_secret" channel option so X-Hub-Signature-256 payloads can be validated; unverified webhooks must not face a public network.'

export const WHATSAPP_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['persistent WhatsApp socket transport'],
}

export interface WhatsAppChannelOptions {
  readonly accessToken: string
  readonly apiBaseUrl?: string
  readonly apiVersion?: string
  readonly appSecret?: string
  readonly fetchImplementation?: ChannelFetch
  readonly phoneNumberId: string
}

/** WhatsApp Business Cloud API webhook relay and text sender. */
export class WhatsAppChannel extends WebhookRelayAdapter {
  override readonly transport = WHATSAPP_TRANSPORT

  constructor(options: WhatsAppChannelOptions) {
    const accessToken = requiredOption(options.accessToken, 'WhatsApp accessToken')
    const apiBaseUrl = options.apiBaseUrl ?? 'https://graph.facebook.com/'
    const apiVersion = options.apiVersion ?? 'v23.0'
    const phoneNumberId = requiredOption(options.phoneNumberId, 'WhatsApp phoneNumberId')
    const appSecret = options.appSecret?.trim() ?? ''
    let warned = false
    super({
      name: 'whatsapp', transport: WHATSAPP_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      beforeWebhook: (headers, body) => {
        if (!appSecret) { if (!warned) { warned = true; console.warn(UNVERIFIED_WARNING) }; return undefined }
        return whatsAppSigMatches(headers, body, appSecret) ? undefined : { status: 401, body: 'unauthorized' }
      },
      parseJson: payload => {
        const messages: ChannelMessage[] = []
        for (const entry of arrayValue(payload.entry)) {
          for (const change of arrayValue(recordValue(entry).changes)) {
            for (const raw of arrayValue(recordValue(recordValue(change).value).messages)) {
              const m = recordValue(raw)
              const text = stringValue(recordValue(m.text).body) || stringValue(recordValue(m.button).text)
                || stringValue(recordValue(recordValue(m.interactive).button_reply).title)
                || stringValue(recordValue(recordValue(m.interactive).list_reply).title)
              if (!text) continue
              const sender = stringValue(m.from)
              messages.push(relayInboundMessage('whatsapp', text, {
                channelUserId: sender, roomId: sender, platformMessageId: stringValue(m.id), metadata: { type: stringValue(m.type) },
              }))
            }
          }
        }
        return messages
      },
      send: message => ({
        url: providerUrl(apiBaseUrl, `${apiVersion}/${phoneNumberId}/messages`),
        body: { messaging_product: 'whatsapp', to: outboundDestination(message, 'WhatsApp'), type: 'text', text: { body: message.text } },
        headers: bearerHeader(accessToken),
      }),
    })
  }
}

/** Return Meta's verification challenge only when its configured token matches. */
export function whatsAppWebhookChallenge(query: Readonly<Record<string, string | undefined>>, verifyToken: string): string | undefined {
  const provided = query['hub.verify_token']
  return verifyToken && provided && query['hub.mode'] === 'subscribe' && constantTimeEqualStrings(provided, verifyToken)
    ? query['hub.challenge']
    : undefined
}

function whatsAppSigMatches(headers: WebhookHeaders, body: Uint8Array, appSecret: string): boolean {
  const provided = webhookHeaderValue(headers, 'x-hub-signature-256')
  if (!provided || !provided.toLowerCase().startsWith(PREFIX)) return false
  const norm = PREFIX + provided.slice(PREFIX.length).toLowerCase()
  const expected = PREFIX + createHmac('sha256', appSecret).update(body).digest('hex')
  return constantTimeEqualStrings(norm, expected)
}
