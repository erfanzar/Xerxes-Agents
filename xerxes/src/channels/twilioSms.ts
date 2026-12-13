// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Buffer } from 'node:buffer'
import { createHmac } from 'node:crypto'

import { providerUrl, type ChannelFetch } from './http.js'
import { outboundDestination, requiredOption, type RelayChannelTransport } from './relay.js'
import { fetchOpt, relayInboundMessage, WebhookRelayAdapter } from './webhookRelay.js'
import { constantTimeEqualStrings, webhookHeaderValue } from './webhookSignatures.js'
import type { WebhookHeaders } from './webhooks.js'

const DEFAULT_WEBHOOK_PATH = '/channels/sms/webhook'

export const TWILIO_SMS_TRANSPORT: RelayChannelTransport = {
  inbound: 'webhook-relay',
  outbound: 'http-api',
  unsupported: ['MMS media download and delivery callbacks'],
}

export interface TwilioSmsChannelOptions {
  readonly accountSid: string
  readonly apiBaseUrl?: string
  readonly authToken: string
  readonly fetchImplementation?: ChannelFetch
  readonly fromNumber: string
  readonly webhookUrl?: string
}

/** Twilio SMS form-webhook relay and `Messages.json` API adapter. */
export class TwilioSmsChannel extends WebhookRelayAdapter {
  override readonly transport = TWILIO_SMS_TRANSPORT

  constructor(options: TwilioSmsChannelOptions) {
    const accountSid = requiredOption(options.accountSid, 'Twilio accountSid')
    const apiBaseUrl = options.apiBaseUrl ?? 'https://api.twilio.com/'
    const authToken = requiredOption(options.authToken, 'Twilio authToken')
    const fromNumber = requiredOption(options.fromNumber, 'Twilio fromNumber')
    const webhookUrl = options.webhookUrl?.trim() ?? ''
    const credentials = Buffer.from(`${accountSid}:${authToken}`, 'utf8').toString('base64')
    super({
      name: 'sms', transport: TWILIO_SMS_TRANSPORT, ...fetchOpt(options.fetchImplementation),
      beforeWebhook: (h, body) => (twilioSignatureMatches(h, body, authToken, webhookUrl) ? undefined : { status: 401, body: 'unauthorized' }),
      parse: (_h, body) => {
        const fields = new URLSearchParams(new TextDecoder().decode(body))
        if (![...fields.keys()].length) return []
        const sender = fields.get('From') ?? ''
        return [relayInboundMessage('sms', fields.get('Body') ?? '', {
          channelUserId: sender, roomId: sender, platformMessageId: fields.get('MessageSid') ?? '',
          metadata: { to: fields.get('To') ?? '' },
        })]
      },
      send: message => ({
        form: true,
        url: providerUrl(apiBaseUrl, `2010-04-01/Accounts/${accountSid}/Messages.json`),
        body: { From: fromNumber, To: outboundDestination(message, 'Twilio SMS'), Body: message.text },
        headers: { Authorization: `Basic ${credentials}` },
      }),
    })
  }
}

function twilioSignatureMatches(headers: WebhookHeaders, body: Uint8Array, authToken: string, webhookUrl: string): boolean {
  const provided = webhookHeaderValue(headers, 'x-twilio-signature')
  const host = webhookHeaderValue(headers, 'x-forwarded-host')?.split(',')[0]?.trim() || webhookHeaderValue(headers, 'host')
  const proto = (webhookHeaderValue(headers, 'x-forwarded-proto')?.split(',')[0] ?? '').trim() || 'http'
  const requestUrl = webhookUrl || (host ? `${proto}://${host}${DEFAULT_WEBHOOK_PATH}` : undefined)
  if (!provided || !requestUrl) return false
  const params = [...new URLSearchParams(new TextDecoder().decode(body)).entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([, v]) => v).join('')
  return constantTimeEqualStrings(provided, createHmac('sha1', authToken).update(requestUrl + params).digest('base64'))
}
