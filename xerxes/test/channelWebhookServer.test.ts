// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import type { Channel, InboundHandler } from '../src/channels/base.js'
import { ChannelManager } from '../src/channels/manager.js'
import { TelegramChannel } from '../src/channels/telegram.js'
import type { ChannelMessage } from '../src/channels/types.js'
import type { WebhookCapableChannel, WebhookHeaders, WebhookResponse } from '../src/channels/webhooks.js'
import { ChannelWebhookServer } from '../src/channels/webhookServer.js'
import { DaemonServer } from '../src/daemon/server.js'
import { withTempDir } from './support/tempWorkspace.js'

function makeChannel(): WebhookCapableChannel & { received: { body: Uint8Array; headers: WebhookHeaders } | undefined } {
  let inbound: InboundHandler | undefined
  const ch: WebhookCapableChannel & { received: { body: Uint8Array; headers: WebhookHeaders } | undefined } = {
    name: 'test', received: undefined,
    async handleWebhook(headers, body): Promise<WebhookResponse> {
      ch.received = { headers, body }
      await inbound?.({ attachments: [], channel: 'test', direction: 'inbound', messageId: 'incoming', metadata: {}, text: new TextDecoder().decode(body), timestamp: new Date() })
      return { status: 202, body: 'accepted', headers: { 'X-Webhook': 'yes' } }
    },
    async send() {}, async start(fn) { inbound = fn }, async stop() { inbound = undefined },
  }
  return ch
}

async function withWebhookServer(
  channels: [string, Channel][],
  onInbound: (m: ChannelMessage) => Promise<void>,
  opts: { maxBodyBytes?: number },
  body: (base: URL) => Promise<void>,
) {
  const manager = new ChannelManager({ channels, onInbound })
  for (const [name] of channels) await manager.enable(name)
  const server = new ChannelWebhookServer({ manager, port: 0, ...opts })
  server.start()
  const base = server.url
  if (!base) throw new Error('webhook server did not start')
  try { await body(base) } finally { await server.stop(); await manager.stopAll() }
}

test('webhook server exposes configured channel status and forwards raw webhook requests', async () => {
  const channel = makeChannel(), inbound: string[] = []
  await withWebhookServer([['incoming', channel]], async m => { inbound.push(m.text) }, {}, async base => {
    const listing = await fetch(new URL('/channels', base))
    expect(listing.status).toBe(200)
    expect(await listing.json()).toMatchObject({ ok: true, channels: [expect.objectContaining({ name: 'incoming', enabled: true })] })
    const delivered = await fetch(new URL('/channels/incoming/webhook', base), { method: 'POST', headers: { 'X-Provider-Signature': 'raw' }, body: 'hello channel' })
    expect(delivered.status).toBe(202); expect(delivered.headers.get('x-webhook')).toBe('yes'); expect(await delivered.text()).toBe('accepted')
    expect(new TextDecoder().decode(channel.received?.body)).toBe('hello channel'); expect(channel.received?.headers['x-provider-signature']).toBe('raw')
    expect(inbound).toEqual(['hello channel'])
    expect((await fetch(new URL('/channels/missing/webhook', base), { method: 'POST' })).status).toBe(404)
    expect((await fetch(new URL('/channels/incoming/webhook', base))).status).toBe(405)
  })
})

test('webhook server rejects unauthenticated non-loopback binds without affecting loopback defaults', () => {
  const manager = new ChannelManager({ channels: [], onInbound: async () => undefined })
  expect(() => new ChannelWebhookServer({ host: '0.0.0.0', manager, port: 0 })).toThrow('non-loopback webhook listeners require authToken')
  expect(() => new ChannelWebhookServer({ host: '192.0.2.10', manager, port: 0 })).toThrow('non-loopback webhook listeners require authToken')
  expect(() => new ChannelWebhookServer({ host: '0.0.0.0', authToken: 'shared-secret', manager, port: 0 })).not.toThrow()
  expect(() => new ChannelWebhookServer({ manager, port: 0 })).not.toThrow()
})

test('webhook server enforces its body limit before a provider adapter runs', async () => {
  const channel = makeChannel()
  await withWebhookServer([['incoming', channel]], async () => undefined, { maxBodyBytes: 4 }, async base => {
    expect((await fetch(new URL('/channels/incoming/webhook', base), { method: 'POST', body: 'oversized' })).status).toBe(413)
    expect(channel.received).toBeUndefined()
  })
})

test('webhook server honors a Telegram adapter payload cap below its global limit', async () => {
  const received: ChannelMessage[] = [], channel = new TelegramChannel({ token: 'test-token', maxPayloadBytes: 4 })
  await withWebhookServer([['telegram', channel]], async m => { received.push(m) }, { maxBodyBytes: 1_024 }, async base => {
    expect((await fetch(new URL('/channels/telegram/webhook', base), { method: 'POST', body: 'oversized' })).status).toBe(413)
    expect(received).toEqual([])
  })
})

test('daemon lifecycle owns an optional configured channel webhook listener', () => withTempDir(async directory => {
  const channel = makeChannel(), manager = new ChannelManager({ channels: [['incoming', channel]], onInbound: async () => undefined })
  await manager.enable('incoming')
  const daemon = new DaemonServer({ socketPath: join(directory, 'daemon.sock'), channelManager: manager, channelWebhook: { port: 0 } })
  try {
    await daemon.start()
    const base = daemon.channelWebhookUrl
    if (!base) throw new Error('daemon webhook listener did not start')
    expect((await fetch(new URL('/channels/incoming/webhook', base), { method: 'POST', body: 'through daemon' })).status).toBe(202)
    expect(new TextDecoder().decode(channel.received?.body)).toBe('through daemon')
  } finally { await daemon.stop() }
}, 'xerxes-channel-daemon-'))
