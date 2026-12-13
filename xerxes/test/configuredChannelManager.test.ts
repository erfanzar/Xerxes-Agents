// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createServer } from 'node:net'

import {
  ChannelConfigurationError, ConfiguredChannelManager, MessageDirection, createChannelMessage, createConfiguredChannel,
  type Channel, type ChannelMessage, type InboundHandler, type TelegramUpdatesOptions, type WebhookCapableChannel, type WebhookHeaders, type WebhookResponse,
} from '../src/channels/index.js'

class FixedNameChannel implements Channel {
  readonly name = 'telegram'
  readonly sent: ChannelMessage[] = []
  private inbound: InboundHandler | undefined
  async send(m: ChannelMessage) { this.sent.push(m) }
  async start(onInbound: InboundHandler) { this.inbound = onInbound }
  async stop() { this.inbound = undefined }
  async receive(text: string) {
    if (!this.inbound) throw new Error('channel is not running')
    await this.inbound(createChannelMessage({ channel: this.name, direction: MessageDirection.INBOUND, text }))
  }
}

class PollingFixedNameChannel extends FixedNameChannel {
  calls = 0; deletes = 0
  async deleteWebhook() { this.deletes += 1 }
  async getUpdates(opts: TelegramUpdatesOptions = {}): Promise<Readonly<Record<string, unknown>>> {
    if (++this.calls === 1) return { result: [{ update_id: 7 }] }
    return new Promise((_r, rej) => { opts.signal?.addEventListener('abort', () => rej(new Error('aborted')), { once: true }) })
  }
  async handleWebhook(_h: WebhookHeaders, _b: Uint8Array): Promise<WebhookResponse> { await this.receive('from long poll'); return { status: 200, body: 'ok' } }
}

class TimeoutRecordingPollingChannel extends FixedNameChannel {
  readonly updatesOptions: TelegramUpdatesOptions[] = []
  async deleteWebhook() {}
  async getUpdates(opts: TelegramUpdatesOptions = {}): Promise<Readonly<Record<string, unknown>>> {
    this.updatesOptions.push(opts)
    return new Promise((_r, rej) => { opts.signal?.addEventListener('abort', () => rej(new Error('aborted')), { once: true }) })
  }
  async handleWebhook(): Promise<WebhookResponse> { return { status: 200, body: 'ok' } }
}

const isWebhookChannel = (ch: unknown): ch is WebhookCapableChannel =>
  typeof ch === 'object' && ch !== null && 'handleWebhook' in ch && typeof ch.handleWebhook === 'function'

async function eventually(pred: () => boolean) {
  for (let i = 0; i < 100; i += 1) { if (pred()) return; await Bun.sleep(1) }
  throw new Error('condition was not reached')
}

async function withSmtpFixture(run: (port: number) => Promise<void>, commands: string[]) {
  const server = createServer(socket => {
    let buf = '', dataMode = false
    socket.write('220 fixture SMTP\r\n')
    socket.on('data', chunk => {
      buf += chunk.toString()
      for (let i = buf.indexOf('\n'); i >= 0; i = buf.indexOf('\n')) {
        const line = buf.slice(0, i).replace(/\r$/, ''); buf = buf.slice(i + 1)
        if (dataMode) { if (line === '.') { dataMode = false; socket.write('250 accepted\r\n') }; continue }
        commands.push(line)
        if (line === 'DATA') { dataMode = true; socket.write('354 continue\r\n') }
        else if (line === 'QUIT') { socket.write('221 closing\r\n'); socket.end() }
        else socket.write('250 accepted\r\n')
      }
    })
  })
  await new Promise<void>((res, rej) => { server.once('error', rej); server.listen(0, '127.0.0.1', () => res()) })
  const addr = server.address()
  if (!addr || typeof addr === 'string') { server.close(); throw new Error('SMTP fixture did not bind a TCP port') }
  try { await run(addr.port) } finally { await new Promise<void>(res => server.close(() => res())) }
}

test('configured channel manager retains disabled declarations and constructs resolved adapter settings', async () => {
  const manager = new ConfiguredChannelManager({
    channels: { telegram: { type: 'telegram', enabled: false, settings: { token: 'resolved-token', accept_edited_messages: true, transport: 'webhook' } } },
    onInbound: async () => {},
  })
  expect(manager.hasConfiguredChannels).toBe(true)
  expect(manager.list()).toEqual([{ name: 'telegram', adapterName: 'telegram', enabled: false }])
  expect(manager.registry.get('telegram')?.name).toBe('telegram')
  await manager.startConfigured(); expect(manager.status('telegram')?.enabled).toBe(false)
  await manager.enable('telegram'); expect(manager.status('telegram')?.enabled).toBe(true)
  await manager.stopAll()
})

test('configured manager starts enabled webhook adapters and routes their inbound delivery', async () => {
  const received: string[] = []
  const manager = new ConfiguredChannelManager({
    channels: { intake: { type: 'generic_webhook', enabled: true, settings: { outbound_url: 'https://example.invalid/outbound' } } },
    onInbound: async m => { received.push(m.text) },
  })
  await manager.startConfigured()
  const ch = manager.registry.get('intake')
  expect(manager.hasWebhookChannels()).toBe(true)
  expect(manager.status('intake')).toEqual({ name: 'intake', adapterName: 'generic_webhook', enabled: true })
  if (!isWebhookChannel(ch)) throw new Error('generic webhook adapter was not constructed')
  expect(await ch.handleWebhook({}, new TextEncoder().encode(JSON.stringify({ text: 'real message' })))).toEqual({ status: 200, body: 'ok' })
  expect(received).toEqual(['real message'])
  await manager.stopAll()
})

test('configured manager maps an adapter fixed name onto its configured daemon name in both directions', async () => {
  const adapter = new FixedNameChannel(), received: ChannelMessage[] = []
  const manager = new ConfiguredChannelManager({
    channels: { product_telegram: { type: 'telegram', enabled: true, settings: { transport: 'webhook' } } },
    factory: () => adapter, onInbound: async m => { received.push(m) },
  })
  await manager.startConfigured(); await adapter.receive('inbound')
  await manager.registry.send(createChannelMessage({ channel: 'product_telegram', direction: MessageDirection.OUTBOUND, text: 'outbound' }))
  expect(received[0]?.channel).toBe('product_telegram'); expect(adapter.sent[0]?.channel).toBe('telegram')
  expect(manager.status('product_telegram')).toMatchObject({ adapterName: 'telegram', enabled: true, name: 'product_telegram' })
  await manager.stopAll()
})

test('configured manager starts and stops Telegram long polling for configured polling transport', async () => {
  const adapter = new PollingFixedNameChannel(), received: ChannelMessage[] = []
  const manager = new ConfiguredChannelManager({
    channels: { bot: { type: 'telegram', enabled: true, settings: { transport: 'polling', polling_timeout: 0, polling_retry_delay: 0 } } },
    factory: () => adapter, onInbound: async m => { received.push(m) },
  })
  await manager.startConfigured(); await eventually(() => received.length === 1)
  expect(received[0]).toMatchObject({ channel: 'bot', text: 'from long poll' }); expect(adapter.deletes).toBe(1)
  await manager.stopAll()
})

test('configured manager accepts a decimal string Telegram polling timeout', async () => {
  const adapter = new TimeoutRecordingPollingChannel()
  const manager = new ConfiguredChannelManager({
    channels: { bot: { type: 'telegram', enabled: true, settings: { transport: 'polling', polling_timeout: '45', polling_retry_delay: 0 } } },
    factory: () => adapter, onInbound: async () => {},
  })
  await manager.startConfigured(); await eventually(() => adapter.updatesOptions.length >= 1)
  expect(adapter.updatesOptions[0]?.timeout).toBe(45)
  await manager.stopAll()
})

test('configured factory accepts a decimal string SMTP port for the email adapter', async () => {
  const rcpt: string[] = []
  await withSmtpFixture(async port => {
    const ch = createConfiguredChannel('email', 'mail', { from_address: 'xerxes@example.test', smtp_host: '127.0.0.1', smtp_port: String(port) })
    await ch.send(createChannelMessage({ channel: 'mail', direction: MessageDirection.OUTBOUND, channelUserId: 'alice@example.test', text: 'string port delivery' }))
  }, rcpt)
  expect(rcpt).toContain('RCPT TO:<alice@example.test>')
})

test('configured manager contains invalid declarations without silently inventing a transport', async () => {
  const manager = new ConfiguredChannelManager({
    channels: { discord: { type: 'discord', enabled: true, settings: {} }, legacy_mail: { type: 'email', enabled: false, settings: {} } },
    onInbound: async () => {},
  })
  await expect(manager.startConfigured()).resolves.toHaveLength(2)
  expect(manager.list()).toEqual([
    { name: 'discord', adapterName: 'discord', enabled: false, lastError: 'missing required setting bot_token for discord' },
    { name: 'legacy_mail', adapterName: 'email', enabled: false },
  ])
  await expect(manager.enable('discord')).rejects.toBeInstanceOf(ChannelConfigurationError)
})

test('configured factory accepts Python daemon snake-case fields for concrete adapters', async () => {
  expect(createConfiguredChannel('matrix', 'matrix', { access_token: 'matrix-secret', homeserver_url: 'https://matrix.example' }).name).toBe('matrix')
  expect(createConfiguredChannel('sms', 'sms', { account_sid: 'AC123', auth_token: 'auth-secret', from_number: '+15555550100' }).name).toBe('sms')
  const telegram = createConfiguredChannel('telegram', 'telegram', { token: '123:testing-token', allowed_user_ids: '77', bot_username: 'xerxes_bot', require_allowed_sender: true })
  if (!isWebhookChannel(telegram)) throw new Error('Telegram adapter was not constructed')
  const received: ChannelMessage[] = []
  await telegram.start(async m => { received.push(m) })
  await telegram.handleWebhook({}, new TextEncoder().encode(JSON.stringify({ message: { message_id: 3, text: '@xerxes_bot hi', from: { id: 77 }, chat: { id: -100, type: 'supergroup' } } })))
  expect(received).toHaveLength(1)
})
