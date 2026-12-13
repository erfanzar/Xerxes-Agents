// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  ChannelRegistry, ChannelTurnDeliveryError, MessageDirection, UnknownChannelError, WebhookChannel, WebhookDispatcher,
  createChannelMessage, gatherInbound, parseJsonBody,
  type Channel, type ChannelMessage, type InboundHandler, type WebhookFailure, type WebhookHeaders,
} from '../src/channels/index.js'

class RecordingChannel implements Channel {
  readonly sent: ChannelMessage[] = []
  starts = 0; stops = 0; handler: InboundHandler | undefined
  constructor(readonly name: string, private readonly opts: { readonly startError?: Error; readonly stopError?: Error } = {}) {}
  async start(onInbound: InboundHandler) { this.starts += 1; if (this.opts.startError) throw this.opts.startError; this.handler = onInbound }
  async stop() { this.stops += 1; if (this.opts.stopError) throw this.opts.stopError; this.handler = undefined }
  async send(m: ChannelMessage) { this.sent.push(m) }
}

class TestWebhookChannel extends WebhookChannel {
  readonly name = 'test-webhook'
  failParse = false
  readonly outbound: ChannelMessage[] = []
  parsedMessages: readonly ChannelMessage[] = []
  protected parseInbound(_h: WebhookHeaders, _b: Uint8Array) { if (this.failParse) throw new Error('bad payload'); return this.parsedMessages }
  protected async sendOutbound(m: ChannelMessage) { this.outbound.push(m) }
}

test('channel messages receive isolated Xerxes defaults and preserve explicit fields', () => {
  const ts = new Date('2026-07-13T12:00:00.000Z')
  const first = createChannelMessage({ channel: 'telegram', text: 'hello', attachments: [{ file: 'one.png' }], metadata: { chatType: 'private' }, timestamp: ts })
  const second = createChannelMessage({ channel: 'telegram', text: 'again' })
  expect(first.direction).toBe(MessageDirection.INBOUND); expect(first.messageId).toEqual(expect.any(String))
  expect(first.timestamp).toEqual(ts); expect(first.timestamp).not.toBe(ts)
  expect(first.attachments).toEqual([{ file: 'one.png' }]); expect(first.metadata).toEqual({ chatType: 'private' })
  expect(first.attachments).not.toBe(second.attachments); expect(first.metadata).not.toBe(second.metadata); expect(second.direction).toBe(MessageDirection.INBOUND)
})

test('registry routes outbound messages and owns idempotent lifecycle state', async () => {
  const registry = new ChannelRegistry(), ch = new RecordingChannel('telegram')
  registry.register('telegram', ch); registry.setHandler(async () => {})
  await registry.startAll(); await registry.startAll()
  expect(ch.starts).toBe(1); expect(registry.startedNames()).toEqual(['telegram'])
  const msg = createChannelMessage({ channel: 'telegram', direction: MessageDirection.OUTBOUND, text: 'reply' })
  await registry.send(msg); expect(ch.sent).toEqual([msg])
  const snapshot = registry.all(); snapshot.delete('telegram'); expect(registry.get('telegram')).toBe(ch)
  await registry.stopAll(); expect(ch.stops).toBe(1); expect(registry.startedNames()).toEqual([])
  await expect(registry.send(createChannelMessage({ channel: 'missing', text: 'nope' }))).rejects.toBeInstanceOf(UnknownChannelError)
})

test('registry requires a handler and isolates adapter lifecycle failures', async () => {
  const reported: string[] = [], failedStart = new Error('start failed'), failedStop = new Error('stop failed')
  const registry = new ChannelRegistry({ onFailure: f => reported.push(`${f.operation}:${f.channel}`) })
  const broken = new RecordingChannel('broken', { startError: failedStart }), healthy = new RecordingChannel('healthy', { stopError: failedStop })
  registry.register('broken', broken); registry.register('healthy', healthy)
  await expect(registry.startAll()).rejects.toThrow('ChannelRegistry.setHandler must be called before startAll()')
  registry.setHandler(async () => {}); await registry.startAll()
  expect(broken.starts).toBe(1); expect(healthy.starts).toBe(1); expect(registry.startedNames()).toEqual(['healthy'])
  await registry.stopAll(); expect(healthy.stops).toBe(1); expect(registry.startedNames()).toEqual(['healthy'])
  expect(registry.lifecycleFailures()).toEqual([{ channel: 'broken', error: failedStart, operation: 'start' }, { channel: 'healthy', error: failedStop, operation: 'stop' }])
  expect(reported).toEqual(['start:broken', 'stop:healthy'])
})

test('registry retains started state after stop failure so teardown can be retried', async () => {
  const registry = new ChannelRegistry(), ch = new RecordingChannel('retryable')
  let attempts = 0
  ch.stop = async () => { if (++attempts === 1) throw new Error('transient stop failure'); ch.stops += 1; ch.handler = undefined }
  registry.register('retryable', ch); registry.setHandler(async () => {}); await registry.startAll()
  await registry.stopAll(); expect(attempts).toBe(1); expect(registry.isStarted('retryable')).toBe(true)
  await registry.stopAll(); expect(attempts).toBe(2); expect(registry.isStarted('retryable')).toBe(false)
})

test('gatherInbound starts independent registries concurrently', async () => {
  const first = new ChannelRegistry(), second = new ChannelRegistry()
  const c1 = new RecordingChannel('first'), c2 = new RecordingChannel('second')
  first.register('first', c1); second.register('second', c2); first.setHandler(async () => {}); second.setHandler(async () => {})
  await gatherInbound(first, second); expect(c1.starts).toBe(1); expect(c2.starts).toBe(1)
})

test('webhook dispatcher preserves raw requests and contains handler errors', async () => {
  const failures: WebhookFailure[] = []
  const dispatcher = new WebhookDispatcher({ onFailure: f => failures.push(f) })
  const headers = { 'x-signature': 'exact-value' }, body = new TextEncoder().encode('{"event":"message"}')
  dispatcher.register('service', async (h, b) => { expect(h).toBe(headers); expect(b).toBe(body); return { status: 202, body: 'accepted', headers: { 'x-result': 'ok' } } })
  expect(await dispatcher.dispatch('missing', headers, body)).toEqual({ status: 404, body: "unknown channel 'missing'" })
  expect(await dispatcher.dispatch('service', headers, body)).toEqual({ status: 202, body: 'accepted', headers: { 'x-result': 'ok' } })
  dispatcher.register('broken', async () => { throw new Error('handler failed') })
  expect(await dispatcher.dispatch('broken', headers, body)).toEqual({ status: 500, body: '' })
  expect(failures).toHaveLength(1); expect(failures[0]).toMatchObject({ channel: 'broken', source: 'dispatcher' })
})

test('webhook channel normalizes transport lifecycle and failure responses', async () => {
  const failures: WebhookFailure[] = [], ch = new TestWebhookChannel({ onFailure: f => failures.push(f) })
  const headers = { 'x-provider': 'test' }, body = new Uint8Array()
  expect(await ch.handleWebhook(headers, body)).toEqual({ status: 503, body: 'channel not started' })
  ch.parsedMessages = [createChannelMessage({ channel: ch.name, text: 'first' }), createChannelMessage({ channel: ch.name, text: 'broken' })]
  const handled: string[] = []
  await ch.start(async m => { handled.push(m.text); if (m.text === 'broken') throw new Error('runtime failed') })
  expect(await ch.handleWebhook(headers, body)).toEqual({ status: 500, body: 'ok' }); expect(handled).toEqual(['first', 'broken'])
  ch.failParse = true; expect(await ch.handleWebhook(headers, body)).toEqual({ status: 400, body: 'invalid payload' })
  expect(failures.map(f => f.source)).toEqual(['inbound_handler', 'parse'])
  const out = createChannelMessage({ channel: ch.name, direction: MessageDirection.OUTBOUND, text: 'reply' })
  await ch.send(out); expect(ch.outbound).toEqual([out])
  await ch.stop(); expect(await ch.handleWebhook(headers, body)).toEqual({ status: 503, body: 'channel not started' })
})

test('parseJsonBody rejects malformed JSON while accepting valid non-object payloads as empty', () => {
  const enc = (s: string) => new TextEncoder().encode(s)
  expect(parseJsonBody(enc('{"ok":true}'))).toEqual({ ok: true })
  expect(parseJsonBody(enc('["not", "an", "object"]'))).toEqual({})
  expect(() => parseJsonBody(enc('not json'))).toThrow('invalid JSON webhook payload')
  expect(parseJsonBody(new Uint8Array())).toEqual({})
})

test('webhook delivery deduplicates concurrent provider retries', async () => {
  const ch = new TestWebhookChannel()
  ch.parsedMessages = [createChannelMessage({ channel: ch.name, platformMessageId: 'same-id', roomId: 'same-room', text: 'once' })]
  let deliveries = 0
  await ch.start(async () => { deliveries += 1; await Bun.sleep(10) })
  await Promise.all([ch.handleWebhook({}, new Uint8Array()), ch.handleWebhook({}, new Uint8Array())])
  expect(deliveries).toBe(1)
})

test('webhook retry after completed turn delivery failure does not repeat inbound work', async () => {
  const ch = new TestWebhookChannel()
  ch.parsedMessages = [createChannelMessage({ channel: ch.name, platformMessageId: 'completed-turn', roomId: 'same-room', text: 'once' })]
  let deliveries = 0
  await ch.start(async () => { deliveries += 1; throw new ChannelTurnDeliveryError(ch.name, new Error('provider send failed')) })
  expect(await ch.handleWebhook({}, new Uint8Array())).toEqual({ status: 500, body: 'ok' })
  expect(await ch.handleWebhook({}, new Uint8Array())).toEqual({ status: 200, body: 'ok' })
  expect(deliveries).toBe(1)
})
