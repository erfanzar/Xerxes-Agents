// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'

import { expect, test } from 'bun:test'

import { WebhookMonitorHub } from '../src/runtime/webhookMonitorSource.js'

const secret = '0123456789abcdef0123456789abcdef'
const noop = () => undefined

const signHeaders = (bytes: Uint8Array, delivery = 'delivery-1', ts = Math.floor(Date.now() / 1_000)) => ({
  'x-xerxes-timestamp': String(ts), 'x-xerxes-delivery-id': delivery,
  'x-xerxes-signature': `sha256=${createHmac('sha256', secret).update(`${ts}.${delivery}.`).update(bytes).digest('hex')}`,
})

const signed = (name: string, body: string | Uint8Array, delivery = 'delivery-1', ts = Math.floor(Date.now() / 1_000)) => {
  const bytes = typeof body === 'string' ? new TextEncoder().encode(body) : body
  return new Request(`http://127.0.0.1/monitors/${name}`, { method: 'POST', body: bytes as unknown as BodyInit, headers: signHeaders(bytes, delivery, ts) })
}

const makeHub = (names = ['alerts']) => new WebhookMonitorHub({ sources: names.map(name => ({ name, secret })) })

test('lists configured names and delivers authenticated events with replay protection', async () => {
  const hub = makeHub(), events: { text: string; identity: string }[] = []
  const watcher = await hub.open('alerts', e => events.push(e), noop)
  const first = await hub.handle(signed('alerts', 'hello')), dup = await hub.handle(signed('alerts', 'hello'))
  expect(hub.list()).toEqual([{ name: 'alerts' }])
  expect(first.status).toBe(202)
  expect(dup.status).toBe(200)
  expect(await dup.json()).toEqual({ accepted: true, duplicate: true })
  expect(events).toEqual([{ text: 'hello', identity: 'delivery-1' }])
  watcher.close()
  expect((await hub.handle(signed('alerts', 'later'))).status).toBe(410)
  await hub.stop()
})

test('rejects malformed, unauthorized, stale, oversized, and invalid UTF-8 requests', async () => {
  const hub = makeHub()
  await hub.open('alerts', noop, noop)
  expect((await hub.handle(new Request('http://127.0.0.1/monitors/missing', { method: 'POST' }))).status).toBe(404)
  expect((await hub.handle(new Request('http://127.0.0.1/monitors/alerts', { method: 'GET' }))).status).toBe(405)
  expect((await hub.handle(signed('alerts', 'body', 'stale', Math.floor(Date.now() / 1_000) - 301))).status).toBe(401)
  const bad = signed('alerts', 'body', 'bad'); bad.headers.set('x-xerxes-signature', 'sha256=' + '0'.repeat(64))
  expect((await hub.handle(bad)).status).toBe(401)
  expect((await hub.handle(signed('alerts', new Uint8Array([0xc3, 0x28]), 'utf8'))).status).toBe(400)
  expect((await hub.handle(signed('alerts', new Uint8Array(65 * 1024), 'large'))).status).toBe(413)
  await hub.stop()
})

test('isolates sources, supports abort unsubscribe, and notifies active watchers on stop', async () => {
  const hub = makeHub(['one', 'two']), first: string[] = [], errors: unknown[] = [], ctrl = new AbortController()
  await hub.open('one', e => first.push(e.text), e => errors.push(e), ctrl.signal)
  await hub.open('two', () => { throw new Error('wrong source') }, noop)
  ctrl.abort()
  expect((await hub.handle(signed('one', 'ignored', 'one-id'))).status).toBe(410)
  expect((await hub.handle(signed('two', 'ok', 'two-id'))).status).toBe(202)
  const watcher = await hub.open('one', noop, e => errors.push(e))
  await hub.stop()
  watcher.close()
  expect(errors.some(e => String(e).includes('source closed'))).toBe(true)
})

test('starts a bounded local listener and exposes its URL', async () => {
  const hub = makeHub()
  await hub.open('alerts', noop, noop)
  expect(hub.url).toBeUndefined()
  hub.start()
  expect(hub.url?.hostname).toBe('127.0.0.1')
  expect((await fetch(new Request(new URL('/monitors/alerts', hub.url), signed('alerts', 'live')))).status).toBe(202)
  await hub.stop()
  expect(hub.url).toBeUndefined()
})

test('cancels a pending streaming read when stopped', async () => {
  const hub = makeHub()
  await hub.open('alerts', noop, noop)
  let cancelled = false
  const body = new ReadableStream<Uint8Array>({ cancel() { cancelled = true } })
  const pending = hub.handle(new Request('http://127.0.0.1/monitors/alerts', { method: 'POST', body, duplex: 'half', headers: signed('alerts', '').headers } as RequestInit))
  await hub.stop()
  expect((await pending).status).toBe(503)
  expect(cancelled).toBe(true)
})

test('cancels oversized streaming bodies and reports callback failures', async () => {
  const hub = makeHub(), chunks = [new Uint8Array(64 * 1024), new Uint8Array(1)]
  let cancelled = false
  const body = new ReadableStream<Uint8Array>({ pull(c) { const ch = chunks.shift(); if (ch) c.enqueue(ch) }, cancel() { cancelled = true } })
  await hub.open('alerts', noop, noop)
  const oversized = new Request('http://127.0.0.1/monitors/alerts', {
    method: 'POST', body, duplex: 'half', headers: signHeaders(new Uint8Array(65 * 1024), 'stream-large'),
  } as RequestInit)
  expect((await hub.handle(oversized)).status).toBe(413)
  expect(cancelled).toBe(true)
  const errors: unknown[] = []
  let second: { close: () => void } | undefined
  await hub.open('alerts', () => { second?.close(); throw new Error('callback failed') }, e => errors.push(e))
  second = await hub.open('alerts', () => errors.push('should not receive'), noop)
  expect((await hub.handle(signed('alerts', 'callback', 'callback-error'))).status).toBe(202)
  expect(String(errors[0])).toContain('callback failed')
  expect(errors).not.toContain('should not receive')
  await hub.stop()
})

test('admits concurrent duplicate deliveries once and enforces source count bounds', async () => {
  const hub = makeHub(), events: string[] = []
  await hub.open('alerts', e => events.push(e.text), noop)
  const responses = await Promise.all([hub.handle(signed('alerts', 'same', 'concurrent')), hub.handle(signed('alerts', 'same', 'concurrent'))])
  expect(responses.map(r => r.status).sort()).toEqual([200, 202])
  expect(events).toEqual(['same'])
  expect(() => new WebhookMonitorHub({ sources: [] })).toThrow()
  expect(() => new WebhookMonitorHub({ sources: Array.from({ length: 65 }, (_, i) => ({ name: `s${i}`, secret })) })).toThrow()
  await hub.stop()
})
