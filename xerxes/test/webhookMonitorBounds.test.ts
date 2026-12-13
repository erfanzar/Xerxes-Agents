// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHmac } from 'node:crypto'

import { expect, test } from 'bun:test'

import { WebhookMonitorHub } from '../src/runtime/webhookMonitorSource.js'

const secret = 'webhook-bounds-test-secret-1234567890'
const url = 'http://127.0.0.1/monitors/build'

const headers = (body: string, id: string): HeadersInit => {
  const ts = String(Math.floor(Date.now() / 1000))
  return { 'x-xerxes-timestamp': ts, 'x-xerxes-delivery-id': id, 'x-xerxes-signature': 'sha256=' + createHmac('sha256', secret).update(`${ts}.${id}.${body}`).digest('hex') }
}
const req = (id: string) => new Request(url, { method: 'POST', body: 'ok', headers: headers('ok', id) })

async function withHub(onEvent: () => void, fn: (hub: WebhookMonitorHub) => Promise<void>) {
  const hub = new WebhookMonitorHub({ sources: [{ name: 'build', secret }] })
  await hub.open('build', onEvent, () => {})
  try { await fn(hub) } finally { await hub.stop() }
}

test('full replay cache refuses admission without forgetting admitted IDs', async () => {
  let delivered = 0
  await withHub(() => { delivered++ }, async hub => {
    for (let i = 0; i < 4096; i++) expect((await hub.handle(req(String(i)))).status).toBe(202)
    expect((await hub.handle(req('overflow'))).status).toBe(429)
    expect((await hub.handle(req('0'))).status).toBe(200)
    expect(delivered).toBe(4096)
  })
})

test('concurrent reads are capped and shutdown cancels every pending stream', async () => {
  let cancelled = 0
  await withHub(() => {}, async hub => {
    const pending = Array.from({ length: 32 }, (_, i) => hub.handle(new Request(url, {
      method: 'POST', body: new ReadableStream<Uint8Array>({ cancel() { cancelled++ } }), headers: headers('', String(i)),
    })))
    expect((await hub.handle(req('overflow'))).status).toBe(429)
    await hub.stop()
    expect((await Promise.all(pending)).map(r => r.status)).toEqual(Array(32).fill(503))
    expect(cancelled).toBe(32)
  })
})

test('body deadline cancels a stalled stream rather than admitting a truncated message', async () => {
  let delivered = 0, cancelled = false
  await withHub(() => { delivered++ }, async hub => {
    const res = await hub.handle(new Request(url, { method: 'POST', body: new ReadableStream<Uint8Array>({ cancel() { cancelled = true } }), headers: headers('', 'slow') }))
    expect(res.status).toBe(408)
    expect(cancelled).toBe(true)
    expect(delivered).toBe(0)
  })
}, { timeout: 10000 })

test('pre-aborted requests never publish even an empty signed body', async () => {
  let delivered = false
  await withHub(() => { delivered = true }, async hub => {
    expect((await hub.handle(new Request(url, { method: 'POST', headers: headers('', 'abort'), signal: AbortSignal.abort() }))).status).toBe(400)
    expect(delivered).toBe(false)
  })
})
