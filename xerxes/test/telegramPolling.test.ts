// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { getEventListeners } from 'node:events'

import { TelegramChannel, TelegramPollingLoop, type TelegramUpdatesOptions, type WebhookHeaders, type WebhookResponse } from '../src/channels/index.js'

const waitAbort = (signal?: AbortSignal) => new Promise<never>((_r, reject) => { signal?.addEventListener('abort', () => reject(new Error('request aborted')), { once: true }) })
const decode = (body: Uint8Array) => JSON.parse(new TextDecoder().decode(body)) as Record<string, unknown>

async function eventually(predicate: () => boolean): Promise<void> {
  for (let i = 0; i < 100; i += 1) { if (predicate()) return; await Bun.sleep(1) }
  throw new Error('condition was not reached')
}

function makeChannel(
  onPoll: (options: TelegramUpdatesOptions, count: number) => Promise<Readonly<Record<string, unknown>>>,
  onWebhook: (payload: Record<string, unknown>) => WebhookResponse,
) {
  const calls: TelegramUpdatesOptions[] = []
  return {
    calls,
    getUpdates: (options: TelegramUpdatesOptions = {}) => { calls.push(options); return onPoll(options, calls.length) },
    handleWebhook: async (_headers: WebhookHeaders, body: Uint8Array) => onWebhook(decode(body)),
  }
}

test('telegram polling replays Bot API updates through the adapter webhook and advances offset', async () => {
  const delivered: unknown[] = []
  const channel = makeChannel(
    async (opts, n) => n === 1 ? { result: [{ update_id: 41, message: { text: 'from poll' } }] } : waitAbort(opts.signal),
    payload => { delivered.push(payload); return { status: 200, body: 'ok' } },
  )
  const loop = new TelegramPollingLoop({ channel, timeout: 0, retryDelay: 0 })
  await eventually(() => channel.calls.length >= 2)
  expect(delivered).toEqual([{ update_id: 41, message: { text: 'from poll' } }])
  expect(channel.calls[0]).toMatchObject({ timeout: 0 }); expect(channel.calls[1]).toMatchObject({ offset: 42, timeout: 0 })
  await loop.stop(); expect(loop.stopped).toBe(true)
})

test('telegram polling delivers updates even when a webhook secret token is configured', async () => {
  const received: string[] = []
  let polls = 0
  const telegram = new TelegramChannel({
    token: 'token', webhookSecretToken: 'configured-secret',
    fetchImplementation: async (_input, init) => {
      if (++polls > 1) { await new Promise<void>(r => { init?.signal?.addEventListener('abort', () => r(), { once: true }) }); return Response.json({ ok: true, result: [] }) }
      return Response.json({ ok: true, result: [{ update_id: 41, message: { message_id: 9, text: 'polled hello', from: { id: 7 }, chat: { id: 7, type: 'private' } } }] })
    },
  })
  await telegram.start(async m => { received.push(m.text) })
  expect(await telegram.handleWebhook({}, new TextEncoder().encode('{}'))).toEqual({ status: 401, body: 'unauthorized' })
  const loop = new TelegramPollingLoop({ channel: telegram, timeout: 0, retryDelay: 0 })
  await eventually(() => received.length === 1 && polls >= 2)
  expect(received).toEqual(['polled hello']); await loop.stop()
})

test('telegram polling keeps fetching updates while an accepted turn is still running', async () => {
  const received: string[] = [], errors: unknown[] = [], releaseTurn = Promise.withResolvers<void>()
  let polls = 0
  const update = (id: number, text: string) => ({ update_id: id, message: { message_id: id, text, from: { id: 7 }, chat: { id: 7, type: 'private' } } })
  const telegram = new TelegramChannel({
    token: 'token',
    fetchImplementation: async (_input, init) => {
      polls += 1
      if (polls === 1) return Response.json({ ok: true, result: [update(41, 'long goal')] })
      if (polls === 2) return Response.json({ ok: true, result: [update(42, '/stop')] })
      await new Promise<void>(r => { init?.signal?.addEventListener('abort', () => r(), { once: true }) })
      return Response.json({ ok: true, result: [] })
    },
  })
  await telegram.start(async m => {
    received.push(m.text)
    if (m.text === 'long goal') { await releaseTurn.promise; throw new Error('turn failed after it was accepted') }
  })
  const loop = new TelegramPollingLoop({ channel: telegram, timeout: 0, retryDelay: 0, onError: e => { errors.push(e) } })
  try {
    await eventually(() => received.includes('/stop'))
    expect(received).toEqual(['long goal', '/stop'])
    await loop.stop()
  } finally { releaseTurn.resolve() }
  await eventually(() => errors.length === 1)
  expect(String(errors[0])).toContain('Telegram update 41 failed while handling its turn (500)'); expect(received).toEqual(['long goal', '/stop'])
})

test('telegram polling acknowledges the offset only after successful delivery', async () => {
  const delivered: number[] = [], errors: unknown[] = []
  let attempts = 0
  const channel = makeChannel(
    async (opts, n) => n <= 2 ? { result: [{ update_id: 41, message: { text: 'retry me' } }] } : waitAbort(opts.signal),
    payload => { if (++attempts === 1) return { status: 500, body: 'handler failed' }; delivered.push(Number(payload.update_id)); return { status: 200, body: 'ok' } },
  )
  const loop = new TelegramPollingLoop({ channel, timeout: 0, retryDelay: 1, onError: e => { errors.push(e) } })
  await eventually(() => channel.calls.length >= 3)
  expect(channel.calls[0]?.offset).toBeUndefined(); expect(channel.calls[1]?.offset).toBeUndefined(); expect(channel.calls[2]?.offset).toBe(42)
  expect(attempts).toBe(2); expect(delivered).toEqual([41]); expect(errors).toHaveLength(1)
  await loop.stop()
})

test('telegram polling dead-letters a deterministically failing update after its retry budget', async () => {
  const delivered: number[] = [], errors: unknown[] = []
  let poisonAttempts = 0
  const channel = makeChannel(
    async opts => {
      if ((opts.offset ?? 0) >= 44) return waitAbort(opts.signal)
      if ((opts.offset ?? 0) >= 43) return { result: [{ update_id: 43, message: { text: 'after the poison' } }] }
      return { result: [{ update_id: 41, message: { text: 'deterministically failing' } }, { update_id: 42, message: { text: 'queued behind the poison' } }] }
    },
    payload => {
      const id = Number(payload.update_id)
      if (id === 41) { poisonAttempts += 1; return { status: 500, body: 'handler always fails' } }
      delivered.push(id); return { status: 200, body: 'ok' }
    },
  )
  const loop = new TelegramPollingLoop({ channel, timeout: 0, retryDelay: 0, onError: e => { errors.push(e) } })
  await eventually(() => delivered.includes(43)); await loop.stop()
  expect(poisonAttempts).toBe(5); expect(delivered).toContain(42); expect(delivered).toContain(43)
  expect(channel.calls.some(c => c.offset === 43)).toBeTrue()
  const deadLetters = errors.map(String).filter(t => t.includes('dead-lettered'))
  expect(deadLetters).toHaveLength(1); expect(deadLetters[0]).toContain('update_id 41')
})

test('telegram polling retry sleep removes its abort listener when the timer wins', async () => {
  const retryEntered = Promise.withResolvers<void>(), releaseRetry = Promise.withResolvers<void>()
  let signal: AbortSignal | undefined
  const channel = makeChannel(
    async (opts, n) => { signal = opts.signal; if (n === 1) throw new Error('retry'); retryEntered.resolve(); await releaseRetry.promise; throw new Error('released') },
    () => ({ status: 200, body: 'ok' }),
  )
  const loop = new TelegramPollingLoop({ channel, retryDelay: 1, timeout: 0 })
  await retryEntered.promise
  expect(signal).toBeDefined(); expect(getEventListeners(signal!, 'abort')).toHaveLength(0)
  const stopping = loop.stop(); releaseRetry.resolve(); await stopping
})

test('telegram long-poll requests forward AbortSignal through the HTTP adapter', async () => {
  let seenSignal: AbortSignal | null = null
  const telegram = new TelegramChannel({ token: 'token', fetchImplementation: async (_input, init) => { seenSignal = init?.signal ?? null; return Response.json({ ok: true, result: [] }) } })
  const controller = new AbortController()
  await telegram.getUpdates({ signal: controller.signal })
  expect(seenSignal === controller.signal).toBe(true)
})
