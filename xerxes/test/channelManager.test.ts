// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  ChannelInboundHandlerUnavailableError,
  ChannelManager,
  ChannelNotConfiguredError,
  MessageDirection,
  createChannelMessage,
  type Channel,
  type InboundHandler,
} from '../src/channels/index.js'

function makeChannel(name: string, startError?: Error): Channel & { starts: number; stops: number; receive: (text: string) => Promise<void> } {
  let handler: InboundHandler | undefined
  const ch = {
    name, starts: 0, stops: 0,
    async start(onInbound: InboundHandler) { ch.starts += 1; if (startError) throw startError; handler = onInbound },
    async stop() { ch.stops += 1; handler = undefined },
    async send() {},
    async receive(text: string) { if (!handler) throw new Error('channel is not enabled'); await handler(createChannelMessage({ channel: name, direction: MessageDirection.INBOUND, text })) },
  }
  return ch
}

test('channel manager only enables configured adapters with a host inbound route', async () => {
  const channel = makeChannel('telegram'), received: string[] = []
  const manager = new ChannelManager({ channels: [['telegram', channel]], onInbound: async m => { received.push(m.text) } })
  expect(manager.list()).toEqual([{ name: 'telegram', adapterName: 'telegram', enabled: false }])
  expect(await manager.enable('telegram')).toEqual({ name: 'telegram', adapterName: 'telegram', enabled: true })
  await channel.receive('real inbound')
  expect(received).toEqual(['real inbound']); expect(channel.starts).toBe(1)
  expect(await manager.disable('telegram')).toEqual({ name: 'telegram', adapterName: 'telegram', enabled: false })
  expect(channel.stops).toBe(1)
  await expect(manager.enable('missing')).rejects.toBeInstanceOf(ChannelNotConfiguredError)
})

test('channel manager stops a running adapter before replacing it', async () => {
  const original = makeChannel('original'), replacement = makeChannel('replacement')
  const manager = new ChannelManager({ channels: [['telegram', original]], onInbound: async () => {} })
  await manager.enable('telegram'); await manager.register('telegram', replacement)
  expect(original.stops).toBe(1); expect(manager.status('telegram')).toEqual({ name: 'telegram', adapterName: 'replacement', enabled: false })
})

test('channel manager reports missing host routing and concrete lifecycle failures', async () => {
  await expect(new ChannelManager({ channels: [['telegram', makeChannel('telegram')]] }).enable('telegram')).rejects.toBeInstanceOf(ChannelInboundHandlerUnavailableError)
  const manager = new ChannelManager({ channels: [['broken', makeChannel('broken', new Error('adapter refused startup'))]], onInbound: async () => {} })
  await expect(manager.enable('broken')).rejects.toThrow('adapter refused startup')
  expect(manager.status('broken')).toEqual({ name: 'broken', adapterName: 'broken', enabled: false, lastOperation: 'start', lastError: 'adapter refused startup' })
})

test('channel manager retains a failed stop until teardown really succeeds', async () => {
  const channel = makeChannel('retryable')
  let stopAttempts = 0
  channel.stop = async () => { stopAttempts += 1; if (stopAttempts === 1) throw new Error('transient stop failure'); channel.stops += 1 }
  const manager = new ChannelManager({ channels: [['retryable', channel]], onInbound: async () => {} })
  await manager.enable('retryable')
  await expect(manager.disable('retryable')).rejects.toThrow('transient stop failure')
  const stuck = { name: 'retryable', adapterName: 'retryable', enabled: true, lastOperation: 'stop' as const, lastError: 'transient stop failure' }
  expect(manager.status('retryable')).toEqual(stuck)
  expect(await manager.enable('retryable')).toEqual(stuck); expect(channel.starts).toBe(1)
  expect(await manager.disable('retryable')).toEqual({ name: 'retryable', adapterName: 'retryable', enabled: false })
  expect(stopAttempts).toBe(2)
})
