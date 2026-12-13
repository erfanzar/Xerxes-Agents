// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { DeliveryOutbox } from '../src/cron/outbox.js'
import { withTempDir } from './support/tempWorkspace.js'

test('outbox survives reopen, scopes payloads and never implicitly retries uncertain delivery', () => withTempDir(async dir => {
  const outbox = new DeliveryOutbox(join(dir, 'delivery.sqlite')), id = outbox.enqueue('job', { platform: 'channel' }, 'result', 'archive.md')
  expect(new DeliveryOutbox(outbox.path).inspect('job', id)?.content).toBe('result'); expect(outbox.inspect('other', id)).toBeNull()
  let calls = 0
  await expect(outbox.send('job', id, () => { calls++; throw new Error('lost acknowledgement') })).rejects.toThrow('lost acknowledgement')
  expect(outbox.inspect('job', id)?.state).toBe('uncertain')
  await expect(outbox.send('job', id, () => { calls++ })).rejects.toThrow('reconcile'); expect(calls).toBe(1)
}, 'cron-outbox-'))

test('outbox keeps concurrent sends exclusive and sent receipts idempotent', () => withTempDir(async dir => {
  const outbox = new DeliveryOutbox(join(dir, 'delivery.sqlite')), id = outbox.enqueue('job', { platform: 'channel' }, 'result', 'archive.md')
  const gate = Promise.withResolvers<void>()
  let calls = 0
  const sending = outbox.send('job', id, async () => { calls++; await gate.promise })
  await expect(new DeliveryOutbox(outbox.path).send('job', id, () => { calls++ })).rejects.toThrow('reconcile')
  gate.resolve(); await sending
  await outbox.send('job', id, () => { calls++ })
  expect(calls).toBe(1); expect(outbox.inspect('job', id)?.state).toBe('sent')
}, 'cron-outbox-'))

test('explicit reconciliation permits retry but stale decisions cannot reset a newer attempt', () => withTempDir(async dir => {
  const outbox = new DeliveryOutbox(join(dir, 'delivery.sqlite')), id = outbox.enqueue('job', { platform: 'channel' }, 'result', 'archive.md')
  await expect(outbox.send('job', id, () => { throw new Error('uncertain') })).rejects.toThrow()
  expect(outbox.list('other')).toEqual([]); expect(outbox.list('job')[0]).not.toHaveProperty('content')
  expect(() => outbox.reconcile('other', id, 1, 'retry')).toThrow(); outbox.reconcile('job', id, 1, 'retry')
  await expect(outbox.send('job', id, () => { throw new Error('uncertain again') })).rejects.toThrow()
  expect(() => outbox.reconcile('job', id, 1, 'retry')).toThrow(); outbox.reconcile('job', id, 2, 'sent')
  expect(outbox.inspect('job', id)?.state).toBe('sent')
}, 'cron-outbox-'))

test('exited senders recover as uncertain while stale completion cannot settle a retry', () => withTempDir(async dir => {
  const path = join(dir, 'delivery.sqlite'), first = new DeliveryOutbox(path, { pid: 12345 }), id = first.enqueue('job', { platform: 'test' }, 'output', 'archive')
  const oldGate = Promise.withResolvers<void>(), newGate = Promise.withResolvers<void>()
  const old = first.send('job', id, () => oldGate.promise)
  const recovered = new DeliveryOutbox(path, { isAlive: () => false })
  expect(recovered.inspect('job', id)?.state).toBe('uncertain'); expect(recovered.inspect('job', id)?.error).toContain('outcome is unknown')
  recovered.reconcile('job', id, 1, 'retry')
  const current = recovered.send('job', id, () => newGate.promise)
  oldGate.resolve(); await expect(old).rejects.toThrow('claim changed')
  expect(recovered.inspect('job', id)?.state).toBe('sending')
  newGate.resolve(); await current
  expect(recovered.inspect('job', id)?.state).toBe('sent'); expect(recovered.inspect('job', id)?.attempts).toBe(2)
}, 'cron-outbox-recovery-'))

test('live or reused process IDs remain fenced on reopen', () => withTempDir(async dir => {
  const outbox = new DeliveryOutbox(join(dir, 'delivery.sqlite')), id = outbox.enqueue('job', { platform: 'test' }, 'output', 'archive')
  const gate = Promise.withResolvers<void>(), active = outbox.send('job', id, () => gate.promise)
  const reopened = new DeliveryOutbox(outbox.path, { isAlive: () => true })
  expect(reopened.inspect('job', id)?.state).toBe('sending'); expect(() => reopened.reconcile('job', id, 1, 'retry')).toThrow()
  gate.resolve(); await active
}, 'cron-outbox-live-'))
