// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ConnectionLeases } from '../src/daemon/connectionLease.js'
import { LOCAL_PROVIDER_BINDING, RemoteProviderBindings, type RemoteProviderRequest } from '../src/daemon/remoteProviderBindings.js'

const selection = { source: 'local workstation', profile: 'chosen', model: 'gpt-4o' }
const completion = { model: 'gpt-4o', messages: [{ role: 'user' as const, content: 'Private model context' }] }
const session = () => ({ id: 'session-a', cwd: '/workspace/a', metadata: {} as Record<string, unknown> })

test('bundle routes stay owner scoped, bounded and unavailable after disconnect or restart', async () => {
  const bindings = new RemoteProviderBindings(), owner = {}, s = session(), frames: RemoteProviderRequest[] = []
  try {
    const marker = bindings.bind(owner, s, { ...selection, alternatives: [{ ...selection, profile: 'second', model: 'gpt-4.1' }] }, f => { frames.push(f); return true })
    const pending = bindings.sourceClient(s, 'gpt-4.1', 'second')!.llm.stream({ ...completion, model: 'gpt-4.1' })[Symbol.asyncIterator]().next().catch(e => e)
    expect(frames[0]?.binding).toBe(marker.alternatives![0]!.binding)
    expect(() => bindings.reply({}, frames[0]!.binding, frames[0]!.request_id, { done: true })).toThrow('unavailable')
    expect(() => bindings.useRemote(s)).toThrow('concurrency')
    bindings.disconnect(owner); expect(await pending).toHaveProperty('code', 'grant_unavailable')
    expect(() => bindings.client(s, 'gpt-4.1', 'second')).toThrow('unavailable')
    const restarted = new RemoteProviderBindings()
    try { expect(() => restarted.client(structuredClone(s), 'gpt-4.1', 'second')).toThrow('unavailable') } finally { restarted.close() }
    expect(() => bindings.bind(owner, s, { ...selection, alternatives: [selection] }, () => true)).toThrow('unsupported')
    expect(() => bindings.bind(owner, s, { ...selection, alternatives: Array.from({ length: 32 }, (_, i) => ({ ...selection, profile: String(i) })) }, () => true)).toThrow('unsupported')
  } finally { bindings.close() }
})

test('binding cannot be hijacked, moved to another workspace or changed to another model', async () => {
  const bindings = new RemoteProviderBindings(), owner = {}, other = {}, s = session(), frames: RemoteProviderRequest[] = []
  try {
    expect(bindings.client(s, selection.model)).toBeUndefined()
    bindings.bind(owner, s, selection, f => { frames.push(f); return true })
    expect(() => bindings.bind(other, s, selection, () => true)).toThrow('unavailable')
    expect(() => bindings.client({ ...s, cwd: '/workspace/b' }, selection.model)).toThrow('unavailable')
    expect(() => bindings.client(s, 'different-model')).toThrow('not covered')
    const stream = bindings.client(s, selection.model)!.stream(completion)[Symbol.asyncIterator](), pending = stream.next(), frame = frames[0]!
    expect(() => bindings.reply(other, frame.binding, frame.request_id, { done: true })).toThrow('unavailable')
    bindings.reply(owner, frame.binding, frame.request_id, { done: true, deltas: [{ content: 'approved' }] })
    expect(await pending).toMatchObject({ value: { content: 'approved' } })
    expect(await stream.next()).toMatchObject({ done: true })
    expect(() => bindings.reply(owner, frame.binding, frame.request_id, { done: true })).toThrow('unavailable')
    bindings.disconnect(owner)
    expect(() => bindings.client(s, selection.model)).toThrow('unavailable')
    expect(s.metadata).toHaveProperty(LOCAL_PROVIDER_BINDING)
  } finally { bindings.close() }
})

test('cancel and timeout settle pending pulls and late replies cannot revive them', async () => {
  const bindings = new RemoteProviderBindings(20), owner = {}, s = session(), frames: RemoteProviderRequest[] = []
  try {
    bindings.bind(owner, s, selection, f => { frames.push(f); return true })
    const abort = new AbortController(), next = bindings.client(s, selection.model)!.stream(completion, abort.signal)[Symbol.asyncIterator]().next().catch(e => e)
    abort.abort(); expect(await next).toHaveProperty('code', 'cancelled')
    expect(() => bindings.reply(owner, frames[0]!.binding, frames[0]!.request_id, { done: true })).toThrow('unavailable')
    const timed = bindings.client(s, selection.model)!.stream(completion)[Symbol.asyncIterator]().next().catch(e => e)
    await Bun.sleep(35); expect(await timed).toHaveProperty('code', 'grant_unavailable')
  } finally { bindings.close() }
})

test('private model context is never put in a reconnect journal', () => {
  const frames: object[] = [], transport = { activeSessionKey: 'session', send: (f: object) => frames.push(f) }, leases = new ConnectionLeases(() => {}, 1000)
  try {
    const token = leases.enable(transport), owner = leases.owner(transport)
    expect(leases.sendPrivate(owner, { private: 'before' })).toBe(true); expect(frames).toEqual([{ private: 'before' }])
    leases.disconnect(transport); expect(leases.sendPrivate(owner, { private: 'offline context' })).toBe(false)
    leases.resume({ activeSessionKey: 'session', send: (f: object) => frames.push(f) }, token)
    expect(leases.sendPrivate(owner, { private: 'restoration context' })).toBe(false); expect(leases.takeReplay(owner)).toEqual([])
    expect(leases.sendPrivate(owner, { private: 'after' })).toBe(true); expect(frames).toEqual([{ private: 'before' }, { private: 'after' }])
  } finally { leases.close() }
})

test('paused relay consumers remain bounded and release cancels every tracked stream', async () => {
  const bindings = new RemoteProviderBindings(), owner = {}, s = session(), frames: RemoteProviderRequest[] = []
  try {
    bindings.bind(owner, s, selection, f => { frames.push(f); return true })
    for (let i = 0; i < 16; i++) {
      const next = bindings.client(s, selection.model)!.stream(completion)[Symbol.asyncIterator]().next(), f = frames.at(-1)!
      bindings.reply(owner, f.binding, f.request_id, { done: false, deltas: [{ content: 'partial' }] })
      expect(await next).toMatchObject({ value: { content: 'partial' } })
    }
    const count = frames.filter(f => f.frame.op === 'next').length
    await expect(bindings.client(s, selection.model)!.stream(completion)[Symbol.asyncIterator]().next()).rejects.toHaveProperty('code', 'concurrency_limit')
    expect(frames.filter(f => f.frame.op === 'next')).toHaveLength(count)
    bindings.disconnect(owner)
    const cancelled = new Set(frames.filter(f => f.frame.op === 'cancel').map(f => f.frame.id))
    for (const f of frames.filter(x => x.frame.op === 'next')) expect(cancelled.has(f.frame.id)).toBe(true)
  } finally { bindings.close() }
})

test('explicit remote override refuses pending and paused streams, then removes authority and requirement', async () => {
  const bindings = new RemoteProviderBindings(), owner = {}, s = session(), frames: RemoteProviderRequest[] = []
  try {
    bindings.bind(owner, s, selection, f => { frames.push(f); return true })
    const client = bindings.client(s, selection.model)!, stream = client.stream(completion)[Symbol.asyncIterator](), pending = stream.next()
    expect(() => bindings.useRemote(s)).toThrow('concurrency')
    bindings.reply(owner, frames.at(-1)!.binding, frames.at(-1)!.request_id, { done: false, deltas: [{ content: 'partial' }] })
    await pending; expect(() => bindings.useRemote(s)).toThrow('concurrency')
    const finished = stream.next()
    bindings.reply(owner, frames.at(-1)!.binding, frames.at(-1)!.request_id, { done: true })
    await finished; bindings.useRemote(s)
    expect(Object.hasOwn(s.metadata, LOCAL_PROVIDER_BINDING)).toBe(false)
    expect(bindings.client(s, selection.model)).toBeUndefined()
    await expect(client.stream(completion)[Symbol.asyncIterator]().next()).rejects.toHaveProperty('code', 'grant_unavailable')
  } finally { bindings.close() }
})
