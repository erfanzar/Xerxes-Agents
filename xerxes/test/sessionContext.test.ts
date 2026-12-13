// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { AsyncSessionContext, getActiveSession, runWithActiveSession, withActiveSession } from '../src/runtime/sessionContext.js'

test('active sessions propagate through asynchronous work and nested scopes restore their parent', async () => {
  const outer = { id: 'outer' }, inner = { id: 'inner' }
  await runWithActiveSession(outer, async () => {
    await Promise.resolve()
    expect(getActiveSession<typeof outer>()).toBe(outer)
    await runWithActiveSession(inner, async () => {
      await Promise.resolve()
      expect(getActiveSession<typeof inner>()).toBe(inner)
    })
    expect(getActiveSession<typeof outer>()).toBe(outer)
  })
  expect(getActiveSession()).toBeUndefined()
})

test('async iterator scopes remain isolated across interleaved live turns', async () => {
  const observed: string[] = []
  async function* source(expected: string): AsyncGenerator<string> {
    observed.push(getActiveSession<{ id: string }>()?.id ?? 'missing')
    await Promise.resolve()
    observed.push(getActiveSession<{ id: string }>()?.id ?? 'missing')
    yield expected
    await Promise.resolve()
    observed.push(getActiveSession<{ id: string }>()?.id ?? 'missing')
    yield expected + '-done'
  }
  const consume = async (session: { id: string }) => {
    const values: string[] = []
    for await (const v of withActiveSession(session, source(session.id))) values.push(v)
    return values
  }
  await expect(Promise.all([consume({ id: 'first' }), consume({ id: 'second' })])).resolves.toEqual([['first', 'first-done'], ['second', 'second-done']])
  expect(observed).toEqual(expect.arrayContaining(['first', 'second']))
  expect(observed.filter(v => v === 'missing')).toEqual([])
})

test('caller-owned session contexts do not share the default carrier', () => {
  const context = new AsyncSessionContext<{ id: string }>()
  context.run({ id: 'private' }, () => {
    expect(context.current()).toEqual({ id: 'private' })
    expect(getActiveSession()).toBeUndefined()
  })
})
