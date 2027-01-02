// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { SuperagentControl } from '../src/hub/supervisor/abilities/control.js'
import { makeWorld, scriptedModel } from './hubSupervisorHarness.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'

afterEach(disposeAll)
function fixture() {
  const world = makeWorld(); const events: string[] = []
  const options = { db: world.db, clock: world.clock, isOwner: (id: string) => id === world.user('owner').id,
    audit: async (event: { kind: string }) => { events.push(event.kind) } }
  return { ...world, options, control: new SuperagentControl(options), events }
}

test('only the live owner can configure durable pause/kill and bounded daily limits', async () => {
  const world = fixture(); await expect(world.control.configure('alice', { revision: 0, paused: true })).rejects.toThrow()
  await expect(world.control.configure('owner', { revision: 0, limits: { actions: -1 } })).rejects.toThrow()
  await expect(world.control.configure('owner', { revision: 0, owner_approved: true })).rejects.toThrow()
  const first = await world.control.configure('owner', { revision: 0, limits: { actions: 2, tokens: 50, usd: 1 } }); expect(first.revision).toBe(1)
  await expect(world.control.configure('owner', { revision: 0, paused: true })).rejects.toThrow()
  const reservation = await world.control.reserve('command', 'cmd-1'); expect(reservation.id).toBe('cmd-1')
  await world.control.configure('owner', { revision: 1, killed: true }); expect(world.control.signal.aborted).toBe(true)
  await expect(world.control.reserve('command', 'cmd-2')).rejects.toThrow(); const reopened = new SuperagentControl(world.options)
  expect(reopened.status().killed).toBe(true); expect(reopened.signal.aborted).toBe(true); await expect(reopened.reserve('command', 'cmd-2')).rejects.toThrow()
})

test('daily budget reservations are atomic, persistent and never replay external work', async () => {
  const world = fixture(); await world.control.configure('owner', { revision: 0, limits: { actions: 1 } })
  const outcomes = await Promise.allSettled([world.control.reserve('command', 'a'), world.control.reserve('command', 'b')])
  expect(outcomes.filter(result => result.status === 'fulfilled')).toHaveLength(1); const reopened = new SuperagentControl(world.options)
  await expect(reopened.reserve('command', 'c')).rejects.toThrow(); const winner = outcomes[0]?.status === 'fulfilled' ? 'a' : 'b'
  await expect(reopened.reserve('command', winner)).rejects.toThrow(); world.time.now += 24 * 3600_000
  expect((await reopened.reserve('command', 'next-day')).id).toBe('next-day')
})

test('model monetary/token caps refuse unknown quotes rather than counting unknown as zero', async () => {
  const world = fixture(); await world.control.configure('owner', { revision: 0, limits: { tokens: 100, usd: 1 } })
  await expect(world.control.reserve('model', 'unknown')).rejects.toThrow()
  await expect(world.control.reserve('model', 'unknown-usd', { tokens: 10 })).rejects.toThrow()
  await expect(world.control.reserve('model', 'negative', { tokens: 10, usd: -1 })).rejects.toThrow()
  await world.control.reserve('model', 'known', { tokens: 80, usd: 0.8 })
  await expect(world.control.reserve('model', 'over', { tokens: 30, usd: 0.3 })).rejects.toThrow(); world.control.settle('known', { tokens: 50, usd: 0.5 })
  await world.control.reserve('model', 'within', { tokens: 40, usd: 0.4 }); expect(world.control.usage().tokens).toBe(90)
  expect(world.control.usage().usd).toBeCloseTo(0.9)
})

test('a pause while admission audit is pending prevents admission after the await', async () => {
  const world = fixture(); let finish = (): void => {}; const blocker = new Promise<void>(resolve => { finish = resolve })
  const control = new SuperagentControl({ ...world.options, audit: async event => { if (event.kind === 'reserve') await blocker } })
  const pending = control.reserve('command', 'pending'); await world.control.configure('owner', { revision: 0, paused: true }); finish()
  await expect(pending).rejects.toThrow()
})

test('usage exceeding a promised bound pauses further work and retains actual charges', async () => {
  const world = fixture(); await world.control.configure('owner', { revision: 0, limits: { tokens: 100 } })
  await world.control.reserve('model', 'underestimated', { tokens: 10, usd: 0.01 })
  expect(() => world.control.settle('underestimated', { tokens: 20, usd: 0.02 })).toThrow(); expect(world.control.status().paused).toBe(true)
  expect(world.control.usage().tokens).toBe(20); await expect(world.control.reserve('command', 'blocked')).rejects.toThrow()
})

test('controlled model calls reserve daily budget before invoking the real port', async () => {
  const world = fixture(); const fake = scriptedModel([{ text: 'ok', toolCalls: [], usage: { inputTokens: 3, outputTokens: 2, costUsd: 0.1 } }])
  const controlled = world.control.model({ ...fake.model, quote: () => ({ tokens: 30, usd: 0.2 }) })
  await world.control.configure('owner', { revision: 0, limits: { modelCalls: 1, tokens: 100, usd: 1 } })
  const request = { system: '', messages: [], tools: [], maxTokens: 10 }; expect((await controlled.complete(request)).text).toBe('ok')
  expect(world.control.usage()).toMatchObject({ modelCalls: 1, tokens: 5, usd: 0.1 }); await expect(controlled.complete(request)).rejects.toThrow()
  expect(fake.requests).toHaveLength(1)
})

test('an estimate admits calls until the limit is reached, and real use replaces it without pausing', async () => {
  const world = fixture(); const reply = { text: 'ok', toolCalls: [], usage: { inputTokens: 35, outputTokens: 5 } }
  const fake = scriptedModel([reply, reply, reply])
  const controlled = world.control.model({ ...fake.model, quote: () => ({ tokens: 10, estimated: true }) })
  await world.control.configure('owner', { revision: 0, limits: { tokens: 50 } })
  const request = { system: '', messages: [], tools: [], maxTokens: 10 }
  await controlled.complete(request); expect(world.control.usage().tokens).toBe(40)
  // The call that reaches the limit may go over it. The next one is refused.
  await controlled.complete(request); expect(world.control.usage().tokens).toBe(80)
  await expect(controlled.complete(request)).rejects.toThrow('the daily token limit of 50 is used up')
  expect(fake.requests).toHaveLength(2); expect(world.control.status().paused).toBe(false)
  // Work that uses no tokens is not held back by a used-up token limit.
  expect((await world.control.reserve('command', 'free')).id).toBe('free')
})

test('a call that does not report its use leaves today unknown instead of keeping the guess', async () => {
  const world = fixture()
  await world.control.reserve('model', 'm1', { tokens: 10, usd: 0.1 }, true)
  // Until the call ends, the guess stands in for it.
  expect(world.control.usage()).toMatchObject({ tokens: 10, usd: 0.1 })
  world.control.settle('m1', {}, true)
  expect(world.control.usage()).toMatchObject({ tokens: null, usd: null })
})

test('a limit warns once a day when it is nearly used up, also across restarts, and again when it changes', async () => {
  const world = fixture(), warned: string[] = []
  const options = { ...world.options, onNearLimit: (w: { name: string; used: number; cap: number }) => { warned.push(`${w.name} ${w.used}/${w.cap}`) } }
  const control = new SuperagentControl(options)
  await control.configure('owner', { revision: 0, limits: { actions: 5, tokens: 100, wakes: 0 } })
  for (const id of ['a', 'b', 'c']) await control.reserve('command', id)
  expect(warned).toEqual([])
  await control.reserve('command', 'd'); expect(warned).toEqual(['action 4/5'])
  // A guess is not use. Only what the call really used counts.
  await control.reserve('model', 'm1', { tokens: 95 }, true); expect(warned).toHaveLength(1)
  control.settle('m1', { tokens: 50 }, true); expect(warned).toHaveLength(1)
  await control.reserve('model', 'm2', { tokens: 10 }, true); control.settle('m2', { tokens: 35 }, true)
  expect(warned).toEqual(['action 4/5', 'token 85/100'])
  const reopened = new SuperagentControl(options)
  await reopened.reserve('command', 'e'); expect(warned).toHaveLength(2)
  await reopened.configure('owner', { revision: 1, limits: { actions: 6 } })
  await reopened.reserve('command', 'f'); expect(warned.at(-1)).toBe('action 6/6')
  world.time.now += 24 * 3600_000
  for (let i = 0; i < 5; i += 1) await reopened.reserve('command', `next-${i}`)
  expect(warned).toHaveLength(4)
})

test('a warning that cannot be shown never stops the work it is about', async () => {
  const world = fixture(), control = new SuperagentControl({ ...world.options, onNearLimit: () => { throw new Error('no chat') } })
  await control.configure('owner', { revision: 0, limits: { actions: 1 } })
  expect((await control.reserve('command', 'a')).id).toBe('a')
})

test('a monetary cap without a trustworthy model quote makes zero provider calls', async () => {
  const world = fixture(); const fake = scriptedModel([{ text: '', toolCalls: [] }])
  await world.control.configure('owner', { revision: 0, limits: { usd: 1 } })
  await expect(world.control.model(fake.model).complete({ system: '', messages: [], tools: [], maxTokens: 10 })).rejects.toThrow()
  expect(fake.requests).toHaveLength(0)
})

test('a dollar limit does not hold back a confirmed action that costs nothing', async () => {
  const root = await realpath(await tempDir('xh-free-action-')), file = join(root, 'old.txt'), profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  await writeFile(file, 'x')
  let asked = false
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles, taskPollMs: 60_000, persona: 'Test persona', priceCall: () => 0,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }), broadcast: () => undefined,
    completeModel: async () => {
      const first = !asked; asked = true
      return { ok: true, text: first ? '' : 'Review the card.', usage: { input_tokens: 1, output_tokens: 1 },
        tool_calls: first ? [{ id: 't1', name: 'propose_risky_action', arguments: JSON.stringify({ workspace_id: 'local', operation: 'delete', target: 'old.txt', details: 'Delete it' }) }] : [] }
    },
  })
  registerCleanup(() => agent.close())
  const { control } = await agent.safety({}) as unknown as { control: { revision: number } }
  await agent.safety({ revision: control.revision, limits: { usd: 1 } })
  await agent.send({ text: 'Delete old.txt' })
  const card = () => (agent.open({}) as unknown as { confirmations: { id: string; state: string; message?: string }[] }).confirmations[0]
  for (let i = 0; i < 200 && card() === undefined; i += 1) await Bun.sleep(10)
  await agent.respond({ confirmation_id: card()!.id, decision: 'confirm' })
  for (let i = 0; i < 100 && await Bun.file(file).exists(); i += 1) await Bun.sleep(10)
  expect(await Bun.file(file).exists(), card()?.message ?? '').toBe(false)
})

test('kill and shutdown fence a late model response even when the model ignores abort', async () => {
  for (const shutdown of [false, true]) {
    const world = fixture(); let finish = (): void => {}; let started = (): void => {}; const blocking = new Promise<void>(resolve => { finish = resolve })
    const ready = new Promise<void>(resolve => { started = resolve })
    const controlled = world.control.model({ id: 'late', reportsCost: false, async complete() { started(); await blocking; return { text: 'too late', toolCalls: [] } } })
    const pending = controlled.complete({ system: '', messages: [], tools: [], maxTokens: 10 }); await ready
    if (shutdown) { world.control.dispose(); world.db.close() } else await world.control.configure('owner', { revision: 0, killed: true })
    finish()
    await expect(pending).rejects.toThrow(/killed|disposed/i)
  }
})
