// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'

afterEach(disposeAll)

const until = async (done: () => boolean): Promise<void> => {
  for (let i = 0; i < 300 && !done(); i += 1) await Bun.sleep(10)
  expect(done()).toBe(true)
}

/** Superagent with Auto on and one task of the owner's. `next` is the tool the model calls once, on its next reply. */
async function superagent() {
  const root = await tempDir('xh-needs-'), profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const sessions: Record<string, unknown>[] = [{ id: 'mine', key: 'mine', title: 'Mine', status: 'idle', model: 'anthropic/claude-sonnet-4' }]
  const events: Record<string, unknown>[] = [], model: { next?: { name: string; arguments: Record<string, unknown> } } = {}
  const later = { ms: 0 }
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles, taskPollMs: 60_000, persona: 'Test persona', clock: () => Date.now() + later.ms,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions }], callLocalRpc: async () => ({ ok: true }),
    completeModel: async () => {
      const { next } = model, usage = { input_tokens: 1, output_tokens: 1 }
      delete model.next
      return { ok: true, text: next ? '' : 'Checked it.', tool_calls: next ? [{ id: 't1', name: next.name, arguments: JSON.stringify(next.arguments) }] : [], usage }
    },
    broadcast: (_type, payload) => { events.push(payload) },
  })
  registerCleanup(() => agent.close())
  agent.open({})
  await agent.control({ autopilot: { enabled: true, mode: 'auto' } })
  /** Ids of what the main chat showed live. */
  const live = (kind: 'message' | 'confirmation') => [...new Set(events.filter(e => e.kind === kind && e.dot_id === undefined).map(e => (e[kind] as { id: string }).id))]
  const said = (text: string) => events.some(e => e.kind === 'message' && (e.message as { text?: string }).text === text)
  const finishGoal = () => {
    for (const goal_phase of ['active', 'complete']) agent.notifyWorkspaceEvent({ workspace_id: 'local', session_id: 'mine', type: 'status_update', payload: { goal: 'Mine', goal_phase } })
  }
  const reopened = (kind: 'messages' | 'confirmations') => ((agent.open({}) as Record<string, unknown>)[kind] as { id: string }[]).map(m => m.id)
  /** What needs the owner, after an optional change to one item. */
  const needs = async (change: Record<string, unknown> = {}) => (await agent.needs(change) as unknown as { needs: Need[] }).needs
  const raiseCard = async () => {
    model.next = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: ['hi'] } }
    finishGoal()
    await until(() => said('Checked it.'))
    return live('confirmation')[0]!
  }
  return { agent, sessions, events, model, later, live, said, finishGoal, reopened, needs, raiseCard }
}
interface Need { readonly id: string; readonly kind: string; readonly title: string; readonly since: string; readonly card_id?: string; readonly task_id?: string }
interface Card { readonly id: string; readonly state: string; readonly auto?: boolean }
const cardOf = (agent: LocalSuperagent, id: string | undefined) => (agent.open({}) as unknown as { confirmations: Card[] }).confirmations.find(c => c.id === id)

test('every background message the chat showed is still there after reopening it', async () => {
  const t = await superagent()
  t.finishGoal()
  await until(() => t.said('Checked it.'))
  const shown = t.live('message')
  // Autopilot replies in a thread of its own, which the main chat also shows.
  expect(shown.length).toBeGreaterThan(0)
  const kept = t.reopened('messages')
  expect(shown.filter(id => !kept.includes(id))).toEqual([])
})

test('an approval card raised by background work is still there after reopening the chat', async () => {
  const t = await superagent()
  t.model.next = { name: 'workspace_run', arguments: { workspace_id: 'local', command: 'echo', args: ['hi'] } }
  t.finishGoal()
  await until(() => t.said('Checked it.'))
  const shown = t.live('confirmation')
  expect(shown).toHaveLength(1)
  expect(t.reopened('confirmations')).toEqual(shown)
})

test('an expired card stays on the list, and asking again makes a new card', async () => {
  const t = await superagent(), card = await t.raiseCard()
  expect(await t.needs()).toMatchObject([{ kind: 'card', card_id: card }])
  t.later.ms = 2 * 60 * 60_000
  const [expired, ...rest] = await t.needs()
  expect(rest).toEqual([])
  expect(expired).toMatchObject({ kind: 'expired', card_id: card })
  const again = await t.needs({ id: expired!.id, action: 'ask_again' })
  expect(again).toMatchObject([{ kind: 'card' }])
  expect(again[0]!.card_id).not.toBe(card)
  expect(cardOf(t.agent, again[0]!.card_id)).toMatchObject({ state: 'pending' })
})

test('a change says whether it was applied, so a device never claims one that did nothing', async () => {
  const t = await superagent()
  await t.raiseCard()
  const [card] = await t.needs(), snooze = { id: card!.id, action: 'snooze', minutes: 60 }
  expect(await t.agent.needs(snooze)).toMatchObject({ ok: true, applied: true })
  expect(await t.agent.needs(snooze)).toMatchObject({ ok: true, applied: false })
  expect(await t.agent.needs({})).not.toHaveProperty('applied')
})

test('asking again from two devices at once makes one new card', async () => {
  const t = await superagent()
  await t.raiseCard()
  t.later.ms = 2 * 60 * 60_000
  const [expired] = await t.needs(), change = { id: expired!.id, action: 'ask_again' }
  await Promise.allSettled([t.agent.needs(change), t.agent.needs(change)])
  expect((await t.needs()).filter(n => n.kind === 'card')).toHaveLength(1)
})

test('asking again waits for the owner even where Auto would have run the same request', async () => {
  const t = await superagent()
  await t.agent.control({ autopilot: { enabled: false } })
  t.model.next = { name: 'task_start', arguments: { workspace_id: 'local', text: 'Tidy the docs' } }
  // A typed request would just run. A spoken one leaves a card while Auto is off.
  await t.agent.send({ text: 'Start a task to tidy the docs', source: 'voice', message_id: 'spoken-1' })
  await until(() => t.live('confirmation').length > 0)
  t.later.ms = 2 * 60 * 60_000
  const [expired] = await t.needs()
  expect(expired).toMatchObject({ kind: 'expired' })
  await t.agent.control({ autopilot: { enabled: true, mode: 'auto' } })
  const again = await t.needs({ id: expired!.id, action: 'ask_again' })
  expect(again).toMatchObject([{ kind: 'card' }])
  const card = cardOf(t.agent, again[0]!.card_id)
  expect(card).toMatchObject({ state: 'pending' })
  expect(card?.auto).toBeUndefined()
})

test('a snoozed item comes back when its time is up', async () => {
  const t = await superagent(), card = await t.raiseCard(), [item] = await t.needs()
  expect(await t.needs({ id: item!.id, action: 'snooze', minutes: 5 })).toEqual([])
  t.later.ms = 4 * 60_000
  expect(await t.needs()).toEqual([])
  // Screens that find the card in another way can tell that it was put off.
  expect(await t.agent.needs({})).toMatchObject({ needs: [], hidden: [{ id: item!.id, card_id: card }] })
  t.later.ms = 6 * 60_000
  expect(await t.needs()).toMatchObject([{ id: item!.id, card_id: card }])
})

test('a card that expires while snoozed stays hidden until the snooze ends', async () => {
  const t = await superagent(), card = await t.raiseCard(), [item] = await t.needs()
  await t.needs({ id: item!.id, action: 'snooze', minutes: 60 })
  t.later.ms = 30 * 60_000
  expect(await t.needs()).toEqual([])
  expect(cardOf(t.agent, card)).toMatchObject({ state: 'expired' })
  t.later.ms = 61 * 60_000
  expect(await t.needs()).toMatchObject([{ kind: 'expired', card_id: card }])
})

test('screens are told when a snooze ends, even if nothing else happens', async () => {
  const t = await superagent()
  await t.raiseCard()
  const [item] = await t.needs(), told = () => t.events.filter(e => e.kind === 'needs').length
  await t.needs({ id: item!.id, action: 'snooze', minutes: 5 })
  await Bun.sleep(600)
  const before = told()
  t.later.ms = 5 * 60_000 - 1000
  expect(await t.needs()).toEqual([])
  await until(() => told() > before)
  expect(await t.needs()).toMatchObject([{ id: item!.id }])
})

test('a dismissed task that is retried and fails again is listed again, although its turn count is the same', async () => {
  const t = await superagent()
  Object.assign(t.sessions[0]!, { status: 'failed', turn_count: 3, last_turn_id: 'turn-a' })
  const [first] = await t.needs()
  expect(await t.needs({ id: first!.id, action: 'dismiss' })).toEqual([])
  Object.assign(t.sessions[0]!, { last_turn_id: 'turn-b' })
  expect(await t.needs()).toMatchObject([{ kind: 'failed', task_id: 'mine' }])
})

test('a runtime that is closing never answers that nothing needs the owner', async () => {
  const t = await superagent()
  await t.raiseCard()
  const answer = t.agent.needs({}).then(() => 'answered', () => 'refused')
  t.agent.close()
  expect(await answer).toBe('refused')
})

test('screens are told when an old item drops off the list', async () => {
  const t = await superagent()
  const card = await t.raiseCard(), { expiresAt } = t.agent['supervisor'].actions.get(card)!
  const told = () => t.events.filter(e => e.kind === 'needs').length
  // Two seconds before it has been expired for three days.
  t.later.ms = expiresAt + 3 * 86_400_000 - 2000 - Date.now()
  expect(await t.needs()).toMatchObject([{ kind: 'expired' }])
  await Bun.sleep(700)
  const before = told()
  await until(() => told() > before)
  expect(await t.needs()).toEqual([])
})

test('dismissing a failed task hides that failure, not the next one', async () => {
  const t = await superagent()
  Object.assign(t.sessions[0]!, { status: 'failed', turn_count: 3 })
  const [failed] = await t.needs()
  expect(failed).toMatchObject({ kind: 'failed', title: 'Mine', task_id: 'mine' })
  expect(await t.needs({ id: failed!.id, action: 'dismiss' })).toEqual([])
  // The phone also finds failed tasks by itself, so it has to know that this one was dismissed.
  expect(await t.agent.needs({})).toMatchObject({ hidden: [{ id: failed!.id, task_id: 'mine' }] })
  Object.assign(t.sessions[0]!, { turn_count: 4 })
  expect(await t.needs()).toMatchObject([{ kind: 'failed', task_id: 'mine' }])
})
