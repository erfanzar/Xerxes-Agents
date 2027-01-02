// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { afterEach, expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { disposeAll, registerCleanup, tempDir } from './hubHarness.js'

afterEach(disposeAll)

test('a new schedule uses the owner’s time zone when the model names none', async () => {
  const root = await tempDir('xh-schedule-zone-'), profiles = new ProfileStore(join(root, 'profiles.json')), databasePath = join(root, 'local-superagent.sqlite')
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  let calls = 0
  const agent = new LocalSuperagent({
    databasePath, hostname: 'test-mac', profiles, persona: 'Test persona', timeZone: () => 'Asia/Tokyo', clock: () => Date.parse('2027-01-02T13:05:00Z'),
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    completeModel: async () => {
      calls += 1
      const create = { id: 's1', name: 'schedule_create', arguments: JSON.stringify({ workspace_id: 'local', name: 'Morning check', cron_expr: '0 9 * * *', reason: 'Check the build.' }) }
      return { ok: true, text: calls === 1 ? '' : 'Done.', tool_calls: calls === 1 ? [create] : [], usage: { input_tokens: 1, output_tokens: 1 } }
    },
    broadcast: () => undefined,
  })
  registerCleanup(() => agent.close())
  agent.open({})
  await agent.send({ text: 'Check the build every morning at 9.' })
  for (let i = 0; i < 300 && calls < 2; i += 1) await Bun.sleep(10)
  const db = new Database(databasePath, { readonly: true })
  try {
    expect(db.query('SELECT timezone, next_run_at FROM hub_superagent_schedules').all()).toEqual([{ timezone: 'Asia/Tokyo', next_run_at: Date.parse('2027-01-03T00:00:00Z') }])
  } finally { db.close() }
})

test('each turn tells the model the date, time and time zone once, and leaves the system prompt alone', async () => {
  const root = await tempDir('xh-turn-time-'), profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'k', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const requests: { system: string; messages: string[] }[] = []
  let now = Date.parse('2027-01-02T13:05:00Z'), replies = 0
  const agent = new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles, persona: 'Test persona', clock: () => now,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }], callLocalRpc: async () => ({ ok: true }),
    completeModel: async params => {
      requests.push({ system: String(params.system), messages: (params.messages as { content: unknown }[]).map(m => String(m.content)) })
      return { ok: true, text: 'Noted.', tool_calls: [], usage: { input_tokens: 1, output_tokens: 1 } }
    },
    broadcast: (_type, payload) => { if (payload.kind === 'message' && (payload.message as { role?: string }).role === 'xerxes') replies += 1 },
  })
  registerCleanup(() => agent.close())
  agent.open({})
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone
  const dayOf = (at: number) => new Intl.DateTimeFormat('sv-SE', { timeZone: zone, year: 'numeric', month: '2-digit', day: '2-digit' }).format(at)
  const days: string[] = []
  for (const text of ['What day is it?', 'And now?']) {
    const before = replies
    days.push(dayOf(now))
    await agent.send({ text })
    for (let i = 0; i < 300 && replies === before; i += 1) await Bun.sleep(10)
    now += 86_400_000
  }
  expect(requests).toHaveLength(2)
  for (const [i, request] of requests.entries()) {
    const notes = request.messages.filter(m => m.includes(`(${zone}`))
    expect(notes).toHaveLength(1)
    expect(notes[0]).toContain(days[i]!)
    // The owner's own words stay last.
    expect(request.messages.at(-1)).toContain(i === 0 ? 'What day is it?' : 'And now?')
  }
  expect(requests[1]!.system).toBe(requests[0]!.system)
})
