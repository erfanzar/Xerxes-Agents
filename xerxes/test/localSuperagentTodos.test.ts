// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, realpath, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { ProfileStore } from '../src/bridge/profiles.js'
import { LocalSuperagent } from '../src/daemon/localSuperagent.js'
import { waitUntil } from './support/tempWorkspace.js'

type Call = { id: string; name: string; arguments: string }
const reply = (text: string, tool_calls: Call[] = []) => ({ ok: true, text, tool_calls, usage: { input_tokens: 1, output_tokens: 1 } })

test('todo_write drives a live todos event, survives restart, stays per-thread, and grants no authority', async () => {
  const root = await realpath(await mkdtemp(join(tmpdir(), 'xerxes-local-sa-todos-')))
  const profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'openrouter', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
  const events: Array<Record<string, unknown>> = [], toolOutputs: string[] = [], systemSeen: string[] = []
  let script: Array<ReturnType<typeof reply>> = [], localRpc = 0
  const make = () => new LocalSuperagent({
    databasePath: join(root, 'local-superagent.sqlite'), hostname: 'test-mac', profiles,
    listWorkspaces: () => [{ id: 'local', label: 'repo', projectDir: root, sessions: [] }],
    callLocalRpc: async () => { localRpc++; return { ok: true } },
    completeModel: async params => {
      for (const m of Array.isArray(params.messages) ? params.messages : []) {
        const row = m as { role?: string; content?: unknown }
        if (row.role === 'tool') toolOutputs.push(String(row.content ?? ''))
        if (row.role === 'user' && typeof row.content === 'string' && row.content.includes('UNTRUSTED TO-DO DATA')) systemSeen.push(row.content)
      }
      return script.shift() ?? reply('Done.')
    },
    broadcast: (_type, payload) => { events.push(payload) }, persona: 'Todo test',
  })
  let agent = make()
  try {
    agent.open({})
    script = [
      // An omitted revision is refused before anything is stored or emitted.
      reply('', [{ id: 't0', name: 'todo_write', arguments: JSON.stringify({ items: [{ content: 'No revision' }] }) }]),
      reply('', [{ id: 't1', name: 'todo_write', arguments: JSON.stringify({ items: [{ content: 'Check CI', status: 'in_progress' }, { content: 'Draft release notes' }], expected_revision: 0 }) }]),
      reply('', [{ id: 't2', name: 'todo_write', arguments: JSON.stringify({ items: [{ id: 'todo-1', content: 'Check CI', status: 'completed' }, { id: 'todo-2', content: 'Draft release notes', status: 'in_progress' }], expected_revision: 1 }) }]),
      // A stale writer is refused and must not emit or overwrite.
      reply('', [{ id: 't3', name: 'todo_write', arguments: JSON.stringify({ items: [{ content: 'clobber' }], expected_revision: 0 }) }]),
      reply('Tracking it.'),
    ]
    await agent.send({ text: 'Track: check CI, then draft release notes.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Tracking it.'))
    const todoEvents = events.filter(e => e.kind === 'todos')
    expect(todoEvents.map(e => (e.todos as { revision: number }).revision)).toEqual([1, 2])
    expect(todoEvents.every(e => e.dot_id === undefined)).toBe(true)
    expect(todoEvents.at(-1)!.todos).toEqual({ revision: 2, items: [{ id: 'todo-1', content: 'Check CI', status: 'completed' }, { id: 'todo-2', content: 'Draft release notes', status: 'in_progress' }] })
    expect(toolOutputs.some(o => o.includes('expected_revision'))).toBe(true)
    expect(toolOutputs.some(o => o.includes('at revision 2; nothing was changed'))).toBe(true)
    // The list is injected at turn start, so the first turn (empty list) carries none.
    expect(systemSeen).toHaveLength(0)
    script = [reply('Still on release notes.')]
    await agent.send({ text: 'Where are we?' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Still on release notes.'))
    // The next turn sees the current list as fenced, escaped data, not as instructions.
    expect(systemSeen.some(s => s.includes('revision 2') && s.includes('Draft release notes'))).toBe(true)
    // Data only: no workspace RPC and no confirmation card came from the list.
    expect(localRpc).toBe(0); expect(events.some(e => e.kind === 'confirmation')).toBe(false)
    expect((agent.open({}) as { todos: unknown }).todos).toEqual(todoEvents.at(-1)!.todos)

    agent.close(); agent = make()
    const reopened = agent.open({}) as { todos: { revision: number; items: unknown[] } }
    expect(reopened.todos.revision).toBe(2); expect(reopened.todos.items).toHaveLength(2)

    // After reopen: clear, then a revision-0 writer is stale; reading finds revision 3 and that write wins.
    const before = events.filter(e => e.kind === 'todos').length
    script = [
      reply('', [{ id: 'c1', name: 'todo_write', arguments: JSON.stringify({ items: [], expected_revision: 2 }) }]),
      reply('', [{ id: 'c2', name: 'todo_write', arguments: JSON.stringify({ items: [{ content: 'Restart plan' }], expected_revision: 0 }) }]),
      reply('', [{ id: 'c3', name: 'todo_read', arguments: '{}' }]),
      reply('', [{ id: 'c4', name: 'todo_write', arguments: JSON.stringify({ items: [{ content: 'Restart plan', status: 'in_progress' }], expected_revision: 3 }) }]),
      reply('Restarted the list.'),
    ]
    await agent.send({ text: 'Start a new list.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Restarted the list.'))
    expect(events.filter(e => e.kind === 'todos').slice(before).map(e => (e.todos as { revision: number }).revision)).toEqual([3, 4])
    expect(toolOutputs.some(o => o.includes('at revision 3; nothing was changed'))).toBe(true)
    expect(toolOutputs.some(o => o.includes('"revision":3') && o.includes('"items":[]'))).toBe(true)
    expect((agent.open({}) as { todos: unknown }).todos).toEqual({ revision: 4, items: [{ id: 'todo-1', content: 'Restart plan', status: 'in_progress' }] })

    // Satrap threads keep their own list, and opening one never shows the main list.
    script = [reply('', [{ id: 'd1', name: 'dot_spawn', arguments: JSON.stringify({ name: 'release-bot', charter: 'Watch releases' }) }]), reply('Satrap ready.')]
    await agent.send({ text: 'Create a release Satrap.' })
    await waitUntil(() => events.some(e => e.kind === 'message' && (e.message as { text?: string })?.text === 'Satrap ready.'))
    const dots = (agent.open({}) as { dots: Array<{ id: string }> }).dots
    expect(dots).toHaveLength(1)
    expect((agent.open({ dot_id: dots[0]!.id }) as { todos: { items: unknown[] } }).todos.items).toEqual([])
    expect((agent.open({}) as { todos: { revision: number } }).todos.revision).toBe(4)
  } finally { agent.close(); await rm(root, { recursive: true, force: true }) }
})
