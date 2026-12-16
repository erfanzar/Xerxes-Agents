// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createLocalSuperagentSession, parseSuperagentTodos, type LocalDaemonBridge } from '../src/desktop/renderer/localSuperagentClient.js'
import { SuperagentTodos } from '../src/desktop/renderer/SuperagentTodos.js'

const plain = (html: string): string => html.replaceAll('<!-- -->', '')
const ITEMS = [{ id: 'todo-1', content: 'Check CI', status: 'completed' }, { id: 'todo-2', content: 'Draft release notes', status: 'in_progress' }, { id: 'todo-3', content: 'Tag the release', status: 'pending' }]

function fakeBridge(openTodos: Record<string, unknown> | undefined, dotTodos?: Record<string, unknown>) {
  const listeners = new Set<(event: { type: string; payload: Record<string, unknown> }) => void>()
  const bridge: LocalDaemonBridge = {
    async call(method, params) {
      if (method === 'superagent.open') {
        const dot = params?.dot_id === 'dot-1'
        return {
          ok: true, hostname: 'mac', config: { profile: 'p', model: 'm', effort: 'high' }, messages: [], confirmations: [], working: false, steps: [], workspaces: [],
          dots: [{ id: 'dot-1', name: 'release-bot', status: 'active', created_at: '2026-12-16T00:00:00.000Z' }], inbox_unread: 0,
          active_dot: dot ? { id: 'dot-1', name: 'release-bot', status: 'active', created_at: '2026-12-16T00:00:00.000Z' } : null,
          ...(dot ? (dotTodos ? { todos: dotTodos } : {}) : openTodos ? { todos: openTodos } : {}),
        }
      }
      return { ok: true }
    },
    onEvent: h => { listeners.add(h); return () => { listeners.delete(h) } },
  }
  return { bridge, emit: (payload: Record<string, unknown>) => { for (const l of listeners) l({ type: 'superagent_event', payload }) } }
}

test('the wire parser accepts only structured to-do lists, never assistant text', () => {
  expect(parseSuperagentTodos({ revision: 2, items: ITEMS })).toEqual({ revision: 2, items: ITEMS as never })
  expect(parseSuperagentTodos('1. [x] Check CI\n2. [~] Draft')).toBeUndefined()
  expect(parseSuperagentTodos({ revision: -1, items: [] })).toBeUndefined()
  expect(parseSuperagentTodos({ revision: 1, items: [{ content: 'a', status: 'done' }] })).toBeUndefined()
  expect(parseSuperagentTodos({ items: [] })).toBeUndefined()
})

test('open restores the list, live events update it in order, stale events are ignored, and threads stay separate', async () => {
  const { bridge, emit } = fakeBridge({ revision: 1, items: [{ id: 'todo-1', content: 'Check CI', status: 'in_progress' }] })
  const s = createLocalSuperagentSession(bridge)
  try {
    expect(s.getSnapshot().todos).toEqual({ revision: 0, items: [] })
    await s.open()
    expect(s.getSnapshot().todos.revision).toBe(1)
    let renders = 0; const unsub = s.subscribe(() => { renders++ })
    emit({ kind: 'todos', todos: { revision: 3, items: ITEMS } })
    expect(s.getSnapshot().todos.items.map(i => i.status)).toEqual(['completed', 'in_progress', 'pending'])
    expect(renders).toBe(1)
    // A late, older event never rolls the list back.
    emit({ kind: 'todos', todos: { revision: 2, items: [] } })
    expect(s.getSnapshot().todos.revision).toBe(3)
    // Another conversation's list is not shown here; malformed payloads are dropped.
    emit({ kind: 'todos', dot_id: 'dot-1', todos: { revision: 9, items: [{ id: 'x', content: 'Satrap work', status: 'pending' }] } })
    emit({ kind: 'todos', todos: { revision: 10, items: 'parse me' } })
    expect(s.getSnapshot().todos.revision).toBe(3)
    unsub()
    await s.selectDot('dot-1')
    expect(s.getSnapshot().todos).toEqual({ revision: 0, items: [] })
    emit({ kind: 'todos', dot_id: 'dot-1', todos: { revision: 1, items: [{ id: 'x', content: 'Satrap work', status: 'pending' }] } })
    expect(s.getSnapshot().todos.items[0]?.content).toBe('Satrap work')
  } finally { s.dispose() }
})

test('the checklist renders open with progress while active, compact when completed, and nothing when empty', () => {
  const active = plain(renderToStaticMarkup(createElement(SuperagentTodos, { list: { revision: 3, items: ITEMS as never }, working: true })))
  expect(active).toContain('aria-label="To-dos"')
  expect(active).toContain('2 left · 1/3')
  expect(active).toContain('Doing')
  expect(active).toContain('<ol class="composer-task-summary__steps"')
  for (const state of ['completed', 'in_progress', 'pending']) expect(active).toContain(`data-state="${state}"`)
  expect(active).toContain('aria-expanded="true"')

  const doneItems = ITEMS.map(i => ({ ...i, status: 'completed' }))
  const done = plain(renderToStaticMarkup(createElement(SuperagentTodos, { list: { revision: 4, items: doneItems as never }, working: false })))
  expect(done).toContain('All to-dos completed')
  expect(done).toContain('3/3')
  expect(done).toContain('data-complete="true"')
  expect(done).not.toContain('composer-task-summary__steps')
  expect(done).toContain('aria-expanded="false"')

  expect(renderToStaticMarkup(createElement(SuperagentTodos, { list: { revision: 5, items: [] }, working: false }))).toBe('')
})
