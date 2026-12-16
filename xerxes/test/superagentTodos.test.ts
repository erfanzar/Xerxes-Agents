// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test } from 'bun:test'
import { SupervisorTodos, TodoStaleError, TODO_MAX_ITEMS, TODO_REVISION_REQUIRED, normalizeTodoItems } from '../src/hub/supervisor/abilities/todos.js'

test('to-do lists are isolated per owner and thread, persist across reopen, and refuse stale revisions', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-todos-')), path = join(dir, 'db.sqlite')
  try {
    let now = 1000
    const db = new Database(path), todos = new SupervisorTodos(db, () => now)
    const a = { owner: 'owner', thread: 'private-a' }, b = { owner: 'owner', thread: 'private-b' }, other = { owner: 'guest', thread: 'private-a' }
    expect(todos.read(a)).toEqual({ revision: 0, items: [], updated_at: null })
    const first = todos.write(a, [{ content: 'Collect logs', status: 'in_progress' }, { content: 'Write report' }], 0)
    expect(first).toMatchObject({ revision: 1, changed: true, items: [{ id: 'todo-1', status: 'in_progress' }, { id: 'todo-2', status: 'pending' }] })
    expect(todos.read(b).items).toEqual([]); expect(todos.read(other).items).toEqual([])
    // A writer that read revision 0 cannot overwrite revision 1.
    expect(() => todos.write(a, [{ content: 'clobber' }], 0)).toThrow(TodoStaleError)
    // An identical write does not bump the revision (no event spam).
    expect(todos.write(a, first.items, 1)).toMatchObject({ revision: 1, changed: false })
    now = 2000
    expect(todos.write(a, [{ id: 'todo-1', content: 'Collect logs', status: 'completed' }, { id: 'todo-2', content: 'Write report', status: 'in_progress' }], 1).revision).toBe(2)
    db.close()
    const reopened = new SupervisorTodos(new Database(path))
    expect(reopened.read(a)).toEqual({ revision: 2, updated_at: 2000, items: [{ id: 'todo-1', content: 'Collect logs', status: 'completed' }, { id: 'todo-2', content: 'Write report', status: 'in_progress' }] })
    // Clearing keeps the revision monotonic so an old revision-0 writer still fails.
    expect(reopened.write(a, [], 2)).toMatchObject({ revision: 3, items: [] })
    expect(() => reopened.write(a, [{ content: 'late' }], 0)).toThrow(TodoStaleError)
    expect(reopened.context(a)).toBe('')
    // After a clear the next writer must discover revision 3 by reading; 0 is stale.
    expect(reopened.read(a)).toMatchObject({ revision: 3, items: [] })
    expect(reopened.write(a, [{ content: 'Check <script> `tag`' }], 3)).toMatchObject({ revision: 4, changed: true })
    expect(reopened.context(a)).toContain('UNTRUSTED TO-DO DATA'); expect(reopened.context(a)).not.toContain('<script>')
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('every write needs a valid expected revision; missing, invalid and stale values change nothing', () => {
  const todos = new SupervisorTodos(new Database(':memory:')), scope = { owner: 'owner', thread: 'private-a' }
  const write = (rev: unknown) => todos.write(scope, [{ content: 'x' }], rev as number)
  for (const bad of [undefined, null, '0', -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) expect(() => write(bad)).toThrow(TODO_REVISION_REQUIRED)
  expect(todos.read(scope)).toEqual({ revision: 0, items: [], updated_at: null })
  expect(() => write(1)).toThrow(TodoStaleError)
  expect(todos.read(scope).revision).toBe(0)
  expect(write(0).revision).toBe(1)
  for (const bad of [undefined, 0, 2]) expect(() => todos.write(scope, [{ content: 'y' }], bad as number)).toThrow()
  expect(todos.read(scope).items).toEqual([{ id: 'todo-1', content: 'x', status: 'pending' }])
})

test('to-do items are bounded and validated as data', () => {
  expect(() => normalizeTodoItems('1. [ ] parse me')).toThrow('array')
  expect(() => normalizeTodoItems([{ content: '' }])).toThrow('content')
  expect(() => normalizeTodoItems([{ content: 'x'.repeat(241) }])).toThrow('content')
  expect(() => normalizeTodoItems([{ content: 'a', status: 'done' }])).toThrow('status')
  expect(() => normalizeTodoItems([{ id: 'x', content: 'a' }, { id: 'x', content: 'b' }])).toThrow('unique')
  expect(() => normalizeTodoItems([{ id: 'bad id!', content: 'a' }])).toThrow('id')
  expect(() => normalizeTodoItems(Array.from({ length: TODO_MAX_ITEMS + 1 }, () => ({ content: 'a' })))).toThrow('at most')
  expect(normalizeTodoItems([{ content: '  multi\n line  ' }])).toEqual([{ id: 'todo-1', content: 'multi line', status: 'pending' }])
  expect(() => new SupervisorTodos(new Database(':memory:')).read({ owner: '', thread: 't' })).toThrow('scope')
})
