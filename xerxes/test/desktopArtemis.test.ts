// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { sessionPayload } from '../src/daemon/serverHelpers.js'
import { withTempDir } from './support/tempWorkspace.js'
import { artemisIntent, parsePanelRequest } from '../src/desktop/artemis.js'
import { collectActivity, createTaskList, installShortcut } from '../src/desktop/main/artemis.js'
import { screenScope } from '../src/desktop/wake.js'

test('only whole requests select a scope; ambiguous requests narrow to a window', () => {
  for (const text of ['Artemis, what is this?', 'Can you describe the window?', 'Explain this page', 'Explain the error on my screen', 'Look at this.']) {
    expect(screenScope(text)).toBe('window')
  }
  expect(screenScope('Please read my display.')).toBe('display')
  expect(screenScope('Look at the selected region')).toBe('region')
  expect(screenScope('What’s on my screen?')).toBe('display')
})

test('typed and spoken commands do not steal partial requests or authorize actions', () => {
  expect(artemisIntent('Hey Artemis, what are my agents doing?')).toEqual({ kind: 'list', filter: 'all' })
  expect(artemisIntent('What needs my attention?')).toEqual({ kind: 'list', filter: 'waiting' })
  expect(artemisIntent('Show me what needs approval.')).toEqual({ kind: 'list', filter: 'waiting' })
  expect(artemisIntent('What failed?')).toEqual({ kind: 'list', filter: 'failed' })
  expect(artemisIntent('Show me where to change the model.')).toEqual({ kind: 'guide', target: 'change the model' })
  expect(artemisIntent('open the first one')).toEqual({ kind: 'open', index: 0 })
  expect(artemisIntent('Stop the current task')).toEqual({ kind: 'stop-task' })
  for (const words of ['do not stop the current task', '"stop"', 'stop and deploy', 'approve it', 'show me the code', 'summarize the problem']) expect(artemisIntent(words)).toBeUndefined()
  for (const value of [null, { kind: 'stop-task' }, { kind: 'open', id: '/tmp/x' }, { kind: 'submit', text: 'a', scope: 'all' }, { kind: 'submit', text: ' '.repeat(16) }]) expect(parsePanelRequest(value)).toBeNull()
})

const row = { id: 'one', title: 'Build', cwd: '/work', kind: 'main', status: 'working', active_turn_id: 't' }
const endpoint = (scope: string, rows: unknown[]) => ({ scope, label: scope, read: async () => rows })
const supervisor = async () => ({ working: false, pending_count: 0 })
test('history-free live summaries report a failed turn, never a cancelled, recovered or currently running one', () => withTempDir(async root => {
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: `${root}/sessions` })
  try {
    const session = await runtime.openSession('artemis-status')
    const counts = async () => {
      const summary = sessionPayload(session, 1000, undefined, {}, 0)
      expect(summary.transcript).toBeUndefined()
      return (await collectActivity([endpoint('local', [summary])], supervisor)).counts
    }
    session.messages.push({ role: 'assistant', content: 'failed', turn_outcome: { version: 1, reason: 'provider_failed' } })
    expect(await counts()).toMatchObject({ failed: 1, working: 0 })
    session.activeTurnId = 'running'
    expect(await counts()).toMatchObject({ failed: 0, working: 1 })
    session.activeTurnId = ''
    session.messages.push({ role: 'assistant', content: 'recovered', turn_outcome: { version: 1, reason: 'completed' } })
    expect((await counts()).failed).toBe(0)
    session.messages.push({ role: 'user', content: 'stopped', turn_outcome: { version: 1, reason: 'aborted' } })
    expect((await counts()).failed).toBe(0)
    expect((await collectActivity([endpoint('local', [{ ...row, goal_phase: 'blocked' }])], supervisor)).counts.waiting).toBe(1)
  } finally { await runtime.shutdown() }
}))
test('one live read per endpoint, pending before busy, no double count or cross-host collisions', async () => {
  const activity = await collectActivity([
    endpoint('local', [{ ...row, pending_interaction_count: 1 }, { ...row, id: 'x', kind: 'agent' }]),
    endpoint('local', [row]), endpoint('ssh:test', [row]),
    { scope: 'ssh:offline', label: 'offline', read: async () => { throw new Error('offline') } },
  ], supervisor)
  expect(activity.counts).toEqual({ working: 1, waiting: 1, failed: 0, unavailable: 1 })
  expect(activity.tasks.map(t => [t.scope, t.status])).toEqual([['local', 'waiting'], ['ssh:test', 'working']])
})
test('numbered navigation rechecks the exact displayed identity and never silently reindexes', async () => {
  const rows = [row, { ...row, id: 'two' }]
  const tasks = createTaskList(() => collectActivity([endpoint('local', rows)], supervisor))
  expect(await tasks.select(0)).toBeNull()
  const shown = await tasks.list('all')
  expect(JSON.stringify(shown)).not.toContain('/work')
  rows.reverse()
  expect(await tasks.select(0)).toMatchObject({ scope: 'local', id: 'one' })
  rows.pop(); expect(await tasks.select(0)).toBeNull()
  rows.push({ ...row, cwd: '/different' }); expect(await tasks.select(0)).toBeNull()
  expect(await tasks.select(99)).toBeNull()
})
test('shortcut collisions and storage failures preserve the previous binding, disable releases only ours', () => {
  const active = new Set(['CmdOrCtrl+Shift+K'])
  const binding = installShortcut({ register(key) { if (active.has(key)) return false; active.add(key); return true }, unregister(key) { active.delete(key) } }, () => {}, key => { if (key.endsWith('+B')) throw new Error('Read only') })
  expect(binding.change('CmdOrCtrl+Shift+A').active).toBe('CmdOrCtrl+Shift+A')
  for (const key of ['CmdOrCtrl+Shift+K', 'CmdOrCtrl+Shift+B', 'Q', 'CmdOrCtrl+Q', '']) {
    expect(binding.change(key).active).toBe('CmdOrCtrl+Shift+A')
    expect(binding.state().error).toBeTruthy()
  }
  expect(binding.change('off').active).toBe('off')
  expect([...active]).toEqual(['CmdOrCtrl+Shift+K'])
})
