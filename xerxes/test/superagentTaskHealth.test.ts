// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { DelegatedTaskHealth, TASK_STALL_MS, TASK_TOOL_STALL_MS } from '../src/hub/supervisor/abilities/taskHealth.js'

function delegatedTask(options: { streams?: boolean } = {}) {
  const alerts: string[] = [], state = { now: 1_000, owed: true, working: true, accept: true }
  let calls = 0
  const health = new DelegatedTaskHealth({
    clock: () => state.now, owed: () => state.owed, working: () => state.working, streams: () => options.streams ?? true,
    alert: (_ws, _task, details) => { if (state.accept) alerts.push(details.join('; ')); return state.accept },
  })
  const notify = (type: string, payload: Readonly<Record<string, unknown>> = {}) => { health.observe({ workspace_id: 'w1', session_id: 't1', type, payload }) }
  const call = (name: string, args: string, finish = true) => {
    const id = `c${calls += 1}`
    notify('tool_call', { id, name, arguments: args })
    if (finish) notify('tool_result', { id, name, result: 'ok' })
  }
  return { health, state, alerts, notify, call }
}

test('the same call made over and over is reported once', () => {
  const t = delegatedTask()
  for (let i = 0; i < 4; i += 1) t.call('ReadFile', '{"file_path":"a"}')
  expect(t.alerts).toHaveLength(0)
  for (let i = 0; i < 6; i += 1) t.call('ReadFile', '{"file_path":"a"}')
  expect(t.alerts).toHaveLength(1)
  expect(t.alerts[0]).toContain('ReadFile was called 5 times')
})

test('waiting for a background command is not a loop', () => {
  const t = delegatedTask()
  for (let i = 0; i < 10; i += 1) t.call('check_command', '{"proc_id":"p1"}')
  expect(t.alerts).toHaveLength(0)
})

test('silence is a stall sooner when no tool is running', () => {
  const quiet = delegatedTask()
  quiet.call('ReadFile', '{}')
  quiet.state.now += TASK_STALL_MS - 1; quiet.health.tick()
  expect(quiet.alerts).toHaveLength(0)
  quiet.state.now += 1; quiet.health.tick(); quiet.health.tick()
  expect(quiet.alerts).toHaveLength(1); expect(quiet.alerts[0]).toContain('no activity')

  const building = delegatedTask()
  building.call('exec_command', '{"cmd":"make"}', false)
  building.state.now += TASK_TOOL_STALL_MS - 1; building.health.tick()
  expect(building.alerts).toHaveLength(0)
  building.state.now += 1; building.health.tick()
  expect(building.alerts).toHaveLength(1)
})

test('a task that waits for the owner, is no longer owed a report or sends no activity is never a stall', () => {
  const waiting = delegatedTask()
  waiting.call('ReadFile', '{}'); waiting.state.working = false
  const settled = delegatedTask()
  settled.call('ReadFile', '{}'); settled.state.owed = false
  const linked = delegatedTask({ streams: false })
  linked.notify('turn_begin')
  for (const t of [waiting, settled, linked]) {
    t.state.now += TASK_TOOL_STALL_MS * 2; t.health.tick()
    expect(t.alerts).toHaveLength(0)
  }
})

test('an alert that could not be sent is tried again', () => {
  const t = delegatedTask()
  t.call('ReadFile', '{}'); t.state.accept = false
  t.state.now += TASK_STALL_MS; t.health.tick()
  t.state.accept = true; t.health.tick()
  expect(t.alerts).toHaveLength(1)
})
