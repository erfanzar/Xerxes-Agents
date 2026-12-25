// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { ComputerUseGate, permissionDescription } from '../src/streaming/permissions.js'
import { toolCall } from './support/mockProvider.js'

for (const name of ['default', 'creator', 'plugin-creator', 'objective', 'coder', 'tester', 'researcher', 'reviewer', 'planner', 'knowledge-curator', 'xerxes-supervisor']) {
  test(`computer_use preset ceiling: ${name}`, () => {
    const agent = BUILTIN_AGENTS.get(name)
    if (!agent) throw new Error(`Missing preset ${name}`)
    const allowed = agent.tools.includes('computer_use') && (agent.allowedTools === null || agent.allowedTools.includes('computer_use')) && !agent.excludeTools.includes('computer_use')
    expect(allowed).toBe(['default', 'creator', 'plugin-creator', 'objective', 'coder', 'tester'].includes(name))
  })
}

test('a delegated foreground action shows its scope alongside the exact inputs', async () => {
  const board = new DaemonInteractionBoard()
  const gate = new ComputerUseGate(() => ({ enabled: true, autonomous: true, epoch: 1 }))
  const call = toolCall('computer_use', { action: 'focus_app', app: 'Notes' })
  const release = board.bind('parent', event => {
    expect(event.payload).toMatchObject({ allow_permanent: false, inputs: call.function.arguments })
    expect(event.payload.reason).toMatch(/^Subagent child: .*foreground/)
    expect(event.payload.description).toContain(`Subagent child: ${permissionDescription(call)}`)
    board.respondPermission('request', 'reject')
  }, true)
  const broker = board.childComputerBroker('parent', 'child', gate)
  expect(await broker.request({ requestId: 'request', toolCall: call, inputs: call.function.arguments, description: permissionDescription(call) })).toBe('reject')
  release()
})

test.each(['confirm', 'unbound', 'shared', 'remote', 'cancel', 'rebind'] as const)('delegated screen approval is bound to the active parent and child: %s', async variant => {
  const board = new DaemonInteractionBoard(), events: string[] = []
  const gate = new ComputerUseGate(() => ({ enabled: true, autonomous: true, epoch: 1 }))
  const release = board.bind('parent', e => events.push(e.type), variant !== 'remote')
  if (variant === 'unbound') release()
  board.setSharedSessionProbe(() => variant === 'shared')
  const broker = board.childComputerBroker('parent', 'child', gate)
  const call = toolCall('computer_use', { action: 'capture' })
  const req = { requestId: 'request', toolCall: call, inputs: call.function.arguments, description: permissionDescription(call) }
  const abort = new AbortController()
  const pending = broker.request(req, abort.signal)
  const visible = ['confirm', 'cancel', 'rebind'].includes(variant)
  expect(events).toEqual(visible ? ['approval_request'] : [])
  if (variant === 'cancel') abort.abort()
  if (variant === 'rebind') { release(); board.bind('parent', () => {}, true) }
  expect(board.respondPermission(req.requestId, 'approve')).toBe(variant === 'confirm')
  expect(await pending).toBe(variant === 'confirm' ? 'approve' : 'reject')
  if (variant === 'confirm') expect(gate.consume(req.toolCall.function.arguments, 'child').current()).toBe(true)
  expect(board.pendingPermissionIds()).toEqual([])
  release()
})
