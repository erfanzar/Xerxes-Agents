// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { HookRunner } from '../src/extensions/hooks.js'
import { ApprovalScope, ApprovalStore, approvalArgumentsHash } from '../src/security/approvals.js'
import { createAgentState, type PermissionRequest } from '../src/streaming/events.js'
import { runTurn, type TurnDependencies } from '../src/streaming/loop.js'
import { ALWAYS_APPROVAL_TOOLS, PER_INVOCATION_APPROVAL_TOOLS, permissionDescription, permissionDisposition, type PermissionMode } from '../src/streaming/permissions.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'

const writes = ['gmail_draft', 'gmail_send', 'calendar_create', 'calendar_update', 'calendar_delete'] as const
const args: JsonObject = { account: 'owner@example.test', to: ['recipient@example.test'], subject: 'Exact subject', body: 'Full body '.repeat(30), event_id: 'event-123', calendar_id: 'primary', changes: { summary: 'Updated meeting', attendees: ['guest@example.test'] } }
const callFor = (name: string, id = 'google-write'): ToolCall => ({ id, type: 'function', function: { name, arguments: structuredClone(args) } })
const requestFor = (name: string, id: string): PermissionRequest => {
  const toolCall = callFor(name, id)
  return { requestId: id, toolCall, inputs: toolCall.function.arguments, description: permissionDescription(toolCall) }
}

for (const name of writes) {
  test(`${name}: every mode and bypass still requires human approval; plan denies`, () => {
    const call = callFor(name)
    expect(ALWAYS_APPROVAL_TOOLS.has(name)).toBe(false)
    expect(PER_INVOCATION_APPROVAL_TOOLS.has(name)).toBe(true)
    for (const mode of ['accept-all', 'auto', 'manual', 'plan'] satisfies PermissionMode[]) {
      for (const planAcceptAll of [false, true]) {
        expect(permissionDisposition(call, mode, undefined, undefined, {
          bypassAlwaysApprove: true, planAcceptAll,
          boundary: { toolDisposition: () => 'allow' }, runSafety: { toolDisposition: () => 'allow' },
        })).toBe(mode === 'plan' ? 'deny' : 'prompt')
        // A boundary prompt must not make a forbidden plan-mode write approvable.
        expect(permissionDisposition(call, mode, undefined, undefined, { boundary: { toolDisposition: () => 'prompt' } })).toBe(mode === 'plan' ? 'deny' : 'prompt')
      }
      expect(permissionDisposition(call, mode, { check: () => 'deny' })).toBe('deny')
      expect(permissionDisposition(call, mode, undefined, undefined, { boundary: { toolDisposition: () => 'deny' } })).toBe('deny')
    }
    expect(permissionDescription(call)).toContain(JSON.stringify(args, null, 2))
  })

  test(`${name}: remembered grants cannot approve a new invocation`, async () => {
    for (const scope of [ApprovalScope.ONCE, ApprovalScope.SESSION, ApprovalScope.ALWAYS]) {
      for (const argsHash of ['', approvalArgumentsHash(args)]) {
        const store = new ApprovalStore()
        store.add({ toolName: name, scope, sessionId: 'session', argsHash, granted: true })
        const board = new DaemonInteractionBoard({ approvalStore: store })
        const unbind = board.bind('session', () => undefined)
        const broker = board.permissionBroker('session')
        const promise = broker.request(requestFor(name, 'first'))
        const pending = broker.isPending?.('first')
        board.respondPermission('first', 'approve_for_session')
        unbind()
        const decision = await promise
        expect(pending).toBe(true)
        expect(decision).toBe('approve')
        expect(store.list()).toHaveLength(1)
      }
    }
  })

  test(`${name}: session/always answers approve only this call and replay is refused`, async () => {
    for (const response of ['approve_for_session', 'always']) {
      const store = new ApprovalStore()
      const board = new DaemonInteractionBoard({ approvalStore: store })
      const unbind = board.bind('session', () => undefined)
      const broker = board.permissionBroker('session')
      const first = broker.request(requestFor(name, 'first'))
      expect(board.respondPermission('first', response)).toBe(true)
      expect(await first).toBe('approve')
      expect(board.respondPermission('first', response)).toBe(false)
      const second = broker.request(requestFor(name, 'second'))
      const pending = broker.isPending?.('second')
      board.respondPermission('second', 'reject')
      unbind()
      expect(await second).toBe('reject')
      expect(pending).toBe(true)
      expect(store.list()).toHaveLength(0)
    }
  })

  test(`${name}: broker without active human turn fails closed`, async () => {
    const board = new DaemonInteractionBoard()
    const broker = board.permissionBroker('session')
    const controller = new AbortController()
    const result = broker.request(requestFor(name, 'unbound'), controller.signal)
    const pending = broker.isPending?.('unbound')
    controller.abort()
    expect(await result).toBe('reject')
    expect(pending).toBe(false)
  })

  test(`${name}: no broker or an automatic reviewer cannot execute it`, async () => {
    let reviews = 0
    const result = await runWrite(name, 'auto', {
      autoReviewer: { review: async () => { reviews++; return { outcome: 'allow', risk: 'low', authorization: 'high', rationale: 'Automatic yes' } } },
    })
    expect(reviews).toBe(0)
    expect(result.executed).toHaveLength(0)
    expect(result.prompts).toHaveLength(1)
    expect(result.prompts[0]?.inputs).toEqual(args)
    expect(result.prompts[0]?.description).toContain(JSON.stringify(args, null, 2))
    expect((await runWrite(name, 'accept-all')).executed).toHaveLength(0)
    const plan = await runWrite(name, 'plan', { permissionBroker: { request: async () => 'approve' } })
    expect(plan.executed).toHaveLength(0)
    expect(plan.prompts).toHaveLength(0)
  })

  test(`${name}: native loop prompts separately for identical calls and executes exact approved args`, async () => {
    const board = new DaemonInteractionBoard()
    const unbind = board.bind('session', () => undefined)
    try {
      const result = await runWrite(name, 'accept-all', { permissionBroker: board.permissionBroker('session') }, request => {
        expect(board.respondPermission(request.requestId, 'always')).toBe(true)
      }, 2)
      expect(result.prompts).toHaveLength(2)
      expect(result.executed.map(call => call.function.arguments)).toEqual([args, args])
    } finally { unbind() }
  })
}

test('native approval abort rejects an outstanding Google write', async () => {
  const board = new DaemonInteractionBoard()
  const unbind = board.bind('session', () => undefined)
  const controller = new AbortController()
  const broker = board.permissionBroker('session')
  const pending = broker.request(requestFor('gmail_send', 'cancelled'), controller.signal)
  controller.abort()
  expect(await pending).toBe('reject')
  expect(board.respondPermission('cancelled', 'approve')).toBe(false)
  unbind()
})

test('approval shows and executes the effective arguments after before-tool hooks', async () => {
  const hookRunner = new HookRunner()
  const updated: JsonObject = { ...args, to: ['changed@example.test'], body: 'The exact replacement body' }
  hookRunner.register('before_tool_call', () => structuredClone(updated))
  const result = await runWrite('gmail_send', 'manual', {
    hookRunner,
    permissionBroker: { request: async request => {
      expect(request.inputs).toEqual(updated)
      expect(request.description).toContain(JSON.stringify(updated, null, 2))
      return 'approve'
    } },
  })
  expect(result.executed.map(call => call.function.arguments)).toEqual([updated])
})

test('human rejection and permission-hook rejection prevent Google writes', async () => {
  expect((await runWrite('gmail_send', 'accept-all', {
    permissionBroker: { request: async () => 'reject' },
  })).executed).toHaveLength(0)
  const hookRunner = new HookRunner()
  hookRunner.register('tool_permission_check', () => ({ allow: false, reason: 'Blocked by project policy' }))
  expect((await runWrite('calendar_delete', 'accept-all', {
    hookRunner, permissionBroker: { request: async () => 'approve' },
  })).executed).toHaveLength(0)
})

test('existing bypassable approvals retain their prior bypass semantics', () => {
  expect(permissionDisposition(callFor('send_message'), 'accept-all', undefined, undefined, { bypassAlwaysApprove: true })).toBe('allow')
  expect(permissionDisposition(callFor('ReadFile'), 'auto')).toBe('allow')
})

async function runWrite(name: string, permissionMode: PermissionMode, overrides: Partial<TurnDependencies> = {}, onPrompt?: (request: PermissionRequest) => void, count = 1) {
  const executed: ToolCall[] = [], prompts: PermissionRequest[] = []
  const tools: ToolDefinition[] = [{ type: 'function', function: { name, description: 'Offline write fixture', parameters: { type: 'object', additionalProperties: true } } }]
  let round = 0
  for await (const event of runTurn({
    model: 'offline-fixture', state: createAgentState(), userMessage: 'Perform this action', tools, permissionMode, maxModelTurns: 2,
  }, {
    llm: { async *stream() {
      if (round++ === 0) yield { toolCalls: Array.from({ length: count }, (_, i) => callFor(name, `call-${i}`)) }
      else yield { content: 'Finished.' }
    } },
    toolExecutor: { execute: async call => { executed.push(structuredClone(call)); return 'Offline fixture result' } },
    ...overrides,
  })) {
    if (event.type === 'permission_request') { prompts.push(event.request); onPrompt?.(event.request) }
  }
  return { executed, prompts }
}
