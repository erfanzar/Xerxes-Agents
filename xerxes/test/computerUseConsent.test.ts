// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { AcpPermissionBoard } from '../src/acp/permissions.js'
import { AcpAgentRunner } from '../src/acp/runner.js'
import { AcpServer } from '../src/acp/server.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import type { DaemonSession, PersonalTurn } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { ComputerUseGate, permissionDescription, permissionDisposition } from '../src/streaming/permissions.js'
import { ComputerUseSession } from '../src/tools/computerUse/backend.js'
import { MacOSComputerUseHost } from '../src/tools/computerUse/host.js'
import { computerUse, registerComputerUseTool } from '../src/tools/computerUse/tool.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'

function request(inputs: JsonObject = { action: 'list_apps' }) {
  const toolCall: ToolCall = { id: 'id', type: 'function', function: { name: 'computer_use', arguments: inputs } }
  return { toolCall, inputs, requestId: 'req', description: permissionDescription(toolCall) }
}
test.each(['confirm', 'extra-click', 'key', 'autonomous'] as const)('native bound element: %s activity between capture and input', async variant => {
  const { gate, broker, board, context } = fixture(variant === 'autonomous')
  const counts = Array<number>(14).fill(1)
  let sent = 0
  const action = () => { sent++; return { ok: true, action: 'click' } }
  let clickTime = 0
  const session = new ComputerUseSession({ inputActivity: () => counts.join(':'), lastHidEventAt: () => clickTime, port: {
    isAvailable: () => true,
    capture: req => ({ mode: req.mode, width: 0, height: 0, app: 'Notes', windowTitle: 'Draft', elements: [
      { index: 1, pid: 7, windowId: 8, role: 'AXButton', label: 'Pin', bounds: [1, 1, 10, 10] },
    ] }),
    click: action, doubleClick: action, middleClick: action, rightClick: action, drag: action, scroll: action, type: action,
    key: action, setValue: action, wait: action, listApps: action, focusApp: action,
  } })
  async function run(inputs: JsonObject) {
    const pending = broker.request(request(inputs))
    board.respondPermission('req', 'approve')
    expect(await pending).toBe('approve')
    return computerUse(inputs, context, { gate, session })
  }
  await run({ action: 'capture', app: 'Notes', mode: 'ax' })
  clickTime = performance.now()
  counts[0] = counts[1] = variant === 'extra-click' ? 3 : 2
  if (variant === 'key') counts[7] = 2
  const click = run({ action: 'click', element: 1 })
  if (variant === 'confirm') await click
  else await expect(click).rejects.toThrow(/activity/)
  expect(sent).toBe(variant === 'confirm' ? 1 : 0)
})

function fixture(autonomous = false) {
  const state = { enabled: true, autonomous, epoch: 1 }
  const gate = new ComputerUseGate(() => ({ ...state }))
  const board = new DaemonInteractionBoard()
  board.bind('s', () => {})
  const broker = gate.broker(board.permissionBroker('s'), 's', () => 'allow')
  const context = { sessionId: 's', metadata: {} }
  let calls = 0
  class Fake extends ComputerUseSession {
    override async wait() { calls++; return { ok: true, action: 'wait' } }
    override async capture() { return { mode: 'ax' as const, width: 10, height: 10 } }
    override async key() { calls++; return { ok: true, action: 'key' } }
    override async listApps() { calls++; return { ok: true, action: 'list_apps' } }
  }
  const session = new Fake()
  return { gate, state, board, broker, context, session, calls: () => calls }
}

test.each(['confirm', 'autonomous', 'no-owner', 'lost-owner', 'subagent'] as const)('real streaming runner and registry: %s', async mode => {
  const { board, gate, session, calls } = fixture(mode !== 'confirm' && mode !== 'lost-owner')
  const tools = new ToolRegistry()
  registerComputerUseTool(tools, { gate, session })
  const cwd = '/offline-computer-use-test'
  const chat: DaemonSession = {
    activeTurnId: 'turn1', agentId: 'default', cancelRequested: false, cwd, extra: {}, id: 's',
    interactionMode: 'code', sessionKey: 's', lastActive: 0, messages: [], metadata: mode === 'subagent' ? { session_kind: 'subagent' } : {}, model: 'offline',
    planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0,
    totalOutputTokens: 0, turnCount: 0, workspace: cwd,
  }
  let eligible = true, prompts = 0, rounds = 0
  const profile = { enabled: false, learning: false, revision: 1, chatOff: false, used: [], notes: [], suggestions: [] }
  const personalization: PersonalTurn = {
    context: { projectRoot: cwd, sessionId: chat.id }, text: 'list apps', eligible: () => eligible,
    store: { get: async () => profile, suggest: async () => profile, recordUsed: async () => {} },
  }
  const runner = new AgentTurnRunner({
    model: 'offline', permissionMode: 'accept-all', interactions: board, computerUseGate: gate,
    toolRegistry: tools, tools: tools.definitions(), toolExecutor: tools,
    llm: { async *stream() {
      if (!rounds++) yield { toolCalls: [request().toolCall] }
      else yield { content: 'Done' }
    } },
  })
  for await (const event of runner.run(chat, 'list apps', new AbortController().signal, mode === 'no-owner' ? {} : { localOwnerTurn: true, personalization })) {
    if (event.type !== 'approval_request') continue
    prompts++
    if (mode === 'lost-owner') eligible = false
    expect(board.respondPermission(String(event.payload.request_id), 'approve')).toBe(true)
  }
  expect(rounds).toBe(2)
  expect(prompts).toBe(mode === 'confirm' || mode === 'lost-owner' ? 1 : 0)
  expect(calls()).toBe(mode === 'confirm' || mode === 'autonomous' ? 1 : 0)
})

test('real child loop uses the child history ID and exact repaired arguments with a fresh parent confirmation', async () => {
  const { board, gate, session, calls } = fixture(true)
  const tools = new ToolRegistry()
  registerComputerUseTool(tools, { gate, session })
  let prompts = 0, rounds = 0
  board.bind('parent', event => {
    prompts++
    expect(event.payload.inputs).toEqual({ action: 'wait', ms: 1 })
    expect(board.respondPermission(String(event.payload.request_id), 'approve')).toBe(true)
  }, true)
  const events = runTurn({ agentId: 'coder', sessionId: 'child-history', model: 'offline', permissionMode: 'accept-all', state: createAgentState(), tools: tools.definitions(), userMessage: 'list apps' }, {
    llm: { async *stream() {
      if (!rounds++) yield { toolCalls: [request({ action: 'wait', ms: '1' }).toolCall] }
      else yield { content: 'Done' }
    } },
    permissionBroker: board.childComputerBroker('parent', 'child-history', gate), toolExecutor: tools,
  })
  for await (const event of events) if (event.type === 'tool_end') expect(event.result.result).toContain('wait')
  expect(prompts).toBe(1)
  expect(calls()).toBe(1)
})

test('ACP approval cannot authorize the headless production host even under accept-all', async () => {
  let probes = 0, rounds = 0, approvals = 0
  const host = new MacOSComputerUseHost({ platform: 'darwin', hostAvailable: () => true, fileExists: () => false,
    createMacOSPort: () => ({ isAvailable: () => { probes++; return false },
      capture: () => { throw new Error('unexpected capture') },
      click: denied, doubleClick: denied, middleClick: denied, rightClick: denied, drag: denied, scroll: denied,
      type: denied, key: denied, setValue: denied, wait: denied, listApps: denied, focusApp: denied }),
  })
  function denied(): never { throw new Error('unexpected input') }
  try {
    const tools = new ToolRegistry()
    registerComputerUseTool(tools, host.toolOptions({ computer_use_enabled: true }, {}))
    const runner = new AcpAgentRunner({ model: 'offline', defaultPermissionMode: 'accept-all', tools: tools.definitions(), toolExecutor: tools,
      llm: { async *stream() {
        if (!rounds++) yield { toolCalls: [request().toolCall] }
        else yield { content: 'Done' }
      } },
    })
    const server = new AcpServer({ runner })
    const session = server.sessions.get(String(server.openSession('/offline').session_id))
    if (!session) throw new Error('No ACP session')
    const board = new AcpPermissionBoard()
    runner.setPermissionBoard(board)
    const result = await runner.runPrompt({ session, text: 'list apps', emit: event => {
      if (event.kind === 'permission_request' && board.resolve(String(event.permission_id), true)) approvals++
    } })
    expect(result.ok).toBe(true)
    expect(approvals).toBe(1)
    expect(JSON.stringify(runner.stateFor(session.sessionId)?.messages)).toContain('local owner broker')
    expect(probes).toBe(0)
  } finally { await host.dispose() }
})

test.each(['consent', 'ownership', 'last-sample'] as const)('production host rechecks authority during preflight: %s', async variant => {
  const { gate, state, board, context } = fixture(true)
  let owner = true, checked = false
  const broker = gate.broker(board.permissionBroker('s'), 's', () => owner ? 'allow' : 'deny')
  let dispatches = 0
  const input = () => { dispatches++; return { ok: true, action: 'key' } }
  const host = new MacOSComputerUseHost({
    platform: 'darwin', hostAvailable: () => true, fileExists: () => false, inputActivity: () => {
      if (checked && variant === 'last-sample') owner = false
      return 'stable'
    },
    createMacOSPort: () => ({
      isAvailable: () => true,
      capture: req => ({ mode: req.mode, width: 10, height: 10 }),
      preflight: async () => {
        checked = true
        if (variant === 'consent') state.epoch++
        if (variant === 'ownership') owner = false
        return undefined
      },
      click: input, doubleClick: input, middleClick: input, rightClick: input, drag: input, scroll: input, type: input,
      key: input, setValue: input, wait: input, listApps: input, focusApp: input,
    }),
  })
  try {
    const options = host.toolOptions({ computer_use_backend: 'macos' }, {})
    if (!options) throw new Error('Missing host options')
    const capture = request({ action: 'capture', mode: 'ax' })
    await expect(computerUse(capture.inputs, context, options)).rejects.toThrow(/Screen control/)
    expect(await broker.request(capture)).toBe('approve')
    await computerUse(capture.inputs, context, { ...options, gate })
    const key = request({ action: 'key', key: 'a' })
    expect(await broker.request(key)).toBe('approve')
    await expect(computerUse(key.inputs, context, { ...options, gate })).rejects.toThrow(/Screen control/)
    expect(dispatches).toBe(0)
  } finally { await host.dispose() }
})

test('registry replacement of null optional fields cannot transfer an approval to a different object', async () => {
  const { gate, broker, session, context, calls } = fixture(true)
  const tools = new ToolRegistry()
  registerComputerUseTool(tools, { gate, session })
  const req = request({ action: 'list_apps', app: null })
  expect(await broker.request(req)).toBe('approve')
  await expect(tools.execute(req.toolCall, context)).rejects.toThrow(/Screen control/)
  expect(calls()).toBe(0)
})

test('computer_use never inherits accept-all, run safety, reviewer eligibility or plan writes', () => {
  const req = request({ action: 'type', text: 'exact' })
  for (const mode of ['manual', 'accept-all', 'auto', 'plan'] as const) {
    expect(permissionDisposition(req.toolCall, mode, undefined, undefined, { bypassAlwaysApprove: true, runSafety: { toolDisposition: () => 'allow' } })).toBe(mode === 'plan' ? 'deny' : 'prompt')
  }
  expect(req.description).toContain('exact')
})
test('screen off refuses even autonomous, without prompting or touching the session', async () => {
  const { state, broker, board, gate, context, session, calls } = fixture(true)
  state.enabled = false
  const req = request()
  expect(await broker.request(req)).toBe('reject')
  expect(board.pendingPermissionIds()).toEqual([])
  await expect(computerUse(req.inputs, context, { session, gate })).rejects.toThrow(/Screen control/)
  expect(calls()).toBe(0)
})
test('revocation during capture withholds the result and invalidates earlier observations', async () => {
  const { broker, state, gate, context, session, calls } = fixture(true)
  const capture = request({ action: 'capture', mode: 'ax' })
  expect(await broker.request(capture)).toBe('approve')
  await computerUse(capture.inputs, context, { session, gate })
  state.epoch++
  const key = request({ action: 'key', key: 'a' })
  expect(await broker.request(key)).toBe('approve')
  await expect(computerUse(key.inputs, context, { session, gate })).rejects.toThrow(/capture again/)
  expect(calls()).toBe(0)
  expect(await broker.request(capture)).toBe('approve')
  const result = computerUse(capture.inputs, context, { session, gate })
  state.enabled = false
  await expect(result).rejects.toThrow(/Screen control/)
})
test('Confirm is exact, single-use and never remembered even when an older client chooses always', async () => {
  const { broker, board, gate, context, session, calls } = fixture()
  for (let i = 0; i < 2; i++) {
    const req = request(), pending = broker.request(req)
    expect(board.respondPermission('req', 'always')).toBe(true)
    expect(await pending).toBe('approve')
    await computerUse(req.inputs, context, { session, gate })
    await expect(computerUse(req.inputs, context, { session, gate })).rejects.toThrow()
  }
  expect(calls()).toBe(2)
})
test('changing consent while Confirm is pending invalidates the response', async () => {
  const { broker, board, state } = fixture()
  const pending = broker.request(request())
  state.epoch++
  board.respondPermission('req', 'approve')
  expect(await pending).toBe('reject')
})
test('autonomous still needs a current single-use grant after async resolution', async () => {
  const { broker, state, gate, context, session, calls } = fixture(true)
  const req = request()
  expect(await broker.request(req)).toBe('approve')
  await expect(computerUse(req.inputs, context, { gate, resolveSession: async () => { state.autonomous = false; state.epoch++; return session } })).rejects.toThrow(/Screen control/)
  expect(calls()).toBe(0)
})
test('autonomous does not replace a stricter boundary or allow cross-session or mutated arguments', async () => {
  const { board, broker, gate, context, session, calls } = fixture(true)
  const strict = gate.broker(board.permissionBroker('s'), 's', () => 'prompt')
  const pending = strict.request(request())
  expect(board.respondPermission('req', 'reject')).toBe(true)
  expect(await pending).toBe('reject')
  for (const mutate of [true, false]) {
    const req = request({ action: 'wait', ms: 1 })
    expect(await broker.request(req)).toBe('approve')
    const inputs = req.inputs
    if (mutate) Object.assign(inputs, { ms: 2 })
    await expect(computerUse(inputs, mutate ? context : { ...context, sessionId: 'other' }, { gate, session })).rejects.toThrow(/Screen control/)
  }
  expect(calls()).toBe(0)
})
