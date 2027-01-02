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
import type { MCPToolCallResult } from '../src/mcp/types.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { ComputerUseGate, permissionDescription, permissionDisposition } from '../src/streaming/permissions.js'
import { ComputerUseSession } from '../src/tools/computerUse/backend.js'
import { CuaBackend } from '../src/tools/computerUse/cuaBackend.js'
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
  const profile = { enabled: false, learning: false, revision: 1, chatOff: false, used: [], notes: [] }
  const personalization: PersonalTurn = {
    context: { projectRoot: cwd, sessionId: chat.id }, text: 'list apps', eligible: () => eligible,
    store: { get: async () => profile, learn: async () => [], recordUsed: async () => {}, remember: async () => 'saved' },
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
    createPort: () => ({ isAvailable: () => { probes++; return false },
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
    createPort: () => ({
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
    const options = host.toolOptions({}, {})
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

test.each(['approve', 'manual', 'revoked', 'cancelled'] as const)('background control rechecks consent and cancellation through the last app check: %s', async variant => {
  const { gate, state, broker, context, board } = fixture(variant !== 'manual')
  const abort = new AbortController(), inputs: JsonObject[] = []
  let activity = 0, checking = false, finalCheck = false
  const ok = (structuredContent: JsonObject): MCPToolCallResult => ({ content: [], structuredContent })
  const host = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => String(activity++), createDriver: () => ({
    isAvailable: () => true,
    callTool(name, args) {
      if (name === 'check_permissions') return ok({ accessibility: true, screen_recording: true })
      if (name === 'list_windows') return ok({ windows: [{ pid: 7, window_id: 8, bounds: { width: 400, height: 300 } }] })
      if (name === 'get_window_state') {
        checking = true
        return ok({ app_name: 'Notes', pid: 7, window_id: 8, window_title: 'Note',
          elements: [{ role: 'AXScrollArea', element_index: 0, element_token: 's00000001:0', frame: { x: 0, y: 0, w: 400, h: 300 } }] })
      }
      if (name === 'list_apps') {
        if (checking) {
          finalCheck = true
          if (variant === 'revoked') state.epoch++
          if (variant === 'cancelled') abort.abort()
        }
        return ok({ apps: [{ name: 'Notes', pid: 7, running: true, active: false }, { name: 'Editor', pid: 9, running: true, active: true }] })
      }
      inputs.push(args); return ok({ success: true })
    },
  }) })
  try {
    const options = { ...host.toolOptions({}, {}), gate }
    async function run(args: JsonObject) {
      const approval = broker.request(request(args))
      if (variant === 'manual') board.respondPermission('req', 'approve')
      expect(await approval).toBe('approve')
      return computerUse(args, context, options, abort.signal)
    }
    await run({ action: 'capture', app: 'Notes', mode: 'ax' })
    checking = false
    const result = run({ action: 'scroll', element: 1, dy: 80 })
    if (variant === 'revoked' || variant === 'cancelled') {
      await expect(result).rejects.toThrow(/consent|abort|cancel/i)
      expect(inputs).toEqual([])
    } else {
      expect(await result).toMatchObject({ ok: true, outcome: 'unknown' })
      expect(inputs).toEqual([expect.objectContaining({ pid: 7, window_id: 8, element_token: 's00000001:0', delivery_mode: 'background' })])
    }
    expect(finalCheck).toBe(true)
  } finally { await host.dispose() }
})

test.each(['approve', 'manual', 'revoked', 'cancelled'] as const)('one native approval covers guarded foreground recovery: %s', async variant => {
  const { gate, state, broker, context, board } = fixture(variant !== 'manual')
  const abort = new AbortController(), inputs: JsonObject[] = []
  let rechecked = false
  const ok = (structuredContent: JsonObject): MCPToolCallResult => ({ content: [], structuredContent })
  const host = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => 'stable', createDriver: () => ({
    isAvailable: () => true,
    callTool(name, args) {
      if (name === 'check_permissions') return ok({ accessibility: true, screen_recording: true })
      if (name === 'list_windows') return ok({ windows: [{ pid: 7, window_id: 8, bounds: { width: 400, height: 300 } }] })
      if (name === 'list_apps') return ok({ apps: [{ name: 'Notes', pid: 7, running: true, active: false }, { name: 'Editor', pid: 9, running: true, active: true }] })
      if (name === 'get_window_state') {
        if (inputs.length) {
          rechecked = true
          if (variant === 'revoked') state.epoch++
          if (variant === 'cancelled') abort.abort()
        }
        return ok({ app_name: 'Notes', pid: 7, window_id: 8, window_title: 'Note',
          elements: [{ role: 'AXTextArea', element_index: 0, element_token: 's00000001:0', frame: { x: 0, y: 0, w: 400, h: 300 } }] })
      }
      inputs.push(args)
      return args.delivery_mode === 'background' ? ok({ code: 'target_focus_unconfirmed', effect: 'refused' }) : ok({ effect: 'confirmed' })
    },
  }) })
  try {
    const options = { ...host.toolOptions({}, {}), gate }
    async function run(args: JsonObject) {
      const approval = broker.request(request(args))
      if (variant === 'manual') board.respondPermission('req', 'approve')
      expect(await approval).toBe('approve')
      return computerUse(args, context, options, abort.signal)
    }
    await run({ action: 'capture', app: 'Notes', mode: 'ax' })
    const args = { action: 'type', element: 1, text: 'ticket' }
    const result = run(args)
    if (variant === 'revoked' || variant === 'cancelled') {
      await expect(result).rejects.toThrow(/consent|abort|cancel/i)
      expect(inputs.map(r => r.delivery_mode)).toEqual(['background'])
    } else {
      expect(await result).toMatchObject({ ok: true, outcome: 'verified', message: expect.stringMatching(/foreground/i) })
      expect(inputs.map(r => [r.delivery_mode, r.text, r.window_id])).toEqual([['background', 'ticket', 8], ['foreground', 'ticket', 8]])
      await expect(computerUse(args, context, options)).rejects.toThrow(/fresh approval/)
    }
    expect(rechecked).toBe(true)
  } finally { await host.dispose() }
})

test.each(['Tab', 'type', 'extra click', 'keystroke', 'late click', 'changed field', 'shared shortcut', 'autonomous', 'multiple windows'] as const)(
  'keyboard recovery distinguishes the native Confirm click from takeover: %s', async variant => {
    const { gate, broker, context, board } = fixture(variant === 'autonomous')
    const counts = Array<number>(14).fill(1), sent: JsonObject[] = []
    const ok = (structuredContent: JsonObject): MCPToolCallResult => ({ content: [], structuredContent })
    const target = { pid: 7, window_id: 8 }
    let clicked = 0
    const port = new CuaBackend({
      isAvailable: () => true,
      callTool(name, args) {
        if (name === 'check_permissions') return ok({ accessibility: true, screen_recording: true })
        if (name === 'list_apps') return ok({ apps: [{ name: 'Notes', pid: 7, running: true, active: false }, { name: 'Editor', pid: 9, running: true, active: true }] })
        if (name === 'list_windows') {
          const win = { ...target, z_index: 2, bounds: { width: 400, height: 300 } }
          return ok({ windows: variant === 'multiple windows' ? [win, { ...win, window_id: 15, z_index: 1 }] : [win] })
        }
        if (name === 'get_window_state') return ok({ ...target, app_name: 'Notes', window_title: 'Draft',
          focused_element_index: variant === 'changed field' && sent.length ? 1 : 0,
          elements: [{ role: 'AXTextArea', element_index: 0 }, { role: 'AXTextField', element_index: 1 }] })
        sent.push(args)
        return args.delivery_mode === 'background' ? ok({ effect: 'refused', code: 'target_focus_unconfirmed' }) : ok({ effect: 'confirmed' })
      },
    })
    const session = new ComputerUseSession({ port, inputActivity: () => counts.join(':'), lastHidEventAt: () => clicked })
    async function run(inputs: JsonObject) {
      const approval = broker.request(request(inputs))
      if (variant !== 'autonomous') board.respondPermission('req', 'approve')
      expect(await approval).toBe('approve')
      return computerUse(inputs, context, { session, gate })
    }
    try {
      await run({ action: 'capture', app: 'Notes', mode: 'ax' })
      counts[0] = counts[1] = variant === 'extra click' ? 3 : 2
      if (variant === 'keystroke') counts[7] = 2
      clicked = performance.now() - (variant === 'late click' ? 500 : 0)
      const pending = run(variant === 'type' ? { action: 'type', text: 'memo' } : { action: 'key', key: variant === 'shared shortcut' ? 'command+v' : 'Tab' })
      if (variant === 'Tab' || variant === 'type' || variant === 'multiple windows') {
        expect(await pending).toMatchObject({ ok: true, outcome: 'verified' })
        const routes = variant === 'multiple windows' ? ['foreground'] : ['background', 'foreground']
        expect(sent).toEqual(routes.map(delivery_mode => ({ ...target, scope: 'window', delivery_mode, ...(variant === 'type' ? { text: 'memo' } : { key: 'tab' }) })))
      } else {
        await expect(pending).rejects.toThrow(variant === 'changed field' ? /Keyboard target changed/ : /activity/)
        expect(sent.map(args => args.delivery_mode)).toEqual(variant === 'shared shortcut' ? [] : ['background'])
      }
    } finally { await session.stop() }
  },
)

test.each(['during', 'after'] as const)('revocation %s focus_app cannot carry a foreground request into a new consent epoch', async when => {
  const { gate, state, broker, context } = fixture(true)
  const modes: unknown[] = []
  const ok = (structuredContent: JsonObject): MCPToolCallResult => ({ content: [], structuredContent })
  const host = new MacOSComputerUseHost({ platform: 'darwin', inputActivity: () => 'stable', createDriver: () => ({
    isAvailable: () => true,
    callTool(name, args) {
      if (name === 'check_permissions') return ok({ accessibility: true, screen_recording: true })
      if (name === 'list_windows') return ok({ windows: [{ pid: 7, window_id: 8, bounds: { width: 400, height: 300 } }] })
      if (name === 'list_apps') return ok({ apps: [{ name: 'Notes', pid: 7, running: true, active: true }] })
      if (name === 'get_window_state') return ok({ app_name: 'Notes', pid: 7, window_id: 8, window_title: 'Note', elements: [{ role: 'AXTextArea', element_index: 0 }] })
      if (name === 'bring_to_front') { if (when === 'during') state.epoch++ }
      else modes.push(args.delivery_mode)
      return ok({ effect: 'confirmed' })
    },
  }) })
  try {
    const options = { ...host.toolOptions({}, {}), gate }
    async function run(args: JsonObject) {
      expect(await broker.request(request(args))).toBe('approve')
      return computerUse(args, context, options)
    }
    const focus = run({ action: 'focus_app', app: 'Notes' })
    if (when === 'during') await expect(focus).rejects.toThrow(/consent/)
    else { await focus; state.epoch++ }
    await run({ action: 'capture', app: 'Notes', mode: 'ax' })
    await run({ action: 'key', key: 'Tab' })
    expect(modes).toEqual(['background'])
  } finally { await host.dispose() }
})

test('screen approval distinguishes foreground-capable input, explicit focus and observation', () => {
  expect(request({ action: 'type', text: 'exact' }).description).toMatch(/foreground/i)
  expect(request({ action: 'focus_app', app: 'Notes' }).description).toMatch(/foreground/i)
  expect(request({ action: 'capture', app: 'Notes' }).description).not.toMatch(/foreground/i)
})

test.each(['install', 'status', 'handoff'] as const)('revoking consent during %s stops on-demand permission setup', async phase => {
  const { gate, state, broker, context } = fixture(true)
  const calls: string[] = []
  const host = new MacOSComputerUseHost({
    platform: 'darwin', inputActivity: () => 'stable',
    ensureDriver: async () => { calls.push('install'); if (phase === 'install') state.enabled = false },
    readGrants: async () => { calls.push('status'); if (phase === 'status') state.enabled = false; return { accessibility: true, screen: false } },
    requestSetup: async (_path, _signal, checkConsent) => {
      calls.push('handoff'); state.enabled = false; checkConsent?.(); calls.push('show')
    },
  })
  try {
    const req = request({ action: 'capture', mode: 'ax' })
    expect(await broker.request(req)).toBe('approve')
    const pending = computerUse(req.inputs, context, { ...host.toolOptions({}, {}), gate })
    await expect(pending).rejects.toThrow(/^Client computer_use: Screen control consent changed/)
    expect(calls).toEqual(phase === 'install' ? ['install'] : phase === 'status' ? ['install', 'status'] : ['install', 'status', 'handoff'])
  } finally { await host.dispose() }
})

test.each(['focus', 'launch', 'scroll', 'capture_after'] as const)('production host stops at the revoked driver boundary: %s', async variant => {
  const { board, state, context } = fixture(true)
  let unreadable = false
  const gate = new ComputerUseGate(() => {
    // A single unreadable sample must latch, even if a best-effort capture catches the refusal.
    if (!unreadable) return state
    unreadable = false
    return { ...state, enabled: false }
  })
  const broker = gate.broker(board.permissionBroker('s'), 's', () => 'allow')
  const calls: string[] = []
  const ok = (structuredContent: JsonObject): MCPToolCallResult => ({ content: [], structuredContent })
  const host = new MacOSComputerUseHost({
    platform: 'darwin', inputActivity: () => 'stable',
    createDriver: () => ({
      isAvailable: () => true,
      async callTool(name, args) {
        calls.push(name === 'scroll' ? `scroll:${args.direction}` : name)
        if (name === 'check_permissions') return ok({ accessibility: true, screen_recording: true })
        if (name === 'list_windows') return ok({ windows: [{ pid: 7, window_id: 8, bounds: { width: 400, height: 300 } }] })
        if (name === 'get_window_state') return ok({ app_name: 'Notes', pid: 7, window_id: 8,
          elements: [{ role: 'AXScrollArea', element_index: 0, element_token: 'snapshot:0' }] })
        await Promise.resolve()
        if (name === 'list_apps') {
          if (variant === 'focus' || variant === 'launch') state.epoch++
          return ok({ apps: variant === 'launch' ? [] : [{ name: 'Notes', pid: 7, running: true, active: true }] })
        }
        if (name === 'scroll' && variant === 'scroll') state.enabled = false
        if (name === 'scroll' && variant === 'capture_after') unreadable = true
        return ok({ success: true })
      },
    }),
  })
  try {
    const options = host.toolOptions({}, {})
    if (!options) throw new Error('Missing host options')
    async function run(inputs: JsonObject) {
      expect(await broker.request(request(inputs))).toBe('approve')
      return computerUse(inputs, context, { ...options, gate })
    }
    if (variant === 'scroll' || variant === 'capture_after') {
      await run({ action: 'capture', mode: 'ax', app: 'Notes' })
      calls.length = 0
      await expect(run({ action: 'scroll', dy: 80, dx: variant === 'scroll' ? 40 : 0, capture_after: true })).rejects.toThrow(/outcome unknown/)
      expect(calls).toEqual(['list_apps', 'list_windows', 'scroll:down'])
    } else {
      await expect(run({ action: 'focus_app', app: 'Notes' })).rejects.toThrow(/Screen control/)
      expect(calls).toEqual(['check_permissions', 'list_apps'])
    }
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
test.each(['disabled', 'epoch', 'autonomous', 'owner', 'read error'] as const)('pending Confirm closes without an answer on revocation: %s', async variant => {
  const { board, state } = fixture()
  let owner = true, unreadable = false
  const polls = new Set<() => void>()
  const gate = new ComputerUseGate(() => {
    if (unreadable) throw new Error('consent unavailable')
    return state
  }, poll => { polls.add(poll); return () => polls.delete(poll) })
  const broker = gate.broker(board.permissionBroker('s'), 's', () => owner ? 'allow' : 'deny')
  const req = request(), turn = new AbortController()
  const pending = broker.request(req, turn.signal)
  expect(board.pendingPermissionIds()).toEqual(['req'])
  if (variant === 'disabled') state.enabled = false
  if (variant === 'epoch') state.epoch++
  if (variant === 'autonomous') state.autonomous = true
  if (variant === 'owner') owner = false
  if (variant === 'read error') unreadable = true
  for (const poll of polls) poll()
  expect(board.pendingPermissionIds()).toEqual([])
  expect(await pending).toBe('reject')
  expect(board.respondPermission('req', 'approve')).toBe(false)
  expect(turn.signal.aborted).toBe(false)
  expect(polls.size).toBe(0)
  expect(() => gate.consume(req.inputs, 's')).toThrow(/fresh approval/)
})
test('pending Confirm shares one consent read per tick and stops watching on answer, abort or session teardown', async () => {
  const { board, state } = fixture()
  let reads = 0
  const polls = new Set<() => void>()
  const gate = new ComputerUseGate(() => { reads++; return state }, poll => { polls.add(poll); return () => polls.delete(poll) })
  const broker = gate.broker(board.permissionBroker('s'), 's', () => 'allow')
  const turn = new AbortController()
  const first = broker.request(request(), turn.signal)
  const second = broker.request({ ...request(), requestId: 'other' })
  expect(polls.size).toBe(1)
  const before = reads
  for (const poll of polls) poll()
  expect(reads).toBe(before + 1)
  turn.abort()
  expect(await first).toBe('reject')
  expect(board.pendingPermissionIds()).toEqual(['other'])
  expect(polls.size).toBe(1)
  board.respondPermission('other', 'approve')
  expect(await second).toBe('approve')
  expect(polls.size).toBe(0)
  const third = broker.request(request())
  expect(polls.size).toBe(1)
  board.cancelSession('s')
  expect(await third).toBe('reject')
  expect(polls.size).toBe(0)
})
test('pending Confirm cleans up when a child card cannot be emitted after registration', async () => {
  const { board, state } = fixture()
  const polls = new Set<() => void>()
  const gate = new ComputerUseGate(() => state, poll => { polls.add(poll); return () => polls.delete(poll) })
  board.bind('parent', () => { throw new Error('disconnected') }, true)
  const broker = board.childComputerBroker('parent', 'child', gate)
  await expect(broker.request(request())).rejects.toThrow('disconnected')
  expect(board.pendingPermissionIds()).toEqual([])
  expect(polls.size).toBe(0)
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
