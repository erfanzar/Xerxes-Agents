// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { LlmDelta } from '../src/llms/client.js'
import { PersonalizationStore } from '../src/memory/personalization.js'
import { ComputerUseGate } from '../src/streaming/permissions.js'
import { InMemoryDaemonClient, withSocketDaemon, type SocketDaemonContext } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const session_key = 'native-control'
const submit = { session_key, text: 'Use the dummy tool', personalization_input: true }

function fixture(autonomous: boolean, check: (ctx: SocketDaemonContext, calls: string[]) => Promise<void>) {
  const interactions = new DaemonInteractionBoard()
  const gate = new ComputerUseGate(() => ({ enabled: true, autonomous, epoch: 1 }))
  const tools = new ToolRegistry()
  const calls: string[] = []
  tools.register({ type: 'function', function: { name: 'computer_use', description: 'Offline stub', parameters: { type: 'object', properties: {} } } }, (inputs, context) => {
    const grant = gate.consume(inputs, context.sessionId)
    calls.push(grant.localConfirmAt === undefined ? 'automatic' : 'confirmed')
    return 'done'
  })
  let rounds = 0
  const runner = new AgentTurnRunner({
    model: 'offline', permissionMode: 'accept-all', interactions, computerUseGate: gate,
    toolRegistry: tools, tools: tools.definitions(), toolExecutor: tools,
    llm: { async *stream(): AsyncGenerator<LlmDelta> {
      if (!rounds++) yield { toolCalls: [{ id: 'stub', type: 'function', function: { name: 'computer_use', arguments: { action: 'key', key: 'Tab' } } }] }
      else yield { content: 'Done' }
    } },
  })
  return withTempDir(root => withSocketDaemon(ctx => check(ctx, calls), {
    runner, runtimeOptions: { interactions, model: 'offline' },
    serverOptions: { interactions, personalization: { store: new PersonalizationStore(root, root), authenticate: proof => proof === 'owner' } },
  }))
}

test('session-owned Desktop: only the initiating lease can answer a native computer_use request', () => fixture(false, async ({ client, connectClient, dir }, calls) => {
  const init = { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' }
  expect(await client.init(session_key, init)).toMatchObject({ personalization_supported: true })
  await client.call('connection.lease')
  const observer = await connectClient()
  await observer.init(session_key, init)
  await client.call('turn.submit', submit)
  const { request_id, inputs, description, reason } = await client.nextEvent('approval_request')
  expect(inputs).toEqual({ action: 'key', key: 'Tab' })
  expect(reason).toMatch(/foreground/)
  expect(description).toContain(String(reason))
  expect(await observer.nextEvent('approval_request')).toMatchObject({ request_id, tool_name: 'computer_use', allow_permanent: false })
  const answer = { request_id, response: 'approve' }
  expect(await observer.call('permission_response', answer)).toMatchObject({ ok: false })
  expect(calls).toEqual([])
  expect(await client.call('permission_response', answer)).toEqual({ ok: true })
  expect(await observer.nextEvent('approval_response')).toMatchObject({ request_id })
  await client.nextEvent('turn_end')
  expect(calls).toEqual(['confirmed'])
  expect(await client.call('permission_response', answer)).toMatchObject({ ok: false })
}))

test.each([false, true])('unverified native socket (including SSH forwards) requires an explicit decision, session-owned=%p', sessionOwned => fixture(true, async ({ client, dir }, calls) => {
  await client.init(session_key, { project_dir: dir, session_owned_turns: sessionOwned })
  if (sessionOwned) await client.call('connection.lease')
  await client.call('turn.submit', { ...submit, userAuthored: true, localOwnerTurn: true, nativeSocketTurn: true })
  const first = await client.next(frame => frame.params?.type === 'approval_request' || frame.params?.type === 'turn_end')
  expect(calls).toEqual([])
  expect(first.params?.type).toBe('approval_request')
  expect(await client.call('permission_response', { request_id: first.params?.payload?.request_id, response: 'approve' })).toEqual({ ok: true })
  await client.nextEvent('turn_end')
  expect(calls).toEqual(['confirmed'])
}))

test('a pending TUI confirmation follows its lease only to another native socket', () => fixture(true, async ({ client, dir, server, connectClient }, calls) => {
  const init = { project_dir: dir, session_owned_turns: true }
  const { session_id } = await client.init(session_key, init)
  const { token } = await client.call('connection.lease')
  await client.call('turn.submit', { session_key, text: submit.text })
  const { request_id } = await client.nextEvent('approval_request')
  const remote = new InMemoryDaemonClient(server)
  const answer = { request_id, response: 'approve' }
  try {
    const reclaim = () => remote.callRaw('connection.lease', { token, project_dir: dir })
    const attached = 'Connection lease is already attached to another transport.'
    expect((await reclaim()).error).toMatchObject({ code: -32000, message: attached })
    client.socket.end()
    // The local close event can precede the daemon's close handler. Wait only for
    // that specific lease conflict to clear; never retry the approval itself.
    const deadline = performance.now() + 2_000
    let lease = await reclaim()
    while (lease.error?.code === -32000 && lease.error.message === attached && performance.now() < deadline) {
      await Bun.sleep(5)
      lease = await reclaim()
    }
    expect(lease.error).toBeUndefined()
    expect(lease.result).toMatchObject({ ok: true })
    expect(await remote.call('permission_response', answer)).toMatchObject({ ok: false })
    expect(calls).toEqual([])
  } finally { remote.close() }
  const resumed = await connectClient()
  expect(await resumed.call('connection.lease', { token, project_dir: dir })).toMatchObject({ ok: true })
  await resumed.init(session_key, { ...init, resume_session_id: session_id })
  expect(await resumed.call('permission_response', answer)).toEqual({ ok: true })
  await resumed.nextEvent('turn_end')
  expect(calls).toEqual(['confirmed'])
}))

test('non-socket transport cannot claim native authority with a lease or composer flags', () => fixture(true, async ({ server, dir }, calls) => {
  const remote = new InMemoryDaemonClient(server)
  try {
    await remote.init(session_key, { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' })
    await remote.call('connection.lease')
    await remote.call('turn.submit', { ...submit, nativeSocketTurn: true })
    const first = await remote.next(frame => frame.params?.type === 'approval_request' || frame.params?.type === 'turn_end')
    expect(calls).toEqual([])
    expect(first.params?.type).toBe('turn_end')
  } finally { remote.close() }
}))

test('verified private Desktop composer can still use opt-in autonomy', () => fixture(true, async ({ client, dir }, calls) => {
  await client.init(session_key, { project_dir: dir, session_owned_turns: true, personalization_proof: 'owner' })
  await client.call('connection.lease')
  await client.call('turn.submit', submit)
  await client.nextEvent('turn_end')
  expect(client.eventsOf('approval_request')).toEqual([])
  expect(calls).toEqual(['automatic'])
}))
