// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { Database } from 'bun:sqlite'
import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { autopilotStatus } from '../src/client/autopilot.js'
import { parseAutopilotView } from '../src/client/hubParsers.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { HubModelService } from '../src/daemon/hubModels.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import { LocalSuperagent, type LocalSuperagentHost } from '../src/daemon/localSuperagent.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { voiceReply } from '../src/daemon/voiceReply.js'
import { desktopVoiceModels } from '../src/desktop/main/voiceModels.js'
import { completeLlm, type LlmClient } from '../src/llms/client.js'
import type { JsonRpcPayload } from '../src/protocol/jsonRpc.js'
import { SocketDaemonClient } from './support/daemonHarness.js'
import { waitUntil } from './support/tempWorkspace.js'

const ok = (text: string) => ({ ok: true, text, tool_calls: [], usage: { input_tokens: 4, output_tokens: 3 } })

async function fixture(completeModel: LocalSuperagentHost['completeModel'], clock?: () => number) {
  const root = await mkdtemp(join(tmpdir(), 'live-voice-'))
  const databasePath = join(root, 'test.sqlite'), profiles = new ProfileStore(join(root, 'profiles.json'))
  profiles.save({ name: 'local', provider: 'openrouter', apiKey: 'fixture', baseUrl: 'https://example.invalid', model: 'offline-model', setActive: true })
  const events: JsonRpcPayload[] = []
  const agent = new LocalSuperagent({
    databasePath, profiles, completeModel, persona: 'Test assistant',
    listWorkspaces: () => [{ id: 'local', label: 'test', projectDir: root, sessions: [] }],
    callLocalRpc: async () => { throw new Error('No external runtime') },
    broadcast: (_, p) => events.push(p), ...(clock ? { clock } : {}),
  })
  expect(agent.open().live_voice).toBe(true)
  return {
    root, databasePath, events, agent,
    say: (id: string, text: string) => agent.send({ message_id: id, text, source: 'voice' }),
    done: (id: string) => waitUntil(() => events.some(p => p.kind === 'voice' && p.message_id === id && !!p.stop), 2000, 5),
    async close() { agent.close(); await rm(root, { recursive: true, force: true }) },
  }
}

test('targeted Stop revokes queued text and voice and an active snapshot without stopping an unrelated writer', async () => {
  const gate = Promise.withResolvers<void>(), signals: (AbortSignal | undefined)[] = []
  const f = await fixture(async (_params, signal) => {
    signals.push(signal)
    await gate.promise
    return ok('Finished.')
  })
  try {
    await f.agent.send({ text: 'Start a long job' })
    await waitUntil(() => signals.length === 1)
    for (const message_id of ['', null, 2, 'invalid id', 'not-here']) {
      expect(await f.agent.cancel({ message_id })).toEqual({ ok: true, cancelled: false })
    }
    await f.say('active-question', 'How is it going?')
    await waitUntil(() => signals.length === 2)
    await f.say('queued-question', 'What is happening?')
    await f.say('queued-work', 'Run the tests')
    expect(await f.agent.send({ text: 'Check the files', message_id: 'typed' })).toMatchObject({ accepted: true, message_id: 'typed' })
    await f.say('keep', 'Check the build')
    for (const message_id of ['queued-question', 'queued-work', 'typed', 'active-question']) {
      expect(await f.agent.cancel({ message_id })).toEqual({ ok: true, cancelled: true })
      expect(await f.agent.cancel({ message_id })).toEqual({ ok: true, cancelled: false })
    }
    expect(signals.map(s => s?.aborted)).toEqual([false, true])
    await f.done('queued-work'); await f.done('queued-question')
    gate.resolve(); await f.done('keep'); await f.done('active-question')
    expect(signals).toHaveLength(3)
    expect(f.events.filter(p => p.stop === 'cancelled').map(p => p.message_id).sort()).toEqual(['active-question', 'queued-question', 'queued-work'])
    expect(f.events.some(p => p.message_id === 'keep' && p.stop === 'completed')).toBe(true)
  } finally { gate.resolve(); await f.close() }
})

test('thread Stop covers both lanes and their queues, but not requests submitted after Stop', async () => {
  const gate = Promise.withResolvers<void>(), signals: (AbortSignal | undefined)[] = []
  const f = await fixture(async (_params, signal) => {
    signals.push(signal)
    await gate.promise
    return ok('Finished.')
  })
  try {
    await f.say('writer', 'Start the job')
    await waitUntil(() => signals.length === 1)
    await f.say('question', 'How is it going?')
    await waitUntil(() => signals.length === 2)
    await f.say('next', 'Run the tests'); await f.say('later', 'What is happening?')
    expect(await f.agent.cancel()).toEqual({ ok: true, cancelled: true })
    expect(signals.map(s => s?.aborted)).toEqual([true, true])
    await f.say('after', 'Review the report')
    gate.resolve(); await f.done('after'); await f.done('later')
    expect(signals).toHaveLength(3)
    expect(f.events.filter(p => p.stop === 'cancelled').map(p => p.message_id).sort()).toEqual(['later', 'next', 'question', 'writer'])
    expect(f.events.some(p => p.message_id === 'after' && p.stop === 'completed')).toBe(true)
  } finally { gate.resolve(); await f.close() }
})

test('Stop between submission and acknowledgment prevents dispatch', async () => {
  let calls = 0
  const f = await fixture(async () => { calls++; return ok('Unexpected') })
  try {
    const sent = f.say('race', 'Check the build')
    expect(await f.agent.cancel({ message_id: 'race' })).toEqual({ ok: true, cancelled: true })
    expect(await sent).toMatchObject({ accepted: false })
    await f.done('race')
    expect(calls).toBe(0)
  } finally { await f.close() }
})

test('desktop RPC blocks bare answers during a permission, waits for the tool boundary and accepts yes after resolution', async () => {
  const firstDelta = Promise.withResolvers<void>()
  const root = await mkdtemp(join(tmpdir(), 'v-'))
  const gate = Promise.withResolvers<void>()
  const profileStore = new ProfileStore(join(root, 'profiles.json'))
  profileStore.save({ name: 'local', provider: 'openrouter', apiKey: 'fixture', baseUrl: 'https://example.invalid', model: 'offline-model', setActive: true })
  const runtime = new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  const socketPath = join(root, 's')
  const interactions = new DaemonInteractionBoard()
  const server = new DaemonServer({
    runtime, interactions, socketPath, projectDirectory: root, profileStore, skillDirectories: [],
    localSuperagentDbPath: join(root, 'supervisor.sqlite'), localSuperagentPersona: 'Test assistant',
    eventJournal: { directory: join(root, 'events') }, autoTitle: false, autoSnapshotTurns: false,
    hubModelClientFactory: () => ({
      async *stream(request) {
        expect(request.model).toBe('offline-model')
        yield { content: 'I can hear you.' }
        firstDelta.resolve()
        await gate.promise
        yield { content: ' All done.', usage: { inputTokens: 5, outputTokens: 6 } }
      },
    }),
  })
  let client: SocketDaemonClient | undefined
  try {
    await server.start()
    client = await SocketDaemonClient.connect(socketPath)
    const events = () => client!.eventsOf('superagent_event').filter(e => e.kind === 'voice')
    expect(await client.call('superagent.open')).toMatchObject({ live_voice: true })
    const params = { text: 'Confirm you can hear me.', source: 'voice', message_id: 'sample' }
    expect(await client.call('superagent.send', { ...params, question_request_id: 'question' })).toMatchObject({ accepted: false })
    const permission = interactions.permissionBroker('task').request({
      requestId: 'approval', description: 'Write report', inputs: {},
      toolCall: { id: 'tool', type: 'function', function: { name: 'WriteFile', arguments: {} } },
    })
    for (const text of ['Yes.', 'No.', 'Approve.']) {
      expect(await client.call('superagent.send', { ...params, text })).toMatchObject({ accepted: false, approval_pending: true })
    }
    expect(await client.call('superagent.open')).toMatchObject({ messages: [], control: { usage: { modelCalls: 0 } } })
    expect(await client.call('superagent.send', params)).toMatchObject({ accepted: true, message_id: 'sample' })
    await firstDelta.promise
    expect(events()).toEqual([])
    gate.resolve()
    await waitUntil(() => events().some(e => e.stop === 'completed'))
    expect(events().map(e => e.sentence ?? e.stop)).toEqual(['I can hear you.', 'All done.', 'completed'])
    expect(await client.call('superagent.open')).toMatchObject({
      messages: [{ id: 'sample', source: 'voice' }, { text: 'I can hear you. All done.', causal_message_id: 'sample' }],
      control: { usage: { modelCalls: 1, tokens: 11 } },
    })
    expect(interactions.pendingPermissionIds()).toEqual(['approval'])
    interactions.respondPermission('approval', 'reject')
    await expect(permission).resolves.toBe('reject')
    expect(await client.call('superagent.send', { ...params, text: 'Yes.', message_id: 'after' })).toMatchObject({ accepted: true })
    await waitUntil(() => events().some(e => e.message_id === 'after' && e.stop === 'completed'))
  } finally { gate.resolve(); client?.close(); await server.stop(); await rm(root, { recursive: true, force: true }) }
})

test('idle social voice streams once in the writer, but a follow-up request keeps the tool boundary', async () => {
  const finish = Promise.withResolvers<void>()
  let calls = 0
  const f = await fixture(async (params, _signal, _media, onText) => {
    expect(params.model).toBe('offline-model')
    if (++calls === 1) {
      expect(params.tools).toEqual([])
      onText?.('Yes, I can'); onText?.(' hear you. How')
      await finish.promise
      onText?.(' can I help?')
      return ok('Yes, I can hear you. How can I help?')
    }
    expect(params.tools).toContainEqual(expect.objectContaining({ function: expect.objectContaining({ name: 'workspace_write' }) }))
    onText?.('Tentative preamble.')
    return ok('Final response.')
  })
  try {
    await f.say('hello', 'Can you hear me?')
    await waitUntil(() => f.events.some(p => p.sentence === 'Yes, I can hear you.'))
    expect(f.agent.open().working).toBe(true)
    finish.resolve(); await f.done('hello')
    await f.say('more', 'Hello, can you check my files?'); await f.done('more')
    expect(f.events.filter(p => p.sentence).map(p => p.sentence)).toEqual(['Yes, I can hear you.', 'How can I help?', 'Final response.'])
    expect(calls).toBe(2)
  } finally { finish.resolve(); await f.close() }
})

test('speech can be answered before the writer finishes, with separate causal replies and charged calls', async () => {
  const writer = Promise.withResolvers<void>(), first = Promise.withResolvers<void>(), finish = Promise.withResolvers<void>()
  let count = 0, aborted = false
  const f = await fixture(async (params, signal, _media, onText) => {
    count++
    if (count === 1) {
      expect(onText).toBeUndefined()
      signal?.addEventListener('abort', () => { aborted = true })
      first.resolve()
      await writer.promise
      return ok('Original done.')
    }
    expect(params.model).toBe('offline-model')
    expect(params.tools).toEqual([])
    expect(JSON.stringify(params.messages)).toContain('current_activity')
    expect(params.system).toContain('spoken English')
    onText?.('Still '); onText?.('working.'); onText?.(' One moment')
    await finish.promise
    onText?.('.')
    return ok('Still working. One moment.')
  })
  try {
    const original = await f.agent.send({ text: 'Start a long job' })
    await first.promise
    expect((await f.say('utterance', 'How is it going?')).message_id).toBe('utterance')
    await waitUntil(() => f.events.some(p => p.sentence === 'Still working.'), 1500, 5)
    expect(f.events.some(p => p.sentence === 'One moment.')).toBe(false)
    finish.resolve(); await f.done('utterance')
    expect(f.agent.open().working).toBe(true)
    expect(f.events.filter(p => p.kind === 'voice').map(p => p.sentence ?? p.stop)).toEqual(['Still working.', 'One moment.', 'completed'])
    expect(f.events.filter(p => p.kind === 'status').map(p => p.working)).toEqual([true])
    writer.resolve()
    await waitUntil(() => f.events.some(p => p.kind === 'status' && p.working === false), 1500, 5)
    const result = f.agent.open()
    expect(result.messages).toMatchObject([
      { id: original.message_id }, { id: 'utterance', source: 'voice' },
      { text: 'Still working. One moment.', causal_message_id: 'utterance' },
      { text: 'Original done.', causal_message_id: original.message_id },
    ])
    expect(aborted).toBe(false)
    expect(result.control).toMatchObject({ usage: { modelCalls: 2, tokens: 14 } })
    const db = new Database(f.databasePath, { readonly: true })
    try {
      expect(db.query("SELECT COUNT(*) AS n FROM local_superagent_audit WHERE action = 'superagent.control.reserve'").get()).toMatchObject({ n: 2 })
    } finally { db.close() }
    await f.agent.control({ paused: true })
    expect((await f.say('paused', 'What now?')).accepted).toBe(false)
    expect(count).toBe(2)
  } finally { writer.resolve(); finish.resolve(); await f.close() }
})

test('voice with Autopilot off leaves a card and partial speech, yes and a forged permission tool cannot act', async () => {
  let n = 0
  const f = await fixture(async params => {
    expect(JSON.stringify(params.tools)).not.toContain('answer_permission')
    n++
    if (n === 1) return { ...ok(''), tool_calls: [{ id: 'write', name: 'workspace_write', arguments: JSON.stringify({ workspace_id: 'local', path: 'proof.txt', content: 'unsafe' }) }] }
    if (n === 2) return ok('Please check the card.')
    return { ...ok(''), tool_calls: [{ id: 'bad', name: 'answer_permission', arguments: '{}' }] }
  })
  try {
    expect((await f.agent.send({ source: 'voice', partial: true, message_id: 'partial', text: 'Write a file' })).accepted).toBe(false)
    expect(n).toBe(0)
    await f.say('ask', 'Save the file.'); await f.done('ask')
    expect(f.agent.open().confirmations).toMatchObject([{ state: 'pending', tool: 'workspace.write' }])
    expect(f.events.filter(e => e.sentence).map(e => e.sentence)).toEqual([expect.stringMatching(/Autopilot is off.*Autopilot on the Superagent page.*Auto/), 'Please check the card.'])
    expect((await f.say('yes', 'Yes, approve that.')).accepted).toBe(false)
    expect((await f.say('again', 'Yeah, please do it.')).accepted).toBe(false)
    expect(n).toBe(2)
    await f.say('forged', 'Describe that action.'); await f.done('forged')
    expect(f.events.at(-1)).toMatchObject({ stop: 'denied' })
    expect(f.agent.open().confirmations).toMatchObject([{ state: 'pending', tool: 'workspace.write' }])
    expect(existsSync(join(f.root, 'proof.txt'))).toBe(false)
    // Only the separate card response can authorize this action. Verify
    // the actual message shape used by the desktop outcome announcement.
    const card = (f.agent.open().confirmations as { id: string }[])[0]!
    await f.agent.respond({ confirmation_id: card.id, decision: 'confirm' })
    expect(f.events).toContainEqual(expect.objectContaining({
      kind: 'message', message: expect.objectContaining({ role: 'system', causal_message_id: card.id, text: expect.stringMatching(/^Done:/u) }),
    }))
    expect(existsSync(join(f.root, 'proof.txt'))).toBe(true)
    expect((await f.agent.send({ source: 'voice', dot_id: 'child', text: 'go', message_id: 'no' })).accepted).toBe(false)
  } finally { await f.close() }
})

const tool = (name: string, args: Record<string, unknown>) => ({
  ...ok(''), tool_calls: [{ id: 'tool', name, arguments: JSON.stringify({ workspace_id: 'local', ...args }) }],
})
const save = (path: string) => tool('workspace_write', { path, content: 'verified' })
const enableAuto = (agent: LocalSuperagent) => agent.control({ autopilot: { enabled: true, mode: 'auto' } })

test('local controls persist one workspace separately and reject a malformed scope instead of enabling All', async () => {
  const f = await fixture(async () => ok('Unused'))
  try {
    await expect(f.agent.control({ autopilot: { workspace_id: '', enabled: true } })).rejects.toThrow()
    expect(f.agent.open().autopilot_settings).toMatchObject({ all: { active: false }, workspaces: [{ workspace_id: 'local', active: false }] })
    const changed = await f.agent.control({ autopilot: { workspace_id: 'local', enabled: true, mode: 'observe', instruction: 'Check the build.' } })
    expect(changed.autopilot_settings).toMatchObject({ all: { active: false }, workspaces: [{ workspace_id: 'local', active: true, mode: 'observe', instruction: 'Check the build.' }] })
    expect(f.agent.open().autopilot_settings).toEqual(changed.autopilot_settings)
    await f.agent.control({ autopilot: { workspace_id: 'local', enabled: false, mode: 'auto' } })
    const watch = await f.agent.control({ autopilot: { enabled: true, mode: 'observe' } })
    expect(watch.autopilot_settings).toMatchObject({ workspaces: [{ workspace_id: 'local', active: true, via_all: true, mode: 'observe' }] })
  } finally { await f.close() }
})

test('voice does what the page says in every state: untouched, All, own row, Watch only, off and expired', async () => {
  let step = 0, now = Date.now()
  const script = () => [save(`file-${step}`), ok('Finished.')]
  let queue = script()
  const f = await fixture(async () => queue.shift() ?? ok('Unexpected.'), () => now)
  const hour = () => new Date(now + 3_600_000).toISOString()
  type Change = Record<string, unknown> | 'expire'
  const states: readonly [changes: readonly Change[], page: string][] = [
    [[], 'off'],
    [[{ enabled: true, mode: 'auto' }], 'auto'],
    [[{ workspace_id: 'local', enabled: true, mode: 'observe' }], 'observe'],
    [[{ enabled: false }], 'observe'],
    [[{ workspace_id: 'local', enabled: true, mode: 'auto' }], 'auto'],
    [[{ workspace_id: 'local', enabled: false }], 'off'],
    [[{ workspace_id: 'local', enabled: true, expires_at: hour() }], 'auto'],
    [['expire'], 'off'],
  ]
  try {
    for (const [changes, page] of states) {
      for (const change of changes) { if (change === 'expire') now += 2 * 3_600_000; else await f.agent.control({ autopilot: change }) }
      step++; queue = script()
      const view = parseAutopilotView(f.agent.open().autopilot_settings)!
      expect([step, autopilotStatus(view.workspaces[0]!)]).toEqual([step, page as 'off'])
      await f.say(`say-${step}`, 'Save the file.'); await f.done(`say-${step}`)
      expect([step, existsSync(join(f.root, `file-${step}`))]).toEqual([step, page === 'auto'])
    }
    expect(f.events.filter(e => typeof e.sentence === 'string' && e.sentence.includes('Autopilot is off')).map(e => e.message_id)).toEqual(['say-1'])
  } finally { await f.close() }
})

test('an Autopilot change reaches every open window once, with the settings the page reads', async () => {
  const f = await fixture(async () => ok('Unused'))
  try {
    await f.agent.control({ autopilot: { enabled: true, mode: 'auto' } })
    const sent = f.events.filter(e => e.kind === 'autopilot')
    expect(sent).toHaveLength(1)
    expect(sent[0]!.autopilot_settings).toEqual(f.agent.open().autopilot_settings)
  } finally { await f.close() }
})

test('voice explains off once across multiple actions and utterances, and Watch only never starts a write', async () => {
  const script = [save('one'), save('two'), ok('Review the cards.'), save('three'), ok('Review it.'), save('four'), ok('Watch only.')]
  const f = await fixture(async () => script.shift() ?? ok('Unexpected.'))
  try {
    for (const id of ['one', 'two', 'watch']) {
      if (id === 'watch') await f.agent.control({ autopilot: { enabled: true, mode: 'observe' } })
      await f.say(id, 'Write the requested files.'); await f.done(id)
    }
    const hints = f.events.filter(e => typeof e.sentence === 'string' && e.sentence.includes('Autopilot is off'))
    expect(hints).toHaveLength(1)
    expect(hints[0]?.message_id).toBe('one')
    expect(f.agent.open().confirmations).toMatchObject(Array.from({ length: 4 }, () => ({ state: 'pending' })))
    expect(['one', 'two', 'three', 'four'].some(p => existsSync(join(f.root, p)))).toBe(false)
  } finally { await f.close() }
})

test('ordinary spoken answers and explicit requests reach the model unchanged with no pending decision', async () => {
  const calls: string[] = []
  const f = await fixture(async params => {
    calls.push(JSON.stringify(params.messages))
    return ok('Understood.')
  })
  const answers = ['Yes.', 'No!', 'Okay.', 'Sure.', 'Do it.', 'Approve.', 'Go ahead.', 'Confirm.', 'Allow.', 'Reject.']
  const requests = ['Go ahead and run the tests.', 'Yes, run the tests.', 'Confirm the tests passed.', 'Allow retries.', 'Reject the duplicate.']
  try {
    for (const [index, text] of [...answers, ...requests].entries()) {
      const id = 'reply-' + index
      expect(await f.say(id, text)).toMatchObject({ accepted: true, message_id: id })
      await f.done(id)
      expect(calls).toHaveLength(index + 1)
      expect(calls.at(-1)).toContain(text)
      expect(f.agent.open().messages).toContainEqual(expect.objectContaining({ id, role: 'user', source: 'voice', text }))
    }
  } finally { await f.close() }
})

test('go ahead with a new request uses normal Auto admission and leaves the original risky card pending', async () => {
  const script = [tool('propose_risky_action', {
    operation: 'service.control', target: 'hub.status', expected_revision: 'current', details: 'Inspect service status',
  }), ok('Review the card.'), save('report.txt'), ok('Report saved.')]
  const f = await fixture(async () => script.shift() ?? ok('Unexpected.'))
  try {
    await enableAuto(f.agent)
    await f.say('risk', 'Inspect the service.'); await f.done('risk')
    const card = (f.agent.open().confirmations as { id: string }[])[0]!
    expect(card).toMatchObject({ state: 'pending', tool: 'risk.execute' })
    for (const text of ['Yes.', 'No.', 'Approve.', 'Go ahead.', 'Please confirm that.']) {
      expect(await f.say('blocked', text)).toMatchObject({ accepted: false, approval_pending: true })
    }
    expect(script).toHaveLength(2)
    expect((await f.say('write', 'Go ahead and write report.txt.')).accepted).toBe(true)
    await f.done('write')
    expect(await Bun.file(join(f.root, 'report.txt')).text()).toBe('verified')
    expect(f.agent.open().confirmations).toContainEqual(expect.objectContaining({ id: card.id, tool: 'risk.execute', state: 'pending' }))
    expect(f.agent.open().control).toMatchObject({ usage: { modelCalls: 4, actions: 1 } })
  } finally { await f.close() }
})

test('yes during a buffered question waits for the writer, sees the question and can perform ordinary work', async () => {
  const gate = Promise.withResolvers<void>()
  const question = 'Want me to save the results?'
  const calls: JsonRpcPayload[] = []
  const f = await fixture(async (params, _signal, _media, onText) => {
    calls.push(params)
    if (calls.length === 1) {
      onText?.(question)
      await gate.promise
      return ok(question)
    }
    return calls.length === 2 ? save('results.txt') : ok('Saved.')
  })
  try {
    await enableAuto(f.agent)
    await f.say('ask', 'What is next?')
    await waitUntil(() => calls.length === 1)
    expect(f.events.some(p => p.sentence === question)).toBe(false)
    expect((await f.say('yes', 'Yes.')).accepted).toBe(true)
    expect(f.events.some(p => p.message_id === 'yes' && String(p.sentence).includes('queued'))).toBe(true)
    expect(calls).toHaveLength(1)
    gate.resolve()
    await f.done('yes')
    const history = JSON.stringify(calls[1]?.messages)
    expect(history).not.toContain('current_activity')
    expect(calls[1]?.system).toContain('Speech never confirms a card or grants permission.')
    expect(history).toContain(question)
    expect(history.indexOf('Yes.')).toBeGreaterThan(history.indexOf(question))
    expect(calls[1]?.tools).toContainEqual(expect.objectContaining({ function: expect.objectContaining({ name: 'workspace_write' }) }))
    expect(await Bun.file(join(f.root, 'results.txt')).text()).toBe('verified')
  } finally { gate.resolve(); await f.close() }
})

test('voice Auto announces and executes an ordinary action, keeps risk on a card and ignores yes', async () => {
  const script = [save('proof.txt'), ok('Saved.'), tool('propose_risky_action', {
    operation: 'service.control', target: 'hub.status', expected_revision: 'current', details: 'Inspect service status',
  }), ok('Review the card.')]
  const f = await fixture(async () => script.shift() ?? ok('Unexpected.'))
  try {
    await enableAuto(f.agent)
    await f.say('save', 'Write proof.txt.'); await f.done('save')
    expect(await Bun.file(join(f.root, 'proof.txt')).text()).toBe('verified')
    expect(f.events.filter(p => p.kind === 'voice' && p.message_id === 'save').map(p => p.sentence ?? p.stop)).toEqual([
      "I'm going to write workspace file proof.txt.", 'Saved.', 'completed',
    ])
    await f.say('risk', 'Check the service.'); await f.done('risk')
    expect((await f.say('accept', 'Yes.')).accepted).toBe(false)
    expect(f.agent.open().confirmations).toContainEqual(expect.objectContaining({ state: 'pending', tool: 'risk.execute' }))
    expect(f.events.filter(p => p.kind === 'voice' && p.message_id === 'risk' && p.sentence).map(p => p.sentence)).toEqual(['Review the card.'])
    expect(f.agent.open().control).toMatchObject({ usage: { modelCalls: 4, actions: 1 } })
  } finally { await f.close() }
})

test('voice and typed actions both wait for confirmation when another person is in context', async () => {
  const script = [save('voice.txt'), ok('Check the card.'), save('typed.txt'), ok('Another card.')]
  const f = await fixture(async () => script.shift() ?? ok('Unexpected.'))
  try {
    await enableAuto(f.agent)
    // Insert another participant into the private history without widening the local RPC.
    const db = new Database(f.databasePath)
    try {
      db.run(`INSERT INTO hub_supervisor_messages(id, thread_id, role, text, author_id, source, created_at)
        SELECT 'other', id, 'user', 'Hello', 'other-person', 'text', 1 FROM hub_supervisor_threads
        WHERE owner_id='local-owner' AND kind='private' AND id NOT LIKE 'autopilot:%' LIMIT 1`)
    } finally { db.close() }
    expect(f.agent.open().messages).toContainEqual(expect.objectContaining({ id: 'other' }))
    await f.say('spoken', 'Write voice.txt.'); await f.done('spoken')
    await f.agent.send({ text: 'Write typed.txt.' })
    await waitUntil(() => script.length === 0 && !f.agent.open().working)
    expect(f.agent.open().confirmations).toMatchObject([{ state: 'pending' }, { state: 'pending' }])
    expect(['typed.txt', 'voice.txt'].some(path => existsSync(join(f.root, path)))).toBe(false)
  } finally { await f.close() }
})

test('spoken work queues in order behind the writer while questions remain tool-free', async () => {
  const gate = Promise.withResolvers<void>(), started = Promise.withResolvers<void>()
  const calls: string[] = []
  const f = await fixture(async params => {
    const history = JSON.stringify(params.messages)
    if (!calls.length) { calls.push('writer'); started.resolve(); await gate.promise; return ok('Original complete.') }
    if (history.includes('current_activity')) {
      expect(params.tools).toEqual([])
      calls.push('question')
      return ok('Still busy.')
    }
    const messages = params.messages as { role: string; content: string }[]
    if (messages.at(-1)?.role === 'tool') return ok('Done.')
    const last = messages.findLast(m => m.role === 'user' && m.content.includes('(spoken)'))?.content ?? ''
    if (last.includes('one.txt')) { expect(history).not.toContain('two.txt'); calls.push('one'); return save('one.txt') }
    if (last.includes('two.txt')) { calls.push('two'); return save('two.txt') }
    return ok('Done.')
  })
  try {
    await enableAuto(f.agent)
    await f.agent.send({ text: 'Start a job' }); await started.promise
    await f.say('one', 'Please write one.txt.')
    await f.say('two', 'Can you write two.txt?')
    await f.say('question', 'How is it going?'); await f.done('question')
    expect(calls).toEqual(['writer', 'question'])
    expect(f.events.filter(p => String(p.sentence).includes('queued')).map(p => p.message_id)).toEqual(['one', 'two'])
    expect(existsSync(join(f.root, 'one.txt'))).toBe(false)
    gate.resolve()
    await f.done('one'); await f.done('two')
    expect(calls).toEqual(['writer', 'question', 'one', 'two'])
    for (const id of ['one', 'two']) {
      expect(await Bun.file(join(f.root, id + '.txt')).text()).toBe('verified')
      expect(f.agent.open().messages).toContainEqual(expect.objectContaining({ causal_message_id: id, text: 'Done.' }))
    }
  } finally { gate.resolve(); await f.close() }
})

test('a spoken question gets one bounded internal slot when both shared completion slots are busy', async () => {
  const hold = Promise.withResolvers<void>(), release = Promise.withResolvers<void>()
  const f = await fixture((params, signal, media, onText) => models.complete({}, params, signal, media, onText))
  const profiles = new ProfileStore(join(f.root, 'profiles.json'))
  const models: HubModelService = new HubModelService({
    profiles, fetchModels: async () => ({}), reasoningLevels: async () => { throw new Error('No effort') },
    createClient: () => ({
      async complete() { await hold.promise; return { content: 'Done.', toolCalls: [] } },
      async *stream(request) {
        expect(request.tools).toBeUndefined()
        yield { content: 'Still running.' }
        await release.promise
      },
    }),
  })
  const req = { profile: 'local', model: 'offline-model', system: '', messages: [{ role: 'user', content: 'Another call' }] }
  try {
    await f.agent.send({ text: 'Start work.' })
    const other = models.complete({}, req)
    await waitUntil(() => models.inFlight === 2)
    expect(await models.complete({}, { ...req, voice: true })).toMatchObject({ code: 'busy' })
    await f.say('ask', 'What are you doing?')
    await waitUntil(() => f.events.some(p => p.sentence === 'Still running.'))
    expect(models.inFlight).toBe(3)
    expect(await models.complete({}, req, undefined, undefined, () => {})).toMatchObject({ code: 'busy' })
    release.resolve(); await f.done('ask')
    expect(models.inFlight).toBe(2)
    expect(f.agent.open().working).toBe(true)
    hold.resolve(); await other
    await waitUntil(() => !f.agent.open().working && models.inFlight === 0)
  } finally { hold.resolve(); release.resolve(); await f.close() }
})

test('cancelling an announced voice command aborts the active workspace run through the existing turn path', async () => {
  const f = await fixture(async () => tool('workspace_run', { command: 'bun', args: ['run', 'wait.ts'] }))
  try {
    await Bun.write(join(f.root, 'wait.ts'), `await Bun.write('running', 'yes'); await Bun.sleep(2000); await Bun.write('finished', 'yes')`)
    await enableAuto(f.agent)
    await f.say('run', 'Run the command.')
    await waitUntil(() => existsSync(join(f.root, 'running')), 1500)
    expect(f.events.some(p => String(p.sentence).includes('run workspace command'))).toBe(true)
    expect(await f.agent.cancel()).toMatchObject({ cancelled: true })
    await f.done('run')
    expect(f.events.some(p => p.stop === 'cancelled')).toBe(true)
    expect(existsSync(join(f.root, 'finished'))).toBe(false)
    expect(f.agent.open().confirmations).toContainEqual(expect.objectContaining({ tool: 'workspace.run', state: 'failed' }))
  } finally { await f.close() }
})

test('voice stream collects tools and usage but never speaks thinking, code or raw tool calls', async () => {
  const events: JsonRpcPayload[] = [], sink = voiceReply('a', p => events.push(p))
  const client: LlmClient = {
    async complete() { throw new Error('prefer streaming') },
    async *stream() {
      yield { thinking: 'secret' }
      yield { content: '**Working**. ' }
      expect(events).toHaveLength(0)
      yield { content: 'Nearly there.' }
      yield { toolCalls: [{ id: 'id', type: 'function', function: { name: 'tasks_list', arguments: {} } }], usage: { inputTokens: 10, outputTokens: 2 } }
    },
  }
  const result = await completeLlm(client, { model: 'test', messages: [] }, undefined, { onText: sink.onText })
  sink.onBoundary(result.content, false)
  sink.onText('Going to read more.')
  sink.onBoundary('Going to read more.', false)
  sink.onAction('Read more files')
  sink.onBoundary('Done. ' + '```ts\nprivate()\n```', true)
  expect(events.map(p => p.sentence)).toEqual(['Working on it.', 'Done.'])
  expect(result.toolCalls).toHaveLength(1)
  expect(result.usage).toMatchObject({ inputTokens: 10, outputTokens: 2 })
})

test('closing the last preflight aborts downloads while another waiting surface keeps them alive', async () => {
  const root = await mkdtemp(join(tmpdir(), 'voice-prepare-'))
  let active: AbortSignal | undefined
  const models = desktopVoiceModels(root, async (_, init) => {
    const signal = init.signal!
    active = signal
    return new Promise<Response>((_, reject) => signal.addEventListener('abort', () => reject(signal.reason)))
  })
  try {
    const pending = models.prepare(1)
    expect(models.prepare(2)).toBe(pending)
    await waitUntil(() => !!active)
    models.cancel(1)
    expect(active?.aborted).toBe(false)
    models.cancel(2)
    await expect(pending).rejects.toThrow()
    expect(active?.aborted).toBe(true)
  } finally { await models.close(); await rm(root, { recursive: true, force: true }) }
})

test('the Electron protocol cannot initiate downloads, traverse directories, or proxy arbitrary URLs', async () => {
  const models = desktopVoiceModels(tmpdir())
  try {
    for (const url of ['https://example.invalid', 'xerxes-voice://local/voice-models/../../secret', 'xerxes-voice://other/voice-models/model.onnx', 'xerxes-voice://local/voice-models/onnx-community/silero-vad/resolve/main/onnx/model.onnx']) {
      expect((await models.serve(new Request(url))).status).toBe(404)
    }
    expect(models.progress().loaded).toBe(0)
  } finally { await models.close() }
})
