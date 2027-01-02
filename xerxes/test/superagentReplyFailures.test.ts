// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, spyOn, test } from 'bun:test'
import { Database } from 'bun:sqlite'
import { chmod } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore, type ProviderProfile } from '../src/bridge/profiles.js'
import { HubModelService } from '../src/daemon/hubModels.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { createCompactionClient } from '../src/daemon/serverHelpers.js'
import type { StatusSnapshot } from '../src/hub/supervisor/digests.js'
import { completeLlm, type LlmClient, type LlmCompletion, type LlmDelta } from '../src/llms/client.js'
import { ModelSilenceError, withSilenceLimit } from '../src/llms/silenceLimit.js'
import { closeModelUsageLedger, openModelUsageLedger } from '../src/runtime/modelUsageLedger.js'
import { disposeAll, tempDir } from './hubHarness.js'
import { T0, makeRunner, makeWorld, scriptedModel, type World } from './hubSupervisorHarness.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'

afterEach(async () => { closeModelUsageLedger(); await disposeAll() })

const CANNED = 'Here is what the Hub shows'
const snapshot: StatusSnapshot = {
  tasks: [{
    workspace_id: 'w1', session_id: 's2', workspace_label: 'One', title: 'Second task', status: 'working', agents_total: 2, agents_active: 0,
    pending_human_count: 0, goal_objective: '', updated_at: new Date(T0 - 30_000).toISOString(), stale: false,
  }],
  attention: [],
}
const status = { read: () => snapshot }
const ask = (world: World, text = 'ye') => {
  const alice = world.user('alice')
  world.threads.access('shared', alice)
  const { message } = world.threads.append({ threadId: 'shared', role: 'user', text, author: { id: 'alice', name: 'ALICE' } })
  return { threadId: 'shared', requester: alice, causalMessageId: message.id }
}
const messages = (world: World, role: 'xerxes' | 'system') => world.threads.messagesFor('shared', 'alice').filter(m => m.role === role).map(m => m.text)
const serviceFor = (client: LlmClient) => {
  const profile = { name: 'work', provider: 'openai', model: 'gpt-5.1', api_key: '', base_url: '' } as ProviderProfile
  return new HubModelService({
    profiles: { get: () => profile, list: () => [{ ...profile, active: true }] }, fetchModels: async () => ({}),
    reasoningLevels: async () => { throw new Error('unused') }, createClient: () => client,
  })
}
const request = { profile: 'work', model: 'gpt-5.1', system: 'x', messages: [{ role: 'user', content: 'hi' }], tools: [] }

describe('a reply that failed is never passed off as an answer', () => {
  test('an empty reply is asked for again, and the second answer is the one posted', async () => {
    const world = makeWorld(), scripted = scriptedModel([{ text: '', toolCalls: [] }, { text: 'On it.', toolCalls: [] }])
    const result = await makeRunner(world, scripted.model, { status }).enqueue(ask(world))
    expect(scripted.requests).toHaveLength(2)
    expect(result.stop).toBe('completed')
    expect(messages(world, 'xerxes')).toEqual(['On it.'])
  })

  test('two empty replies are reported as a failure, not answered with the status list', async () => {
    const world = makeWorld(), scripted = scriptedModel([{ text: '', toolCalls: [] }])
    const result = await makeRunner(world, scripted.model, { status }).enqueue(ask(world))
    expect(scripted.requests).toHaveLength(2)
    expect(result.stop).toBe('model_error')
    expect(messages(world, 'xerxes')).toEqual([])
    expect(messages(world, 'system').join('\n')).toContain('empty reply')
    expect(messages(world, 'system').join('\n')).not.toContain(CANNED)
  })

  test('a declined request is not sent again, and the reason given is shown', async () => {
    const world = makeWorld(), scripted = scriptedModel([{ text: 'Half', toolCalls: [], finishReason: 'refusal', refusal: 'Blocked by the safety classifiers.' }])
    const result = await makeRunner(world, scripted.model, { status }).enqueue(ask(world))
    expect(scripted.requests).toHaveLength(1)
    expect(result.stop).toBe('model_error')
    expect(messages(world, 'xerxes')).toEqual([])
    expect(messages(world, 'system').join('\n')).toContain('declined')
    expect(messages(world, 'system').join('\n')).toContain('Blocked by the safety classifiers.')
  })

  test('an answer from the fallback model says which model gave it', async () => {
    const world = makeWorld(), scripted = scriptedModel([{ text: 'It is idle.', toolCalls: [], finishReason: 'stop', answeredBy: 'claude-opus-5-5' }])
    await makeRunner(world, scripted.model, { status }).enqueue(ask(world))
    const [posted] = messages(world, 'xerxes')
    expect(posted).toStartWith('It is idle.'); expect(posted).toContain('claude-opus-5-5')
  })

  test('a schedule that is declined every time says so once, and one with nothing to say stays quiet', async () => {
    const world = makeWorld(), { threadId, requester } = ask(world)
    const wake = { threadId, requester, trigger: { kind: 'autopilot' as const, text: 'Scheduled observation.' } }
    const declined = makeRunner(world, scriptedModel([{ text: '', toolCalls: [], finishReason: 'refusal', refusal: 'Blocked.' }]).model, { status })
    await declined.enqueue(wake); await declined.enqueue(wake)
    expect(messages(world, 'system')).toHaveLength(1); expect(messages(world, 'system')[0]).toContain('declined')
    await makeRunner(world, scriptedModel([{ text: '', toolCalls: [] }]).model, { status }).enqueue(wake)
    expect(messages(world, 'xerxes')).toEqual([])
  })

  test('a cut-off reply is asked for again, and the complete answer is the only one posted', async () => {
    const world = makeWorld()
    const scripted = scriptedModel([{ text: "I'm looking for those research findings", toolCalls: [], finishReason: 'length' }, { text: 'Found them all.', toolCalls: [], finishReason: 'stop' }])
    await makeRunner(world, scripted.model, { status }).enqueue(ask(world))
    expect(messages(world, 'xerxes')).toEqual(['Found them all.'])
  })

  test('a reply cut off twice is kept but clearly marked incomplete', async () => {
    const world = makeWorld(), scripted = scriptedModel([{ text: 'Half of an answ', toolCalls: [], finishReason: 'length' }])
    await makeRunner(world, scripted.model, { status }).enqueue(ask(world))
    expect(scripted.requests).toHaveLength(2)
    const [posted] = messages(world, 'xerxes')
    expect(posted).toStartWith('Half of an answ')
    expect(posted).toContain('incomplete')
  })
})

describe('the model call between Superagent and the provider', () => {
  test('the reason a reply ended reaches the caller', async () => {
    const reply: LlmCompletion = { content: 'Half', toolCalls: [], finishReason: 'refusal', declined: { explanation: 'Blocked.' }, answeredBy: 'other' }
    const client: LlmClient = { async *stream() {}, complete: async () => reply }
    const result = await serviceFor(client).complete({}, request)
    expect(result).toMatchObject({ ok: true, text: 'Half', finish_reason: 'refusal', refusal: 'Blocked.', answered_by: 'other' })
  })

  test('a silent call is tried once more, and both calls are logged without any text', async () => {
    const path = join(await tempDir('superagent-usage-'), 'usage.sqlite')
    openModelUsageLedger(path)
    let calls = 0
    const client: LlmClient = { async *stream() {}, complete: async () => {
      calls += 1
      if (calls === 1) throw new ModelSilenceError(180_000)
      return { content: 'Here.', toolCalls: [], finishReason: 'stop', usage: { inputTokens: 5, outputTokens: 2, cacheReadTokens: 3, cacheCreationTokens: 4 } }
    } }
    expect(await serviceFor(client).complete({}, request)).toMatchObject({ ok: true, text: 'Here.' })
    expect(calls).toBe(2)
    closeModelUsageLedger()
    const db = new Database(path, { readonly: true })
    try {
      expect(db.query('SELECT model, profile, outcome, text_chars FROM calls ORDER BY rowid').all()).toEqual([
        { model: 'gpt-5.1', profile: 'work', outcome: 'silent', text_chars: 0 }, { model: 'gpt-5.1', profile: 'work', outcome: 'stop', text_chars: 5 },
      ])
      expect(db.query('SELECT input_tokens, output_tokens, cache_read_tokens, cache_write_tokens FROM rounds').all()).toEqual([
        { input_tokens: 5, output_tokens: 2, cache_read_tokens: 3, cache_write_tokens: 4 },
      ])
    } finally { db.close() }
  })

  test('a model that stays silent twice is reported as a timeout', async () => {
    let calls = 0
    const client: LlmClient = { async *stream() {}, complete: async () => { calls += 1; throw new ModelSilenceError(180_000) } }
    const result = await serviceFor(client).complete({}, request)
    expect(result).toMatchObject({ ok: false, code: 'timeout' })
    expect(String(result.error)).toContain('stopped responding')
    expect(calls).toBe(2)
  })

  test('a slow stream that keeps sending outlives the silence limit; a quiet one is stopped and aborted', async () => {
    const slow = async function* (): AsyncGenerator<LlmDelta> { for (let i = 0; i < 6; i += 1) { await Bun.sleep(50); yield i < 5 ? {} : { content: 'done' } } }
    const seen: LlmDelta[] = []
    for await (const delta of withSilenceLimit(slow, 200)) seen.push(delta)
    expect(seen.at(-1)).toEqual({ content: 'done' })

    let inner: AbortSignal | undefined
    const quiet = (signal: AbortSignal) => { inner = signal; return (async function* (): AsyncGenerator<LlmDelta> { await new Promise(() => {}) })() }
    await expect((async () => { for await (const _ of withSilenceLimit(quiet, 30)) { /* Never reached. */ } })()).rejects.toBeInstanceOf(ModelSilenceError)
    expect(inner?.aborted).toBe(true)
  })

  test('Desktop Superagent retries a reply that was cut off', async () => {
    const root = await tempDir('superagent-desktop-'), profiles = new ProfileStore(join(root, 'profiles.json'))
    profiles.save({ name: 'work', provider: 'openrouter', apiKey: 'test-key', baseUrl: 'https://openrouter.ai/api/v1', model: 'anthropic/claude-sonnet-4', setActive: true })
    const script: LlmCompletion[] = [{ content: 'Looking for those findings', toolCalls: [], finishReason: 'length' }, { content: 'Found them all.', toolCalls: [], finishReason: 'stop' }]
    const server = new DaemonServer({
      skillDirectories: [], socketPath: join(root, 'daemon.sock'), projectDirectory: root, profileStore: profiles, autoTitle: false, autoSnapshotTurns: false,
      runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') }),
      eventJournal: { directory: join(root, 'events') }, localSuperagentDbPath: join(root, 'superagent.sqlite'), localSuperagentPersona: 'Test persona',
      hubModelClientFactory: () => ({ async *stream() {}, complete: async () => script.shift() ?? { content: 'Unexpected call', toolCalls: [] } }),
    })
    const client = new InMemoryDaemonClient(server, 'desktop')
    try {
      await client.call('superagent.open', {})
      await client.call('superagent.send', { text: 'ye' })
      let answers: string[] = []
      for (let i = 0; i < 400 && answers.length === 0; i += 1) {
        await Bun.sleep(10)
        const opened = await client.call('superagent.open', {})
        answers = (opened.messages as { role: string; text: string }[]).filter(m => m.role === 'xerxes').map(m => m.text)
      }
      expect(answers).toEqual(['Found them all.'])
    } finally { client.close(); await server.stop() }
  })

  test('the provider wrapper adds no time limit of its own', async () => {
    const cli = join(await tempDir('superagent-claude-'), 'claude')
    const lines = [
      { type: 'stream_event', event: { type: 'message_start', message: { usage: { input_tokens: 1, output_tokens: 0 } } } },
      { type: 'stream_event', event: { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'hello' } } },
      { type: 'stream_event', event: { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } } },
      { type: 'stream_event', event: { type: 'message_stop' } },
      { type: 'result', is_error: false, result: 'hello', usage: { input_tokens: 1, output_tokens: 1 } },
    ]
    await Bun.write(cli, `#!/bin/sh\ncat >/dev/null\ncat <<'EOF'\n${lines.map(l => JSON.stringify(l)).join('\n')}\nEOF\n`)
    await chmod(cli, 0o755)
    const previous = process.env.CLAUDE_CODE_CLI
    process.env.CLAUDE_CODE_CLI = cli
    const limits = spyOn(AbortSignal, 'timeout')
    try {
      const client = createCompactionClient('claude-code/opus', undefined, {})
      const result = await completeLlm(client, { model: 'claude-code/opus', messages: [{ role: 'user', content: 'hi' }] }, undefined, { timeoutMs: Number.POSITIVE_INFINITY })
      expect(result.content).toBe('hello')
      expect(limits.mock.calls.map(([ms]) => ms)).not.toContain(180_000)
    } finally {
      limits.mockRestore()
      if (previous === undefined) delete process.env.CLAUDE_CODE_CLI
      else process.env.CLAUDE_CODE_CLI = previous
    }
  })
})
