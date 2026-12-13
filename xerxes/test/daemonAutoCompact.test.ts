// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { createCompactionAgent } from '../src/agents/compactionAgent.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { compactMessagesIfNeeded, compactionCompletionPort, DEFAULT_AUTO_COMPACT_THRESHOLD, lazyCompactionCompletionPort } from '../src/daemon/compactionRunner.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type TurnRunner } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import type { FetchImplementation, LlmClient, LlmDelta } from '../src/llms/client.js'
import { seedModelsDev } from './fixtures/modelsDev.js'
import { InMemoryDaemonClient, eventFrame, type DaemonRpcFrame } from './support/daemonHarness.js'
import { deferred, waitUntil, withTempDir } from './support/tempWorkspace.js'

seedModelsDev()

const notificationWith = (text: string) => (f: DaemonRpcFrame) =>
  f.method === 'event' && f.params?.type === 'notification' && String(f.params?.payload?.body ?? '').includes(text)

const summaryStream = (content: string): Response =>
  new Response('data: ' + JSON.stringify({ choices: [{ delta: { content }, finish_reason: 'stop' }] }) + '\n\ndata: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } })

const contextOverflowResponse = (): Response =>
  new Response(JSON.stringify({ error: { message: "This model's maximum context length is 128000 tokens", code: 'context_length_exceeded' } }), { status: 400 })

function scriptedOpenAiFetch(requests: Array<Record<string, unknown>>, respond: (call: number) => Response = () => summaryStream('durable auto-compact summary')): FetchImplementation {
  return async (input, init) => {
    const url = typeof input === 'string' ? input : input.toString()
    if (!url.includes('/chat/completions')) return new Response(JSON.stringify({ error: 'unexpected endpoint' }), { status: 404 })
    requests.push(typeof init?.body === 'string' ? (JSON.parse(init.body) as Record<string, unknown>) : {}); return respond(requests.length)
  }
}

function seedTranscript(runtime: InMemoryDaemonRuntime, sessionKey: string): void {
  const session = runtime.sessionStatus(sessionKey); if (!session) throw new Error('session must exist before seeding')
  const filler = 'transcript filler '.repeat(300)
  session.messages.push(
    { role: 'user', content: `first request ${filler}` }, { role: 'assistant', content: `first answer ${filler}` }, { role: 'user', content: 'second request' },
    { role: 'assistant', content: 'second answer' }, { role: 'user', content: 'third request' }, { role: 'assistant', content: 'third answer' },
  )
}

function seedLargeTranscript(runtime: InMemoryDaemonRuntime, sessionKey: string, tokens: number): void {
  const session = runtime.sessionStatus(sessionKey); if (!session) throw new Error('session must exist before seeding')
  session.messages.push({ role: 'user', content: 'word '.repeat(Math.ceil(tokens / 1.25)) }, { role: 'assistant', content: 'acknowledged' })
}

interface CompactionHarnessOptions {
  readonly baseUrl?: string; readonly compactionSettingsFile?: boolean; readonly contextLimit?: number; readonly fetch?: FetchImplementation
  readonly model?: string; readonly profileName?: string; readonly provider?: string; readonly runner?: TurnRunner
  readonly runtimeSettings?: Record<string, unknown>; readonly sessionKey: string; readonly threshold?: number
}

interface CompactionHarness {
  readonly client: InMemoryDaemonClient; readonly connectClient: (key?: string) => InMemoryDaemonClient; readonly dir: string
  readonly runtime: InMemoryDaemonRuntime; readonly server: DaemonServer; submit(text?: string): Promise<void>
}

async function withCompactionDaemon(label: string, options: CompactionHarnessOptions, body: (h: CompactionHarness) => Promise<void>): Promise<void> {
  await withTempDir(async dir => {
    const model = options.model ?? 'gpt-4', provider = options.provider ?? 'openai', profileName = options.profileName ?? 'openai-test'
    const baseUrl = options.baseUrl ?? 'https://api.openai.test', profileStore = new ProfileStore(join(dir, 'profiles.json'))
    profileStore.save({ name: profileName, apiKey: 'fake-api-key', baseUrl, model, provider, setActive: true })
    if (options.contextLimit !== 0) profileStore.replaceModelCapabilities(profileName, { [model]: { context_limit: options.contextLimit ?? 128_000 } })
    const runtime = new InMemoryDaemonRuntime(options.runner, {
      currentProjectDirectory: dir, model, runtimeSettings: { base_url: baseUrl, provider, ...(options.runtimeSettings ?? {}) },
      sessionDirectory: join(dir, 'sessions'),
    })
    const server = new DaemonServer({
      ...(options.threshold === undefined ? {} : { autoCompactThreshold: options.threshold }), autoTitle: false, cronLeasePath: join(dir, 'cron.lease'),
      ...(options.compactionSettingsFile ? { compactionSettingsFile: join(dir, 'compaction.json') } : {}),
      socketPath: join(dir, 'daemon.sock'), runtime, profileStore,
    })
    const nativeFetch = globalThis.fetch
    if (options.fetch) globalThis.fetch = Object.assign(options.fetch, { preconnect: nativeFetch.preconnect }) as typeof globalThis.fetch
    const clients: InMemoryDaemonClient[] = []
    const connectClient = (key = options.sessionKey) => { const c = new InMemoryDaemonClient(server, key); clients.push(c); return c }
    const client = connectClient()
    try {
      await client.call('initialize', { session_key: options.sessionKey, project_dir: dir }); await client.next(eventFrame('init_done')); await client.next(eventFrame('status_update'))
      const submit = async (text = 'hello') => {
        const before = client.eventsOf('turn_end').length; await client.call('turn.submit', { text })
        await waitUntil(() => client.eventsOf('turn_end').length > before)
      }
      await body({ client, connectClient, dir, runtime, server, submit })
    } finally { globalThis.fetch = nativeFetch; for (const c of clients) c.close(); await server.stop() }
  }, `xerxes-bun-${label}-`)
}

test('forced compaction summarizes tool-heavy transcripts instead of silently no-oping', async () => {
  const bigTool = 'x'.repeat(20_000), tc = (id: string) => ({ id, type: 'function', function: { name: 'ReadFile', arguments: '{}' } })
  const messages = [
    { role: 'system', content: 'system prompt' }, { role: 'user', content: 'please inspect the repo' },
    { role: 'assistant', content: 'reading files', tool_calls: [tc('c1')] }, { role: 'tool', tool_call_id: 'c1', content: bigTool },
    { role: 'assistant', content: 'more reading', tool_calls: [tc('c2')] }, { role: 'tool', tool_call_id: 'c2', content: bigTool },
    { role: 'assistant', content: 'still reading', tool_calls: [tc('c3')] }, { role: 'tool', tool_call_id: 'c3', content: bigTool },
    { role: 'user', content: 'what did you find?' }, { role: 'assistant', content: 'here is the summary so far' },
  ]
  let completionCalls = 0
  const compacted = await createCompactionAgent({ model: 'gpt-4', completion: () => { completionCalls += 1; return 'REAL LLM SUMMARY' } }).summarizeMessages(messages)
  expect(completionCalls).toBe(1); const serialized = JSON.stringify(compacted); expect(serialized).toContain('REAL LLM SUMMARY')
  expect(serialized.length).toBeLessThan(JSON.stringify(messages).length)
})

test('daemon auto-compacts before submitting a turn once usage crosses the threshold', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact', { fetch: scriptedOpenAiFetch(requests), sessionKey: 'auto-compact', threshold: 0.01 }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'auto-compact'); await submit(); const notice = await client.next(notificationWith('auto-compacting')); expect(String(notice.params?.payload?.body ?? '')).toContain('%')
    const completed = await client.next(notificationWith('Auto-compacted'))
    expect(completed.params?.payload).toMatchObject({ category: 'history', type: 'compaction', payload: { automatic: true, tokens_after: expect.any(Number), tokens_before: expect.any(Number) } })
    await client.next(eventFrame('turn_begin')); expect(requests.length).toBe(1)
    expect(String((requests[0] as { messages?: Array<{ content?: unknown }> })?.messages?.[0]?.content ?? '')).toContain('CONTEXT TO SUMMARIZE')
    const session = runtime.sessionStatus('auto-compact'); expect(session?.metadata.last_compaction).toBeDefined(); expect(JSON.stringify(session?.messages ?? [])).toContain('durable auto-compact summary')
  })
})

test('pre-turn auto-compaction reaches OpenRouter for a vendor-prefixed model id', async () => {
  const requests: Array<Record<string, unknown>> = [], model = 'mistralai/mistral-large-4-0'
  await withCompactionDaemon('autocompact-vendor', {
    baseUrl: 'https://openrouter.test/api/v1', fetch: scriptedOpenAiFetch(requests), model, profileName: 'openrouter', provider: 'openrouter', sessionKey: 'vendor-model', threshold: 0.01,
  }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'vendor-model'); const session = runtime.sessionStatus('vendor-model'); if (!session) throw new Error('session missing')
    session.model = model; session.metadata.provider_profile = 'openrouter'; await submit(); await client.next(notificationWith('auto-compacting')); await client.next(notificationWith('Auto-compacted'))
    expect(requests.length).toBe(1); expect(requests[0]).toMatchObject({ model })
    expect(JSON.stringify(session.messages)).toContain('durable auto-compact summary')
  })
})

test('cancel during pre-turn auto-compaction prevents the admitted turn from launching', async () => {
  const compactionStarted = deferred(), releaseCompaction = deferred(); let runnerCalls = 0
  try {
    await withCompactionDaemon('autocompact-cancel', {
      fetch: async () => { compactionStarted.resolve(); await releaseCompaction.promise; return summaryStream('summary') },
      runner: { async *run(): AsyncGenerator<DaemonEvent> { runnerCalls += 1; yield { type: 'text_part', payload: { text: 'must not run' } } } },
      sessionKey: 'cancel-before-launch', threshold: 0.01,
    }, async ({ client, runtime }) => {
      seedTranscript(runtime, 'cancel-before-launch'); await client.call('turn.submit', { text: 'hello' }); await compactionStarted.promise; expect(await client.call('turn.cancel')).toEqual({ ok: true }); releaseCompaction.resolve()
      expect((await client.next(eventFrame('turn_end'))).params?.payload).toMatchObject({ cancelled: true, unstarted: true }); expect(runnerCalls).toBe(0)
      expect(runtime.sessionStatus('cancel-before-launch')).toMatchObject({ activeTurnId: '', cancelRequested: true, status: 'idle' })
    })
  } finally { releaseCompaction.resolve() }
})

test('disconnect during pre-turn auto-compaction does not start an ownerless turn', async () => {
  const compactionStarted = deferred(), releaseCompaction = deferred(); let runnerCalls = 0
  try {
    await withCompactionDaemon('autocompact-disconnect', {
      fetch: async () => { compactionStarted.resolve(); await releaseCompaction.promise; return summaryStream('summary') },
      runner: { async *run(): AsyncGenerator<DaemonEvent> { runnerCalls += 1; yield { type: 'text_part', payload: { text: 'must not run' } } } },
      sessionKey: 'disconnecting', threshold: 0.01,
    }, async ({ client, runtime }) => {
      seedTranscript(runtime, 'disconnecting'); await client.call('turn.submit', { text: 'hello' }); await compactionStarted.promise; client.close(); await Bun.sleep(25); releaseCompaction.resolve(); await Bun.sleep(50); expect(runnerCalls).toBe(0); expect(runtime.sessionStatus('disconnecting')?.activeTurnId).toBe('')
    })
  } finally { releaseCompaction.resolve() }
})

test('a second submit cannot wait behind compaction and launch after its owner disconnects', async () => {
  const compactionStarted = deferred(), releaseCompaction = deferred(), submitted: string[] = []
  try {
    await withCompactionDaemon('autocompact-double-submit', {
      fetch: async () => { compactionStarted.resolve(); await releaseCompaction.promise; return summaryStream('summary') },
      runner: { async *run(_s, text): AsyncGenerator<DaemonEvent> { submitted.push(text); yield { type: 'text_part', payload: { text } } } },
      sessionKey: 'double', threshold: 0.01,
    }, async ({ client, runtime }) => {
      seedTranscript(runtime, 'double'); await client.call('turn.submit', { text: 'first' }); await compactionStarted.promise
      await client.call('turn.submit', { text: 'second' }); client.close(); await Bun.sleep(25); releaseCompaction.resolve(); await Bun.sleep(50)
      expect(submitted).toEqual([]); expect(runtime.sessionStatus('double')?.activeTurnId).toBe('')
    })
  } finally { releaseCompaction.resolve() }
})

test('a submit serialized behind manual compaction keeps its newly appended prompt', async () => {
  const compactionStarted = deferred(), releaseCompaction = deferred()
  try {
    await withCompactionDaemon('compact-prompt-race', {
      fetch: async () => { compactionStarted.resolve(); await releaseCompaction.promise; return summaryStream('summary') },
      sessionKey: 'prompt-race', threshold: 0.01,
    }, async ({ client, connectClient, dir, runtime }) => {
      const submitter = connectClient('prompt-race'); await submitter.call('initialize', { session_key: 'prompt-race', project_dir: dir })
      await submitter.next(eventFrame('init_done')); await submitter.next(eventFrame('status_update')); seedTranscript(runtime, 'prompt-race')
      const compressing = client.call('session.compress'); await compactionStarted.promise
      await submitter.call('turn.submit', { text: 'new prompt must survive' }); releaseCompaction.resolve(); await compressing; await submitter.next(eventFrame('turn_end'))
      expect(JSON.stringify(runtime.sessionStatus('prompt-race')?.messages ?? [])).toContain('new prompt must survive')
    })
  } finally { releaseCompaction.resolve() }
})

test('manual compaction does not restore stale idle status over a live turn', async () => {
  const compactionStarted = deferred(), releaseCompaction = deferred(), releaseTurn = deferred()
  try {
    await withCompactionDaemon('compact-status-race', {
      fetch: async () => { compactionStarted.resolve(); await releaseCompaction.promise; return summaryStream('summary') },
      runner: { async *run(): AsyncGenerator<DaemonEvent> { await releaseTurn.promise; yield { type: 'text_part', payload: { text: 'done' } } } },
      sessionKey: 'status-race',
    }, async ({ client, runtime }) => {
      seedTranscript(runtime, 'status-race'); const compressing = client.call('session.compress'); await compactionStarted.promise
      const liveTurn = runtime.submitTurn('status-race', 'live', () => undefined); await Bun.sleep(10)
      expect(runtime.sessionStatus('status-race')?.status).toBe('working'); releaseCompaction.resolve(); await compressing
      expect(runtime.sessionStatus('status-race')?.status).toBe('working'); releaseTurn.resolve(); await liveTurn
    })
  } finally { releaseCompaction.resolve(); releaseTurn.resolve() }
})

test('Settings saves the auto-compact threshold, applies it, refuses nonsense and returns to the default', () =>
  withCompactionDaemon('compaction-settings', { compactionSettingsFile: true, contextLimit: 0, sessionKey: 'settings' }, async ({ client, runtime }) => {
    expect(await client.call('compaction.settings.get')).toMatchObject({ ok: true, threshold: 0.6, label: '60%', default_threshold: 0.6, default_label: '60%', saved: false })
    expect(await client.call('compaction.settings.save', { threshold: '400k' })).toMatchObject({ threshold: 400_000, label: '400K tokens', saved: true })
    expect(runtime.status().auto_compact_threshold).toBe(400_000); const refused = await client.callRaw('compaction.settings.save', { threshold: 'whenever' })
    expect(refused.error?.message ?? JSON.stringify(refused.result)).toContain('auto_compact_threshold')
    expect(runtime.status().auto_compact_threshold).toBe(400_000)
    expect(await client.call('compaction.settings.save', { threshold: null })).toMatchObject({ threshold: 0.6, label: '60%', saved: false })
    expect(runtime.status().auto_compact_threshold).toBeUndefined()
  }))

test('default auto-compaction threshold is 60% of the prompt budget', () => { expect(DEFAULT_AUTO_COMPACT_THRESHOLD).toBe(0.6) })

test('daemon leaves small transcripts alone under the default 60% threshold', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-off', { fetch: scriptedOpenAiFetch(requests), sessionKey: 'small-transcript' }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'small-transcript'); await submit(); await client.next(eventFrame('turn_begin')); expect(requests.length).toBe(0); expect(runtime.sessionStatus('small-transcript')?.metadata.last_compaction).toBeUndefined()
  })
})

test('context accounting prices tool_calls, so a tool-heavy session compacts before it overflows', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-toolcalls', { fetch: scriptedOpenAiFetch(requests, () => summaryStream('tool summary')), sessionKey: 'tool-heavy', threshold: 0.3 }, async ({ client, runtime, submit }) => {
    const session = runtime.sessionStatus('tool-heavy'); if (!session) throw new Error('session must exist before seeding')
    const writeCall = (id: string) => ({ id, type: 'function', function: { name: 'WriteFile', arguments: JSON.stringify({ patch: 'word '.repeat(15_000) }) } })
    session.messages.push(
      { role: 'user', content: 'rewrite the module' }, { role: 'assistant', content: '', tool_calls: [writeCall('call-1')] },
      { role: 'tool', tool_call_id: 'call-1', content: 'written' }, { role: 'assistant', content: '', tool_calls: [writeCall('call-2')] },
      { role: 'tool', tool_call_id: 'call-2', content: 'written' }, { role: 'assistant', content: '', tool_calls: [writeCall('call-3')] },
      { role: 'tool', tool_call_id: 'call-3', content: 'written' }, { role: 'user', content: 'and now the tests' }, { role: 'assistant', content: 'on it' },
    )
    expect(Number((await client.call('session.usage')).context_used ?? 0)).toBeGreaterThan(40_000); await submit(); await client.next(notificationWith('Auto-compacted')); expect(requests).toHaveLength(1)
  })
})

test('a compaction call that overflows the window retries with a smaller summary budget', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-overflow', {
    fetch: scriptedOpenAiFetch(requests, call => call === 1 ? contextOverflowResponse() : summaryStream('second-try summary')), sessionKey: 'overflow', threshold: 0.01,
  }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'overflow'); await submit(); await client.next(notificationWith('Auto-compacted')); expect(requests).toHaveLength(2)
    expect(requests[0]?.max_tokens).toBe(8_192); expect(requests[1]?.max_tokens).toBe(4_096)
    expect(JSON.stringify(runtime.sessionStatus('overflow')?.messages ?? [])).toContain('second-try summary')
  })
})

test('a response holding no text is permanent and is never retried', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-shape', {
    fetch: scriptedOpenAiFetch(requests, () => new Response(JSON.stringify({ choices: [{ message: {} }] }))), sessionKey: 'bad-shape', threshold: 0.01,
  }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'bad-shape'); await submit(); await client.next(notificationWith('Auto-compaction skipped')); expect(requests).toHaveLength(1)
    expect(runtime.sessionStatus('bad-shape')?.metadata.last_compaction).toBeUndefined()
  })
})

test('auto-compaction stops after three consecutive failures instead of retrying every turn', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-loop', { fetch: scriptedOpenAiFetch(requests, () => contextOverflowResponse()), sessionKey: 'looping', threshold: 0.01 }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'looping'); await submit(); await waitUntil(() => client.frames.filter(notificationWith('Auto-compaction skipped')).length >= 1)
    await submit(); await waitUntil(() => client.frames.filter(notificationWith('Auto-compaction skipped')).length >= 2); await submit(); const bail = await client.next(notificationWith('further turns are paused'))
    expect(String(bail.params?.payload?.body ?? '')).toContain('/compact'); const callsBeforeBail = requests.length; expect(callsBeforeBail).toBe(9); await submit(); expect(requests).toHaveLength(callsBeforeBail)
    expect(runtime.sessionStatus('looping')?.metadata.last_compaction_failure).toMatchObject({ failures: 3 })
    expect(client.frames.filter(eventFrame('turn_begin'))).toHaveLength(0)
  })
})

test('a disabled threshold still warns once as the prompt budget fills', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-warn', {
    fetch: scriptedOpenAiFetch(requests, () => summaryStream('unused')), contextLimit: 8_192, model: 'moonshot-v1-8k',
    runtimeSettings: { auto_compact_threshold: 0, max_tokens: 2_048 }, sessionKey: 'warned',
  }, async ({ client, runtime, submit }) => {
    seedLargeTranscript(runtime, 'warned', 6_000); await submit(); const warning = await client.next(notificationWith('auto-compaction is disabled'))
    expect(String(warning.params?.payload?.body ?? '')).toContain('6,144'); expect(requests).toHaveLength(0); await submit(); expect(client.frames.filter(notificationWith('auto-compaction is disabled'))).toHaveLength(1)
  })
})

test('runtime setting auto_compact_threshold = 0 disables auto-compaction', async () => {
  const requests: Array<Record<string, unknown>> = []
  await withCompactionDaemon('autocompact-zero', {
    fetch: scriptedOpenAiFetch(requests), runtimeSettings: { auto_compact_threshold: 0 }, sessionKey: 'disabled', threshold: 0.01,
  }, async ({ client, runtime, submit }) => {
    seedTranscript(runtime, 'disabled'); await submit(); await client.next(eventFrame('turn_begin')); expect(requests.length).toBe(0); expect(runtime.sessionStatus('disabled')?.metadata.last_compaction).toBeUndefined()
  })
})

test('a stalled compaction provider hits the injected deadline instead of hanging', async () => {
  const deadlineMs = 25
  const never: LlmClient = { stream: () => (async function* stuck(): AsyncGenerator<LlmDelta> { await new Promise<void>(() => undefined); yield { content: '' } })() }
  const expectTimeout = (error: unknown): void => { expect(error).toBeInstanceOf(Error); expect((error as Error).name).toBe('TimeoutError') }
  const port = compactionCompletionPort(never, 'gpt-4', deadlineMs), startedAt = Date.now(); let timeoutError: unknown
  try { await port({ prompt: 'CONTEXT TO SUMMARIZE', maxTokens: 32, stream: false, temperature: 0 }) } catch (error) { timeoutError = error }
  expect(timeoutError).toBeDefined(); expectTimeout(timeoutError); expect(Date.now() - startedAt).toBeLessThan(2_000)
  const lazy = lazyCompactionCompletionPort(() => never, 'gpt-4', deadlineMs); let lazyError: unknown
  try { await lazy.port({ prompt: 'CONTEXT TO SUMMARIZE', maxTokens: 32, stream: false, temperature: 0 }) } catch (error) { lazyError = error }
  await lazy.close(); expectTimeout(lazyError); const filler = 'transcript filler '.repeat(40)
  const outcome = await compactMessagesIfNeeded({
    completion: port, messages: [{ role: 'user', content: `first ${filler}` }, { role: 'assistant', content: `second ${filler}` }], model: 'gpt-4', reason: 'auto-compact',
  })
  expect(outcome.compacted).toBe(false)
  if (!outcome.compacted) { expect(outcome.reason).toBe('failed'); expect(String(outcome.error ?? '').length).toBeGreaterThan(0) }
})

test('compaction completion still succeeds under a generous deadline', async () => {
  let calls = 0
  const port = compactionCompletionPort({ async *stream() { calls += 1; yield { content: 'short summary', usage: { inputTokens: 4, outputTokens: 2 } } } }, 'gpt-4', 5_000)
  expect(await port({ prompt: 'CONTEXT TO SUMMARIZE', maxTokens: 32, stream: false, temperature: 0 })).toBe('short summary'); expect(calls).toBe(1)
})

test('external compaction cancellation releases a noncooperative provider promptly', async () => {
  const controller = new AbortController(), started = deferred()
  const client: LlmClient = { stream: () => (async function* () { started.resolve(); await new Promise<void>(() => undefined); yield { content: 'never' } })() }
  const pending = compactionCompletionPort(client, 'gpt-4', 60_000, controller.signal)({ prompt: 'CONTEXT TO SUMMARIZE', maxTokens: 32, stream: false, temperature: 0 })
  await started.promise; controller.abort(); await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
})

test('already aborted lazy compaction does not construct its provider', async () => {
  const controller = new AbortController(); controller.abort(); let constructions = 0
  const lazy = lazyCompactionCompletionPort(() => { constructions += 1; throw new Error('provider must not be constructed') }, 'gpt-4', 5_000, controller.signal)
  await expect(lazy.port({ prompt: 'CONTEXT', maxTokens: 32, stream: false, temperature: 0 })).rejects.toMatchObject({ name: 'AbortError' }); await lazy.close(); expect(constructions).toBe(0)
})

test('external compaction cancellation does not retry with a smaller summary budget', async () => {
  const controller = new AbortController(), started = deferred(); let calls = 0
  const client: LlmClient = { stream: () => { calls += 1; return (async function* () { started.resolve(); await new Promise<void>(() => undefined); yield { content: 'never' } })() } }
  const filler = 'transcript filler '.repeat(40)
  const pending = compactMessagesIfNeeded({
    completion: compactionCompletionPort(client, 'gpt-4', 60_000, controller.signal),
    messages: [{ role: 'user', content: `first ${filler}` }, { role: 'assistant', content: `second ${filler}` }], model: 'gpt-4', reason: 'auto-compact', summaryBudgets: [32, 16],
  })
  await started.promise; controller.abort(); expect((await pending).compacted).toBe(false); expect(calls).toBe(1)
})

test('a timed-out compaction retries with smaller input chunks even with one summary budget', async () => {
  const requests: number[] = []
  const messages = [
    { role: 'user', content: 'FIRST-MARKER ' + 'Important older work and command output. '.repeat(8000) },
    { role: 'assistant', content: 'Recent answer.' }, { role: 'user', content: 'Continue the unfinished task.' },
  ]
  const original = structuredClone(messages)
  const outcome = await compactMessagesIfNeeded({
    model: 'gpt-6-astra', maxContextTokens: 264_000, reason: 'test', summaryBudgets: [1024], messages,
    completion: request => {
      requests.push(request.prompt.length); if (requests.length === 1) throw new Error('The operation timed out.')
      if (requests.length === 2) expect(request.prompt.length).toBeLessThan(requests[0]! / 2); return 'Summary preserving unfinished work.'
    },
  })
  expect(outcome.compacted).toBe(true); expect(requests.length).toBeGreaterThan(2); expect(messages).toEqual(original)
})

test('compaction collects the stream with explicit low effort instead of a buffered completion', async () => {
  const port = compactionCompletionPort({
    async complete() { throw new Error('Buffered completion must not be used') },
    async *stream(request) { expect(request.thinking).toEqual({ effort: 'low' }); yield { content: 'First part. ' }; yield { content: 'Remaining work.', finishReason: 'stop' } },
  }, 'gpt-6-astra', 1000)
  expect(await port({ prompt: 'Summarize', maxTokens: 2048, stream: false, temperature: 0 })).toBe('First part. Remaining work.')
})

test('compaction never stores an incomplete streamed summary', async () => {
  const port = compactionCompletionPort({ async *stream() { yield { content: 'partial summary', finishReason: 'length' } } }, 'gpt-6-astra', 1000)
  await expect(port({ prompt: 'Summarize', maxTokens: 32, stream: false, temperature: 0 })).rejects.toThrow('summary did not finish')
})

test('compaction discards a truncated draft and regenerates once with a wider output window', async () => {
  const budgets: (number | undefined)[] = []
  const port = compactionCompletionPort({
    async *stream(request) {
      budgets.push(request.maxTokens)
      if (budgets.length === 1) { yield { content: 'partial summary that must not be retained', finishReason: 'length' as const }; return }
      yield { content: 'complete summary', finishReason: 'stop' as const }
    },
  }, 'k3.1-pro', 1000)
  await expect(port({ prompt: 'Summarize', maxTokens: 32, stream: false, temperature: 0 })).resolves.toBe('complete summary')
  expect(budgets).toEqual([32, 64_000])
})
