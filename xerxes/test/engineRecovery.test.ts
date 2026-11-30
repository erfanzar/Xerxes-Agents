// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import type { DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import type { LlmClient, LlmDelta } from '../src/llms/client.js'
import { engineRecoveryFor, isEngineFailure, type RecoverableEngine } from '../src/local/engineRecovery.js'
import { createLmStudioEngine, type LmStudioPorts, type LmsRunResult } from '../src/local/lmstudio.js'
import { backendFailure, createLocalServer, type ServerPorts } from '../src/local/server.js'
import { createAgentState, type StreamEvent } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { withTempDir } from './support/tempWorkspace.js'

function fakeLmStudio() {
  const commands: string[][] = [], loaded = new Map<string, number>()
  let serverRunning = false
  const ok = (stdout = ''): LmsRunResult => ({ exitCode: 0, stdout, stderr: '' })
  const ports: LmStudioPorts = {
    which: () => undefined, exists: async () => true, sleep: async () => undefined, now: () => Date.now(),
    async run(argv) {
      const args = argv.slice(1)
      if (args[0] === 'server' && args[1] === 'status') return ok(JSON.stringify({ running: serverRunning, port: 1234 }))
      commands.push([...argv])
      if (args[0] === 'server' && args[1] === 'start') serverRunning = true
      if (args[0] === 'load') loaded.set(args[args.indexOf('--identifier') + 1]!, Number(args[args.indexOf('--context-length') + 1]))
      return ok()
    },
    fetch: async () => Response.json({ data: [...loaded].map(([id, window]) => ({ id, state: 'loaded', loaded_context_length: window })) }),
  }
  return { ports, commands, loaded }
}

function fakeLlamaServer() {
  const spawned: string[][] = []
  let alive: number | undefined, nextPid = 100
  const ports: ServerPorts = {
    which: () => undefined, exists: async () => true, portInUse: async () => false, run: async () => ({ exitCode: 0, output: '' }), sleep: async () => undefined, now: () => Date.now(),
    spawn(argv) { spawned.push([...argv]); alive = nextPid++; return { pid: alive, exited: new Promise<number>(() => undefined) } },
    fetch: async () => ({ status: alive === undefined ? 503 : 200 }),
    isPidAlive: pid => pid === alive, commandOf: async pid => pid === alive ? spawned.at(-1)?.join(' ') : undefined,
    signal: () => { alive = undefined },
  }
  return { ports, spawned, kill: () => { alive = undefined } }
}

test('an engine failure is a dropped or refused connection, or LM Studio saying the model is gone', () => {
  expect(isEngineFailure(Object.assign(new Error('Unable to connect. Is the computer able to access the url?'), { code: 'ConnectionRefused' }))).toBe(true)
  expect(isEngineFailure(new Error('The model has crashed without additional information. (Exit code: null)'))).toBe(true)
  expect(isEngineFailure(new Error('No models loaded. Please load a model in the developer page or use the `lms load` command.'))).toBe(true)
  expect(isEngineFailure(new Error('Model ternary-bonsai-2-27b-mlx is not loaded'))).toBe(true)
  // llama-server once its GPU backend has failed (Metal out of memory).
  expect(isEngineFailure(new Error('500: Compute error.'))).toBe(true)
  expect(isEngineFailure(Object.assign(new Error('invalid api key'), { status: 401 }))).toBe(false)
  expect(isEngineFailure(new Error('maximum context length exceeded'))).toBe(false)
})

test('only a loopback route gets a recovery hook, and it asks each engine for that port and model', async () => {
  const asked: unknown[] = []
  const engine: RecoverableEngine = { async recover(target) { asked.push(target); return { recovered: true, message: 'reloaded' } } }
  expect(engineRecoveryFor([engine], { baseUrl: 'https://api.openai.com/v1', model: 'gpt-4o' })).toBeUndefined()
  expect(engineRecoveryFor([engine], { baseUrl: undefined, model: 'm' })).toBeUndefined()
  expect(await engineRecoveryFor([engine], { baseUrl: 'http://127.0.0.1:1234/v1', model: 'bonsai' })?.()).toBe('reloaded')
  expect(asked).toEqual([{ port: 1234, model: 'bonsai' }])
})

test('LM Studio recovery reloads a crashed model Xerxes loaded, with its recorded window, and keeps ownership', () => withTempDir(async stateDir => {
  const lms = fakeLmStudio(), engine = createLmStudioEngine(lms.ports, { lmsPath: '/bin/lms', stateDir, pollMs: 1 })
  await engine.start({ modelKey: 'bonsai-key', identifier: 'bonsai', contextLength: 16_384 })
  expect(lms.commands.filter(a => a[1] === 'load')).toHaveLength(1)
  expect(await engine.recover({ port: 9999, model: 'bonsai' })).toEqual({ recovered: false, reason: 'other-endpoint' })
  expect(await engine.recover({ port: 1234, model: 'other' })).toEqual({ recovered: false, reason: 'other-endpoint' })
  expect(await engine.recover({ port: 1234, model: 'bonsai' })).toEqual({ recovered: false, reason: 'still-running' })
  lms.loaded.clear()
  const result = await engine.recover({ port: 1234, model: 'bonsai' })
  expect(result.recovered).toBe(true); expect(result.recovered && result.message).toContain('16384-token window')
  const loads = lms.commands.filter(a => a[1] === 'load')
  expect(loads).toHaveLength(2); expect(loads[1]).toEqual(expect.arrayContaining(['bonsai-key', '--context-length', '16384', '--identifier', 'bonsai']))
  expect(JSON.parse(await readFile(join(stateDir, 'lmstudio.json'), 'utf8'))).toMatchObject({ startedServer: true, loadedModel: true, contextLength: 16_384 })
}, 'xerxes-lms-recover-'))

test('LM Studio recovery leaves a model the user loaded alone', () => withTempDir(async stateDir => {
  const lms = fakeLmStudio(), engine = createLmStudioEngine(lms.ports, { lmsPath: '/bin/lms', stateDir, pollMs: 1 })
  expect(await engine.recover({ port: 1234, model: 'bonsai' })).toEqual({ recovered: false, reason: 'not-managed' }); expect(lms.commands).toEqual([])
}, 'xerxes-lms-recover-'))

test('llama-server recovery restarts a server that exited, with the same model, port and window', () => withTempDir(async stateDir => {
  const server = fakeLlamaServer(), engine = createLocalServer(server.ports, { binaryPath: '/bin/llama-server', stateDir, pollMs: 1, graceMs: 1 })
  await engine.start({ modelPath: '/models/bonsai.gguf', port: 11581, ctxSize: 32_768 })
  expect(await engine.recover({ port: 11581, model: 'bonsai' })).toEqual({ recovered: false, reason: 'still-running' })
  expect(await engine.recover({ port: 8080, model: 'bonsai' })).toEqual({ recovered: false, reason: 'other-endpoint' })
  server.kill()
  const result = await engine.recover({ port: 11581, model: 'bonsai' })
  expect(result.recovered).toBe(true); expect(result.recovered && result.message).toContain('32768-token window')
  expect(server.spawned).toHaveLength(2); expect(server.spawned[1]).toEqual(expect.arrayContaining(['-m', '/models/bonsai.gguf', '--port', '11581', '--ctx-size', '32768']))
}, 'xerxes-llama-recover-'))

/** llama-server's log when Metal ran out of memory mid-request, as seen on a 24 GB Mac. */
const METAL_OOM_LOG = [
  'I slot print_timing: id  3 | task 47132 |       total time =    7982.33 ms /   164 tokens',
  'I slot launch_slot_: id  3 | task 47252 | processing task, is_child = 0',
  'E ggml_metal_synchronize: error: command buffer 0 failed with status 5',
  'E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)',
  'E ggml_metal_graph_compute: backend is in error state from a previous command buffer failure - recreate the backend to recover',
  'E graph_compute: ggml_backend_sched_graph_compute_async failed with error -1',
  'E process_ubatch: failed to compute graph, compute status: -1',
  'E srv        decode: Compute error. off = 0, n_batch = 2048, ret = -3',
  'E srv  update_slots: decode() failed: Compute error.',
].join('\n')

test('a failed GPU backend is read from the log only when no reply came after it', () => {
  expect(backendFailure(METAL_OOM_LOG)).toBe('out-of-memory')
  expect(backendFailure(METAL_OOM_LOG.replace(/.*Insufficient Memory.*\n/, ''))).toBe('failed')
  expect(backendFailure(`${METAL_OOM_LOG}\nI slot print_timing: id  0 | task 9 |       total time =   10.00 ms /   4 tokens`)).toBeUndefined()
  expect(backendFailure('I slot print_timing: id  0 | task 9 | total time = 10.00 ms')).toBeUndefined()
  expect(backendFailure('')).toBeUndefined()
})

test('llama-server recovery restarts a live server whose GPU backend failed, and only then', () => withTempDir(async stateDir => {
  const server = fakeLlamaServer(), engine = createLocalServer(server.ports, { binaryPath: '/bin/llama-server', stateDir, pollMs: 1, graceMs: 1 })
  await engine.start({ modelPath: '/models/bonsai.gguf', port: 11581, ctxSize: 32_768 })
  const log = join(stateDir, 'llama-server.log')
  // Answering again after an error: alive and fine, so left alone.
  await writeFile(log, `${METAL_OOM_LOG}\nI slot print_timing: id  0 | task 9 | total time = 10.00 ms`)
  expect(await engine.recover({ port: 11581, model: 'bonsai' })).toEqual({ recovered: false, reason: 'still-running' }); expect(server.spawned).toHaveLength(1)
  await writeFile(log, METAL_OOM_LOG)
  const result = await engine.recover({ port: 11581, model: 'bonsai' })
  expect(result.recovered).toBe(true); expect(result.recovered && result.message).toContain('ran out of GPU memory'); expect(result.recovered && result.message).toContain('32768-token window')
  expect(server.spawned).toHaveLength(2); expect(server.spawned[1]).toEqual(expect.arrayContaining(['-m', '/models/bonsai.gguf', '--port', '11581', '--ctx-size', '32768', '--parallel', '1']))
}, 'xerxes-llama-recover-'))

test('llama-server recovery does not guess a window it never recorded', () => withTempDir(async stateDir => {
  const server = fakeLlamaServer()
  await writeFile(join(stateDir, 'server.json'), JSON.stringify({ pid: 4242, port: 11581, model: '/models/bonsai.gguf', startedAt: '2026-11-01T00:00:00.000Z', logPath: join(stateDir, 'log'), bin: '/bin/llama-server' }))
  const engine = createLocalServer(server.ports, { binaryPath: '/bin/llama-server', stateDir, pollMs: 1, graceMs: 1 })
  expect(await engine.recover({ port: 11581, model: 'bonsai' })).toEqual({ recovered: false, reason: 'not-managed' }); expect(server.spawned).toEqual([])
}, 'xerxes-llama-recover-'))

test('the loop reloads a crashed engine once, retries the step, and says so', async () => {
  let calls = 0, recoveries = 0
  const llm: LlmClient = { async *stream(): AsyncGenerator<LlmDelta> { if (++calls === 1) throw new Error('The model has crashed without additional information. (Exit code: null)'); yield { content: 'answer' } } }
  const events: StreamEvent[] = []
  for await (const e of runTurn({ model: 'bonsai', state: createAgentState([]), userMessage: 'go' }, { llm, recoverEngine: async () => { recoveries += 1; return 'Reloaded bonsai with its 16384-token window.' }, delay: async () => undefined })) events.push(e)
  expect(recoveries).toBe(1); expect(calls).toBe(2)
  const retry = events.find(e => e.type === 'provider_retry')
  expect(retry).toMatchObject({ final: false, delay: 0 })
  expect(retry?.type === 'provider_retry' && retry.error).toContain('Reloaded bonsai with its 16384-token window.')
  expect(events.filter(e => e.type === 'text').map(e => e.type === 'text' ? e.text : '').join('')).toBe('answer')
})

test('the loop recovers at most once per turn and reports a failed reload', async () => {
  let recoveries = 0
  const llm: LlmClient = { async *stream(): AsyncGenerator<LlmDelta> { throw new Error('No models loaded. Please load a model in the developer page or use the `lms load` command.') } }
  const events: StreamEvent[] = []
  for await (const e of runTurn({ model: 'bonsai', state: createAgentState([]), userMessage: 'go' }, { llm, recoverEngine: async () => { recoveries += 1; throw new Error('`lms load` exited with code 1.') }, retryDelays: [], delay: async () => undefined })) events.push(e)
  expect(recoveries).toBe(1)
  const retries = events.filter(e => e.type === 'provider_retry')
  expect(retries.at(-1)).toMatchObject({ final: true }); expect(JSON.stringify(retries)).toContain('could not be reloaded: `lms load` exited with code 1.')
})

test('a daemon turn hands the route to the recovery hook and finishes after a reload', () => withTempDir(async root => {
  let calls = 0
  const llm: LlmClient = { async *stream(): AsyncGenerator<LlmDelta> { if (++calls === 1) throw new Error('Model bonsai is not loaded'); yield { content: 'done' } } }
  const routes: unknown[] = [], events: unknown[] = []
  const runner = new AgentTurnRunner({ llm, model: 'bonsai', providerOverrides: { provider: 'custom', base_url: 'http://127.0.0.1:1234/v1' }, recoverEngineFor: route => { routes.push(route); return async () => 'Reloaded bonsai.' } })
  const session: DaemonSession = {
    activeTurnId: '', agentId: 'default', cancelRequested: false, cwd: root, extra: {}, id: 'recover', interactionMode: 'code', sessionKey: 'recover', lastActive: 0,
    messages: [], metadata: {}, model: 'bonsai', planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, workspace: root,
  }
  for await (const e of runner.run(session, 'go', new AbortController().signal)) events.push(e)
  expect(routes).toEqual([{ baseUrl: 'http://127.0.0.1:1234/v1', model: 'bonsai' }]); expect(calls).toBe(2); expect(JSON.stringify(events)).toContain('Reloaded bonsai.')
}, 'xerxes-recover-turn-'))
