// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, describe, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { mkdir, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { ProfileStore, resolvedProfileContextLimit } from '../src/bridge/profiles.js'
import { GIB } from '../src/local/catalog.js'
import { saveLocalProfile } from '../src/local/cliEntry.js'
import { LOCAL_PROFILE_NAME, LOCAL_USAGE, NO_ENGINE_HELP, runLocalCommand as run, type LocalCommandPorts, type SaveLocalProfileInput } from '../src/local/command.js'
import type { GgufAttention } from '../src/local/ggufMetadata.js'
import type { HardwareProfile } from '../src/local/hardware.js'
import type { LmStudioEngine, LmStudioStartOptions } from '../src/local/lmstudio.js'
import { ServerError, type LocalServer, type ServerStatus, type StartOptions } from '../src/local/server.js'
import { ErrorKind, classifyError } from '../src/runtime/errorClassifier.js'
import { makeTempDir, withTempDir } from './support/tempWorkspace.js'

let dir: string
beforeEach(async () => { dir = await makeTempDir('xerxes-local-cmd-') })
afterEach(async () => { await rm(dir, { recursive: true, force: true }) })

const hw16: HardwareProfile = { platform: 'linux', arch: 'x64', totalMemBytes: 16 * GIB, appleSilicon: false, gpu: { vendor: 'none' } }
const hw8: HardwareProfile = { ...hw16, totalMemBytes: 8 * GIB }
const payload = new TextEncoder().encode('GGUF-model'.repeat(50))
const sha = createHash('sha256').update(payload).digest('hex')
const ggufStub = Buffer.concat([Buffer.from('GGUF'), Buffer.alloc(8)])
const idle: ServerStatus = { running: false, healthy: false, stale: false }

interface Harness {
  readonly ports: LocalCommandPorts; readonly out: string[]; readonly err: string[]
  readonly profiles: SaveLocalProfileInput[]; readonly starts: StartOptions[]; readonly fetched: string[]
  status: ServerStatus; binary: string | undefined; version: string | undefined
}
function harness(hardware: HardwareProfile, runtime: Record<string, unknown> = {}): Harness {
  const out: string[] = [], err: string[] = [], profiles: SaveLocalProfileInput[] = [], starts: StartOptions[] = [], fetched: string[] = []
  const h = { status: { ...idle } as ServerStatus, binary: '/opt/bin/llama-server' as string | undefined, version: 'version: 0.9.0 (build 11683, commit a1b2c3d)' as string | undefined }
  const server: LocalServer = {
    engine: 'llama-server', findBinary: async () => h.binary, version: async () => h.version,
    start: async o => (starts.push(o), (h.status = { running: true, healthy: true, stale: false, pid: 4242, port: o.port, model: o.modelPath, startedAt: 'now', logPath: '/log' })),
    stop: async () => (!h.status.running ? { stopped: false, reason: 'not-running' } : ((h.status = { ...idle }), { stopped: true, pid: 4242, forced: false })),
    status: async () => h.status, recover: async () => ({ recovered: false, reason: 'not-managed' as const }),
  }
  const ports: LocalCommandPorts = {
    hardware: async () => hardware, fetch: async url => (fetched.push(url), new Response(payload, { status: 200 })), server,
    saveProfile: async i => { profiles.push(i) }, stdout: s => out.push(s), stderr: s => err.push(s), env: { XERXES_HOME: dir },
    config: { local: { models_dir: join(dir, 'models'), ...(runtime.local as object | undefined) }, ...runtime, ...(runtime.local === undefined ? {} : { local: { models_dir: join(dir, 'models'), ...(runtime.local as object) } }) },
  }
  return Object.assign(h, { ports, out, err, profiles, starts, fetched }) as unknown as Harness
}
const json = (h: Harness): Record<string, unknown> => (expect(h.out).toHaveLength(1), JSON.parse(h.out[0] ?? '') as Record<string, unknown>)
const writeModel = async (name = 'mine.gguf', sub?: string) => {
  const target = sub ? join(dir, sub, name) : join(dir, name)
  if (sub) await mkdir(join(dir, sub), { recursive: true })
  await writeFile(target, ggufStub); return target
}

describe('a port another program uses', () => {
  const busy = (h: Harness, taken: readonly number[]) => {
    const start = h.ports.server.start
    Object.assign(h.ports.server, { start: async (o: StartOptions) => { if (taken.includes(o.port)) throw new ServerError('PORT_IN_USE', `Port ${o.port} is already in use.`); return start(o) } })
  }

  test('setup and start use the next free port, and the saved profile follows it', async () => {
    const h = harness(hw16), file = await writeModel()
    busy(h, [11581, 11582])
    expect(await run(['setup', '--model-file', file, '--json'], h.ports)).toBe(0)
    expect(json(h)).toMatchObject({ port: 11583, base_url: 'http://127.0.0.1:11583/v1' })
    expect(h.profiles.at(-1)?.baseUrl).toBe('http://127.0.0.1:11583/v1')
    // Later the usual port is free again: start takes it and corrects the profile.
    const later = harness(hw16)
    expect(await run(['start', '--model-file', file, '--json'], later.ports)).toBe(0)
    expect(later.profiles.at(-1)?.baseUrl).toBe('http://127.0.0.1:11581/v1')
  })

  test('a port set by hand is kept: the clash is reported instead', async () => {
    const h = harness(hw16, { local: { port: 9000 } }), file = await writeModel()
    busy(h, [9000])
    expect(await run(['setup', '--model-file', file, '--json'], h.ports)).toBe(1)
    expect(json(h)).toMatchObject({ ok: false, error: { code: 'PORT_IN_USE' } }); expect(h.starts).toEqual([])
  })
})

describe('a Mac with nothing installed', () => {
  const mac = (gb: number): HardwareProfile => ({ platform: 'darwin', arch: 'arm64', totalMemBytes: gb * GIB, appleSilicon: true, gpu: { vendor: 'apple' } })
  const install = (h: Harness, options: { free?: number } = {}) => {
    const installs: string[] = []
    Object.assign(h.ports, {
      engineInstaller: { available: (hw: HardwareProfile) => hw.platform === 'darwin', install: async (hw: HardwareProfile) => { installs.push(hw.arch); h.binary = '/xerxes/llama-server'; h.version = 'version: 1.0.0 (build 12359, commit x)'; return h.binary } },
      ...(options.free === undefined ? {} : { diskFreeBytes: async () => options.free }),
    })
    return installs
  }
  const doctor = async (h: Harness) => { expect(await run(['doctor', '--json'], h.ports)).toBe(1); return json(h) }

  test('setup installs the engine when there is none, or one too old for the model, and leaves a good one alone', async () => {
    for (const [binary, version, expected] of [[undefined, undefined, 1], ['/opt/homebrew/bin/llama-server', 'version: 9000 (abc)', 1], ['/opt/homebrew/bin/llama-server', 'version: 1.0.0 (build 12359, commit x)', 0]] as const) {
      const h = harness(mac(24)), file = await writeModel()
      h.binary = binary; h.version = version
      const installs = install(h)
      expect(await run(['setup', '--model-file', file, '--json'], h.ports)).toBe(0)
      expect(installs).toHaveLength(expected); expect(h.starts).toHaveLength(1)
    }
  })

  test('the check says it can be installed, and that 24 GB is enough', async () => {
    const h = harness(mac(24)); h.binary = undefined; install(h, { free: 100e9 })
    const result = await doctor(h)
    expect(result).toMatchObject({ llama_server: { found: false, installable: true }, disk: { free_bytes: 100e9 } })
    expect(result.unavailable).toBeUndefined(); expect((result.disk as Record<string, unknown>).reason).toBeUndefined()
  })

  test('a 16 GB Mac is told so in one sentence, not offered a model nobody published', async () => {
    const h = harness(mac(16)); install(h)
    expect((await doctor(h)).unavailable).toBe('The local model needs 24 GB of memory. This Mac has 16 GB.')
  })

  test('a disk too full to hold the model stops setup before anything is downloaded', async () => {
    const h = harness(mac(24)); install(h, { free: 4e9 })
    const reason = 'The local model needs 9.7 GB of free disk space. This Mac has 4 GB free.'
    expect((await doctor(h)).disk).toMatchObject({ reason })
    h.out.length = 0
    expect(await run(['setup', '--json'], h.ports)).toBe(1)
    expect(json(h)).toMatchObject({ ok: false, error: { code: 'INSUFFICIENT_DISK', message: reason } }); expect(h.fetched).toEqual([])
  })
})

describe('runLocalCommand', () => {
  test('no arguments prints usage', async () => {
    const h = harness(hw16); expect(await run([], h.ports)).toBe(0); expect(h.out.join('')).toBe(LOCAL_USAGE)
  })
  test('help and engine guidance use local-model while the saved profile and model IDs stay compatible', async () => {
    const h = harness(hw16); expect(await run(['--help'], h.ports)).toBe(0)
    for (const s of ['Run a local-model on this machine', 'Ternary local-model 2.5 27B (the default 27B) downloads', 'bonsai-9b | ternary-bonsai-2-27b | ternary-bonsai-2.5-27b']) expect(h.out.join('')).toContain(s)
    expect(LOCAL_PROFILE_NAME).toBe('bonsai-local'); expect(NO_ENGINE_HELP).toContain('Ternary local-model 2 27B'); expect(NO_ENGINE_HELP).not.toContain('Bonsai')
  })
  test('unknown command and unknown option exit 2', async () => {
    const h = harness(hw16); expect(await run(['bogus'], h.ports)).toBe(2); expect(await run(['status', '--wat'], h.ports)).toBe(2)
  })
  test('setup with no configured source exits non-zero with guidance and fakes nothing', async () => {
    const h = harness(hw16); expect(await run(['setup'], h.ports)).toBe(1)
    expect(h.err.join('')).toContain('sha256'); expect(h.err.join('')).toContain('--model-file'); expect(h.starts).toEqual([]); expect(h.profiles).toEqual([]); expect(h.fetched).toEqual([])
  })
  test('setup --json with a missing source prints one error object', async () => {
    const h = harness(hw16); expect(await run(['setup', '--json'], h.ports)).toBe(1); expect(json(h)).toMatchObject({ ok: false, error: { code: 'NO_SOURCE' } })
  })
  test('setup below 12 GiB suggests a cloud profile and does nothing', async () => {
    const h = harness(hw8); expect(await run(['setup'], h.ports)).toBe(1); expect(h.err.join('')).toContain('cloud provider profile'); expect(h.starts).toEqual([])
  })
  test('setup downloads, verifies, starts, and saves the lean local profile', async () => {
    const h = harness(hw16, { local: { models: { 'bonsai-9b': { url: 'https://models.test/b.gguf', sha256: sha, bytes: payload.byteLength } } } })
    expect(await run(['setup', '--json'], h.ports)).toBe(0)
    expect(json(h)).toMatchObject({ ok: true, model: 'bonsai-9b', port: 11581, base_url: 'http://127.0.0.1:11581/v1', profile: 'bonsai-local', downloaded: true, started: true })
    expect(h.fetched).toEqual(['https://models.test/b.gguf']); expect(h.starts).toEqual([{ modelPath: join(dir, 'models', 'bonsai-9b.gguf'), port: 11581, ctxSize: 32768 }])
    expect(h.profiles).toEqual([{ name: 'bonsai-local', baseUrl: 'http://127.0.0.1:11581/v1', model: 'bonsai-9b', provider: 'custom', dataTrust: 'local', promptProfile: 'lean', contextLimit: 32768 }])
    expect(h.err.join('')).toContain('Downloading')
  })
  test('setup --model-file skips the download entirely', async () => {
    const file = await writeModel(), h = harness(hw16)
    expect(await run(['setup', '--model-file', file, '--json'], h.ports)).toBe(0)
    expect(json(h)).toMatchObject({ ok: true, model_path: file, downloaded: false }); expect(h.fetched).toEqual([]); expect(h.starts[0]?.modelPath).toBe(file); expect(h.profiles).toHaveLength(1)
  })
  test('setup with a hash mismatch fails and saves no profile', async () => {
    const h = harness(hw16, { local: { models: { 'bonsai-9b': { url: 'https://models.test/b.gguf', sha256: 'f'.repeat(64) } } } })
    expect(await run(['setup'], h.ports)).toBe(1); expect(h.err.join('')).toContain('sha256 mismatch'); expect(h.starts).toEqual([]); expect(h.profiles).toEqual([])
  })
  test('setup --model for a model larger than memory needs --yes', async () => {
    const file = await writeModel(), refused = harness(hw16), allowed = harness(hw16)
    expect(await run(['setup', '--model', 'ternary-bonsai-2-27b', '--model-file', file], refused.ports)).toBe(1); expect(refused.err.join('')).toContain('--yes')
    expect(await run(['setup', '--model', 'ternary-bonsai-2-27b', '--model-file', file, '--yes'], allowed.ports)).toBe(0); expect(allowed.starts[0]?.ctxSize).toBe(32768)
  })
  test('an invalid local config exits 2 naming the key', async () => {
    const h = harness(hw16); expect(await run(['status', '--json'], { ...h.ports, config: { local: { port: 'nope' } } })).toBe(2)
    expect(JSON.stringify(JSON.parse(h.out[0] ?? ''))).toContain('local.port')
  })
  test('status --json prints exactly one object; exit code follows running', async () => {
    const h = harness(hw16), r = harness(hw16)
    expect(await run(['status', '--json'], h.ports)).toBe(1); expect(json(h)).toEqual({ ok: true, ...idle })
    r.status = { running: true, healthy: true, stale: false, pid: 7, port: 11581, model: '/m.gguf', startedAt: 't', logPath: '/l' }
    expect(await run(['status', '--json'], r.ports)).toBe(0); expect(json(r)).toMatchObject({ ok: true, running: true, healthy: true, pid: 7, port: 11581, started_at: 't' })
  })
  test('stop reports what happened', async () => {
    const h = harness(hw16), r = harness(hw16)
    expect(await run(['stop', '--json'], h.ports)).toBe(0); expect(json(h)).toMatchObject({ ok: true, stopped: false, reason: 'not-running' })
    r.status = { running: true, healthy: true, stale: false, pid: 4242, port: 11581, model: '/m' }
    expect(await run(['stop', '--json'], r.ports)).toBe(0); expect(json(r)).toMatchObject({ ok: true, stopped: true, pid: 4242 })
  })
  test('start refuses when the model is not downloaded', async () => {
    const h = harness(hw16); expect(await run(['start'], h.ports)).toBe(1); expect(h.err.join('')).toContain('No model file'); expect(h.starts).toEqual([])
  })
  test('start uses a downloaded, unconfigured-source model file and a running server is a no-op', async () => {
    const h = harness(hw16); await writeModel('bonsai-9b.gguf', 'models')
    expect(await run(['start', '--json'], h.ports)).toBe(0); expect(h.starts).toHaveLength(1); expect(json(h)).toMatchObject({ ok: true, already_running: false, running: true })
    h.out.length = 0; expect(await run(['start', '--json'], h.ports)).toBe(0); expect(h.starts).toHaveLength(1); expect(json(h)).toMatchObject({ already_running: true })
  })
  test('doctor --json reports hardware, selection, binary, model and server; not ready exits 1', async () => {
    const h = harness(hw16); h.binary = undefined; expect(await run(['doctor', '--json'], h.ports)).toBe(1)
    expect(json(h)).toMatchObject({
      ready: false, hardware: { platform: 'linux', total_mem_bytes: 16 * GIB, gpu: { vendor: 'none' } },
      selection: { ok: true, model: 'bonsai-9b', basis: 'system-memory' }, llama_server: { found: false },
      model: { id: 'bonsai-9b', present: false, source_configured: false }, server: { running: false },
    })
  })
  test('doctor verifies a configured model file and is ready when everything is present', async () => {
    const h = harness(hw16, { local: { models: { 'bonsai-9b': { url: 'https://models.test/b.gguf', sha256: sha, bytes: payload.byteLength } } } })
    await mkdir(join(dir, 'models'), { recursive: true }); await writeFile(join(dir, 'models', 'bonsai-9b.gguf'), payload)
    expect(await run(['doctor', '--json'], h.ports)).toBe(0)
    expect(json(h)).toMatchObject({ ready: true, model: { present: true, verified: true, source_configured: true }, llama_server: { found: true, path: '/opt/bin/llama-server', build: 11683, version: '0.9.0' } })
  })
})

test('the saved local profile carries the llama-server window, so the runtime can compact before overflowing', async () => {
  await withTempDir(async d => {
    const store = new ProfileStore(join(d, 'profiles.json'))
    saveLocalProfile(store, { name: 'bonsai-local', baseUrl: 'http://127.0.0.1:11581/v1', model: 'ternary-bonsai-2-27b', provider: 'custom', dataTrust: 'local', promptProfile: 'lean', contextLimit: 16384 })
    const saved = store.get('bonsai-local')
    expect(resolvedProfileContextLimit(saved, 'ternary-bonsai-2-27b')).toBe(16384); expect(saved?.prompt_profile).toBe('lean'); expect(store.active()?.name).not.toBe('bonsai-local')
  }, 'xerxes-local-profile-')
})

test("llama.cpp's context overflow error is classified as an overflow, so compaction can rescue the turn", () => {
  expect(classifyError(new Error('400 {"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error"}}')).kind).toBe(ErrorKind.CONTEXT_OVERFLOW)
})

describe('runLocalCommand with LM Studio', () => {
  const KEY = 'ternary-bonsai-2-27b-mlx'
  const mac24: HardwareProfile = { platform: 'darwin', arch: 'arm64', totalMemBytes: 24 * GIB, appleSilicon: true, gpu: { vendor: 'apple', name: 'Apple M4 Pro' } }
  function lmHarness(hardware: HardwareProfile, runtime: Record<string, unknown> = {}) {
    const base = harness(hardware, runtime), starts: LmStudioStartOptions[] = []
    const h = { status: { ...idle } as ServerStatus, library: [KEY, 'qwen/qwen3-8b'], lms: '/opt/lmstudio/bin/lms' as string | undefined, loadedWindow: 16384 }
    const lmstudio: LmStudioEngine = {
      findBinary: async () => h.lms, listModels: async () => h.library.map(modelKey => ({ modelKey, maxContextLength: 262144 })), serverInfo: async () => ({ running: false, port: 1234 }),
      start: async o => (starts.push(o), (h.status = { running: true, healthy: true, stale: false, port: o.port ?? 1234, model: o.identifier, startedAt: 'now', contextLength: h.loadedWindow })),
      stop: async () => (!h.status.running ? { stopped: false, reason: 'not-running' } : ((h.status = { ...idle }), { stopped: true, model: KEY, unloaded: true, serverStopped: true })),
      status: async () => h.status, recover: async () => ({ recovered: false, reason: 'not-managed' as const }),
    }
    return Object.assign(h, { base, starts, ports: { ...base.ports, lmstudio } })
  }

  test('setup --engine lmstudio loads the 27B MLX pack with one slot and saves the window LM Studio loaded', async () => {
    const h = lmHarness(mac24); expect(await run(['setup', '--engine', 'lmstudio', '--json'], h.ports)).toBe(0)
    expect(h.starts).toHaveLength(1); expect(h.starts[0]).toMatchObject({ modelKey: KEY, identifier: KEY, contextLength: 32768 }); expect(h.starts[0]?.port).toBeUndefined()
    expect(json(h.base)).toMatchObject({ ok: true, engine: 'lmstudio', model: KEY, model_id: 'ternary-bonsai-2-27b', base_url: 'http://127.0.0.1:1234/v1', context_length: 16384, started: true })
    expect(h.base.profiles).toEqual([{ name: 'bonsai-local', baseUrl: 'http://127.0.0.1:1234/v1', model: KEY, provider: 'custom', dataTrust: 'local', promptProfile: 'lean', contextLimit: 16384 }])
    expect(h.base.starts).toEqual([]); expect(h.base.fetched).toEqual([])
  })
  test('the runtime.local.engine key, ctx_size and port select the same path without flags', async () => {
    const h = lmHarness(mac24, { local: { engine: 'lmstudio', ctx_size: 42752, port: 1234 } }); h.loadedWindow = 42752
    expect(await run(['setup', '--json'], h.ports)).toBe(0); expect(h.starts[0]).toMatchObject({ modelKey: KEY, contextLength: 42752, port: 1234 }); expect(h.base.profiles[0]?.contextLimit).toBe(42752)
  })
  test('--ctx-size wins over the config and is bounded by the model', async () => {
    const h = lmHarness(mac24, { local: { engine: 'lmstudio', ctx_size: 8192 } }), tooBig = lmHarness(mac24)
    expect(await run(['start', '--ctx-size', '32768', '--json'], h.ports)).toBe(0); expect(h.starts[0]?.contextLength).toBe(32768)
    expect(await run(['setup', '--engine', 'lmstudio', '--ctx-size', '300000'], tooBig.ports)).toBe(2); expect(tooBig.starts).toEqual([])
  })
  test('--model-key loads any LM Studio model; a key not in the library is refused with the keys that are', async () => {
    const h = lmHarness(mac24), missing = lmHarness(mac24)
    expect(await run(['setup', '--engine', 'lmstudio', '--model-key', 'qwen/qwen3-8b', '--json'], h.ports)).toBe(0)
    expect(h.starts[0]).toMatchObject({ modelKey: 'qwen/qwen3-8b', identifier: 'qwen/qwen3-8b' }); expect(h.starts[0]?.contextLength).toBeUndefined()
    expect(h.base.profiles[0]).toMatchObject({ model: 'qwen/qwen3-8b', contextLimit: 16384 })
    expect(await run(['setup', '--engine', 'lmstudio', '--model-key', 'nope'], missing.ports)).toBe(1)
    expect(missing.base.err.join('')).toContain('LM Studio has no model with key "nope"'); expect(missing.base.err.join('')).toContain(KEY)
    expect(missing.starts).toEqual([]); expect(missing.base.profiles).toEqual([])
  })
  test('a model with no LM Studio build, and llama-only or LM-Studio-only flags, are refused', async () => {
    const h = lmHarness(mac24)
    expect(await run(['setup', '--engine', 'lmstudio', '--model', 'bonsai-9b'], h.ports)).toBe(1); expect(h.base.err.join('')).toContain('--model-key')
    for (const args of [['setup', '--engine', 'lmstudio', '--model-file', '/m.gguf'], ['setup', '--engine', 'llama-server', '--model-key', KEY], ['setup', '--engine', 'ollama']]) expect(await run(args, h.ports)).toBe(2)
    expect(h.starts).toEqual([])
  })
  test('--model-key alone picks LM Studio, the only engine it belongs to', async () => {
    const h = lmHarness(mac24); expect(await run(['setup', '--model-key', KEY, '--json'], h.ports)).toBe(0); expect(h.starts[0]).toMatchObject({ modelKey: KEY }); expect(h.base.starts).toEqual([])
  })
  test('without lms the guidance names LM Studio and nothing starts', async () => {
    const h = lmHarness(mac24); h.lms = undefined; expect(await run(['setup', '--engine', 'lmstudio', '--json'], h.ports)).toBe(1)
    expect(json(h.base)).toMatchObject({ ok: false, error: { code: 'BINARY_NOT_FOUND' } }); expect(h.starts).toEqual([])
  })
  test('a 16 GB Mac is below the MLX build budget unless --yes', async () => {
    const mac16: HardwareProfile = { ...mac24, totalMemBytes: 16 * GIB }, refused = lmHarness(mac16)
    expect(await run(['setup', '--engine', 'lmstudio'], refused.ports)).toBe(1); expect(refused.base.err.join('')).toContain('--model-key')
    expect(await run(['setup', '--engine', 'lmstudio', '--model', 'ternary-bonsai-2-27b', '--yes'], lmHarness(mac16).ports)).toBe(0)
  })
  test('status and stop find the LM Studio load without --engine', async () => {
    const h = lmHarness(mac24); h.status = { running: true, healthy: true, stale: false, port: 1234, model: KEY, startedAt: 't', contextLength: 16384 }
    expect(await run(['status', '--json'], h.ports)).toBe(0); expect(json(h.base)).toMatchObject({ ok: true, running: true, engine: 'lmstudio', model: KEY, context_length: 16384 })
    h.base.out.length = 0; expect(await run(['status'], h.ports)).toBe(0); expect(h.base.out.join('')).toContain('LM Studio, port 1234')
    h.base.out.length = 0; expect(await run(['stop', '--json'], h.ports)).toBe(0); expect(json(h.base)).toMatchObject({ ok: true, stopped: true, engine: 'lmstudio', unloaded: true, server_stopped: true })
  })
  test('setup while Xerxes holds another LM Studio load is refused', async () => {
    const h = lmHarness(mac24); h.status = { running: true, healthy: true, stale: false, port: 1234, model: 'qwen/qwen3-8b', contextLength: 8192 }
    expect(await run(['setup', '--engine', 'lmstudio'], h.ports)).toBe(1); expect(h.base.err.join('')).toContain('xerxes local stop --engine lmstudio'); expect(h.starts).toEqual([])
  })
  test('doctor --engine lmstudio reports lms, the library entry and readiness', async () => {
    const h = lmHarness(mac24); expect(await run(['doctor', '--engine', 'lmstudio', '--json'], h.ports)).toBe(0)
    expect(json(h.base)).toMatchObject({ engine: 'lmstudio', ready: true, selection: { ok: true, model_key: KEY, model: 'ternary-bonsai-2-27b', context_length: 32768 }, lms: { found: true }, lmstudio_server: { running: false, port: 1234 }, model: { key: KEY, present: true, max_context_length: 262144 } })
  })
})

test('llama-server setup records the window the server reports, not just the launch setting', async () => {
  const file = await writeModel(), h = harness(hw16), probed: string[] = []
  const ports: LocalCommandPorts = { ...h.ports, loadedWindow: async baseUrl => (probed.push(baseUrl), { ok: true, engine: 'llama-server', window: 30000 }) }
  expect(await run(['setup', '--model-file', file, '--json'], ports)).toBe(0); expect(probed).toEqual(['http://127.0.0.1:11581/v1'])
  expect(h.profiles[0]?.contextLimit).toBe(30000); expect(json(h)).toMatchObject({ engine: 'llama-server', context_length: 30000 })
  h.profiles.length = 0; h.err.length = 0
  expect(await run(['setup', '--model-file', file], { ...ports, loadedWindow: async () => ({ ok: false, reason: 'no answer' }) })).toBe(0)
  expect(h.profiles[0]?.contextLimit).toBe(32768); expect(h.err.join('')).toContain('no answer')
})

describe('runLocalCommand sizes the llama-server window from total memory', () => {
  const hw24: HardwareProfile = { ...hw16, totalMemBytes: 24 * GIB }
  const fitPorts = (free: number | undefined, attention: () => Promise<GgufAttention>, servers: readonly string[] = []): NonNullable<LocalCommandPorts['memoryFit']> => ({ freeBytes: async () => free, attention, weightsBytes: () => 8 * GIB, runningServers: async () => servers })
  const shape = async (): Promise<GgufAttention> => ({ architecture: 'qwen35', blockCount: 64, cachedLayers: 16, kvBytesPerToken: 64 * 1024, contextLength: 262_144 })
  test('setup starts with the window sized for total memory and records it in the profile', async () => {
    const file = await writeModel(), h = harness(hw24)
    expect(await run(['setup', '--model-file', file], { ...h.ports, memoryFit: fitPorts(16 * GIB, shape) })).toBe(0)
    expect(h.starts[0]?.ctxSize).toBe(65_536); expect(h.profiles[0]?.contextLimit).toBe(65_536); expect(h.err.join('')).toContain('Window: 65536 tokens, sized for 24.0 GiB of memory (64 KiB of cache per token)')
  })
  test('a configured ctx_size wins; an unreadable header keeps the fixed window and unmeasured free memory is not checked', async () => {
    const file = await writeModel(), configured = harness(hw16, { local: { ctx_size: 20_000 } }), badHeader = harness(hw16), unmeasured = harness(hw24)
    expect(await run(['setup', '--model-file', file], { ...configured.ports, memoryFit: fitPorts(16 * GIB, shape) })).toBe(0); expect(configured.starts[0]?.ctxSize).toBe(20_000)
    expect(await run(['setup', '--model-file', file], { ...badHeader.ports, memoryFit: fitPorts(16 * GIB, async () => { throw new Error('not a GGUF header') }) })).toBe(0)
    expect(badHeader.starts[0]?.ctxSize).toBe(32_768); expect(badHeader.err.join('')).toContain('Using the 32768-token window: not a GGUF header')
    expect(await run(['setup', '--model-file', file], { ...unmeasured.ports, memoryFit: fitPorts(undefined, shape) })).toBe(0)
    expect(unmeasured.starts[0]?.ctxSize).toBe(65_536); expect(unmeasured.err.join('')).toContain('free memory could not be measured')
  })
  test('free memory holds only the cache of mapped weights; short free memory steps the window down but never under 32K, and names other model servers', async () => {
    const file = await writeModel(), cached = harness(hw24), short = harness(hw24), none = harness(hw24)
    expect(await run(['setup', '--model-file', file], { ...cached.ports, memoryFit: fitPorts(11 * GIB, shape) })).toBe(0); expect(cached.starts[0]?.ctxSize).toBe(65_536)
    expect(await run(['setup', '--model-file', file], { ...short.ports, memoryFit: fitPorts(4 * GIB, shape) })).toBe(0)
    expect(short.starts[0]?.ctxSize).toBe(32_768); expect(short.err.join('')).toContain('Window: 32768 tokens, not 65536, because only 4.0 GiB is free.')
    expect(await run(['setup', '--model-file', file], { ...none.ports, memoryFit: fitPorts(2 * GIB, shape, ['llama-server (pid 2301)']) })).toBe(0)
    expect(none.starts[0]?.ctxSize).toBe(32_768)
    expect(none.err.join('')).toContain('other apps may slow down while it runs. Other model servers are running: llama-server (pid 2301).')
  })
})
