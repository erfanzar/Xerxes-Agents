// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { spawn } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { connect, type Socket } from 'node:net'
import { join } from 'node:path'

import { ConfigurationError, ValidationError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { createLlmClient, type LlmClient, type LlmDelta } from '../src/llms/client.js'
import { EditDiagnostics } from '../src/runtime/editDiagnostics.js'
import { enableLocalOnly, environmentBeforeLocalOnly, isLocalUrl, localOnlyActive, parseLocalOnlyConfig } from '../src/runtime/localOnly.js'
import type { BoundCommandSandbox } from '../src/security/commandSandbox.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { registerCoreTools } from '../src/tools/index.js'
import { EXEC_COMMAND_DEFINITION } from '../src/tools/processTools.js'
import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')
const sse = (chunks: readonly Record<string, unknown>[]) =>
  new Response(chunks.map(c => `data: ${JSON.stringify(c)}\n\n`).join('') + 'data: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } })
const bounded = <T>(p: Promise<T>, ms = 15_000): Promise<T> =>
  Promise.race([p, Bun.sleep(ms).then(() => { throw new Error(`timed out after ${ms} ms`) })])

const RECORDER = `import { appendFileSync } from 'node:fs'; import dns from 'node:dns'; import net from 'node:net'; import tls from 'node:tls'; import cp from 'node:child_process'
const record = w => appendFileSync(process.env.NETWORK_LOG, w + '\\n')
const local = h => !h || h === 'localhost' || h === '::1' || h === '[::1]' || /^127\\./.test(h) || h.endsWith('.localhost')
const hostOf = v => { try { return new URL(String(v)).hostname.replace(/^\\[|\\]$/g, '') } catch { return '' } }
const pf = globalThis.fetch
globalThis.fetch = Object.assign((i, init) => { const u = typeof i === 'string' ? i : i instanceof URL ? i.href : i.url; if (!u.startsWith('unix:') && !local(hostOf(u))) { record('fetch ' + u); return Promise.reject(new Error('recorder refused ' + u)) } return pf(i, init) }, pf)
const PWS = globalThis.WebSocket
globalThis.WebSocket = class extends PWS { constructor(u, p) { if (!local(hostOf(u))) { record('websocket ' + u); throw new Error('recorder refused') } super(u, p) } }
const target = a => typeof a[0] === 'object' && a[0] !== null ? (a[0].path ? undefined : a[0].host ?? 'localhost') : (typeof a[0] === 'string' && !/^\\d+$/.test(a[0]) ? undefined : (typeof a[1] === 'string' ? a[1] : 'localhost'))
for (const [m, ns] of [[net, ['connect', 'createConnection']], [tls, ['connect']]]) for (const n of ns) { const o = m[n]; try { m[n] = (...a) => { const h = target(a); if (h !== undefined && !local(h)) record(n + ' ' + h); return o.apply(m, a) } } catch {} }
try { const o = dns.lookup; dns.lookup = (h, ...r) => { if (!local(h)) record('dns ' + h); return o.call(dns, h, ...r) } } catch {}
const NET = /(^|\\/)(claude|curl|wget|npx)$/, gitR = a => /(^|\\/)git$/.test(a[0] ?? '') && a.some(x => ['fetch', 'pull', 'push', 'clone', 'ls-remote'].includes(x))
try { const o = Bun.spawn; Bun.spawn = (...a) => { const v = Array.isArray(a[0]) ? a[0] : a[0]?.cmd ?? []; if (NET.test(v[0] ?? '') || gitR(v) || (/(^|\\/)bash$/.test(v[0] ?? '') && v.join(' ').includes('curl'))) { record('spawn ' + v.join(' ')); throw new Error('recorder refused ' + v[0]) } return o(...a) } } catch {}
try { const o = cp.spawn; cp.spawn = (c, ...r) => { const v = [c, ...(Array.isArray(r[0]) ? r[0] : [])]; if (NET.test(c) || gitR(v)) { record('spawn ' + v.join(' ')); throw new Error('recorder refused ' + c) } return o.call(cp, c, ...r) } } catch {}`

test('local_only comes from XERXES_LOCAL_ONLY, then runtime.local_only, and a bad value is refused', () => {
  expect(parseLocalOnlyConfig({}, {})).toBe(false); expect(parseLocalOnlyConfig({ local_only: true }, {})).toBe(true)
  expect(parseLocalOnlyConfig({ local_only: true }, { XERXES_LOCAL_ONLY: 'off' })).toBe(false); expect(parseLocalOnlyConfig({}, { XERXES_LOCAL_ONLY: 'Yes' })).toBe(true)
  expect(() => parseLocalOnlyConfig({ local_only: 'yes' }, {})).toThrow(ValidationError); expect(() => parseLocalOnlyConfig({}, { XERXES_LOCAL_ONLY: 'maybe' })).toThrow(ValidationError)
})

test('the guard lets fetch and WebSocket reach only this machine, and restore puts everything back', async () => {
  const reached: string[] = [], platformFetch = globalThis.fetch
  globalThis.fetch = Object.assign(async (i: Parameters<typeof fetch>[0]) => { reached.push(String(i instanceof Request ? i.url : i)); return new Response('ok') }, platformFetch) as typeof fetch
  const env: Record<string, string | undefined> = { XERXES_MODELS_DEV: '1' }
  const restore = enableLocalOnly(env)
  try {
    expect(localOnlyActive()).toBe(true)
    expect(env).toMatchObject({ XERXES_LOCAL_ONLY: '1', XERXES_MODELS_DEV: '0', XERXES_CLAUDE_CODE_AUTOUPDATE: '0', XERXES_AUTO_INSTALL_CLAUDE_CODE: '0' })
    expect(await (await fetch('http://127.0.0.1:9/v1/models')).text()).toBe('ok')
    expect(await (await fetch(new URL('http://localhost:9/x'))).text()).toBe('ok')
    const refused = await fetch('https://api.example.com/v1/chat?key=secret').catch((e: unknown) => e)
    expect(refused).toBeInstanceOf(ConfigurationError); expect(String((refused as Error).message)).toContain('https://api.example.com'); expect(String((refused as Error).message)).not.toContain('secret')
    expect(reached).toEqual(['http://127.0.0.1:9/v1/models', 'http://localhost:9/x'])
    expect(() => new WebSocket('wss://chatgpt.example.com/socket')).toThrow(ConfigurationError)
  } finally { restore(); globalThis.fetch = platformFetch }
  expect(localOnlyActive()).toBe(false); expect(env).toEqual({ XERXES_MODELS_DEV: '1' })
  expect(isLocalUrl('unix:///tmp/engine.sock')).toBe(true); expect(isLocalUrl('https://models.dev/api.json')).toBe(false)
})

test('local mode builds a model client only for a model served on this machine', () => {
  const restore = enableLocalOnly({})
  try {
    expect(() => createLlmClient('gpt-4o', { provider: 'openai', api_key: 'k' })).toThrow(/fully local mode refuses the model gpt-4o/)
    expect(() => createLlmClient('claude-code/sonnet', {})).toThrow(ConfigurationError)
    expect(() => createLlmClient('bonsai', { provider: 'openai', base_url: 'http://127.0.0.1:1234/v1', api_key: 'lm-studio' })).not.toThrow()
  } finally { restore() }
})

test('edit diagnostics install nothing in local mode', async () => {
  const commands: string[][] = []
  const diagnostics = new EditDiagnostics('/project', { checker: { source: 'tsc', command: ['bunx', 'tsc', '--noEmit'] }, commandRunner: async c => { commands.push([...c]); return { exitCode: 0, stdout: '', stderr: '' } } })
  const restore = enableLocalOnly({})
  try { await diagnostics.noteFileWillChange('/project/a.ts') } finally { restore() }
  expect(commands[0]).toEqual(['bunx', '--no-install', 'tsc', '--noEmit'])
})

type Frame = { readonly id?: number; readonly result?: Record<string, unknown>; readonly error?: unknown; readonly params?: { readonly type?: string } }

test.each(['oneshot', 'daemon'] as const)('fully local mode reaches no other machine: %s start, model list and a turn', mode => withTempDir(async root => {
  const home = join(root, 'home'), log = join(root, 'network.log'), toolNames: string[][] = []
  const provider = Bun.serve({
    hostname: '127.0.0.1', port: 0,
    async fetch(req) {
      if (new URL(req.url).pathname.endsWith('/models')) return Response.json({ data: [{ id: 'local-model' }] })
      const body = (await req.json()) as { tools?: Array<{ function?: { name?: string } }>; messages?: Array<{ role?: string }> }
      toolNames.push((body.tools ?? []).map(t => t.function?.name ?? ''))
      const answered = body.messages?.some(m => m.role === 'tool') ?? false
      return answered || mode === 'daemon'
        ? sse([{ choices: [{ delta: { content: 'stayed local' }, finish_reason: 'stop' }] }])
        : sse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: 'models', type: 'function', function: { name: 'list_available_models', arguments: '{}' } }] }, finish_reason: 'tool_calls' }] }])
    },
  })
  let child: ReturnType<typeof Bun.spawn> | undefined, socket: Socket | undefined
  try {
    await mkdir(join(home, 'daemon'), { recursive: true })
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ project_directory: root, runtime: { model: 'local-model', provider: 'openai', base_url: `${provider.url}v1`, api_key: 'local-key', permission_mode: 'accept-all', local_only: true } }))
    const recorder = join(root, 'recorder.ts')
    await writeFile(recorder, RECORDER); await writeFile(log, '')
    const args = mode === 'daemon' ? ['daemon', '--project-dir', root, '--socket', join(root, 's.sock')] : ['List the models you can use.']
    const env = { ...process.env, XERXES_HOME: home, NETWORK_LOG: log, XERXES_MODELS_DEV: '1', XERXES_CLAUDE_CODE_AUTOUPDATE: '1', XERXES_AUTO_INSTALL_CLAUDE_CODE: '1' }
    if (mode === 'oneshot') {
      const res = await bounded(new Promise<{ code: number; stdout: string; stderr: string }>((res, rej) => {
        const proc = spawn(process.execPath, ['--preload', recorder, CLI, ...args], { cwd: root, env, stdio: ['ignore', 'pipe', 'pipe'] })
        const out: Buffer[] = [], err: Buffer[] = []
        proc.stdout.on('data', (c: Buffer) => out.push(c)); proc.stderr.on('data', (c: Buffer) => err.push(c))
        proc.on('error', rej)
        proc.on('close', code => res({ code: code ?? 1, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }))
      }), 60_000)
      expect(res.code).toBe(0); expect(res.stdout).toContain('stayed local')
    } else {
      const spawned = Bun.spawn([process.execPath, '--preload', recorder, CLI, ...args], { cwd: root, env, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
      child = spawned
      const stderr = new Response(spawned.stderr).text()
      const socketPath = join(root, 's.sock')
      for (let i = 0; i < 400 && !socket; i += 1) {
        try { socket = await new Promise<Socket>((res, rej) => { const c = connect(socketPath); c.once('error', rej); c.once('connect', () => res(c)) }) }
        catch { if (spawned.exitCode !== null) throw new Error(await stderr); await Bun.sleep(15) }
      }
      if (!socket) throw new Error('daemon did not open its socket')
      let buf = '', nextId = 0, turnEnded = false
      const pending = new Map<number, (f: Frame) => void>()
      socket.setEncoding('utf8')
      socket.on('data', chunk => {
        buf += String(chunk)
        for (let end = buf.indexOf('\n'); end >= 0; end = buf.indexOf('\n')) {
          const line = buf.slice(0, end); buf = buf.slice(end + 1); if (!line) continue
          const f = JSON.parse(line) as Frame
          if (f.params?.type === 'turn_end') turnEnded = true
          if (f.id !== undefined) { pending.get(f.id)?.(f); pending.delete(f.id) }
        }
      })
      const rpc = (method: string, params: Record<string, unknown> = {}) => bounded(new Promise<Frame>(res => { const id = ++nextId; pending.set(id, res); socket!.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') }))
      await rpc('initialize', { session_key: 'local-only', project_dir: root }); await rpc('fetch_models', {})
      expect((await rpc('turn.submit', { text: 'Say where you ran.' })).error).toBeUndefined()
      for (let i = 0; i < 1000 && !turnEnded; i += 1) await Bun.sleep(5)
      expect(turnEnded).toBe(true)
    }
    expect((await readFile(log, 'utf8')).trim()).toBe('')
    expect(toolNames.length).toBeGreaterThan(0)
    for (const names of toolNames) expect(names).not.toContain('WebScraper')
  } finally {
    socket?.destroy()
    if (child?.exitCode === null) { child.kill('SIGTERM'); await child.exited }
    provider.stop(true)
  }
}, 'xerxes-local-only-'), 90_000)

test('local mode runs a command only inside the no-network sandbox', () => withTempDir(async workspace => {
  const registry = new ToolRegistry(); registerCoreTools(registry, { workspaceRoot: workspace })
  const exec = (args: Record<string, unknown>, commandSandbox?: BoundCommandSandbox) => registry.execute(
    { id: 'c', type: 'function', function: { name: 'exec_command', arguments: { cmd: process.execPath, args: ['-e', 'console.log("ran")'], ...args } } },
    { metadata: {}, sessionId: 'local-session', ...(commandSandbox ? { commandSandbox } : {}) },
  )
  const sandbox: BoundCommandSandbox = { runner: 'seatbelt', wrap: argv => [...argv], env: {} }
  const restore = enableLocalOnly({})
  try {
    await expect(exec({})).rejects.toThrow(/no sandbox without network is available/)
    await expect(exec({ unsandboxed: true }, sandbox)).rejects.toThrow(/outside the no-network sandbox/)
    expect(JSON.parse(await exec({}, sandbox))).toMatchObject({ exitCode: 0, sandbox: 'seatbelt' })
  } finally { restore() }
}, 'xerxes-local-exec-'))

test('local mode hands commands the sandbox under accept-all too', async () => {
  const sandbox: BoundCommandSandbox = { runner: 'seatbelt', wrap: argv => [...argv], env: {} }, seen: Array<BoundCommandSandbox | undefined> = []
  const turn = async () => {
    let round = 0
    const llm: LlmClient = { async *stream(): AsyncGenerator<LlmDelta> { if (round++ === 0) { yield { toolCalls: [{ id: 'run', type: 'function', function: { name: 'exec_command', arguments: { cmd: 'true' } } }] }; return } yield { content: 'done' } } }
    for await (const _ of runTurn({ model: 'local', state: createAgentState([]), userMessage: 'go', permissionMode: 'accept-all', tools: [EXEC_COMMAND_DEFINITION] }, {
      llm, runSafety: { toolDisposition: () => undefined, commandSandbox: () => sandbox, approved: () => undefined },
      toolExecutor: { execute: async (_c, ctx) => { seen.push(ctx.commandSandbox); return 'ok' } },
    })) {}
  }
  await turn()
  const restore = enableLocalOnly({})
  try { await turn() } finally { restore() }
  expect(seen).toEqual([undefined, sandbox])
})

test('the launch environment is still readable after fully local mode sets its own switches', () => {
  const env: Record<string, string | undefined> = { HOME: '/tmp/u', XERXES_MODELS_DEV: '1' }
  const restore = enableLocalOnly(env)
  try { expect(env.XERXES_LOCAL_ONLY).toBe('1'); expect(environmentBeforeLocalOnly(env)).toEqual({ HOME: '/tmp/u', XERXES_MODELS_DEV: '1' }) } finally { restore() }
  expect(environmentBeforeLocalOnly(env)).toEqual(env)
})
