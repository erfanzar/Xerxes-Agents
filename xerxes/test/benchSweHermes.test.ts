// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod, mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { createHermesAdapter, createXerxesAdapter, hermesSandboxProfile, PROXY_DUMMY_KEY, XERXES_BENCH_PROFILE, type AdapterRunContext } from '../bench/swe/adapters.js'
import { parseHermesStream } from '../bench/swe/hermesStream.js'
import { bunCommandRunner, type CommandResult } from '../bench/swe/types.js'

const withTemp = async (fn: (dir: string) => Promise<void>): Promise<void> => {
  const dir = await mkdtemp(join(tmpdir(), 'bench-hermes-'))
  try { await fn(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}

const ctxIn = (dir: string, extra: Partial<AdapterRunContext> = {}): AdapterRunContext => ({
  runId: 'r', workspaceDir: join(dir, 'ws'), homeDir: join(dir, 'home'), promptFile: join(dir, 'prompt.md'), promptText: 'fix the bug',
  proxyBaseUrl: 'http://127.0.0.1:9/r/r', provider: 'openai', model: 'qwen/qwen3-4b-2507', maxCalls: 40, timeoutMs: 30_000, ...extra,
})

const lines = (...records: Record<string, unknown>[]): string => records.map(r => JSON.stringify({ ...r, timestamp: 1 })).join('\n')
const run = (stdout: string, over: Partial<CommandResult> = {}): CommandResult => ({ exitCode: 0, stdout, stderr: '', timedOut: false, wallMs: 1, ...over })
const tokens = { input: 200, output: 40, total: 240, cache_read: 5, cache_write: 0 }

// Recorded from a live Hermes v1.0.6 probe against a scripted upstream (tool call, then text).
const LIVE_TOOL_RUN = [
  '{"type": "system", "subtype": "init", "model": "m-test", "session_id": "", "timestamp": 1797527014399}',
  '{"type": "tool_use", "name": "terminal", "tool_call_id": "c1", "input": {"command": "cat a.txt"}, "timestamp": 1797527021539}',
  '{"type": "tool_result", "name": "terminal", "tool_call_id": "c1", "output": "{\\"output\\": \\"hello\\", \\"exit_code\\": 0, \\"error\\": null}", "duration_ms": 112, "is_error": false, "timestamp": 1797527021651}',
  '{"type": "text", "text": "\\n\\nDONE", "timestamp": 1797527021670}',
  '{"type": "result", "session_id": "local-bf55", "exit_code": 0, "text": "DONE", "tokens": {"input": 200, "output": 40, "total": 240, "cache_read": 0, "cache_write": 0}, "duration_ms": 7359, "timestamp": 1797527021758}',
].join('\n')

const LIVE_MAX_TURNS_TEXT = "I ran out of steps for this turn (2 tool calls) before finishing, and couldn't produce a summary. Send `continue` to keep going, or raise `max_iterations` in your config."

test('parser: live completed run with a tool call', () => {
  const trace = parseHermesStream(run(LIVE_TOOL_RUN))
  expect(trace).toMatchObject({
    outcome: 'completed', finalText: 'DONE', sessionId: 'local-bf55', sawResult: true,
    toolCalls: [{ name: 'terminal', ok: true, durationMs: 112 }],
    usage: { inputTokens: 200, outputTokens: 40, cacheReadTokens: 0, cacheWriteTokens: 0 },
  })
})

test('parser: tool errors, unmatched tool_use, usage, streamed-text fallback', () => {
  const stdout = lines(
    { type: 'system', subtype: 'init', model: 'm', session_id: '' },
    { type: 'tool_use', name: 'patch', tool_call_id: 'a' },
    { type: 'tool_result', name: 'patch', tool_call_id: 'a', output: 'boom', duration_ms: 7, is_error: true },
    { type: 'tool_use', name: 'read_file' },
    { type: 'tool_result', name: 'read_file', output: 'ok', duration_ms: 3, is_error: false },
    { type: 'tool_use', name: 'terminal', tool_call_id: 'z' },
  )
  const trace = parseHermesStream(run(stdout, { exitCode: 137 }))
  expect(trace.outcome).toBe('error')
  expect(trace.sawResult).toBeFalse()
  expect(trace.toolCalls).toEqual([{ name: 'patch', ok: false, durationMs: 7 }, { name: 'read_file', ok: true, durationMs: 3 }, { name: 'terminal', ok: false }])

  const withResult = parseHermesStream(run(lines({ type: 'text', text: 'hel' }, { type: 'text', text: 'lo' }, { type: 'result', exit_code: 0, text: '', tokens })))
  expect(withResult).toMatchObject({ outcome: 'completed', finalText: 'hello', usage: { inputTokens: 200, outputTokens: 40, cacheReadTokens: 5 } })
})

test('parser: outcomes partial (max turns), error, interrupted, timeout', () => {
  expect(parseHermesStream(run(lines({ type: 'result', exit_code: 1, text: LIVE_MAX_TURNS_TEXT, tokens }), { exitCode: 1 })).outcome).toBe('partial')
  expect(parseHermesStream(run(lines({ type: 'result', exit_code: 1, text: '', error: 'credentials or agent init failed', tokens }), { exitCode: 1 }))).toMatchObject({ outcome: 'error', error: 'credentials or agent init failed' })
  expect(parseHermesStream(run(lines({ type: 'result', exit_code: 130, text: '', error: 'Interrupted', tokens }), { exitCode: 130 })).outcome).toBe('interrupted')
  expect(parseHermesStream(run(lines({ type: 'system', subtype: 'init' }), { exitCode: 124, timedOut: true })).outcome).toBe('timeout')
  expect(parseHermesStream(run('not json\n', { exitCode: 2 })).outcome).toBe('error')
})

test('sandbox profile walls off the account ~/.hermes for files and unix sockets', () => {
  const profile = hermesSandboxProfile('/Users/someone/.hermes')
  expect(profile).toContain('(allow default)')
  expect(profile).toContain('(deny file-read* file-write* (subpath "/Users/someone/.hermes"))')
  expect(profile).toContain('(deny network-outbound (remote unix-socket (subpath "/Users/someone/.hermes")))')
})

/** Fake sandbox-exec (drops `-p <profile>`, records it) and fake hermes (records argv/env, emits stream-json). */
async function fakeBinaries(dir: string): Promise<{ sandboxExec: string; hermes: string; log: string }> {
  const bin = join(dir, 'bin'); await mkdir(bin, { recursive: true })
  const log = join(dir, 'log')
  const sandboxExec = join(bin, 'sandbox-exec'), hermes = join(bin, 'hermes')
  await writeFile(sandboxExec, `#!/bin/sh\n[ "$1" = "-p" ] || exit 64\nprintf '%s' "$2" > "${log}.profile"\nshift 2\nexec "$@"\n`)
  await writeFile(hermes, [
    '#!/bin/sh',
    `for a in "$@"; do printf '%s\\n' "$a"; done > "${log}.argv"`,
    `printf 'HOME=%s\\nHERMES_HOME=%s\\n' "$HOME" "$HERMES_HOME" > "${log}.env"`,
    'touch "$HERMES_HOME/state.db"',
    `echo '{"type":"system","subtype":"init","model":"m","session_id":""}'`,
    `echo '{"type":"tool_use","name":"terminal","tool_call_id":"c1","input":{"command":"ls"}}'`,
    `echo '{"type":"tool_result","name":"terminal","tool_call_id":"c1","output":"x","duration_ms":12,"is_error":false}'`,
    `echo '{"type":"text","text":"DONE"}'`,
    `echo '{"type":"result","session_id":"s1","exit_code":0,"text":"DONE","tokens":{"input":10,"output":2,"total":12,"cache_read":0,"cache_write":0},"duration_ms":5}'`,
    '',
  ].join('\n'))
  await chmod(sandboxExec, 0o755); await chmod(hermes, 0o755)
  return { sandboxExec, hermes, log }
}

test.skipIf(process.platform !== 'darwin')('hermes adapter: argv, private-home config and an end-to-end fake run', async () => withTemp(async dir => {
  const { sandboxExec, hermes, log } = await fakeBinaries(dir)
  const accountHome = join(dir, 'account'); await mkdir(join(accountHome, '.hermes'), { recursive: true })
  await mkdir(join(dir, 'ws'), { recursive: true }); await writeFile(join(dir, 'prompt.md'), 'fix the bug')
  const adapter = createHermesAdapter({ executable: hermes, accountHome, sandboxExec })
  expect(adapter.confirmed).toBeTrue()
  const spec = await adapter.prepare(ctxIn(dir, { contextWindow: 65_536 }))
  const base = 'http://127.0.0.1:9/r/r/v1'
  expect(spec.argv).toEqual([
    sandboxExec, '-p', hermesSandboxProfile(join(accountHome, '.hermes')), hermes, 'chat',
    '--query-file', join(dir, 'prompt.md'), '--oneshot', '--format', 'stream-json',
    '--provider', 'custom', '--base-url', base, '--api-key', PROXY_DUMMY_KEY,
    '-m', 'qwen/qwen3-4b-2507', '--max-turns', '40', '--yolo',
  ])
  expect(spec.argv).not.toContain('fix the bug') // prompt only via --query-file
  expect(spec.env).toMatchObject({ HOME: join(dir, 'home'), HERMES_HOME: join(dir, 'home', '.hermes') })
  expect(Object.entries(spec.env ?? {}).filter(([k]) => /API_KEY/.test(k)).every(([, v]) => v === PROXY_DUMMY_KEY)).toBeTrue()
  expect(Object.keys(spec.env ?? {}).some(k => /^GIT_/.test(k))).toBeFalse()

  const yaml = await readFile(join(dir, 'home', '.hermes', 'config.yaml'), 'utf8')
  expect(yaml).toContain('  default: "qwen/qwen3-4b-2507"\n  provider: custom\n')
  expect(yaml).toContain(`  base_url: "${base}"\n  context_length: 65536\n`)
  expect(yaml).toContain('gateway:\n  unmanaged_idle_exit_seconds: 5\n')
  expect(yaml).toContain('  title_generation:\n    model_upgrade_enabled: false\n')
  expect(yaml).not.toMatch(/toolsets|skills|platforms|cron/)

  const result = await bunCommandRunner(spec)
  expect(result.exitCode).toBe(0)
  expect(adapter.parse(result)).toMatchObject({ outcome: 'completed', finalText: 'DONE', toolCalls: [{ name: 'terminal', ok: true, durationMs: 12 }], usage: { inputTokens: 10, outputTokens: 2 } })
  expect((await readFile(`${log}.argv`, 'utf8')).trim().split('\n')).toEqual(spec.argv.slice(4))
  expect(await readFile(`${log}.env`, 'utf8')).toBe(`HOME=${join(dir, 'home')}\nHERMES_HOME=${join(dir, 'home', '.hermes')}\n`)
  expect(await readFile(`${log}.profile`, 'utf8')).toBe(hermesSandboxProfile(join(accountHome, '.hermes')))
  // Writes landed in the private home; the account home is untouched.
  expect((await stat(join(dir, 'home', '.hermes', 'state.db'))).isFile()).toBeTrue()
  await expect(stat(join(accountHome, '.hermes', 'state.db'))).rejects.toThrow()
}))

test.skipIf(process.platform !== 'darwin')('hermes adapter fails closed', async () => withTemp(async dir => {
  const { sandboxExec, hermes } = await fakeBinaries(dir)
  const accountHome = join(dir, 'account'); await mkdir(join(accountHome, '.hermes'), { recursive: true })
  // No context window: no pin.
  const plain = createHermesAdapter({ executable: hermes, accountHome, sandboxExec })
  await plain.prepare(ctxIn(dir))
  expect(await readFile(join(dir, 'home', '.hermes', 'config.yaml'), 'utf8')).not.toContain('context_length')
  // Missing sandbox-exec: refuse rather than run unsandboxed.
  await expect(createHermesAdapter({ executable: hermes, accountHome, sandboxExec: join(dir, 'nope') }).prepare(ctxIn(dir))).rejects.toThrow('refusing to run unsandboxed')
  // A private home that is the account home or inside the real ~/.hermes is refused.
  await expect(plain.prepare(ctxIn(dir, { homeDir: accountHome }))).rejects.toThrow('hermes isolation')
  await expect(plain.prepare(ctxIn(dir, { homeDir: join(accountHome, '.hermes', 'x') }))).rejects.toThrow('hermes isolation')
  await expect(plain.prepare(ctxIn(dir, { provider: 'anthropic' }))).rejects.toThrow('openai')
}))

test('xerxes adapter passes --context-window through a private profiles.json, and only when set', async () => withTemp(async dir => {
  const adapter = createXerxesAdapter({ cliPath: '/x/cli.ts', bunExecutable: '/b/bun' })
  await adapter.prepare(ctxIn(dir))
  await expect(stat(join(dir, 'home', 'profiles.json'))).rejects.toThrow()
  await adapter.prepare(ctxIn(dir, { contextWindow: 65_536 }))
  const doc = JSON.parse(await readFile(join(dir, 'home', 'profiles.json'), 'utf8'))
  expect(doc.active).toBe(XERXES_BENCH_PROFILE)
  expect(doc.profiles[XERXES_BENCH_PROFILE]).toMatchObject({
    provider: 'openai', base_url: 'http://127.0.0.1:9/r/r/v1', api_key: PROXY_DUMMY_KEY, model: 'qwen/qwen3-4b-2507',
    sampling: {}, model_overrides: { 'qwen/qwen3-4b-2507': { context_limit: 65_536 } },
  })
  // The route still comes from runtime.* in config.json.
  const config = JSON.parse(await readFile(join(dir, 'home', 'daemon', 'config.json'), 'utf8'))
  expect(config.runtime).toEqual({ provider: 'openai', model: 'qwen/qwen3-4b-2507', base_url: 'http://127.0.0.1:9/r/r/v1', api_key: PROXY_DUMMY_KEY })
}))

test('xerxes headless resolves the bench profile window through its real ProfileStore', async () => withTemp(async dir => {
  const adapter = createXerxesAdapter({ cliPath: '/x/cli.ts', bunExecutable: '/b/bun' })
  await adapter.prepare(ctxIn(dir, { contextWindow: 65_536 }))
  const { ProfileStore, resolvedProfileContextLimit } = await import('../src/bridge/profiles.js')
  const store = new ProfileStore(join(dir, 'home', 'profiles.json'))
  expect(resolvedProfileContextLimit(store.active(), 'qwen/qwen3-4b-2507')).toBe(65_536)
}))
