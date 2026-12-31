// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { spawn } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { version } from '../package.json' with { type: 'json' }
import { stripTurnContext } from '../src/context/assembly.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')

interface CliResult { readonly exitCode: number; readonly stderr: string; readonly stdout: string }

function spawnCli(args: readonly string[], cwd: string, env: Record<string, string | undefined>): Promise<CliResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [CLI, ...args], { cwd, env, stdio: ['ignore', 'pipe', 'pipe'] })
    const out: Buffer[] = [], err: Buffer[] = []
    child.stdout.on('data', (c: Buffer) => out.push(c))
    child.stderr.on('data', (c: Buffer) => err.push(c))
    child.on('error', reject)
    child.on('close', code => resolve({ exitCode: code ?? 1, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }))
  })
}

async function runCli(args: readonly string[], options: { readonly config?: unknown } = {}): Promise<CliResult> {
  return withTempDir(async root => {
    const home = join(root, 'home')
    if (options.config !== undefined) {
      await mkdir(join(home, 'daemon'), { recursive: true })
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify(options.config), 'utf8')
    }
    return spawnCli(args, root, { ...process.env, XERXES_HOME: home })
  }, 'xerxes-bun-cli-hardening-')
}

async function seedSession(home: string, project: string, sessionId: string): Promise<void> {
  const sessions = join(home, 'sessions')
  await Promise.all([mkdir(join(home, 'daemon'), { recursive: true }), mkdir(project, { recursive: true }), mkdir(sessions, { recursive: true })])
  await writeFile(join(sessions, `${sessionId}.json`), JSON.stringify({
    session_id: sessionId, key: sessionId, cwd: project, agent_id: 'default', updated_at: '2026-07-14T00:00:00.000Z', turn_count: 1,
    messages: [{ role: 'user', content: 'earlier context' }, { role: 'assistant', content: 'kept.' }],
  }), 'utf8')
}

const sseReply = (content: string, usage?: Record<string, number>) => new Response(
  `data: ${JSON.stringify({ choices: [{ delta: { content }, finish_reason: 'stop' }], ...(usage ? { usage } : {}) })}\n\ndata: [DONE]\n\n`,
  { headers: { 'Content-Type': 'text/event-stream' } },
)

test('-v prints the version and exits zero', async () => {
  const result = await runCli(['-v'])
  expect(result.exitCode).toBe(0); expect(result.stderr).toBe(''); expect(result.stdout.trim()).toBe(version)
})

test('-V and --version still print the version', async () => {
  for (const flag of ['-V', '--version']) {
    const result = await runCli([flag])
    expect(result.exitCode).toBe(0); expect(result.stdout.trim()).toBe(version)
  }
})

test('an unrecognized top-level long flag is a usage error, never a prompt', async () => {
  const result = await runCli(['--unknownflag', 'hello'])
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain("Unknown option '--unknownflag'"); expect(result.stderr).toContain("'--'")
})

test('an unrecognized top-level short flag is a usage error too', async () => {
  const result = await runCli(['-x', 'hi'])
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain("Unknown option '-x'")
})

test('--resume rejects dash-led prompt words instead of resuming with them', async () => {
  const result = await runCli(['--resume', 'abc123', '--model', 'gpt-4', 'hi'])
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain("Unknown option '--model'")
  expect(result.stderr).toContain('xerxes --resume <session_id> -- --model'); expect(result.stderr).not.toMatch(/^\s+at\b/m)
})

test('-r rejects dash-led prompt words with the same guard', async () => {
  const result = await runCli(['-r', 'abc123', '--verbose'])
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain("Unknown option '--verbose'")
})

test('--resume sends everything after the -- separator verbatim as the resumed prompt', async () => {
  await withTempDir(async root => {
    const home = join(root, 'home'), project = join(root, 'project'), sessionId = 'beadcafe'
    await seedSession(home, project, sessionId)
    const { stdout, stderr, exitCode } = await spawnCli(['--resume', sessionId, '--', '--model', 'gpt-4'], project, { ...process.env, XERXES_HOME: home })
    expect(exitCode).toBe(0); expect(stderr).toBe(''); expect(stdout).toContain('--model gpt-4'); expect(stdout).not.toContain('Unknown option')
  }, 'xerxes-bun-cli-resume-sep-')
})

test('a one-shot without any configured provider renders a clean two-line usage error', async () => {
  const result = await runCli(['--', '--', '--weird-prompt'])
  expect(result.exitCode).toBe(1)
  expect(result.stderr).toContain('One-shot execution requires a configured runtime connection or active provider profile')
  expect(result.stderr).toContain("run 'xerxes --help' for usage."); expect(result.stderr).not.toMatch(/^\s+at\b/m)
})

test('-- sends everything after the marker verbatim as the prompt', async () => {
  await withTempDir(async root => {
    const home = join(root, 'home'), project = join(root, 'project'), requests: Array<Record<string, unknown>> = []
    const server = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(req) { requests.push(await req.json() as Record<string, unknown>); return sseReply('verbatim received') } })
    try {
      await Promise.all([mkdir(join(home, 'daemon'), { recursive: true }), mkdir(project, { recursive: true })])
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({
        project_directory: project,
        runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${server.url}v1`, api_key: 'test-key', permission_mode: 'accept-all' },
      }), 'utf8')
      const env = { ...process.env, XERXES_HOME: home }
      for (const argv of [['--', '--', '--weird', 'prompt'], ['explain', '--', '--model']]) {
        const res = await spawnCli(argv, project, env)
        expect(res.exitCode).toBe(0); expect(res.stderr).toBe(''); expect(res.stdout).toBe('verbatim received\n')
      }
      expect(requests).toHaveLength(2)
      const userContents = requests.map(r => (Array.isArray(r.messages) ? r.messages : []).find(
        (m): m is { role: string; content: string } => typeof m === 'object' && m !== null && (m as { role?: unknown }).role === 'user' && typeof (m as { content?: unknown }).content === 'string',
      )?.content ?? '').map(stripTurnContext)
      expect(userContents).toContain('--weird prompt'); expect(userContents).toContain('explain --model')
    } finally { server.stop(true) }
  }, 'xerxes-bun-cli-hardening-sep-')
})

test('a lone -- (consumed by the bun launcher) falls back to reading standard input', async () => {
  const result = await runCli(['--'])
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain('No prompt was provided')
})

test('an empty prompt after the -- separator explains itself instead of prompting empty', async () => {
  const result = await runCli(['--', '--'])
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain("Put prompt text after '--'")
})

test('daemon rejects an out-of-range websocket_port instead of silently using the default', async () => {
  const result = await runCli(['daemon'], { config: { control: { websocket_port: 99_999 } } })
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain('control.websocket_port'); expect(result.stderr).toContain('must be between 0 and 65535')
})

test('daemon rejects an unparseable websocket_port with the integer wording', async () => {
  const result = await runCli(['daemon'], { config: { control: { websocket_port: 'soon-ish' } } })
  expect(result.exitCode).toBe(1); expect(result.stderr).toContain('control.websocket_port'); expect(result.stderr).toContain('must be a finite integer')
})

test('XERXES_AUDIT records survive process exit: queued turns land in the JSONL sink', async () => {
  await withTempDir(async root => {
    const home = join(root, 'home'), project = join(root, 'project'), sessionId = 'cafe1234'
    const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: () => sseReply('audited', { prompt_tokens: 1, completion_tokens: 1 }) })
    try {
      await seedSession(home, project, sessionId)
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({
        runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${server.url}v1`, api_key: 'test-key', permission_mode: 'accept-all' },
      }), 'utf8')
      const { stdout, exitCode } = await spawnCli(['--resume', sessionId, 'audit me'], project, { ...process.env, XERXES_AUDIT: '1', XERXES_HOME: home })
      expect(exitCode).toBe(0); expect(stdout).toContain('audited')
      const eventTypes = (await readFile(join(home, 'audit', 'events.jsonl'), 'utf8')).split('\n').filter(l => l.trim()).map(l => (JSON.parse(l) as { event_type?: string }).event_type ?? '')
      expect(eventTypes).toContain('turn_start'); expect(eventTypes).toContain('turn_end')
    } finally { server.stop(true) }
  }, 'xerxes-bun-cli-audit-')
})

test('registry capabilities refine concurrency per invocation args, fail closed otherwise', () => {
  const registry = new ToolRegistry()
  registry.register({ type: 'function', function: { name: 'exec_command', description: 'run a shell command', parameters: { properties: {}, type: 'object' } } }, () => 'ok')
  const baseline = registry.capabilities('exec_command')
  expect(baseline.concurrencySafe).toBeFalse()
  const readOnly = registry.capabilities('exec_command', undefined, { cmd: 'echo', args: ['hi'] })
  expect(readOnly.concurrencySafe).toBeTrue(); expect(readOnly.readOnly).toBe(baseline.readOnly); expect(readOnly.destructive).toBe(baseline.destructive)
  expect(registry.capabilities('exec_command', undefined, { cmd: 'rm', args: ['-rf', 'build'] }).concurrencySafe).toBeFalse()
})
