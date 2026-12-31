// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { stripTurnContext } from '../src/context/assembly.js'
import { decodeTranscriptBuffer } from '../src/session/zstdTranscriptCodec.js'
import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')

function spawnCli(args: readonly string[], cwd?: string, env?: Record<string, string | undefined>) {
  return new Promise<{ exitCode: number; stdout: string; stderr: string }>((resolve, reject) => {
    const child = spawn(process.execPath, [CLI, ...args], { ...(cwd ? { cwd } : {}), ...(env ? { env } : {}), stdio: ['ignore', 'pipe', 'pipe'] })
    const out: Buffer[] = [], err: Buffer[] = []
    child.stdout.on('data', (c: Buffer) => out.push(c)); child.stderr.on('data', (c: Buffer) => err.push(c))
    child.on('error', reject)
    child.on('close', code => resolve({ exitCode: code ?? 1, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }))
  })
}

const sseResponse = (events: readonly Record<string, unknown>[]) =>
  new Response(`${events.map(e => `data: ${JSON.stringify(e)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'Content-Type': 'text/event-stream' } })

type ResumedRun = { exitCode: number; stdout: string; stderr: string; project: string; persisted: { messages: Array<{ content?: string; role: string }>; turn_count: number } }

async function runResumed(
  prefix: string,
  sessionId: string,
  prompt: string,
  fetchFn: (req: Request) => Response | Promise<Response>,
  opts: { permissionMode?: string | undefined; prior?: readonly { role: string; content: string }[]; after?: (run: ResumedRun) => Promise<void> | void } = {},
) {
  return withTempDir(async root => {
    const home = join(root, 'home'), project = join(root, 'project'), sessions = join(home, 'sessions')
    const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: fetchFn })
    let run: ResumedRun
    try {
      await Promise.all([mkdir(join(home, 'daemon'), { recursive: true }), mkdir(project, { recursive: true }), mkdir(sessions, { recursive: true })])
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({
        runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${server.url}v1`, api_key: 'test-key', ...(opts.permissionMode === undefined ? {} : { permission_mode: opts.permissionMode }) },
      }), 'utf8')
      await writeFile(join(sessions, `${sessionId}.json`), JSON.stringify({
        session_id: sessionId, key: sessionId, cwd: project, agent_id: 'default', updated_at: '2026-07-14T00:00:00.000Z', turn_count: 1,
        messages: opts.prior ?? [{ role: 'user', content: 'remember this persisted context' }, { role: 'assistant', content: 'I remembered it.' }],
      }), 'utf8')
      const res = await spawnCli(['--resume', sessionId, prompt], project, { ...process.env, XERXES_HOME: home })
      const zstPath = join(sessions, `${sessionId}.json.zst`), transcriptPath = existsSync(zstPath) ? zstPath : join(sessions, `${sessionId}.json`)
      const persisted = decodeTranscriptBuffer(new Uint8Array(await readFile(transcriptPath))) as ResumedRun['persisted']
      run = { ...res, project, persisted }
    } finally { server.stop(true) }
    await opts.after?.(run)
    return run
  }, prefix)
}

async function resumeWithAWrite(permissionMode: string | undefined, check: (run: { project: string; stderr: string }) => Promise<void>) {
  const requests: Array<Record<string, unknown>> = []
  await runResumed('xerxes-bun-cli-resume-', 'feedface', 'continue the saved work', async req => {
    requests.push(await req.json() as Record<string, unknown>)
    if (requests.length === 1) {
      return sseResponse([{ choices: [{ delta: { tool_calls: [{ index: 0, id: 'write-1', function: { name: 'WriteFile', arguments: '{"file_path":"accepted.txt","content":"accepted without a TUI"}' } }] }, finish_reason: 'tool_calls' }] }])
    }
    return sseResponse([{ choices: [{ delta: { content: 'resumed' }, finish_reason: null }] }, { choices: [{ delta: { content: ' reply' }, finish_reason: 'stop' }], usage: { prompt_tokens: 8, completion_tokens: 2 } }])
  }, {
    permissionMode,
    after: async run => {
      expect(run.exitCode).toBe(0); expect(run.stdout).toBe('resumed reply\n'); expect(requests).toHaveLength(2)
      const messages = Array.isArray(requests[0]?.messages) ? requests[0].messages : []
      expect(messages).toEqual(expect.arrayContaining([
        expect.objectContaining({ role: 'user', content: 'remember this persisted context' }),
        expect.objectContaining({ role: 'assistant', content: 'I remembered it.' }),
        // This chat was saved before chats carried a start snapshot, so the first new message brings one.
        expect.objectContaining({ role: 'user', content: expect.stringMatching(/^<turn-context>[\s\S]*# Session start\n- Date: [\s\S]*<\/turn-context>\n\ncontinue the saved work$/) }),
      ]))
      const tools = Array.isArray(requests[0]?.tools) ? requests[0].tools : []
      expect(tools).toEqual(expect.arrayContaining([expect.objectContaining({ function: expect.objectContaining({ name: 'WriteFile' }) })]))
      expect(tools).not.toEqual(expect.arrayContaining([expect.objectContaining({ function: expect.objectContaining({ name: 'AskUserQuestionTool' }) })]))
      expect(run.persisted.turn_count).toBe(2)
      expect(run.persisted.messages).toEqual(expect.arrayContaining([
        { role: 'user', content: expect.stringMatching(/\n\ncontinue the saved work$/), text: 'continue the saved work' },
        { role: 'assistant', content: 'resumed reply', turn_outcome: { version: 1, reason: 'completed', turn_id: expect.any(String) } },
      ]))
      await check({ project: run.project, stderr: run.stderr })
    },
  })
}

test('CLI keeps a bare --resume interactive when standard input is not a terminal', async () => {
  const { stderr, exitCode } = await spawnCli(['--resume', 'deadbeef'])
  expect(exitCode).not.toBe(0); expect(stderr).toContain('The interactive TUI requires a terminal')
})

test('CLI --resume in auto writes a new file without asking', () => resumeWithAWrite(undefined, async run => {
  expect(run.stderr).toBe(''); expect(await Bun.file(join(run.project, 'accepted.txt')).text()).toBe('accepted without a TUI')
}))

test('CLI --resume keeps a configured manual mode and refuses the write without waiting', () => resumeWithAWrite('manual', async run => {
  expect(run.stderr).toContain('Refused without asking'); expect(await Bun.file(join(run.project, 'accepted.txt')).exists()).toBe(false)
}))

test('CLI --resume rejects a flag in place of the session ID', async () => {
  const { stderr, exitCode } = await spawnCli(['--resume', '--help'])
  expect(exitCode).not.toBe(0); expect(stderr).toContain('The --resume option requires a session ID, not the flag --help')
})

test('CLI --resume exits non-zero when the resumed turn fails at the provider', async () => {
  const { stderr, exitCode } = await runResumed('xerxes-bun-cli-resume-fail-', 'bad0f00d', 'continue', () =>
    new Response(JSON.stringify({ error: { message: 'invalid api key' } }), { headers: { 'Content-Type': 'application/json' }, status: 401 }), {
    permissionMode: 'accept-all', prior: [{ role: 'user', content: 'persisted context' }, { role: 'assistant', content: 'acknowledged' }],
  })
  expect(exitCode).toBe(1); expect(stderr).toContain('Provider error:')
})
