// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { spawn } from 'node:child_process'
import { mkdir, realpath, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { stripTurnContext } from '../src/context/assembly.js'
import { AgentSettingsStore } from '../src/agents/settingsStore.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { hashSkillFile, saveTrustedHashes } from '../src/extensions/skillsGuard.js'
import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')

const sseResponse = (events: readonly Record<string, unknown>[]): Response =>
  new Response(`${events.map(e => `data: ${JSON.stringify(e)}\n\n`).join('')}data: [DONE]\n\n`, { headers: { 'Content-Type': 'text/event-stream' } })

const completionResponse = (content: string): Response =>
  sseResponse([{ choices: [{ delta: { content }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } }])

const toolCallResponse = (id: string, name: string, args: unknown): Response =>
  sseResponse([{ choices: [{ delta: { tool_calls: [{ index: 0, id, function: { name, arguments: typeof args === 'string' ? args : JSON.stringify(args) } }] }, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 1, completion_tokens: 1 } }])

async function runOneShot(
  prefix: string,
  prompt: string,
  fetchFn: (req: Request) => Response | Promise<Response>,
  opts: { basePath?: string; apiKey?: string; setup?: (ctx: { home: string; project: string; serverUrl: string }) => Promise<void> | void } = {},
) {
  return withTempDir(async root => {
    const home = join(root, 'home'), project = join(root, 'project')
    const server = Bun.serve({ hostname: '127.0.0.1', port: 0, fetch: fetchFn })
    try {
      await Promise.all([mkdir(join(home, 'daemon'), { recursive: true }), mkdir(project, { recursive: true })])
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({
        project_directory: project,
        runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${server.url}${opts.basePath ?? 'v1'}`, api_key: opts.apiKey ?? 'test-key', permission_mode: 'accept-all' },
      }), 'utf8')
      await opts.setup?.({ home, project, serverUrl: String(server.url) })
      const { stdout, stderr, exitCode } = await new Promise<{ stdout: string; stderr: string; exitCode: number }>((resolve, reject) => {
        const child = spawn(process.execPath, [CLI, prompt], { cwd: project, env: { ...process.env, XERXES_HOME: home }, stdio: ['ignore', 'pipe', 'pipe'] })
        const out: Buffer[] = [], err: Buffer[] = []
        child.stdout.on('data', (c: Buffer) => out.push(c)); child.stderr.on('data', (c: Buffer) => err.push(c))
        child.on('error', reject)
        child.on('close', code => resolve({ exitCode: code ?? 1, stdout: Buffer.concat(out).toString('utf8'), stderr: Buffer.concat(err).toString('utf8') }))
      })
      return { stdout, stderr, exitCode }
    } finally { server.stop(true) }
  }, prefix)
}

test('one-shot CLI exposes native subagents and their catalog to the main model', async () => {
  const requests: Array<Record<string, unknown>> = []
  let calledCatalog = false
  const { stdout, stderr, exitCode } = await runOneShot('xerxes-bun-cli-oneshot-', 'inspect independent paths', async req => {
    const body = await req.json() as Record<string, unknown>
    requests.push(body)
    const toolNames = (Array.isArray(body.tools) ? body.tools : []).map(t => (t as { function?: { name?: string } }).function?.name)
    if (!calledCatalog) {
      // Deferred loading is the default: list_available_models loads through an exact-name ToolSearchTool call first.
      if (!toolNames.includes('list_available_models')) return toolCallResponse('search', 'ToolSearchTool', { query: 'list_available_models' })
      calledCatalog = true
      return toolCallResponse('catalog', 'list_available_models', { include_usage: false, provider_profile: '', query: '', offset: 0, limit: 1, revision: '' })
    }
    return sseResponse([{ choices: [{ delta: { content: 'one-shot ready' }, finish_reason: 'stop' }] }])
  }, {
    setup: async ({ home, project }) => {
      await mkdir(join(project, '.agents', 'skills', 'demo-skill'), { recursive: true })
      const skillPath = join(project, '.agents', 'skills', 'demo-skill', 'SKILL.md')
      await writeFile(skillPath, '---\nname: demo-skill\ndescription: Demonstrate live skill discovery.\n---\nFollow the demo instructions.', 'utf8')
      const canonical = await realpath(skillPath)
      await saveTrustedHashes({ [canonical]: await hashSkillFile(canonical) }, { skillsDirectory: join(home, 'skills') })
    },
  })
  expect(exitCode).toBe(0); expect(stderr).toBe(''); expect(stdout).toBe('one-shot ready\n'); expect(calledCatalog).toBeTrue()
  expect(JSON.stringify(requests.at(-1)?.messages)).toContain('configured_profiles')
  expect(JSON.stringify(requests.at(-1)?.messages)).not.toContain('Model inventory requires a session')
  const tools = Array.isArray(requests[0]?.tools) ? requests[0].tools : []
  expect(tools).toEqual(expect.arrayContaining(['AgentTool', 'SpawnAgents', 'AwaitAgents', 'SkillTool'].map(name => expect.objectContaining({ function: expect.objectContaining({ name }) }))))
  const messages = Array.isArray(requests[0]?.messages) ? requests[0].messages : []
  const system = messages.find((m): m is { content: string; role: string } => typeof m === 'object' && m !== null && (m as { role?: unknown }).role === 'system' && typeof (m as { content?: unknown }).content === 'string')
  expect(system?.content).toContain('Without a mode, delegate independent work when it helps')
  expect(system?.content).toContain('Available subagent types:')
  expect(system?.content).toContain('- reviewer: Independent read-only code review')
  expect(system?.content).toContain('demo-skill: Demonstrate live skill discovery.')
})

test('one-shot CLI waits for detached subagents and synthesizes their delivered output', async () => {
  const requests: Array<Record<string, unknown>> = []
  const { stdout, stderr, exitCode } = await runOneShot('xerxes-bun-cli-oneshot-join-', 'delegate an independent review', async req => {
    const body = await req.json() as Record<string, unknown>
    requests.push(body)
    const messages = Array.isArray(body.messages) ? body.messages : []
    if (JSON.stringify(messages).includes('[sub-agent events]')) return completionResponse('Integrated CHILD_OK.')
    const userMsgs = messages.flatMap(m => typeof m === 'object' && m !== null && (m as { role?: unknown }).role === 'user' && typeof (m as { content?: unknown }).content === 'string' ? [(m as { content: string }).content] : [])
    if (userMsgs.some(m => stripTurnContext(m) === 'Inspect independently and return CHILD_OK.')) return completionResponse('Child independently found CHILD_OK.')
    if (messages.some(m => typeof m === 'object' && m !== null && (m as { role?: unknown }).role === 'tool' && (m as { name?: unknown }).name === 'SpawnAgents')) {
      return sseResponse([{ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 0 } }])
    }
    return toolCallResponse('spawn-review', 'SpawnAgents', {
      agents: [{ name: 'review-one', prompt: 'Inspect independently and return CHILD_OK.', subagent_type: 'reviewer', title: 'Independent review' }],
      wait: false,
    })
  })
  expect(exitCode).toBe(0); expect(stderr).toBe(''); expect(stdout).toBe('Integrated CHILD_OK.\n')
  expect(requests.some(r => JSON.stringify(r).includes('[sub-agent events]'))).toBeTrue()
  expect(requests.some(r => JSON.stringify(r).includes('Child independently found CHILD_OK.'))).toBeTrue()
})

test('one-shot CLI exits non-zero when the provider turn fails terminally', async () => {
  const { stdout, stderr, exitCode } = await runOneShot('xerxes-bun-cli-oneshot-fail-', 'say hello', () =>
    new Response(JSON.stringify({ error: { message: 'invalid api key' } }), { headers: { 'Content-Type': 'application/json' }, status: 401 }))
  expect(exitCode).toBe(1); expect(stderr).toContain('Provider error:'); expect(stderr).toContain('401'); expect(stdout).toContain('[Error:')
})

test('one-shot child uses TUI-saved tier provider credentials, model and effort', async () => {
  let parentCalls = 0
  const discoveryCredentials: (string | null)[] = []
  const childRequests: { body: Record<string, unknown>; auth: string | null }[] = []
  const { stdout, stderr, exitCode } = await runOneShot('xerxes-tier-cli-', 'Delegate this test', async req => {
    const pathname = new URL(req.url).pathname
    if (req.method === 'GET' && pathname === '/child/v1/models') { discoveryCredentials.push(req.headers.get('authorization')); return Response.json({ data: [{ id: 'gpt-5' }] }) }
    const body = await req.json() as Record<string, unknown>
    if (pathname.startsWith('/child/')) { childRequests.push({ body, auth: req.headers.get('authorization') }); return completionResponse('CHILD_PROVIDER_OK') }
    if (parentCalls++ > 0) return completionResponse('Delegated successfully.')
    return toolCallResponse('delegate', 'SpawnAgents', { agents: [{ title: 'Tier test', prompt: 'Return CHILD_PROVIDER_OK', subagent_type: 'reviewer', intelligence: 'smart' }], wait: true })
  }, {
    basePath: 'parent/v1', apiKey: 'parent-key',
    setup: ({ home, serverUrl }) => {
      new ProfileStore(join(home, 'profiles.json')).save({ name: 'child-profile', provider: 'openai', model: 'gpt-5', baseUrl: `${serverUrl}child/v1`, apiKey: 'child-key' })
      new AgentSettingsStore(join(home, 'daemon', 'agent-settings.sqlite')).save({ smart: { model: 'gpt-5', provider_profile: 'child-profile', reasoning_effort: 'high' } }, 0)
    },
  })
  expect(exitCode).toBe(0); expect(stderr).toBe(''); expect(stdout).toContain('Delegated successfully')
  expect(childRequests).toHaveLength(1); expect(discoveryCredentials).toEqual(['Bearer child-key', 'Bearer child-key'])
  expect(childRequests[0]?.auth).toBe('Bearer child-key'); expect(childRequests[0]?.body).toMatchObject({ model: 'gpt-5', reasoning_effort: 'high' })
})
