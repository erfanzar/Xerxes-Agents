// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { AgentSettingsStore } from '../src/agents/settingsStore.js'
import { ProfileStore } from '../src/bridge/profiles.js'
import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')

test('ACP CLI advertises the native delegation surface', () => withTempDir(async root => {
  const home = join(root, 'home'), project = join(root, 'project')
  await Promise.all([mkdir(join(home, 'daemon'), { recursive: true }), mkdir(project, { recursive: true })])
  await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ runtime: { model: 'gpt-4o', provider: 'openai', base_url: 'http://127.0.0.1:1/v1', api_key: 'test-key', permission_mode: 'accept-all' } }), 'utf8')
  new AgentSettingsStore(join(home, 'daemon', 'agent-settings.sqlite')).save({ smart: { model: 'gpt-5', reasoning_effort: 'high' } }, 0)

  const child = Bun.spawn([process.execPath, CLI, 'acp', '--project-dir', project], { env: { ...process.env, XERXES_HOME: home }, stdin: 'pipe', stderr: 'pipe', stdout: 'pipe' })
  child.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id: 1, method: 'tools/list', params: {} })}\n${JSON.stringify({ jsonrpc: '2.0', id: 2, method: 'shutdown', params: {} })}\n`)
  child.stdin.end()
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  expect({ exitCode, stderr }).toEqual({ exitCode: 0, stderr: '' })
  const frames = stdout.trim().split('\n').map(l => JSON.parse(l) as Record<string, unknown>)
  const tools = Array.isArray(frames.find(f => f.id === 1)?.result) ? frames.find(f => f.id === 1)!.result : []
  expect(tools).toEqual(expect.arrayContaining(['AgentTool', 'SpawnAgents', 'AwaitAgents', 'SkillTool'].map(name => expect.objectContaining({ function: expect.objectContaining({ name }) }))))
  expect(tools).toEqual(expect.arrayContaining([expect.objectContaining({ function: expect.objectContaining({ name: 'AgentTool', parameters: expect.objectContaining({ properties: expect.objectContaining({ intelligence: expect.objectContaining({ enum: ['smart'] }) }) }) }) })]))
  expect(frames.find(f => f.id === 2)?.result).toEqual({ ok: true })
}, 'xerxes-bun-cli-acp-'))

test('ACP CLI executes model discovery and returns its result to the model over an ACP session', () => withTempDir(async root => {
  const home = join(root, 'home'), project = join(root, 'project'), requests: { messages?: { role: string; content?: string }[] }[] = []
  let catalogs = 0
  const endpoint = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(req) {
    if (req.method === 'GET') { catalogs++; return Response.json({ data: [{ id: 'worker', context_length: 16000 }] }) }
    requests.push(await req.json() as { messages?: { role: string; content?: string }[] })
    const delta = requests.length === 1 ? { tool_calls: [{ index: 0, id: 'inventory', function: { name: 'list_available_models', arguments: JSON.stringify({ provider_profile: 'fixture' }) } }] } : { content: 'ACP inventory ready' }
    return new Response(`data: ${JSON.stringify({ choices: [{ delta, finish_reason: requests.length === 1 ? 'tool_calls' : 'stop' }] })}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
  } })
  let child: ReturnType<typeof Bun.spawn> | undefined
  try {
    await mkdir(join(home, 'daemon'), { recursive: true }); await mkdir(project, { recursive: true })
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ runtime: { model: 'worker', provider: 'openai', base_url: `${endpoint.url}v1`, api_key: 'fixture-secret', permission_mode: 'accept-all' } }))
    new ProfileStore(join(home, 'profiles.json')).save({ name: 'fixture', provider: 'openai', baseUrl: `${endpoint.url}v1`, apiKey: 'fixture-secret', model: 'worker' })
    const proc = Bun.spawn([Bun.which('bun')!, CLI, 'acp', '--project-dir', project], { env: { ...globalThis.process.env, XERXES_HOME: home }, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
    child = proc
    const stderr = new Response(proc.stderr).text(), reader = proc.stdout.getReader(), dec = new TextDecoder()
    let buffered = ''
    const receive = async (id: number): Promise<{ result?: Record<string, unknown>; error?: unknown }> => {
      for (;;) {
        const nl = buffered.indexOf('\n')
        if (nl >= 0) { const frame = JSON.parse(buffered.slice(0, nl)); buffered = buffered.slice(nl + 1); if (frame.id === id) return frame }
        else { const c = await reader.read(); if (c.done) throw new Error('ACP closed before response'); buffered += dec.decode(c.value, { stream: true }) }
      }
    }
    const send = (id: number, method: string, params: Record<string, unknown> = {}) => { proc.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n'); return receive(id) }
    const session = await send(1, 'session/open', { cwd: project })
    expect(session.error).toBeUndefined()
    expect((await send(2, 'session/prompt', { session_id: session.result?.session_id, text: 'Discover worker models' })).result).toMatchObject({ ok: true, tool_calls_count: 1 })
    expect(catalogs).toBe(1); expect(requests).toHaveLength(2)
    const tool = requests[1]?.messages?.find(m => m.role === 'tool')
    expect(tool?.content).toContain('context_window'); expect(tool?.content).toContain('worker'); expect(tool?.content).not.toContain('fixture-secret')
    await send(3, 'shutdown'); proc.stdin.end()
    expect(await proc.exited).toBe(0); expect(await stderr).toBe('')
    reader.releaseLock()
  } finally { child?.kill(); if (child) await child.exited; endpoint.stop(true) }
}, 'xerxes-acp-inventory-'))
