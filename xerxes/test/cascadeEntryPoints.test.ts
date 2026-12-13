// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { Xerxes } from '../src/xerxes.js'
import { withTempDir } from './support/tempWorkspace.js'

const LEAN_MARKER = 'You are Xerxes, an assistant for code and data work'
const RETRY_MARKER = 'failed these checks'
const WRITE_CSV = { name: 'WriteFile', arguments: { file_path: 'out.xlsx', content: 'region,revenue\nnorth,10\n' } }
const WRITE_WB = { name: 'XlsxWriter', arguments: { path: 'out.xlsx', overwrite: true, sheets: [{ name: 'Revenue', rows: [['region', 'revenue'], ['north', 10]] }] } }

const nextMove = (msgs: ReadonlyArray<{ readonly role?: string; readonly content?: unknown }>): 'mistake' | 'fix' | 'done' => {
  const last = msgs.at(-1)
  return last?.role === 'tool' ? 'done' : String(last?.content ?? '').includes(RETRY_MARKER) ? 'fix' : 'mistake'
}

function scriptedLlm(): { llm: LlmClient; requests: CompletionRequest[] } {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = {
    async *stream(req): AsyncGenerator<LlmDelta> {
      requests.push(req)
      const move = nextMove(req.messages as ReadonlyArray<{ role?: string; content?: unknown }>)
      const call = move === 'mistake' ? WRITE_CSV : move === 'fix' ? WRITE_WB : undefined
      if (call) { yield { toolCalls: [{ id: `call-${requests.length}`, type: 'function', function: { name: call.name, arguments: call.arguments } }] }; return }
      yield { content: 'Wrote out.xlsx.' }
    },
  }
  return { llm, requests }
}

test('one-shot runs the cascade: a Bonsai run that writes CSV into .xlsx is retried in the same run and fixed', () =>
  withTempDir(async root => {
    const home = join(root, 'home'), seen: Array<{ system: string; tools: number; move: string }> = []
    const provider = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(request) {
      const body = await request.json() as { tools?: unknown[]; messages?: Array<{ role?: string; content?: unknown }> }
      const msgs = body.messages ?? [], move = nextMove(msgs)
      seen.push({ system: String(msgs.find(m => m.role === 'system')?.content ?? ''), tools: body.tools?.length ?? 0, move })
      const call = move === 'mistake' ? WRITE_CSV : move === 'fix' ? WRITE_WB : undefined
      const chunk = call
        ? { choices: [{ delta: { tool_calls: [{ index: 0, id: `call-${seen.length}`, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.arguments) } }] }, finish_reason: 'tool_calls' }] }
        : { choices: [{ delta: { content: 'Wrote out.xlsx.' }, finish_reason: 'stop' }] }
      return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
    } })
    try {
      await mkdir(join(home, 'daemon'), { recursive: true })
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ project_directory: root, runtime: {
        model: 'ternary-bonsai-2-27b', provider: 'openai', base_url: `${provider.url}v1`, api_key: 'fixture-key', permission_mode: 'accept-all',
      } }))
      const child = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), '--output-format', 'json', '--no-save', 'Make a revenue workbook.'], {
        cwd: root, env: { ...process.env, XERXES_HOME: home, XERXES_DEFERRED_TOOL_LOADING: '0', XERXES_EDIT_DIAGNOSTICS: '0' }, stdout: 'pipe', stderr: 'pipe',
      })
      const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
      expect({ code, stderr: code === 0 ? '' : stderr }).toEqual({ code: 0, stderr: '' })
      const res = JSON.parse(stdout.trim().split('\n').at(-1)!) as { cascade?: Array<{ escalation?: string; retried?: boolean; findings?: Array<{ code?: string }> }> }
      expect(res.cascade?.[0]).toMatchObject({ escalation: 'retry_local', retried: true })
      expect(res.cascade?.[0]?.findings?.map(f => f.code)).toContain('xlsx_is_text')
      expect(seen.map(e => e.move)).toEqual(['mistake', 'done', 'fix', 'done'])
      expect(seen[0]!.system).toContain(LEAN_MARKER)
      expect(seen[0]!.tools).toBeLessThanOrEqual(13)
      const bytes = new Uint8Array(await Bun.file(join(root, 'out.xlsx')).arrayBuffer())
      expect([bytes[0], bytes[1]]).toEqual([0x50, 0x4b])
    } finally { provider.stop(true) }
  }, 'xerxes-cascade-cli-'), 30_000)

test('the SDK runs the cascade for a Bonsai model and reports each checked attempt on the result', () =>
  withTempDir(async root => {
    const { llm, requests } = scriptedLlm()
    const res = await new Xerxes({ llm, model: 'ternary-bonsai-2-27b', workspaceRoot: root, permissionMode: 'accept-all' }).run('Make a revenue workbook.')
    expect(requests).toHaveLength(4)
    expect(res.cascade?.[0]?.escalation?.action).toBe('retry_local')
    expect(res.cascade?.[0]?.feedback).toContain(RETRY_MARKER)
    expect(requests[0]!.messages.filter(m => m.role === 'system').map(m => String(m.content)).join('\n')).toContain(LEAN_MARKER)
    const bytes = new Uint8Array(await Bun.file(join(root, 'out.xlsx')).arrayBuffer())
    expect([bytes[0], bytes[1]]).toEqual([0x50, 0x4b])
  }, 'xerxes-cascade-sdk-'))

test('the SDK keeps a non-Bonsai model on one attempt, still reporting the failed check', () =>
  withTempDir(async root => {
    const { llm, requests } = scriptedLlm()
    const res = await new Xerxes({ llm, model: 'gpt-5.5', workspaceRoot: root, permissionMode: 'accept-all' }).run('Make a revenue workbook.')
    expect(requests).toHaveLength(2)
    expect(res.cascade?.[0]?.findings.map(f => f.code)).toContain('xlsx_is_text')
    expect(res.cascade?.[0]?.feedback).toBeUndefined()
    expect(requests[0]!.messages.filter(m => m.role === 'system').map(m => String(m.content)).join('\n')).not.toContain(LEAN_MARKER)
    const quiet = scriptedLlm()
    const plain = await new Xerxes({ llm: quiet.llm, model: 'ternary-bonsai-2-27b', workspaceRoot: root, permissionMode: 'accept-all', cascade: false }).run('Make a revenue workbook.')
    expect(quiet.requests).toHaveLength(2)
    expect(plain.cascade).toBeUndefined()
  }, 'xerxes-cascade-sdk-off-'))
