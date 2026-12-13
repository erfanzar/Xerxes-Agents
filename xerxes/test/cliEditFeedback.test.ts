// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { withTempDir } from './support/tempWorkspace.js'

interface Frame { id?: number; result?: Record<string, unknown>; error?: unknown; params?: { type?: string; payload?: unknown } }
function bounded<T>(p: Promise<T>, ms = 10000): Promise<T> {
  let timer: ReturnType<typeof setTimeout>
  return Promise.race([p, new Promise<never>((_, rej) => { timer = setTimeout(() => rej(new Error('fixture timeout')), ms) })]).finally(() => clearTimeout(timer))
}

test.each(['text', 'json', 'stream-json', 'acp'] as const)('normal CLI %s delivers automatic semantic feedback after a write', mode => withTempDir(async root => {
  const home = join(root, 'home'), marker = join(root, 'called'), toolName = 'LSPTool'
  let sawSchema = false
  const provider = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(req) {
    const body = await req.json() as { tools?: Array<{ function?: { name?: string } }>; messages?: Array<{ role?: string; content?: unknown }> }
    const hasSchema = body.tools?.some(t => t.function?.name === toolName) ?? false
    sawSchema ||= hasSchema
    const lastUser = body.messages?.findLastIndex(m => m.role === 'user') ?? -1
    const hasResult = body.messages?.some((m, i) => i > lastUser && m.role === 'tool')
    const chunk = hasSchema && !hasResult
      ? { choices: [{ delta: { tool_calls: [{ index: 0, id: 'mcp-call', type: 'function', function: { name: 'WriteFile', arguments: '{"file_path":"created.ts","content":"broken source"}' } }] }, finish_reason: 'tool_calls' }] }
      : { choices: [{ delta: { content: 'LSP verified' }, finish_reason: 'stop' }] }
    return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
  } })
  let child: ReturnType<typeof Bun.spawn> | undefined
  try {
    await mkdir(join(home, 'daemon'), { recursive: true })
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ project_directory: root, runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${provider.url}v1`, api_key: 'fixture-key', permission_mode: 'accept-all' } }))
    const script = join(root, 'lsp.ts')
    await writeFile(join(root, 'main.ts'), 'const wired = true')
    await writeFile(script, `import { LspMessageDecoder, encodeLspMessage } from ${JSON.stringify(join(import.meta.dir, '../src/lsp/framing.ts'))};
const decoder = new LspMessageDecoder(value => { const req = value; if (req.method === 'exit') process.exit(0);
 if (req.method === 'textDocument/didOpen' || req.method === 'textDocument/didChange') { require('node:fs').writeFileSync(${JSON.stringify(marker)}, 'wired');
  process.stdout.write(encodeLspMessage({jsonrpc:'2.0',method:'textDocument/publishDiagnostics',params:{...req.params.textDocument,diagnostics:[{message:'fixture semantic error',severity:1,range:{start:{line:0,character:0},end:{line:0,character:1}}}]}})); }
 if (req.id === undefined) return; let result = null;
 if (req.method === 'initialize') result = { capabilities: { textDocumentSync: 1, hoverProvider: true } };
 if (req.method === 'textDocument/hover') { require('node:fs').writeFileSync(${JSON.stringify(marker)}, 'wired'); result = { contents: 'wired' }; }
 process.stdout.write(encodeLspMessage({ jsonrpc: '2.0', id: req.id, result })); });
for await (const chunk of Bun.stdin.stream()) decoder.push(chunk);`)
    await writeFile(join(home, 'lsp.json'), JSON.stringify({ servers: [{ name: 'fixture', command: process.execPath, args: [script], languageId: 'typescript', extensions: ['.ts'] }] }))
    const args = mode === 'acp' ? ['acp', '--project-dir', root] : ['--output-format', mode, 'Create a source file.']
    const sub = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), ...args], { cwd: root, env: { ...process.env, XERXES_HOME: home, XERXES_DEFERRED_TOOL_LOADING: '0' }, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
    child = sub
    if (mode !== 'acp') {
      const output = new Response(sub.stdout).text()
      expect(await bounded(sub.exited)).toBe(0)
      const rendered = await output
      expect(rendered).toContain('fixture semantic error')
      if (mode === 'json') expect(JSON.parse(rendered).response).toContain('fixture semantic error')
      if (mode === 'stream-json') {
        const frames = rendered.trim().split('\n').map(l => JSON.parse(l))
        expect(frames.at(-1).type).toBe('result'); expect(frames.some(f => f.type === 'text' && f.text.includes('fixture semantic error'))).toBe(true)
      }
      expect(await Bun.file(marker).text()).toBe('wired'); expect(sawSchema).toBe(true)
      return
    }
    const events: string[] = [], responses = new Map<number, (f: Frame) => void>()
    let nextId = 0
    const reading = (async () => {
      let buf = ''; const dec = new TextDecoder(), reader = sub.stdout.getReader()
      try { while (true) { const c = await reader.read(); if (c.done) break; buf += dec.decode(c.value, { stream: true }); for (let e; (e = buf.indexOf('\n')) >= 0;) { const l = buf.slice(0, e); buf = buf.slice(e + 1); if (!l) continue; events.push(l); const f = JSON.parse(l) as Frame; if (f.id !== undefined) { responses.get(f.id)?.(f); responses.delete(f.id) } } } } finally { reader.releaseLock() }
    })()
    const rpc = (method: string, params: Record<string, unknown> = {}) => bounded(new Promise<Frame>(res => { const id = ++nextId; responses.set(id, res); sub.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') }))
    const sessionRoot = join(root, 'acp-workspace'); await mkdir(sessionRoot)
    const session = await rpc('open_session', { cwd: sessionRoot })
    expect((await rpc('prompt', { session_id: session.result?.session_id, text: 'Use the LSP fixture echo with value wired.' })).error).toBeUndefined()
    expect(events.join('\n')).toContain('fixture semantic error')
    expect(await Bun.file(join(sessionRoot, 'created.ts')).exists()).toBe(true); expect(await Bun.file(join(root, 'created.ts')).exists()).toBe(false)
    expect(events.findIndex(e => e.includes('turn_end'))).toBeGreaterThan(events.findIndex(e => e.includes('fixture semantic error')))
    expect(await Bun.file(marker).text()).toBe('wired'); expect(sawSchema).toBe(true)
    await rpc('shutdown'); sub.stdin.end(); expect(await bounded(sub.exited)).toBe(0); await reading
  } finally {
    if (child?.exitCode === null) child.kill('SIGTERM')
    if (child) { try { await bounded(child.exited) } catch { child.kill('SIGKILL'); await child.exited } }
    provider.stop(true)
  }
}, 'xm-'), 30000)
