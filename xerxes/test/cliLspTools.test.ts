// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, rm, writeFile } from 'node:fs/promises'
import { connect, type Socket } from 'node:net'
import { join } from 'node:path'

import { withTempDir } from './support/tempWorkspace.js'

interface Frame { id?: number; result?: Record<string, unknown>; error?: unknown; params?: { type?: string; payload?: unknown } }
function bounded<T>(p: Promise<T>, ms = 10000): Promise<T> {
  let timer: ReturnType<typeof setTimeout>
  return Promise.race([p, new Promise<never>((_, rej) => { timer = setTimeout(() => rej(new Error('fixture timeout')), ms) })]).finally(() => clearTimeout(timer))
}
async function waitUntil(pred: () => boolean, maxAttempts = 500, sleepMs = 10) { for (let i = 0; i < maxAttempts && !pred(); i++) await Bun.sleep(sleepMs) }

test.each(['daemon', 'oneshot', 'acp'] as const)('normal CLI %s publishes and executes configured LSP tools', mode => withTempDir(async root => {
  const home = join(root, 'home'), socketPath = join(root, 's.sock'), marker = join(root, 'called'), toolName = 'LSPTool'
  let sawSchema = false, searchedForTool = false
  const provider = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(req) {
    const body = await req.json() as { tools?: Array<{ function?: { name?: string } }>; messages?: Array<{ role?: string; content?: unknown; tool_call_id?: string }> }
    const hasSchema = body.tools?.some(t => t.function?.name === toolName) ?? false
    sawSchema ||= hasSchema
    const lastUser = body.messages?.findLastIndex(m => m.role === 'user') ?? -1
    const answered = (id: string) => body.messages?.some((m, i) => i > lastUser && m.role === 'tool' && m.tool_call_id === id) ?? false
    const hasResult = answered('mcp-call')
    // Under deferred loading the configured tool is not sent up front: load it by exact name first.
    const mustSearch = !hasSchema && !hasResult && !answered('search-call') && (body.tools?.some(t => t.function?.name === 'ToolSearchTool') ?? false)
    if (mustSearch) searchedForTool = true
    const chunk = hasSchema && !hasResult
      ? { choices: [{ delta: { tool_calls: [{ index: 0, id: 'mcp-call', type: 'function', function: { name: toolName, arguments: '{"action":"hover","file_path":"main.ts","line":0,"character":0}' } }] }, finish_reason: 'tool_calls' }] }
      : mustSearch
        ? { choices: [{ delta: { tool_calls: [{ index: 0, id: 'search-call', type: 'function', function: { name: 'ToolSearchTool', arguments: JSON.stringify({ query: toolName }) } }] }, finish_reason: 'tool_calls' }] }
        : { choices: [{ delta: { content: 'LSP verified' }, finish_reason: 'stop' }] }
    return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
  } })
  let child: ReturnType<typeof Bun.spawn> | undefined, socket: Socket | undefined, stderr = Promise.resolve('')
  try {
    await mkdir(join(home, 'daemon'), { recursive: true })
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ project_directory: root, runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${provider.url}v1`, api_key: 'fixture-key', permission_mode: 'accept-all' } }))
    const script = join(root, 'lsp.ts')
    await writeFile(join(root, 'main.ts'), 'const wired = true')
    await writeFile(script, `import { LspMessageDecoder, encodeLspMessage } from ${JSON.stringify(join(import.meta.dir, '../src/lsp/framing.ts'))};
const decoder = new LspMessageDecoder(value => { const req = value; if (req.method === 'exit') process.exit(0); if (req.id === undefined) return; let result = null;
 if (req.method === 'initialize') result = { capabilities: { textDocumentSync: 1, hoverProvider: true } };
 if (req.method === 'textDocument/hover') { require('node:fs').writeFileSync(${JSON.stringify(marker)}, 'wired'); result = { contents: 'wired' }; }
 process.stdout.write(encodeLspMessage({ jsonrpc: '2.0', id: req.id, result })); });
for await (const chunk of Bun.stdin.stream()) decoder.push(chunk);`)
    await writeFile(join(home, 'lsp.json'), JSON.stringify({ servers: [{ name: 'fixture', enabled: mode !== 'daemon', env: { LSP_TEST_SECRET: 'not-for-client' }, command: process.execPath, args: [script], languageId: 'typescript', extensions: ['.ts'] }] }))
    const args = mode === 'daemon' ? ['daemon', '--project-dir', root, '--socket', socketPath] : mode === 'acp' ? ['acp', '--project-dir', root] : ['Use the LSP fixture echo with value wired.']
    const sub = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), ...args], { cwd: root, env: { ...process.env, XERXES_HOME: home, XERXES_DEFERRED_TOOL_LOADING: '0' }, stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
    child = sub; stderr = new Response(sub.stderr).text()

    if (mode === 'oneshot') {
      const output = new Response(sub.stdout).text()
      expect(await bounded(sub.exited)).toBe(0); expect(await output).toContain('LSP verified')
      expect(await Bun.file(marker).text()).toBe('wired'); expect(sawSchema).toBe(true)
      return
    }
    if (mode === 'acp') {
      const responses = new Map<number, (f: Frame) => void>()
      let nextId = 0
      const reading = (async () => {
        let buf = ''; const dec = new TextDecoder(), reader = sub.stdout.getReader()
        try { while (true) { const c = await reader.read(); if (c.done) break; buf += dec.decode(c.value, { stream: true }); for (let e; (e = buf.indexOf('\n')) >= 0;) { const l = buf.slice(0, e); buf = buf.slice(e + 1); if (!l) continue; const f = JSON.parse(l) as Frame; if (f.id !== undefined) { responses.get(f.id)?.(f); responses.delete(f.id) } } } } finally { reader.releaseLock() }
      })()
      const rpc = (method: string, params: Record<string, unknown> = {}) => bounded(new Promise<Frame>(res => { const id = ++nextId; responses.set(id, res); sub.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') }))
      const session = await rpc('open_session', { cwd: root })
      expect((await rpc('prompt', { session_id: session.result?.session_id, text: 'Use the LSP fixture echo with value wired.' })).error).toBeUndefined()
      expect(await Bun.file(marker).text()).toBe('wired'); expect(sawSchema).toBe(true)
      await rpc('shutdown'); sub.stdin.end(); expect(await bounded(sub.exited)).toBe(0); await reading
      return
    }
    for (let i = 0; i < 200; i++) {
      try { socket = await new Promise<Socket>((res, rej) => { const c = connect(socketPath); c.once('error', rej); c.once('connect', () => res(c)) }); break }
      catch { if (child.exitCode !== null) throw new Error(await stderr); await Bun.sleep(25) }
    }
    if (!socket) throw new Error('daemon did not open socket')
    let buf = '', nextId = 0, turnEnded = false
    const errors: unknown[] = [], pending = new Map<number, (f: Frame) => void>()
    socket.setEncoding('utf8')
    socket.on('data', chunk => {
      buf += String(chunk)
      for (let e; (e = buf.indexOf('\n')) >= 0;) {
        const l = buf.slice(0, e); buf = buf.slice(e + 1); if (!l) continue
        const f = JSON.parse(l) as Frame
        if (f.params?.type === 'turn_end') turnEnded = true
        if (f.params?.type?.includes('error')) errors.push(f.params.payload)
        if (f.id !== undefined) { pending.get(f.id)?.(f); pending.delete(f.id) }
      }
    })
    const rpc = (method: string, params: Record<string, unknown> = {}) => bounded(new Promise<Frame>(res => { const id = ++nextId; pending.set(id, res); socket!.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') }))
    await rpc('initialize', { session_key: 'lsp-test', project_dir: root })
    expect((await rpc('complete', { text: '/config l' })).result?.completions).toEqual(expect.arrayContaining([expect.objectContaining({ value: '/config lsp ' })]))
    expect((await rpc('slash', { command: '/config lsp' })).result?.ok).toBe(true)
    const before = await rpc('lsp.settings.get')
    expect(JSON.stringify(before)).not.toContain('not-for-client'); expect(JSON.stringify(before)).not.toContain(script)
    expect((await rpc('tool.inventory')).result?.tools).not.toEqual(expect.arrayContaining([expect.objectContaining({ name: toolName })]))
    const enabled = await rpc('lsp.settings.save', { name: 'fixture', action: 'update', revision: before.result?.revision, changes: { enabled: true } })
    expect(enabled.result?.ok).toBe(true); expect(JSON.stringify(enabled)).not.toContain('not-for-client')
    expect((await rpc('lsp.settings.save', { name: 'fixture', action: 'update', revision: before.result?.revision, changes: { enabled: false } })).result?.ok).toBe(false)
    expect((await rpc('lsp.status')).result?.servers).toEqual(expect.arrayContaining([expect.objectContaining({ name: 'fixture', state: 'idle' })]))
    expect((await rpc('slash', { command: '/lsp status' })).result?.ok).toBe(true)
    expect((await rpc('slash', { command: '/lsp invalid' })).result?.ok).toBe(false)
    let inventory: Frame = {}
    for (let i = 0; i < 100; i++) { inventory = await rpc('tool.inventory'); if ((inventory.result?.tools as Array<{ name: string }> | undefined)?.some(t => t.name === toolName)) break; await Bun.sleep(25) }
    expect(inventory.result?.tools).toEqual(expect.arrayContaining([expect.objectContaining({ name: toolName })]))
    expect((await rpc('turn.submit', { text: 'Use the LSP fixture echo with value wired.' })).error).toBeUndefined()
    await waitUntil(() => turnEnded); expect(turnEnded).toBe(true)
    if (!await Bun.file(marker).exists()) throw new Error(JSON.stringify({ sawSchema, errors, tool: (inventory.result?.tools as Array<{ name: string }>).find(t => t.name === toolName) }))
    expect(await Bun.file(marker).text()).toBe('wired'); expect(sawSchema).toBe(true)
    expect((await rpc('lsp.status')).result?.servers).toEqual(expect.arrayContaining([expect.objectContaining({ state: 'ready' })]))
    expect((await rpc('lsp.release', { name: '' })).result?.ok).toBe(false); expect((await rpc('lsp.release', { name: 'missing' })).result?.ok).toBe(false)
    expect((await rpc('slash', { command: '/lsp release fixture' })).result?.ok).toBe(true)
    expect((await rpc('lsp.status')).result?.servers).toEqual(expect.arrayContaining([expect.objectContaining({ state: 'idle' })]))
    expect((await rpc('lsp.release', { name: 'fixture' })).result?.ok).toBe(true)
    expect((await rpc('slash', { command: '/reload-mcp' })).error).toBeUndefined()
    expect(((await rpc('tool.inventory')).result?.tools as Array<{ name: string }>).filter(t => t.name === toolName)).toHaveLength(1)
    await rm(marker)
    const saved = await rpc('initialize', { session_key: 'lsp-after-reload', project_dir: root })
    turnEnded = false; await rpc('turn.submit', { text: 'Use the reconnected LSP fixture.' })
    await waitUntil(() => turnEnded)
    expect(turnEnded).toBe(true); expect(await Bun.file(marker).text()).toBe('wired'); expect(typeof saved.result?.session_id).toBe('string')
    socket.destroy(); sub.kill('SIGTERM'); await bounded(sub.exited); await rm(marker)
    const resumed = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), '--resume', String(saved.result?.session_id), 'Use the LSP fixture after resuming.'], { cwd: root, env: { ...process.env, XERXES_HOME: home, XERXES_DEFERRED_TOOL_LOADING: '0' }, stdout: 'pipe', stderr: 'pipe' })
    child = resumed
    const out = new Response(resumed.stdout).text(), err = new Response(resumed.stderr).text()
    expect(await bounded(resumed.exited)).toBe(0); expect(await out).toContain('LSP verified'); expect(await err).toBe(''); expect(await Bun.file(marker).text()).toBe('wired')
    expect(searchedForTool).toBe(false)
    // Default deferred loading: the configured LSP tool stays reachable through an exact-name ToolSearchTool load.
    await rm(marker)
    const { XERXES_DEFERRED_TOOL_LOADING: _optOut, ...defaultEnv } = process.env
    const deferred = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), '--resume', String(saved.result?.session_id), 'Use the LSP fixture with deferred loading.'], { cwd: root, env: { ...defaultEnv, XERXES_HOME: home }, stdout: 'pipe', stderr: 'pipe' })
    child = deferred
    const dOut = new Response(deferred.stdout).text(), dErr = new Response(deferred.stderr).text()
    expect(await bounded(deferred.exited)).toBe(0); expect(await dOut).toContain('LSP verified'); expect(await dErr).toBe('')
    expect(searchedForTool).toBe(true); expect(await Bun.file(marker).text()).toBe('wired')
  } finally {
    socket?.destroy(); if (child?.exitCode === null) child.kill('SIGTERM')
    if (child) { try { await bounded(child.exited) } catch { child.kill('SIGKILL'); await child.exited } }
    provider.stop(true)
  }
}, 'xm-'), 30000)
