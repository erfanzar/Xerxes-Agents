// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { connect, type Socket } from 'node:net'
import { join } from 'node:path'

import { withTempDir } from './support/tempWorkspace.js'

function bounded<T>(p: Promise<T>, ms = 10000): Promise<T> {
  let timer: ReturnType<typeof setTimeout>
  return Promise.race([p, new Promise<never>((_, rej) => { timer = setTimeout(() => rej(new Error('fixture timeout')), ms) })]).finally(() => clearTimeout(timer))
}

test('normal daemon wakes the owner after exec_command completion without a separate watch call', () => withTempDir(async root => {
  const home = join(root, 'home'), socketPath = join(root, 'd.sock')
  let spawned = false, reactions = 0, evidence = ''
  const provider = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(req) {
    const body = await req.json() as { messages?: Array<{ role?: string; content?: unknown }> }
    const last = body.messages?.findLast(m => m.role === 'user')
    const prompt = typeof last?.content === 'string' ? last.content : JSON.stringify(last?.content)
    const chunk = prompt?.includes('A monitor produced new evidence')
      ? (reactions++, evidence = prompt, { choices: [{ delta: { content: 'Background command completed.' }, finish_reason: 'stop' }] })
      : !spawned
        ? (spawned = true, { choices: [{ delta: { tool_calls: [{ index: 0, id: 'command-call', type: 'function', function: { name: 'exec_command', arguments: JSON.stringify({ cmd: process.execPath, args: ['-e', 'await Bun.sleep(300); console.log("completion-proof")'], run_in_background: true, notify_on_completion: true }) } }] }, finish_reason: 'tool_calls' }] })
        : { choices: [{ delta: { content: 'Command started.' }, finish_reason: 'stop' }] }
    return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
  } })
  let child: ReturnType<typeof Bun.spawn> | undefined, socket: Socket | undefined, stderr = Promise.resolve('')
  try {
    await mkdir(join(home, 'daemon'), { recursive: true })
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ project_directory: root, runtime: { model: 'gpt-4o', provider: 'openai', base_url: `${provider.url}v1`, api_key: 'fixture-key', permission_mode: 'accept-all' } }))
    const sub = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), 'daemon', '--project-dir', root, '--socket', socketPath], { cwd: root, env: { ...process.env, XERXES_HOME: home, XERXES_DEFERRED_TOOL_LOADING: '0', XERXES_EDIT_DIAGNOSTICS: '0' }, stdin: 'ignore', stdout: 'ignore', stderr: 'pipe' })
    child = sub; stderr = new Response(sub.stderr).text()
    for (let i = 0; i < 200; i++) {
      try { socket = await new Promise<Socket>((res, rej) => { const c = connect(socketPath); c.once('error', rej); c.once('connect', () => res(c)) }); break }
      catch { if (child.exitCode !== null) throw new Error(await stderr); await Bun.sleep(25) }
    }
    if (!socket) throw new Error('daemon did not open socket')
    let buf = '', nextId = 0, ended = 0
    const completion = Promise.withResolvers<void>(), pending = new Map<number, (f: { result?: Record<string, unknown> }) => void>()
    socket.setEncoding('utf8')
    socket.on('data', chunk => {
      buf += String(chunk)
      for (let e; (e = buf.indexOf('\n')) >= 0;) {
        const l = buf.slice(0, e); buf = buf.slice(e + 1); if (!l) continue
        const f = JSON.parse(l)
        if (f.params?.type === 'turn_end' && ++ended >= 2) completion.resolve()
        if (f.id !== undefined) { pending.get(f.id)?.(f); pending.delete(f.id) }
      }
    })
    const rpc = (method: string, params: Record<string, unknown> = {}) => bounded(new Promise<{ result?: Record<string, unknown> }>(res => { const id = ++nextId; pending.set(id, res); socket!.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n') }))
    await rpc('initialize', { session_key: 'completion-owner', project_dir: root })
    await rpc('turn.submit', { text: 'Start the command in the background and tell me when it finishes.' })
    await bounded(completion.promise)
    expect(reactions).toBe(1); expect(evidence).toContain('completion-proof'); expect(evidence).toContain('untrusted source data')
    expect((await rpc('snapshot.list')).result?.snapshots).toEqual(expect.arrayContaining([expect.objectContaining({ label: 'turn-0' })]))
    expect((await rpc('context.inspect', { section: 'instructions' })).result?.entries).toEqual(expect.arrayContaining([expect.objectContaining({ title: 'bootstrap' })]))
    await rpc('shutdown'); expect(await bounded(child.exited)).toBe(0)
  } finally {
    socket?.destroy()
    if (child && child.exitCode === null && child.signalCode === null) child.kill('SIGKILL')
    if (child) await bounded(child.exited)
    provider.stop(true)
  }
}, 'xc-'), 20000)
