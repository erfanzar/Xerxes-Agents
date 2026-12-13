// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { PtySessionManager } from '../src/operators/pty.js'
import { registerPtyTools } from '../src/tools/ptyTools.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const call = (name: string, args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })
const OWNER = { metadata: {}, sessionId: 'session-a' }
const OTHER = { metadata: {}, sessionId: 'session-b' }
const unwrap = <T>(s: string): T => JSON.parse(s) as T

const withPty = (fn: (mgr: PtySessionManager, reg: ToolRegistry) => Promise<void>) =>
  withTempDir(async root => {
    const mgr = new PtySessionManager({ workspaceRoot: root })
    const reg = new ToolRegistry()
    registerPtyTools(reg, mgr)
    try { await fn(mgr, reg) } finally { await mgr.closeAll() }
  }, 'xerxes-pty-tools-')

test('pty_open keeps a shell alive and pty_write runs further commands on it', () =>
  withPty(async (_mgr, reg) => {
    const { sessionId } = unwrap<{ sessionId: string }>(await reg.execute(call('pty_open', { command: 'export XERXES_MARK=alive; exec bash' }), OWNER))
    expect(sessionId.startsWith('pty_')).toBe(true)
    const written = unwrap<{ stdout: string; running: boolean }>(await reg.execute(call('pty_write', { session_id: sessionId, chars: 'echo mark-$XERXES_MARK\n', yield_time_ms: 2_000 }), OWNER))
    expect(written.stdout).toContain('mark-alive')
    expect(written.running).toBe(true)
    expect(unwrap<{ sessions: { sessionId: string }[] }>(await reg.execute(call('pty_list', {}), OWNER)).sessions.map(s => s.sessionId)).toContain(sessionId)
    expect(unwrap<{ closed: boolean }>(await reg.execute(call('pty_close', { session_id: sessionId }), OWNER)).closed).toBe(true)
    expect(unwrap<{ sessions: unknown[] }>(await reg.execute(call('pty_list', {}), OWNER)).sessions).toHaveLength(0)
  }), 20_000)

test('pty sessions are owner-scoped: another session cannot see, write, or close them', () =>
  withPty(async (_mgr, reg) => {
    const { sessionId } = unwrap<{ sessionId: string }>(await reg.execute(call('pty_open', { command: 'exec sleep 30' }), OWNER))
    expect(unwrap<{ sessions: unknown[] }>(await reg.execute(call('pty_list', {}), OTHER)).sessions).toHaveLength(0)
    await expect(reg.execute(call('pty_write', { session_id: sessionId, chars: '' }), OTHER)).rejects.toThrow(/PTY session not found/)
    await expect(reg.execute(call('pty_close', { session_id: sessionId }), OTHER)).rejects.toThrow(/PTY session not found/)
  }), 20_000)

test("disposeOwner closes only that owner's sessions at teardown", () =>
  withPty(async mgr => {
    const a = await mgr.createSession('exec sleep 30', { ownerSessionId: 'session-a' })
    const b = await mgr.createSession('exec sleep 30', { ownerSessionId: 'session-b' })
    await mgr.disposeOwner('session-a')
    expect(mgr.listForOwner('session-a')).toHaveLength(0)
    expect(mgr.listForOwner('session-b').map(s => s.sessionId)).toEqual([b.sessionId])
    await mgr.disposeAll()
    expect(mgr.listSessions()).toHaveLength(0)
    void a
  }), 20_000)

test('closing an interactive shell is prompt: it hangs up instead of waiting out a SIGTERM the shell ignores', async () => {
  const mgr = new PtySessionManager({ maxPendingOutputChars: 100_000 })
  try {
    const opened = await mgr.createSession('', { yieldTimeMs: 200 })
    let seen = opened.stdout
    for (let i = 0; i < 40 && !seen.includes('ready-7'); i += 1) {
      seen += (await mgr.write(opened.sessionId, { chars: i === 0 ? 'echo ready-$((3+4))\r' : '', yieldTimeMs: 150 })).stdout
    }
    expect(seen).toContain('ready-7')
    const started = performance.now(), closed = await mgr.close(opened.sessionId)
    expect(closed.closed).toBe(true)
    expect(performance.now() - started).toBeLessThan(1000)
    expect(closed.exitCode).not.toBe(137)
  } finally { await mgr.closeAll() }
})

test('the shell owns its terminal: a resize reaches it and Ctrl-C stops the running command', async () => {
  if (process.platform === 'win32') return
  const mgr = new PtySessionManager({ maxPendingOutputChars: 200_000 })
  const drain = async (id: string, chars: string, until: RegExp, tries = 40): Promise<string> => {
    let seen = ''
    for (let i = 0; i < tries && !until.test(seen); i += 1) {
      seen += (await mgr.writeForOwner('owner', id, { chars: i === 0 ? chars : '', yieldTimeMs: 150 })).stdout
    }
    return seen
  }
  try {
    const opened = await mgr.createSession('', { ownerSessionId: 'owner', cols: 80, rows: 24, yieldTimeMs: 300 })
    await drain(opened.sessionId, 'echo up-$((1+1))\r', /up-2/)
    mgr.resizeForOwner('owner', opened.sessionId, 150, 40)
    await Bun.sleep(300)
    expect(await drain(opened.sessionId, 'echo cols-$COLUMNS\r', /cols-\d+/)).toMatch(/cols-150/)
    await drain(opened.sessionId, 'sleep 30 && echo NOT-INTERRUPTED\r', /sleep 30/, 3)
    for (let i = 0; i < 40 && mgr.isAtPrompt(opened.sessionId); i += 1) await Bun.sleep(25)
    expect(mgr.isAtPrompt(opened.sessionId)).toBe(false)
    const after = await drain(opened.sessionId, '\x03', /\^C/, 5) + await drain(opened.sessionId, 'echo status-$? alive-$((2+2))\r', /alive-4\r?\n/)
    expect(after).toMatch(/status-130 alive-4\r?\n/)
    expect(after).not.toContain('NOT-INTERRUPTED')
    expect(mgr.isAtPrompt(opened.sessionId)).toBe(true)
  } finally { await mgr.closeAll() }
})
