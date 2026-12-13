// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { RunHistory } from '../src/runtime/runHistory.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import { BackgroundCommandManager } from '../src/tools/backgroundCommands.js'
import type { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { executeCommand } from '../src/tools/processTools.js'
import { waitUntil, withTempWorkspace } from './support/tempWorkspace.js'

const OWNER = 'session-owner'
const LEGACY_OWNER = 'legacy-private-background-commands'
const inWs = (body: (root: string, paths: WorkspacePathResolver) => Promise<void>) =>
  withTempWorkspace(({ dir, paths }) => body(dir, paths), 'xerxes-term-')
const withHistory = (name: string, body: (root: string, history: RunHistory, path: string) => Promise<void>) =>
  inWs(async root => {
    const path = join(root, name); const history = new RunHistory(path)
    try { await body(root, history, path) } finally { history.close() }
  })

test.skipIf(process.platform === 'win32')('inspecting a background command does not consume the output the model has not read', () => inWs(async root => {
  const terminals = new TerminalRegistry(); const bg = new BackgroundCommandManager(undefined, terminals)
  const started = bg.start({ command: '/bin/sh', args: ['-c', 'echo hello-from-the-shell'], cwd: root })
  await waitUntil(() => (terminals.inspect(LEGACY_OWNER, started.procId)?.output ?? '').includes('hello-from-the-shell'), 5_000, 10)
  expect(terminals.inspect(LEGACY_OWNER, started.procId)?.output).toContain('hello-from-the-shell')
  expect(terminals.inspect(LEGACY_OWNER, started.procId)?.output).toContain('hello-from-the-shell')
  expect((await bg.check(started.procId, 10_000, 1_000)).stdout).toContain('hello-from-the-shell')
  await bg.kill(started.procId, 'SIGKILL')
}))

test.skipIf(process.platform === 'win32')('a background command is listed while it runs and keeps its exit code afterwards', () => inWs(async root => {
  const terminals = new TerminalRegistry(); const bg = new BackgroundCommandManager(undefined, terminals)
  const started = bg.start({ command: '/bin/sh', args: ['-c', 'exit 3'], cwd: root })
  const find = () => terminals.list(LEGACY_OWNER).find(e => e.id === started.procId)
  const live = find(); expect(live).toMatchObject({ kind: 'background', canKill: true }); expect(live?.pid).toBeGreaterThan(0)
  await waitUntil(() => find()?.running === false, 5_000, 10)
  const finished = find()
  expect(finished).toMatchObject({ running: false, exitCode: 3, canKill: false })
  expect(finished?.endedAt).toBeGreaterThanOrEqual(finished!.startedAt)
}))

test.skipIf(process.platform === 'win32')('killing through the registry stops a live background process', () => inWs(async root => {
  const terminals = new TerminalRegistry(); const bg = new BackgroundCommandManager(undefined, terminals)
  const started = bg.start({ command: '/bin/sh', args: ['-c', 'sleep 30'], cwd: root })
  await terminals.kill(LEGACY_OWNER, started.procId, 'SIGKILL')
  await waitUntil(() => terminals.list(LEGACY_OWNER).find(e => e.id === started.procId)?.running === false, 5_000, 10)
  await expect(terminals.kill(LEGACY_OWNER, started.procId)).rejects.toThrow(/already exited/)
}))

test.skipIf(process.platform === 'win32')('a foreground command is recorded with its output once it finishes', () => inWs(async (_root, paths) => {
  const terminals = new TerminalRegistry()
  await executeCommand({ cmd: '/bin/sh', args: ['-c', 'echo one; echo two'] }, paths, undefined, undefined, terminals, OWNER)
  const entry = terminals.list(OWNER).at(-1)
  expect(entry).toMatchObject({ kind: 'foreground', running: false, exitCode: 0 })
  expect(terminals.inspect(OWNER, entry!.id)?.output).toContain('two')
}))

test('finished terminals age out of the history but running ones never do', () => {
  const terminals = new TerminalRegistry({ historyLimit: 2 })
  const live = terminals.open({ id: 'live', kind: 'pty', command: 'bash', cwd: '/tmp', ownerSessionId: OWNER })
  for (let i = 0; i < 5; i += 1) terminals.record({ id: `done-${i}`, kind: 'foreground', command: `echo ${i}`, cwd: '/tmp', ownerSessionId: OWNER, exitCode: 0, output: '' })
  expect(terminals.list(OWNER).map(e => e.id)).toEqual(['live', 'done-3', 'done-4'])
  live.close(0)
})

test('the mirror keeps the tail of a chatty process, not its opening lines', () => {
  const terminals = new TerminalRegistry({ mirrorCapacity: 64 })
  const h = terminals.open({ id: 'noisy', kind: 'background', command: 'yes', cwd: '/tmp', ownerSessionId: OWNER })
  for (let i = 0; i < 100; i += 1) h.append(`line-${i}\n`)
  const insp = terminals.inspect(OWNER, 'noisy')
  expect(insp?.output).toContain('line-99'); expect(insp?.output).not.toContain('line-0\n')
  expect(insp?.outputTruncated).toBe(true); expect(insp?.outputChars).toBeGreaterThan(64)
})

test('terminal entries are isolated by owner without exposing owner ids in response rows', () => {
  const terminals = new TerminalRegistry()
  terminals.record({ id: 'owned', kind: 'foreground', command: 'echo secret', cwd: '/tmp', ownerSessionId: OWNER, exitCode: 0, output: 'secret' })
  expect(terminals.list('other-session')).toEqual([]); expect(terminals.inspect('other-session', 'owned')).toBeUndefined()
  expect(terminals.list(OWNER)[0]).not.toHaveProperty('ownerSessionId'); expect(terminals.inspect(OWNER, 'owned')).not.toHaveProperty('ownerSessionId')
})

test('writing to a terminal that has no input channel fails with the reason', async () => {
  const terminals = new TerminalRegistry()
  terminals.open({ id: 'no-stdin', kind: 'background', command: 'sleep 1', cwd: '/tmp', ownerSessionId: OWNER })
  await expect(terminals.write(OWNER, 'no-stdin', 'hi')).rejects.toThrow(/does not accept input/)
  await expect(terminals.write(OWNER, 'nope', 'hi')).rejects.toThrow(/unknown terminal/)
})

test('terminal run history preserves output without consuming the live mirror and restores F8 inspection', () => withHistory('runs.sqlite', async (root, history) => {
  const terminals = new TerminalRegistry({ runHistory: history, mirrorCapacity: 64 })
  const h = terminals.open({ id: 'build', kind: 'background', command: 'bun test', cwd: root, ownerSessionId: OWNER })
  h.append('old'.repeat(30) + 'final output')
  await waitUntil(() => (history.list(OWNER)[0]?.output ?? '').includes('final output'), 2_000, 10)
  const active = history.list(OWNER)[0]!
  expect(active.state).toBe('running'); expect(active.output).toContain('final output'); expect(terminals.inspect(OWNER, 'build')?.output).toContain('final output')
  h.close(1); expect(history.inspect(OWNER, active.id)).toMatchObject({ state: 'failed', unread: true, outputTruncated: true })
  h.close(0); expect(history.inspect(OWNER, active.id)?.state).toBe('failed')

  const reopened = new TerminalRegistry({ runHistory: history }); const archived = reopened.list(OWNER)[0]!
  expect(archived.canKill).toBe(false); expect(reopened.inspect(OWNER, archived.id)?.output).toContain('final output')
  expect(reopened.inspect('another-owner', archived.id)).toBeUndefined()
  await expect(reopened.kill(OWNER, archived.id)).rejects.toThrow('unknown terminal')
  terminals.open({ id: 'quick', kind: 'foreground', command: 'pwd', cwd: root, ownerSessionId: OWNER }).close(0)
  expect(history.list(OWNER, { unreadOnly: true })).toHaveLength(1)
}))

test('independent output cursors survive archive/reopen and report durable retention gaps', () => inWs(async root => {
  const path = join(root, 'runs.sqlite'); const history = new RunHistory(path); const terminals = new TerminalRegistry({ runHistory: history })
  const t = terminals.open({ ownerSessionId: OWNER, id: 'process', cwd: root, kind: 'background', command: 'test' })
  t.append('a'.repeat(70_000))
  const first = terminals.readOutput(OWNER, 'process', undefined, 10)
  expect(first.text).toBe('a'.repeat(10)); expect(terminals.readOutput(OWNER, 'process', undefined, 10)).toEqual(first)
  expect(terminals.readOutput(OWNER, 'process', first.cursor, 10).cursor.offset).toBe(20)
  expect(() => terminals.readOutput('another', 'process', first.cursor)).toThrow('Unknown terminal')
  t.close(0); const runId = history.list(OWNER)[0]!.id; expect(first.cursor.streamId).toBe(runId); history.close()

  const reopened = new RunHistory(path)
  try {
    const restored = new TerminalRegistry({ runHistory: reopened })
    const page = restored.readOutput(OWNER, `run:${runId}`, first.cursor, 10)
    expect(page).toMatchObject({ text: 'a'.repeat(10), droppedChars: 5990, hasMore: true, running: false }); expect(page.cursor.offset).toBe(6010)
    expect(() => restored.readOutput('another', `run:${runId}`, first.cursor)).toThrow('Unknown terminal')
    expect(() => restored.readOutput(OWNER, `run:${runId}`, { streamId: runId, offset: 70001 })).toThrow('Invalid output cursor')
    expect(restored.readOutput(OWNER, `run:${runId}`, { streamId: runId, offset: 70000 })).toMatchObject({ text: '', droppedChars: 0, hasMore: false })
  } finally { reopened.close() }
}))

test('terminal reuse rejects prior cursors and live overflow exposes the lost character count', () => {
  const terminals = new TerminalRegistry({ mirrorCapacity: 4 })
  const opts = { ownerSessionId: OWNER, id: 'reused', cwd: '/repo', kind: 'background' as const, command: 'test' }
  const h = terminals.open(opts); h.append('abcdef')
  const page = terminals.readOutput(OWNER, 'reused', undefined, 2)
  expect(page).toMatchObject({ text: 'cd', droppedChars: 2, hasMore: true })
  h.close(0); terminals.open(opts)
  expect(() => terminals.readOutput(OWNER, 'reused', page.cursor)).toThrow('Invalid output cursor')
  expect(() => terminals.readOutput(OWNER, 'reused', undefined, -1)).toThrow('Invalid output page limit')
})

test('an acknowledged live cursor survives abrupt owner death before the periodic checkpoint', () => inWs(async root => {
  const path = join(root, 'runs.sqlite'); const script = join(root, 'cursor-owner.ts')
  await Bun.write(script, `import { RunHistory } from ${JSON.stringify(join(import.meta.dir, '../src/runtime/runHistory.ts'))}; import { TerminalRegistry } from ${JSON.stringify(join(import.meta.dir, '../src/runtime/terminalRegistry.ts'))}; const h = new RunHistory(${JSON.stringify(path)}); const regs = new TerminalRegistry({ runHistory: h }); const t = regs.open({ ownerSessionId: 'owner', id: 'process', cwd: ${JSON.stringify(root)}, kind: 'background', command: 'test' }); t.append('observed output'); console.log(JSON.stringify(regs.readOutput('owner', 'process'))); Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 5000);`)
  const child = Bun.spawn([process.execPath, script], { stdout: 'pipe', stderr: 'pipe', timeout: 6000 })
  try {
    const reader = child.stdout.getReader(); const chunk = await reader.read(); reader.releaseLock()
    const page = JSON.parse(new TextDecoder().decode(chunk.value)); expect(page.text).toBe('observed output')
    child.kill('SIGKILL'); await child.exited
    const recovered = new RunHistory(path)
    try {
      expect(recovered.terminalOutput('owner', page.cursor.streamId, page.cursor)).toMatchObject({ text: '', running: false, droppedChars: 0 })
      expect(recovered.inspect('owner', page.cursor.streamId)).toMatchObject({ state: 'interrupted', output: 'observed output' })
    } finally { recovered.close() }
  } finally { child.kill('SIGKILL'); await child.exited }
}))

test('incremental reads fail rather than acknowledge an unpersisted cursor when storage fails', () => {
  const history = new RunHistory(':memory:'); const terminals = new TerminalRegistry({ runHistory: history, onPersistenceError: () => {} })
  const h = terminals.open({ ownerSessionId: OWNER, id: 'failed-store', kind: 'background', command: 'test', cwd: '/repo' })
  h.append('pending'); history.close()
  expect(() => terminals.readOutput(OWNER, 'failed-store')).toThrow(); h.close(null)
})

test('confirmed terminal cancellation is persisted only after exit, including exit during signalling', () => withHistory('cancel.sqlite', async (root, history) => {
  const terminals = new TerminalRegistry({ runHistory: history })
  const h = terminals.open({ id: 'cancel', kind: 'background', command: 'worker', cwd: root, ownerSessionId: OWNER, control: { kill: async () => {} } })
  await terminals.kill(OWNER, h.id)
  expect(terminals.inspect(OWNER, h.id)?.running).toBe(true); expect(history.list(OWNER)[0]?.state).toBe('running')
  h.append('last output'); h.close(143)
  expect(history.list(OWNER)[0]).toMatchObject({ state: 'cancelled', exitCode: 143, output: 'last output', error: null })
  expect(terminals.wasCancelled(OWNER, h.id)).toBe(true); expect(terminals.wasCancelled('another-session', h.id)).toBe(false)
  const restored = new TerminalRegistry({ runHistory: history })
  expect(restored.wasCancelled(OWNER, restored.list(OWNER)[0]!.id)).toBe(true)
  const fast = terminals.open({ id: 'fast', kind: 'background', command: 'fast worker', cwd: root, ownerSessionId: OWNER, control: { kill: async () => { fast.close(143) } } })
  await terminals.kill(OWNER, fast.id)
  expect(history.list(OWNER).find(r => r.sourceId === 'fast')?.state).toBe('cancelled')
}))

test('refused terminal cancellation propagates and does not disguise a process failure', () => withHistory('refused.sqlite', async (root, history) => {
  const terminals = new TerminalRegistry({ runHistory: history })
  const h = terminals.open({ id: 'refused', kind: 'background', command: 'worker', cwd: root, ownerSessionId: OWNER, control: { kill: async () => { h.close(1); throw new Error('Signal denied') } } })
  await expect(terminals.kill(OWNER, h.id)).rejects.toThrow('Signal denied')
  expect(history.list(OWNER)[0]).toMatchObject({ state: 'failed', exitCode: 1, error: 'Process exited with code 1' })
}))

test('confirmed Ctrl+C records interruption while unrelated failures and denied interrupts remain failures', () => withHistory('interrupt.sqlite', async (root, history) => {
  const terminals = new TerminalRegistry({ runHistory: history })
  const interrupted = terminals.open({ id: 'interrupted', kind: 'pty', command: 'cat', cwd: root, ownerSessionId: OWNER, control: { interrupt: async () => { interrupted.close(130) } } })
  await terminals.interrupt(OWNER, interrupted.id); await Promise.resolve()
  expect(history.list(OWNER).find(r => r.sourceId === interrupted.id)).toMatchObject({ state: 'interrupted', exitCode: 130, error: null })
  expect(terminals.wasInterrupted(OWNER, interrupted.id)).toBe(true); expect(terminals.wasInterrupted('foreign', interrupted.id)).toBe(false)
  const restored = new TerminalRegistry({ runHistory: history })
  expect(restored.wasInterrupted(OWNER, restored.list(OWNER)[0]!.id)).toBe(true)

  const cont = terminals.open({ id: 'continued', kind: 'pty', command: 'shell', cwd: root, ownerSessionId: OWNER, control: { interrupt: async () => {} } })
  await terminals.interrupt(OWNER, cont.id); expect(terminals.inspect(OWNER, cont.id)?.running).toBe(true)
  cont.close(1); expect(history.list(OWNER).find(r => r.sourceId === cont.id)?.state).toBe('failed')

  const denied = terminals.open({ id: 'denied', kind: 'pty', command: 'shell', cwd: root, ownerSessionId: OWNER, control: { interrupt: async () => { denied.close(130); throw new Error('Interrupt denied') } } })
  await expect(terminals.interrupt(OWNER, denied.id)).rejects.toThrow('Interrupt denied'); await Promise.resolve()
  expect(history.list(OWNER).find(r => r.sourceId === denied.id)?.state).toBe('failed')
}))
