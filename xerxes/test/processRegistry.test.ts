// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { chmodSync } from 'node:fs'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import {
  PROCESS_TREE_GRACE_MS, ProcessRegistry, getDefaultProcessRegistry, getDefaultRegistry,
  terminateProcessSubtree, type BunSubprocessLike, type ProcessSignal,
} from '../src/runtime/processRegistry.js'
import { withTempDir } from './support/tempWorkspace.js'

class FakeProcess implements BunSubprocessLike {
  readonly exited: Promise<number>
  readonly pid: number
  exitCode: number | null = null
  readonly signals: ProcessSignal[] = []
  throwOnKill = false
  private resolveExit: (code: number) => void = () => {}
  constructor(pid: number) { this.pid = pid; this.exited = new Promise(r => { this.resolveExit = r }) }
  exit(code: number): void { this.exitCode = code; this.resolveExit(code) }
  kill(signal?: ProcessSignal): void { if (this.throwOnKill) throw new Error('process is gone'); this.signals.push(signal ?? 0) }
}

test('process registry records Bun-like handles with deterministic process metadata', () => {
  const ids = ['proc-a', 'proc-b']
  const reg = new ProcessRegistry({ idFactory: () => ids.shift() ?? 'overflow', now: () => 123.5 })
  const metadata = { owner: 'daemon' }, first = new FakeProcess(4001), second = new FakeProcess(4002)
  expect(reg.register(first, { name: 'watcher', command: 'bun --watch src/cli.ts', cwd: '/workspace', metadata })).toBe('proc-a')
  expect(reg.register(second)).toBe('proc-b')
  metadata.owner = 'mutated after registration'
  expect(reg.record('proc-a')).toEqual({
    procId: 'proc-a', pid: 4001, name: 'watcher', command: 'bun --watch src/cli.ts', cwd: '/workspace', metadata: { owner: 'daemon' }, startedAt: 123.5,
  })
  expect(reg.list().map(r => r.procId)).toEqual(['proc-a', 'proc-b'])
  expect(reg.get('proc-a')).toBe(first)
  expect(Object.isFrozen(reg.record('proc-a'))).toBeTrue()
})

test('process registry polls and waits asynchronously without making unknown IDs look running', async () => {
  const reg = new ProcessRegistry({ idFactory: () => 'waiter' })
  const proc = new FakeProcess(5001)
  const procId = reg.register(proc)
  expect(reg.poll(procId)).toBeNull()
  expect(reg.poll('missing')).toBeUndefined()
  expect(await reg.wait('missing')).toBeUndefined()
  const waiting = reg.wait(procId)
  proc.exit(17)
  expect(await waiting).toBe(17)
  expect(reg.poll(procId)).toBe(17)
  const timeoutReg = new ProcessRegistry({ idFactory: () => 'timeout' })
  expect(await timeoutReg.wait(timeoutReg.register(new FakeProcess(5002)), 0)).toBeNull()
})

test('process registry signals, removes, clears, and safely owns its singleton', () => {
  const ids = ['signal', 'gone', 'other']
  const reg = new ProcessRegistry({ idFactory: () => ids.shift() ?? 'next' })
  const proc = new FakeProcess(6001), procId = reg.register(proc)
  expect(reg.terminate(procId)).toBeTrue()
  expect(reg.kill(procId)).toBeTrue()
  expect(proc.signals).toEqual(['SIGTERM', 'SIGKILL'])
  proc.exit(0)
  expect(reg.terminate(procId)).toBeFalse()
  const gone = new FakeProcess(6002); gone.throwOnKill = true
  expect(reg.kill(reg.register(gone))).toBeFalse()
  expect(reg.remove(procId)).toBeTrue()
  expect(reg.record(procId)).toBeUndefined()
  expect(reg.remove(procId)).toBeFalse()
  expect(reg.clear()).toBe(1)
  expect(reg.size).toBe(0)
  const first = getDefaultProcessRegistry()
  first.clear()
  expect(getDefaultRegistry()).toBe(first)
  first.clear()
})

test('a real Bun subprocess is accepted and yields its real exit code', async () => {
  const reg = new ProcessRegistry({ idFactory: () => 'bun-child' })
  const child = Bun.spawn([process.execPath, '-e', 'process.exit(7)'], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' })
  const procId = reg.register(child, { command: 'bun -e process.exit(7)' })
  expect(await reg.wait(procId, 5)).toBe(7)
  expect(reg.poll(procId)).toBe(7)
})

test('group-leader registration still signals the direct child when no group exists', () => {
  const reg = new ProcessRegistry({ idFactory: () => 'leader' })
  const proc = new FakeProcess(7001)
  expect(reg.signal(reg.register(proc, { processGroupLeader: true }), 'SIGTERM')).toBeTrue()
  expect(proc.signals).toEqual(['SIGTERM'])
})

test.skipIf(process.platform === 'win32')('terminateProcessSubtree escalates to SIGKILL past a trapped SIGTERM', async () => {
  const child = Bun.spawn(['/bin/sh', '-c', "trap '' TERM\nwhile :; do :; done"], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore', detached: true })
  await Bun.sleep(120)
  const started = Date.now()
  await terminateProcessSubtree(child, { processGroupLeader: true })
  expect(await child.exited).toBe(137)
  const elapsed = Date.now() - started
  expect(elapsed).toBeGreaterThan(PROCESS_TREE_GRACE_MS - 500)
  expect(elapsed).toBeLessThan(15_000)
})

test.skipIf(process.platform === 'win32')('termination sweeps up a helper forked during the kill window', () =>
  withTempDir(async root => {
    const logPath = join(root, 'ticks.log'), scriptPath = join(root, 'late-fork.sh')
    await Bun.write(scriptPath, `#!/bin/sh\ntrap 'sh -c "(while :; do echo tick >> ${logPath}; sleep 0.05; done) &"; exit 0' TERM\nwhile :; do :; done\n`)
    chmodSync(scriptPath, 0o755)
    const child = Bun.spawn(['/bin/sh', scriptPath], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore', detached: true })
    await Bun.sleep(120)
    const started = Date.now()
    await terminateProcessSubtree(child, { processGroupLeader: true })
    expect(Date.now() - started).toBeLessThan(PROCESS_TREE_GRACE_MS + 5_000)
    await Bun.sleep(150)
    const size = async () => ((await Bun.file(logPath).exists()) ? (await Bun.file(logPath).text()).length : -1)
    const before = await size()
    await Bun.sleep(300)
    expect(await size()).toBe(before)
  }, 'xerxes-late-fork-'))

test.skipIf(process.platform === 'win32')('a signal-killed child polls as terminated instead of running forever', async () => {
  const reg = new ProcessRegistry({ idFactory: () => 'signalled' })
  const child = Bun.spawn(['/bin/sh', '-c', 'sleep 30'], { stdin: 'ignore', stdout: 'ignore', stderr: 'ignore' })
  const procId = reg.register(child)
  child.kill('SIGKILL')
  const code = await child.exited
  expect(code).toBeGreaterThan(128)
  expect(reg.poll(procId)).toBe(code)
  expect(await reg.wait(procId)).toBe(code)
})
