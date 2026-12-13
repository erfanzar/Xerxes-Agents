// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { chmod } from 'node:fs/promises'
import { join } from 'node:path'

import { BackgroundCommandManager } from '../src/tools/backgroundCommands.js'
import { BoundedOutputBuffer } from '../src/tools/processOutput.js'
import { ProcessRegistry } from '../src/runtime/processRegistry.js'
import { TerminalRegistry, type TerminalHandle } from '../src/runtime/terminalRegistry.js'
import { RunHistory, type RunRecord } from '../src/runtime/runHistory.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { executeCommand, registerProcessTools } from '../src/tools/processTools.js'
import { toolCall } from './support/mockProvider.js'
import { waitUntil, withTempWorkspace } from './support/tempWorkspace.js'

const concurrentPosixTest = process.platform === 'win32' ? test.skip : test.concurrent

async function writeTreeScript(root: string, logPath: string): Promise<string> {
  const scriptPath = join(root, 'tree.sh')
  await Bun.write(
    scriptPath,
    '#!/bin/sh\n'
      + `(while :; do echo tick >> "${logPath}"; sleep 0.03; done) &\n`
      + 'exec sleep 30\n',
  )
  await chmod(scriptPath, 0o755)
  return scriptPath
}

async function logIsStill(logPath: string, windowMs: number): Promise<boolean> {
  const file = Bun.file(logPath)
  const before = (await file.exists()) ? (await file.text()).length : -1
  await Bun.sleep(windowMs)
  const after = (await file.exists()) ? (await file.text()).length : -1
  return after === before
}

test.concurrent('a command that backgrounds a child still returns, instead of waiting for a pipe nobody will close', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const started = Date.now()
    const result = await executeCommand(
      { cmd: '/bin/sh', args: ['-c', 'sleep 30 & echo started'], timeout_ms: 2_000 },
      paths,
    )
    expect(Date.now() - started).toBeLessThan(2_000)
    expect(result).toMatchObject({ exitCode: 0, timedOut: false })
    expect('stdout' in result ? result.stdout : '').toContain('started')
  }, 'xerxes-bg-')
})

test.concurrent('a foreground command that overflows its cap keeps the true start and end and counts the gap', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const overflowing = await executeCommand({ cmd: 'seq', args: ['1', '200000'], max_output_chars: 1_000 }, paths)
    const stdout = 'stdout' in overflowing ? overflowing.stdout : ''
    expect(stdout.startsWith('1\n2\n3\n')).toBe(true)
    expect(stdout.endsWith('199999\n200000\n')).toBe(true)
    const omitted = /…\[(\d+) chars omitted\]…/.exec(stdout)
    expect(omitted).not.toBeNull()
    const total = Array.from({ length: 200_000 }, (_value, index) => String(index + 1).length + 1).reduce((a, b) => a + b, 0)
    expect(stdout.length - (omitted?.[0].length ?? 0) - 2 + Number(omitted?.[1])).toBe(total)
    expect(overflowing).toMatchObject({ truncated: true })

    const moderate = await executeCommand({ cmd: 'seq', args: ['1', '1000'], max_output_chars: 1_000 }, paths)
    const moderateOut = 'stdout' in moderate ? moderate.stdout : ''
    expect(moderateOut.startsWith('1\n2\n')).toBe(true)
    expect(moderateOut.endsWith('999\n1000\n')).toBe(true)

    const fits = await executeCommand({ cmd: 'seq', args: ['1', '3'], max_output_chars: 1_000 }, paths)
    expect(fits).toMatchObject({ stdout: '1\n2\n3\n', truncated: false })
  }, 'xerxes-bg-')
})

test.concurrent('a slow foreground command is still bounded by its own timeout', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const started = Date.now()
    const result = await executeCommand({ cmd: 'sleep', args: ['30'], timeout_ms: 150 }, paths)
    expect(Date.now() - started).toBeLessThan(5_000)
    expect(result).toMatchObject({ timedOut: true })
  }, 'xerxes-bg-')
})

test.concurrent('run_in_background returns a handle at once rather than waiting out the command', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const background = new BackgroundCommandManager()
    try {
      const started = Date.now()
      const handle = await executeCommand(
        { cmd: '/bin/sh', args: ['-c', 'echo first; sleep 5; echo never-waited-for'], run_in_background: true },
        paths,
        undefined,
        background,
      )
      expect(Date.now() - started).toBeLessThan(2_000)
      expect(handle).toMatchObject({ running: true })
      const procId = 'procId' in handle ? handle.procId : ''
      expect(procId).not.toBe('')
      expect(background.list().some(record => record.procId === procId)).toBe(true)

      let early = await background.check(procId, 1_000, 0)
      await waitUntil(async () => {
        if (early.stdout.includes('first')) return true
        early = await background.check(procId, 1_000, 0)
        return early.stdout.includes('first')
      }, 2_000, 10, 'first line from background process')
      expect(early.stdout).toContain('first')
      expect(early.running).toBe(true)
      expect(early.exitCode).toBeNull()

      const second = await background.check(procId, 1_000, 0)
      expect(second.stdout).not.toContain('first')

      const killed = await background.kill(procId, 'SIGKILL')
      expect(killed.signalled).toBe(true)
      expect(background.list().some(record => record.procId === procId)).toBe(false)
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

test.concurrent('a foreground command that hits its timeout is adopted into the background instead of killed', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const background = new BackgroundCommandManager()
    try {
      const started = Date.now()
      const result = await executeCommand(
        { cmd: '/bin/sh', args: ['-c', 'echo before-ceiling; sleep 30'], timeout_ms: 150 },
        paths,
        undefined,
        background,
        undefined,
        'owner-session',
      )
      expect(Date.now() - started).toBeLessThan(5_000)
      expect(result).toMatchObject({ backgrounded: true, running: true, timedOut: true })
      const procId = 'procId' in result ? result.procId : ''
      expect(procId).not.toBe('')

      const check = await background.checkForOwner('owner-session', procId, 1_000, 0)
      expect(check.stdout).toContain('before-ceiling')
      expect(check.running).toBe(true)

      const killed = await background.killForOwner('owner-session', procId, 'SIGKILL')
      expect(killed.signalled).toBe(true)
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
}, 15_000)

test.concurrent('timeout adoption hands the foreground terminal over instead of reporting it interrupted', async () => {
  await withTempWorkspace(async ({ dir, paths }) => {
    const history = new RunHistory(join(dir, 'runs.sqlite'))
    const notified: RunRecord[] = []
    history.subscribe(run => notified.push(run))
    const terminals = new TerminalRegistry({ runHistory: history })
    const background = new BackgroundCommandManager(undefined, terminals)
    try {
      const result = await executeCommand(
        { cmd: '/bin/sh', args: ['-c', 'echo before-ceiling; sleep 0.3; echo after-the-handoff-output; sleep 30'], timeout_ms: 120, max_output_chars: 1 },
        paths,
        undefined,
        background,
        terminals,
        'owner-session',
      )
      expect(result).toMatchObject({ backgrounded: true, running: true })
      const procId = 'procId' in result ? result.procId : ''
      await Bun.sleep(40)

      expect(notified).toEqual([])
      expect(history.list('owner-session').filter(run => run.state !== 'running')).toEqual([])

      const listed = terminals.list('owner-session')
      expect(listed.map(entry => entry.id)).toEqual([procId])
      expect(terminals.inspect('owner-session', procId)?.output).toContain('before-ceiling')

      let stdout = ''
      await waitUntil(async () => {
        stdout += (await background.checkForOwner('owner-session', procId, 1_000, 0)).stdout
        return stdout.includes('after-the-handoff-output')
      }, 5_000, 20, 'after-the-handoff-output')
      expect(stdout).toContain('after-the-handoff-output')
      expect(terminals.inspect('owner-session', procId)?.output).toContain('before-ceiling\nafter-the-handoff-output')

      await background.killForOwner('owner-session', procId, 'SIGKILL')
    } finally {
      await background.disposeAll()
      history.close()
    }
  }, 'xerxes-bg-')
}, 15_000)

test.concurrent('without a background host the timeout still kills, exactly as before', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const result = await executeCommand({ cmd: 'sleep', args: ['30'], timeout_ms: 150 }, paths)
    expect(result).toMatchObject({ timedOut: true })
    expect('backgrounded' in result).toBe(false)
  }, 'xerxes-bg-')
}, 15_000)

test.concurrent('a background command that finishes reports its exit code and final output', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const background = new BackgroundCommandManager()
    try {
      const handle = await executeCommand(
        { cmd: '/bin/sh', args: ['-c', 'echo done; exit 3'], run_in_background: true },
        paths,
        undefined,
        background,
      )
      const procId = 'procId' in handle ? handle.procId : ''
      const checked = await background.check(procId, 1_000, 5_000)
      expect(checked.running).toBe(false)
      expect(checked.exitCode).toBe(3)
      expect(checked.stdout).toContain('done')
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

test.concurrent('checking or killing an unknown process is a clear validation error, not a crash', async () => {
  const background = new BackgroundCommandManager()
  await expect(background.check('nope', 100, 0)).rejects.toThrow(/proc_id/)
  await expect(background.kill('nope')).rejects.toThrow(/proc_id/)
})

test.concurrent('killing reports honestly when the process had already exited', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const background = new BackgroundCommandManager()
    try {
      const handle = await executeCommand(
        { cmd: '/bin/sh', args: ['-c', 'exit 0'], run_in_background: true },
        paths,
        undefined,
        background,
      )
      const procId = 'procId' in handle ? handle.procId : ''
      await background.check(procId, 100, 5_000)
      expect((await background.kill(procId)).signalled).toBe(false)
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

test.concurrent('run_in_background is refused when the host did not enable it', async () => {
  await withTempWorkspace(async ({ paths }) => {
    await expect(executeCommand({ cmd: 'echo', args: ['hi'], run_in_background: true }, paths))
      .rejects.toThrow(/not enabled by this host/)
  }, 'xerxes-bg-')
})

test.concurrent('process tools isolate background commands by trusted session context', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const background = new BackgroundCommandManager()
    const registry = new ToolRegistry()
    registerProcessTools(registry, paths, background)
    const ownerA = { metadata: {}, sessionId: 'owner-a' }
    const ownerB = { metadata: {}, sessionId: 'owner-b' }

    try {
      const started = JSON.parse(await registry.execute(toolCall('exec_command', {
        cmd: '/bin/sh',
        args: ['-c', 'echo OWNER_A_SECRET; sleep 30'],
        run_in_background: true,
      }), ownerA)) as { procId: string }

      const aList = JSON.parse(await registry.execute(toolCall('list_commands', {}), ownerA)) as {
        processes: Array<{ procId: string }>
      }
      const bList = JSON.parse(await registry.execute(toolCall('list_commands', {}), ownerB)) as {
        processes: Array<{ procId: string }>
      }
      expect(aList.processes.map(process => process.procId)).toContain(started.procId)
      expect(bList.processes).toEqual([])

      await expect(registry.execute(toolCall('check_command', { proc_id: started.procId, wait_ms: 50 }), ownerB))
        .rejects.toThrow(/proc_id/)
      await expect(registry.execute(toolCall('kill_command', { proc_id: started.procId }), ownerB))
        .rejects.toThrow(/proc_id/)

      let checked = { running: false, stdout: '' }
      await waitUntil(async () => {
        checked = JSON.parse(await registry.execute(toolCall('check_command', {
          proc_id: started.procId,
          wait_ms: 0,
        }), ownerA)) as { running: boolean; stdout: string }
        return checked.stdout.includes('OWNER_A_SECRET')
      }, 2_000, 10, 'OWNER_A_SECRET')
      expect(checked.stdout).toContain('OWNER_A_SECRET')
      expect(checked.running).toBeTrue()

      const killed = JSON.parse(await registry.execute(toolCall('kill_command', {
        proc_id: started.procId,
        signal: 'SIGKILL',
      }), ownerA)) as { signalled: boolean }
      expect(killed.signalled).toBeTrue()
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

test.concurrent('background process tools fail closed without trusted session context', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const background = new BackgroundCommandManager()
    const registry = new ToolRegistry()
    registerProcessTools(registry, paths, background)
    const missingContext = { metadata: {} }

    try {
      await expect(registry.execute(toolCall('exec_command', {
        cmd: 'sleep',
        args: ['30'],
        run_in_background: true,
      }), missingContext)).rejects.toThrow(/sessionId/)
      await expect(registry.execute(toolCall('list_commands', {}), missingContext)).rejects.toThrow(/sessionId/)
      await expect(registry.execute(toolCall('check_command', { proc_id: 'unknown' }), missingContext))
        .rejects.toThrow(/sessionId/)
      await expect(registry.execute(toolCall('kill_command', { proc_id: 'unknown' }), missingContext))
        .rejects.toThrow(/sessionId/)
      expect(background.list()).toEqual([])
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

test.concurrent('owner disposal leaves other owners running', async () => {
  await withTempWorkspace(async ({ dir }) => {
    const background = new BackgroundCommandManager()
    try {
      const a = background.startForOwner('owner-a', { command: 'sleep', args: ['30'], cwd: dir })
      const b = background.startForOwner('owner-b', { command: 'sleep', args: ['30'], cwd: dir })

      await background.disposeOwner('owner-b')
      expect(background.listForOwner('owner-b')).toEqual([])
      expect(background.listForOwner('owner-a').map(record => record.procId)).toEqual([a.procId])
      expect((await background.checkForOwner('owner-a', a.procId, 100)).running).toBeTrue()
      await expect(background.checkForOwner('owner-b', a.procId, 100)).rejects.toThrow(/proc_id/)
      expect(b.procId).not.toBe(a.procId)
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

test.concurrent('the output buffer keeps the recent tail and reports that it dropped the rest', () => {
  const buffer = new BoundedOutputBuffer(10)
  buffer.append('0123456789')
  expect(buffer.dropped).toBe(false)
  buffer.append('abcde')
  expect(buffer.dropped).toBe(true)
  expect(buffer.take(100).text).toBe('56789abcde')
  expect(buffer.take(100).text).toBe('')
})

test.concurrent('a capped read keeps the remainder for the next poll instead of discarding it', () => {
  const buffer = new BoundedOutputBuffer(100)
  buffer.append('abcdefghij')
  expect(buffer.take(4)).toEqual({ text: 'abcd', truncated: true })
  expect(buffer.take(100)).toEqual({ text: 'efghij', truncated: false })
})

concurrentPosixTest('a timed out command takes its whole process group down', async () => {
  await withTempWorkspace(async ({ dir, paths }) => {
    const logPath = join(dir, 'ticks.log')
    const script = await writeTreeScript(dir, logPath)

    const started = Date.now()
    const result = await executeCommand({ cmd: '/bin/sh', args: [script], timeout_ms: 150 }, paths)
    expect(result).toMatchObject({ timedOut: true })
    expect(Date.now() - started).toBeLessThan(15_000)

    await Bun.sleep(80)
    expect(await logIsStill(logPath, 200)).toBe(true)
  }, 'xerxes-bg-')
})

concurrentPosixTest('a caller cancel takes the whole process group down', async () => {
  await withTempWorkspace(async ({ dir, paths }) => {
    const logPath = join(dir, 'ticks.log')
    const script = await writeTreeScript(dir, logPath)
    const controller = new AbortController()
    setTimeout(() => controller.abort(new Error('cancelled by test')), 150)

    let observedError: unknown
    try {
      await executeCommand({ cmd: '/bin/sh', args: [script], timeout_ms: 30_000 }, paths, controller.signal)
    } catch (error) {
      observedError = error
    }
    expect(observedError).toBeInstanceOf(DOMException)
    expect((observedError as Error).name).toBe('AbortError')
    expect((observedError as Error).message).toContain('Command interrupted before completion')

    await Bun.sleep(80)
    expect(await logIsStill(logPath, 200)).toBe(true)
  }, 'xerxes-bg-')
})

test.concurrent('interrupted exec retains partial output through the tool registry without claiming invalid arguments', async () => {
  await withTempWorkspace(async ({ paths }) => {
    const controller = new AbortController()
    const terminals = new TerminalRegistry()
    const registry = new ToolRegistry()
    registerProcessTools(registry, paths, undefined, terminals)
    let unobserve = () => {}
    const unsubscribe = terminals.activityChanges.subscribe(() => {
      const terminal = terminals.list('cancel-owner').find(entry => entry.running)
      if (!terminal) return
      unobserve = terminals.subscribe('cancel-owner', terminal.id, event => {
        if (event.text.includes('partial-test-output')) controller.abort(new Error('Test interrupt'))
      })
    })
    try {
      const result = registry.execute(toolCall('exec_command', {
        cmd: process.execPath,
        args: ['-e', 'console.log("partial-test-output"); await Bun.sleep(30000)'],
        timeout_ms: 60000,
      }), { sessionId: 'cancel-owner', metadata: {} }, controller.signal)
      await expect(result).rejects.toThrow('Command interrupted before completion: Test interrupt')
      await expect(result).rejects.toThrow('partial-test-output')
      await expect(result).rejects.not.toThrow('Validation error')
      expect(terminals.list('cancel-owner')[0]?.running).toBe(false)
    } finally { unsubscribe(); unobserve() }
  }, 'xerxes-bg-')
})

concurrentPosixTest('kill_command stops background commands including their grandchildren', async () => {
  await withTempWorkspace(async ({ dir }) => {
    const logPath = join(dir, 'ticks.log')
    const script = await writeTreeScript(dir, logPath)
    const background = new BackgroundCommandManager()
    try {
      const handle = background.startForOwner('owner-kill', { command: '/bin/sh', args: [script], cwd: dir })
      await waitUntil(async () => (await Bun.file(logPath).exists()) && (await Bun.file(logPath).text()).length > 0, 2_000, 15, 'ticks.log')
      const killed = await background.killForOwner('owner-kill', handle.procId, 'SIGTERM')
      expect(killed.signalled).toBeTrue()

      await Bun.sleep(80)
      expect(await logIsStill(logPath, 200)).toBe(true)
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
})

concurrentPosixTest('a command that forks a helper while dying leaves no survivors', async () => {
  await withTempWorkspace(async ({ dir, paths }) => {
    const logPath = join(dir, 'ticks.log')
    const scriptPath = join(dir, 'late-fork.sh')
    await Bun.write(
      scriptPath,
      '#!/bin/sh\n'
        + `trap '(while :; do echo tick >> "${logPath}"; sleep 0.03; done) &' TERM\n`
        + 'echo ready\n'
        + 'while :; do :; done\n',
    )
    await chmod(scriptPath, 0o755)

    const result = await executeCommand({ cmd: '/bin/sh', args: [scriptPath], timeout_ms: 150 }, paths)
    expect(result).toMatchObject({ timedOut: true })

    await Bun.sleep(100)
    expect(await logIsStill(logPath, 200)).toBe(true)
  }, 'xerxes-bg-')
})

test.concurrent('startForOwner kills the child when the terminal mirror cannot be opened', async () => {
  const failingTerminals = {
    open: () => {
      throw new Error('mirror boom')
    },
  } as unknown as TerminalRegistry
  await withTempWorkspace(async ({ dir }) => {
    const logPath = join(dir, 'ticks.log')
    const script = await writeTreeScript(dir, logPath)
    const background = new BackgroundCommandManager(new ProcessRegistry(), failingTerminals)

    await expect(() =>
      background.startForOwner('owner-leak', { command: '/bin/sh', args: [script], cwd: dir }),
    ).toThrow('mirror boom')
    expect(background.list()).toEqual([])

    await Bun.sleep(80)
    expect(await logIsStill(logPath, 200)).toBeTrue()
  }, 'xerxes-bg-')
})

test.concurrent.each([false, true])('completion waits for adopted output drains (pipe remains open: %s)', async heldOpen => {
  await withTempWorkspace(async ({ dir }) => {
    const history = new RunHistory(join(dir, 'runs.sqlite'))
    const completed: RunRecord[] = []
    const terminals = new TerminalRegistry({ runHistory: history, onRunComplete: run => completed.push(run) })
    const manager = new BackgroundCommandManager(undefined, terminals)
    const child = Bun.spawn([process.execPath, '-e', ''], { cwd: dir, stdout: 'ignore', stderr: 'ignore' })
    let finishDrain!: () => void
    let cancelled = false
    let mirror: TerminalHandle | undefined
    const done = new Promise<void>(resolve => { finishDrain = resolve })
    try {
      manager.adoptForOwner('owner', {
        child, command: ['fixture'], cwd: dir,
        stdout: new BoundedOutputBuffer(), stderr: new BoundedOutputBuffer(),
        drains: [{ done, cancel: () => { cancelled = true; finishDrain() } }],
      }, terminal => { mirror = terminal })
      await child.exited
      await Bun.sleep(20)
      expect(completed).toHaveLength(0)
      mirror?.append('final stdout\nfinal stderr\n')
      if (!heldOpen) finishDrain()
      await waitUntil(() => completed.length > 0, 2_000, 10, 'adopted drain completion')
      expect(completed).toHaveLength(1)
      expect(completed[0]?.output).toContain('final stdout\nfinal stderr\n')
      expect(completed[0]?.state).toBe('succeeded')
      expect(cancelled).toBe(heldOpen)
      expect(completed[0]?.output.includes('output pipes remained open')).toBe(heldOpen)
      const restored = new RunHistory(join(dir, 'runs.sqlite'))
      try { expect(restored.inspect('owner', completed[0]!.id)?.output).toBe(completed[0]!.output) }
      finally { restored.close() }
      await manager.disposeAll()
      expect(completed).toHaveLength(1)
    } finally {
      finishDrain()
      await manager.disposeAll()
      history.close()
    }
  }, 'xerxes-bg-')
})

test.concurrent('incremental output tool preserves independent readers and requires the owning session', async () => {
  await withTempWorkspace(async ({ dir, paths }) => {
    const terminals = new TerminalRegistry()
    const handle = terminals.open({ ownerSessionId: 'owner', id: 'shell', cwd: dir, kind: 'background', command: 'test' })
    handle.append('one two')
    handle.close(0)
    const tools = new ToolRegistry()
    registerProcessTools(tools, paths, undefined, terminals)
    const request = toolCall('read_terminal_output', { terminal_id: 'shell', max_output_chars: 3 })
    const first = JSON.parse(await tools.execute(request, { sessionId: 'owner', metadata: {} }))
    expect(first.text).toBe('one')
    const next = JSON.parse(await tools.execute(toolCall('read_terminal_output', { terminal_id: 'shell', cursor: first.cursor }), { sessionId: 'owner', metadata: {} }))
    expect(next.text).toBe(' two')
    expect(JSON.parse(await tools.execute(request, { sessionId: 'owner', metadata: {} })).text).toBe('one')
    await expect(tools.execute(request, { sessionId: 'other', metadata: {} })).rejects.toThrow('Unknown terminal')
  }, 'xerxes-bg-')
})

concurrentPosixTest('background stop reaps helpers forked by a TERM handler before the leader exits', async () => {
  await withTempWorkspace(async ({ dir }) => {
    const logPath = join(dir, 'late-ticks.log')
    const scriptPath = join(dir, 'late-stop.sh')
    await Bun.write(
      scriptPath,
      `trap '(trap "" TERM; while :; do echo tick >> "${logPath}"; sleep 0.03; done) & exit 0' TERM\n`
        + 'echo ready\nwhile :; do :; done\n',
    )
    const background = new BackgroundCommandManager()
    const started = background.startForOwner('owner', { command: '/bin/sh', args: [scriptPath], cwd: dir })
    try {
      let ready = false
      await waitUntil(async () => {
        ready = (await background.checkForOwner('owner', started.procId, 1000, 10)).stdout.includes('ready')
        return ready
      }, 2_000, 10, 'late-stop ready')
      expect(ready).toBe(true)
      expect((await background.killForOwner('owner', started.procId)).signalled).toBe(true)
      await Bun.sleep(80)
      expect(await logIsStill(logPath, 200)).toBe(true)
    } finally { await background.disposeAll() }
  }, 'xerxes-bg-')
})

test.concurrent('an unconfirmed stop retains the process and terminal for a later retry', async () => {
  class DeniedSignalRegistry extends ProcessRegistry {
    deny = true
    override signal(id: string, signal: Parameters<ProcessRegistry['signal']>[1]): boolean {
      return this.deny ? false : super.signal(id, signal)
    }
  }
  await withTempWorkspace(async ({ dir }) => {
    const registry = new DeniedSignalRegistry()
    const terminals = new TerminalRegistry()
    const manager = new BackgroundCommandManager(registry, terminals)
    const started = manager.startForOwner('owner', { command: process.execPath, args: ['-e', 'setInterval(() => {}, 1000)'], cwd: dir })
    try {
      await expect(manager.killForOwner('owner', started.procId)).rejects.toThrow('handle is retained')
      expect(manager.listForOwner('owner')).toHaveLength(1)
      expect(terminals.inspect('owner', started.procId)).toMatchObject({ running: true, canKill: true })
      registry.deny = false
      await manager.killForOwner('owner', started.procId, 'SIGKILL')
      expect(manager.listForOwner('owner')).toHaveLength(0)
      expect(terminals.inspect('owner', started.procId)?.running).toBe(false)
    } finally { registry.deny = false; await manager.disposeAll() }
  }, 'xerxes-bg-')
})

test.concurrent('a stopped turn ends a waiting check instead of sitting out the wait', async () => {
  await withTempWorkspace(async ({ dir }) => {
    const background = new BackgroundCommandManager()
    try {
      const { procId } = background.startForOwner('owner-session', { command: 'sleep', args: ['30'], cwd: dir, name: 'sleep 30' })
      const controller = new AbortController()
      setTimeout(() => controller.abort(), 80)
      const started = Date.now()
      const check = background.checkForOwner('owner-session', procId, 1_000, 60_000, controller.signal)
      await expect(check).rejects.toThrow()
      expect(Date.now() - started).toBeLessThan(5_000)
      const after = await background.checkForOwner('owner-session', procId, 1_000, 0)
      expect(after.running).toBe(true)
    } finally {
      await background.disposeAll()
    }
  }, 'xerxes-bg-')
}, 15_000)
