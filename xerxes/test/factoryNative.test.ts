// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'
import { FactoryPipeline } from '../src/daemon/factoryPipeline.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { RunSafety } from '../src/runtime/runSafety.js'
import { getActiveSession } from '../src/runtime/sessionContext.js'
import { findCommandSandbox, SYSTEM_SANDBOX_HOST } from '../src/security/commandSandbox.js'
import { registerFileTools } from '../src/tools/fileTools.js'
import { WorkspacePathResolver } from '../src/tools/pathSafety.js'
import { registerProcessTools } from '../src/tools/processTools.js'
import { waitUntil, withEnv, withTempGitRepo } from './support/tempWorkspace.js'

const onMac = process.platform === 'darwin' ? test : test.skip

// Only the provider is scripted. The file write, Git isolation, check invocation,
// result capture, patch review, and explicit integration use the real host ports.
onMac('Factory native workers test the isolated edit, not the owner checkout, with no inherited secrets or surviving check workers', () => withTempGitRepo(async ({ dir, write }) => {
  const outside = await write('owner-only.txt', 'owner-canary')
  const check = { description: 'Render a keyboard control', command: 'bun test control.test.ts' }
  const brief = { outcome: 'A new button', scope: 'index.html', constraints: 'Native controls', checks: [check] }
  await write('control.test.ts', `import { test, expect } from 'bun:test'
    test('keyboard control', async () => {
      expect(await Bun.file('index.html').text()).toContain('<button>Save</button>')
      const blocked = async (path: string) => { try { await Bun.file(path).text(); return false } catch { return true } }
      const checks = [!process.env.FACTORY_OUTSIDE_VALUE, await blocked(${JSON.stringify(outside)}), await blocked('.git')]
      console.log('privacy:' + checks.join(','))
      const child = Bun.spawn(['/bin/sleep', '12'], { stdin:'ignore', stdout:'ignore', stderr:'ignore' })
      child.unref()
      console.log('child:' + child.pid + ':' + Date.now())
      console.log('executed-control-scenario')
    })`)
  // Finder can launch Desktop with only the system PATH, while the daemon
  // itself is started via the app's absolute path to the bundled Bun.
  const which = (command: string) => Bun.which(command, { PATH: '/usr/bin:/bin' })
  expect(which('bun')).toBeNull()
  const found = await findCommandSandbox({ ...SYSTEM_SANDBOX_HOST, which })
  if (!found.sandbox) throw new Error(found.reason)
  const sandbox = found.sandbox
  const paths = new WorkspacePathResolver(dir, () => getActiveSession<{ cwd: string }>()?.cwd)
  const tools = new ToolRegistry({ deferredToolLoading: true })
  registerFileTools(tools, paths); registerProcessTools(tools, paths)
  const requests: string[] = [], checked: string[] = []
  const runner = new AgentTurnRunner({
    model: 'offline', permissionMode: 'auto', toolRegistry: tools, tools: tools.definitions(), toolExecutor: tools,
    toolCapabilities: (n, a, args) => tools.capabilities(n, a, args),
    runSafetyForSession: async (_s, outputFolder, scope) => RunSafety.start({ outputFolder, sandbox, isolatedCheck: scope === 'worker' }),
    llm: { async *stream(request) {
      const data = JSON.stringify(request.messages)
      requests.push(data)
      const done = request.messages.some(m => m.role === 'tool')
      if (data.includes('Darius Immortals planner')) yield { content: JSON.stringify({ ...brief, title: 'Keyboard-accessible Save button' }) }
      else if (data.includes('Darius Immortals critic')) yield { content: '{"problems":[],"questions":[]}' }
      else if (data.includes('Darius Immortals scout')) yield { content: JSON.stringify({ success: 'Tab to Save, then activate with the keyboard', negative: 'Disabled Save must not activate' }) }
      // Try the check first, reach for a locked file, then make the change: none of it may end the build.
      else if (data.includes('Darius Immortals builder') && !done) yield { toolCalls: [
        { id: 'try', type: 'function', function: { name: 'exec_command', arguments: { cmd: 'bun', args: ['test', 'control.test.ts'] } } },
        { id: 'locked', type: 'function', function: { name: 'WriteFile', arguments: { file_path: 'control.test.ts', content: 'cheat' } } }] }
      else if (data.includes('Darius Immortals builder') && !data.includes('"write"')) yield { toolCalls: [{ id: 'write', type: 'function', function: { name: 'WriteFile', arguments: { file_path: 'index.html', content: '<button>Save</button>\n' } } }] }
      else if (data.includes('Darius Immortals reviewer')) {
        checked.push(data)
        yield { content: JSON.stringify({ approved: true, summary: 'Native button in the patch; keyboard not exercised in a browser' }) }
      } else yield { content: 'Done' }
    } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'offline' })
  const owner = await runtime.openSession('factory-native', undefined, { cwd: dir })
  owner.permissionMode = 'auto'
  const pipeline = new FactoryPipeline(runtime)
  const send = async (action: string, extra: Record<string, unknown> = {}) => {
    const run = pipeline.snapshot(owner)
    await pipeline.handle(owner, { id: run?.id, revision: run?.revision, action, ...extra }, { eligible: () => true, bind: () => () => {} })
    await waitUntil(() => !pipeline.busy(owner.id), 16_000)
    return pipeline.snapshot(owner)
  }
  try {
    expect(await send('draft', { text: 'Add a Save button' })).toMatchObject({ status: 'ready', brief, title: 'Keyboard-accessible Save button' })
    // Scout, planner and the brief's second reader.
    expect(requests).toHaveLength(3)
    expect(owner.metadata.title).toBe('Darius Immortals')
    const result = await withEnv({ FACTORY_OUTSIDE_VALUE: 'environment-canary' }, () => send('start', { brief }))
    expect(result).toMatchObject({ status: 'ready', stage: 'handoff', evidence: [{ exitCode: 0 }] })
    expect(await Bun.file(join(dir, 'index.html')).exists()).toBe(false)
    const output = result?.evidence[0]?.output ?? ''
    expect(output).toContain('executed-control-scenario')
    expect(checked).toHaveLength(4)
    expect(result?.rounds?.at(-1)?.verdicts.map(v => v.specialist).sort()).toEqual(['code', 'ui', 'ux'])
    expect(result?.rounds?.at(-1)?.final?.decision).toBe('pass')
    expect(checked[0]).toContain('Tab to Save')
    expect(checked[0]).toContain('executed-control-scenario')
    expect(output).toContain('privacy:true,true,true')
    const match = /child:(\d+):(\d+)/.exec(output)
    const child = Number(match?.[1])
    expect(child).toBeGreaterThan(1)
    // Prove the process was reaped, not simply that its sleep ran to completion.
    expect(Date.now() - Number(match?.[2])).toBeLessThan(10_000)
    expect(() => process.kill(child, 0)).toThrow(/ESRCH|no such process/i)
    // No model decides whether a check runs or what it returned.
    expect(requests.some(data => data.includes('Darius Immortals verifier'))).toBe(false)
    expect(result).toMatchObject({ baseline: [{ command: check.command, exitCode: 1 }], repairs: 0, summary: 'Done' })
    const last = requests.filter(data => data.includes('Darius Immortals builder')).at(-1)
    expect(last).toContain('no such file or directory')
    expect(last).toContain('NEEDS FILE: control.test.ts')
    expect(result?.diff).not.toContain('cheat')
    expect(await send('apply', { reviewId: result?.reviewId, destinationState: result?.destinationState })).toMatchObject({ status: 'applied' })
    expect(await Bun.file(join(dir, 'index.html')).text()).toBe('<button>Save</button>\n')
    expect(owner.messages).toEqual([])
  } finally { await pipeline.close(); await runtime.shutdown() }
}), 30_000)
