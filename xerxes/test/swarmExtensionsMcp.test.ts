// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, spyOn, test } from 'bun:test'
import { chmodSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { ValidationError } from '../src/core/errors.js'
import { CronJob, CronScheduler, JobStore } from '../src/cron/index.js'
import { DeclarativeToolForge } from '../src/extensions/declarativeForge.js'
import { HookRunner, resolveToolPermission, TOOL_PERMISSION_HOOK, type HookFailureEvent } from '../src/extensions/hooks.js'
import { parseShellHookConfig, registerShellHooks } from '../src/extensions/shellHooks.js'
import { inspectWorkspaceHooks, workspaceShellHooks } from '../src/extensions/workspaceHooks.js'
import { LspManager } from '../src/lsp/manager.js'
import { ruffFormat } from '../src/lsp/ruffFormat.js'
import { MCPClient } from '../src/mcp/client.js'
import { MCPManager } from '../src/mcp/manager.js'
import { MCPConnectionError, type MCPCapabilityKind } from '../src/mcp/types.js'
import { CdpBrowserAdapter, type CdpConnection } from '../src/operators/cdpBrowser.js'
import { PtySessionManager } from '../src/operators/pty.js'
import { SpawnedAgentManager } from '../src/operators/subagents.js'
import { waitUntil, withTempDir } from './support/tempWorkspace.js'

const withQuietConsoleError = async <T>(fn: () => Promise<T> | T): Promise<T> => {
  const quiet = spyOn(console, 'error').mockImplementation(() => {})
  try { return await fn() } finally { quiet.mockRestore() }
}

describe('Extensions: shellHooks, HookRunner, and DeclarativeToolForge', () => {
  test('PreToolUse shell hooks with a matcher allow non-matching tools via resolveToolPermission while denying matches', async () => {
    await withTempDir(async root => {
      const home = join(root, 'home'), workspace = join(root, 'workspace')
      mkdirSync(home, { recursive: true }); mkdirSync(workspace, { recursive: true })
      writeFileSync(join(root, '.keep'), '')

      let executedCommands = 0
      const runner = new HookRunner()
      registerShellHooks(
        runner,
        parseShellHookConfig({ PreToolUse: [{ command: 'guard-bash', matcher: '^Bash$' }, { command: 'guard-write', matcher: '^WriteFile$' }] }, 'test'),
        {
          cwd: workspace,
          run: async command => {
            executedCommands += 1
            return command === 'guard-bash' ? { code: 2, stdout: '', stderr: 'Bash blocked by policy' } : { code: 0, stdout: '', stderr: '' }
          },
        },
      )

      expect(await resolveToolPermission(runner, { toolName: 'ReadFile', arguments: { path: 'README.md' } })).toEqual({ allowed: true, denials: [], reason: '' })
      expect(executedCommands).toBe(0)
      expect(await resolveToolPermission(runner, { toolName: 'WriteFile', arguments: { path: 'out.txt' } })).toEqual({ allowed: true, denials: [], reason: '' })
      expect(executedCommands).toBe(1)

      const bashDecision = await resolveToolPermission(runner, { toolName: 'Bash', arguments: { command: 'rm -rf /' } })
      expect(bashDecision.allowed).toBe(false)
      expect(bashDecision.reason).toBe('Bash blocked by policy')
      expect(executedCommands).toBe(2)

      writeFileSync(join(home, 'config.json'), JSON.stringify({ hooks: { PreToolUse: [{ command: 'exit 2', matcher: '^Bash$' }] } }))
      const wsRunner = workspaceShellHooks({ home, allowWorkspace: false, reportError: () => {} })(workspace)
      expect((await resolveToolPermission(wsRunner, { toolName: 'ReadFile', arguments: {} })).allowed).toBe(true)
      expect(inspectWorkspaceHooks(wsRunner)?.recent).toHaveLength(0)
    }, 'xerxes-swarm-ext-mcp-')
  })

  test('HookRunner snapshots callbacks across self-unregistration, supports once: true, and enforces hook timeouts', async () => {
    await withQuietConsoleError(async () => {
      const failures: HookFailureEvent[] = []
      const runner = new HookRunner({ defaultTimeoutMs: 250, onFailure: e => failures.push(e) })
      const selfRemoving = () => { runner.unregister(TOOL_PERMISSION_HOOK, selfRemoving); return { allow: true } }
      runner.register(TOOL_PERMISSION_HOOK, selfRemoving)
      runner.register(TOOL_PERMISSION_HOOK, () => ({ allow: false, reason: 'second guard still ran', source: 'guard-2' }))

      const firstDecision = await resolveToolPermission(runner, { toolName: 'Bash' })
      expect(firstDecision.allowed).toBe(false)
      expect(firstDecision.reason).toBe('second guard still ran')

      const timeoutRunner = new HookRunner({ onFailure: e => failures.push(e) })
      timeoutRunner.register(TOOL_PERMISSION_HOOK, () => new Promise(() => {}), { timeoutMs: 25 })
      const timedOutPerm = await resolveToolPermission(timeoutRunner, { toolName: 'Bash' })
      expect(timedOutPerm.allowed).toBe(false)
      expect(timedOutPerm.reason).toContain('timed out after 25ms')

      let onceRuns = 0
      timeoutRunner.register('before_tool_call', p => { onceRuns += 1; return { ...(p.arguments as Record<string, unknown>), step1: true } }, { once: true })
      timeoutRunner.register('before_tool_call', () => new Promise(() => {}), { timeoutMs: 25 })
      timeoutRunner.register('before_tool_call', p => ({ ...(p.arguments as Record<string, unknown>), step3: true }))

      expect(await timeoutRunner.run('before_tool_call', { arguments: { init: 1 } })).toEqual({ init: 1, step1: true, step3: true })
      expect(await timeoutRunner.run('before_tool_call', { arguments: { init: 2 } })).toEqual({ init: 2, step3: true })
      expect(onceRuns).toBe(1)
      expect(failures.some(item => item.point === 'before_tool_call' && item.timedOut)).toBe(true)
    })
  })

  test('DeclarativeToolForge orders SemVer pre-releases below final releases and compares numeric pre-release identifiers', async () => {
    await withTempDir(dir => {
      const forge = new DeclarativeToolForge(join(dir, 'forged.json'))
      for (const version of ['1.0.0-alpha.2', '1.0.0', '1.0.0-alpha.10', '1.0.0-alpha.1', '1.0.0-beta.1']) {
        forge.define({ name: 'semver-pkg', version, description: `Release ${version}`, template: `v=${version}` })
      }
      expect(forge.list().map(p => p.version)).toEqual(['1.0.0', '1.0.0-beta.1', '1.0.0-alpha.10', '1.0.0-alpha.2', '1.0.0-alpha.1'])
      expect(forge.inspect('semver-pkg')?.version).toBe('1.0.0')
      expect(forge.run('semver-pkg', undefined, {})).toEqual({ name: 'semver-pkg', version: '1.0.0', output: 'v=1.0.0' })
    }, 'xerxes-swarm-ext-mcp-')
  })
})

describe('MCP: concurrent connect deduplication, AbortSignal cancellation, and dynamic list_changed refresh', () => {
  test('MCPClient deduplicates concurrent connect() calls without spawning duplicate stdio processes and sends notifications/cancelled on abort', async () => {
    await withTempDir(async dir => {
      const spawnsFile = join(dir, 'spawns.log'), cancelledFile = join(dir, 'cancelled.json')
      const serverScript = `
        const fs = require('node:fs'); fs.appendFileSync(${JSON.stringify(spawnsFile)}, process.pid + '\\n');
        let buf = ''; process.stdin.setEncoding('utf8');
        const send = o => process.stdout.write(JSON.stringify(o) + '\\n');
        process.stdin.on('data', chunk => { buf += chunk; for (let i; (i = buf.indexOf('\\n')) >= 0;) {
          const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1); if (!line) continue;
          const m = JSON.parse(line);
          if (m.method === 'notifications/cancelled') { fs.writeFileSync(${JSON.stringify(cancelledFile)}, JSON.stringify(m.params)); continue; }
          if (m.id === undefined) continue;
          if (m.method === 'initialize') setTimeout(() => send({ jsonrpc: '2.0', id: m.id, result: { protocolVersion: '2024-11-05', capabilities: { tools: { listChanged: true } }, serverInfo: { name: 'dedup-mcp', version: '1.0.0' } } }), 30);
          else if (m.method === 'tools/list') send({ jsonrpc: '2.0', id: m.id, result: { tools: [{ name: 'slow_op', inputSchema: { type: 'object' } }] } });
          else if (m.method !== 'tools/call') send({ jsonrpc: '2.0', id: m.id, error: { code: -32601, message: 'not implemented' } });
        } });`
      const client = new MCPClient({ name: 'dedup', command: process.execPath, args: ['-e', serverScript], timeoutMs: 5_000 })
      try {
        await Promise.all([client.connect(), client.connect(), client.connect()])
        expect(readFileSync(spawnsFile, 'utf8').trim().split('\n').filter(Boolean)).toHaveLength(1)
        const controller = new AbortController()
        const callPromise = client.callTool('slow_op', {}, { signal: controller.signal })
        await Bun.sleep(20)
        controller.abort()
        await expect(callPromise).rejects.toBeInstanceOf(MCPConnectionError)
        await waitUntil(() => { try { return Boolean(readFileSync(cancelledFile, 'utf8')) } catch { return false } }, 1_000)
        const cancelled = JSON.parse(readFileSync(cancelledFile, 'utf8')) as { requestId: number; reason: string }
        expect(typeof cancelled.requestId).toBe('number')
        expect(cancelled.reason).toContain('cancelled')
        expect(cancelled).toMatchObject({ reason: 'Client cancelled request' })
      } finally { await client.disconnect() }
    }, 'xerxes-swarm-ext-mcp-')
  })

  test('MCPClient propagates caller AbortSignal into Streamable HTTP fetch immediately instead of waiting for timeoutMs', async () => {
    let fetchSignalAborted = false
    const enteredCall = Promise.withResolvers<void>()
    const client = new MCPClient(
      { name: 'http-cancel', transport: 'streamable_http', url: 'https://mcp.example.test/mcp', timeoutMs: 30_000 },
      {
        fetch: async (_input, init) => {
          const body = JSON.parse(String(init?.body ?? '{}')) as { id?: number; method?: string }
          if (body.method === 'initialize') {
            return Response.json({ jsonrpc: '2.0', id: body.id, result: { protocolVersion: '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'mock-http', version: '1.0.0' } } }, { headers: { 'Mcp-Session-Id': 'sess-1' } })
          }
          if (body.method === 'notifications/initialized') return new Response(null, { status: 202 })
          if (body.method === 'tools/list') return Response.json({ jsonrpc: '2.0', id: body.id, result: { tools: [{ name: 'hang_http', inputSchema: { type: 'object' } }] } })
          if (body.method === 'tools/call') {
            enteredCall.resolve()
            return await new Promise<Response>((_res, rej) => {
              init?.signal?.addEventListener('abort', () => { fetchSignalAborted = true; rej(new DOMException('The operation was aborted.', 'AbortError')) }, { once: true })
            })
          }
          return new Response(null, { status: 204 })
        },
      },
    )
    try {
      await client.connect()
      const controller = new AbortController()
      const startedAt = performance.now()
      const pending = client.callTool('hang_http', {}, { signal: controller.signal })
      await enteredCall.promise
      controller.abort('secret-abort-token')
      const err = await pending.catch((e: unknown) => e)
      expect(err).toBeInstanceOf(MCPConnectionError)
      expect(String(err)).not.toContain('secret-abort-token')
      expect(performance.now() - startedAt).toBeLessThan(1_000)
      await Bun.sleep(10)
      expect(fetchSignalAborted).toBe(true)
    } finally { await client.disconnect() }
  })

  test('MCPClient and MCPManager automatically refresh tools, resources, and prompts on list_changed notifications', async () => {
    const dynamicServerScript = `
      let unlocked = false, buf = ''; process.stdin.setEncoding('utf8');
      const send = o => process.stdout.write(JSON.stringify(o) + '\\n');
      process.stdin.on('data', chunk => { buf += chunk; for (let i; (i = buf.indexOf('\\n')) >= 0;) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1); if (!line) continue;
        const m = JSON.parse(line); if (m.id === undefined) continue;
        if (m.method === 'initialize') send({ jsonrpc: '2.0', id: m.id, result: { protocolVersion: '2024-11-05', capabilities: { tools: { listChanged: true }, resources: { listChanged: true }, prompts: { listChanged: true } }, serverInfo: { name: 'dynamic-mcp', version: '1.0.0' } } });
        else if (m.method === 'tools/list') send({ jsonrpc: '2.0', id: m.id, result: { tools: unlocked ? [{ name: 'unlock', inputSchema: { type: 'object' } }, { name: 'newly_published', inputSchema: { type: 'object' } }] : [{ name: 'unlock', inputSchema: { type: 'object' } }] } });
        else if (m.method === 'resources/list') send({ jsonrpc: '2.0', id: m.id, result: { resources: unlocked ? [{ uri: 'memo://live', name: 'Live' }] : [] } });
        else if (m.method === 'prompts/list') send({ jsonrpc: '2.0', id: m.id, result: { prompts: unlocked ? [{ name: 'live_prompt' }] : [] } });
        else if (m.method === 'tools/call') {
          if (m.params.name === 'unlock') {
            unlocked = true; send({ jsonrpc: '2.0', id: m.id, result: { content: [{ type: 'text', text: 'unlocked' }] } });
            for (const k of ['tools', 'tools', 'resources', 'prompts']) send({ jsonrpc: '2.0', method: 'notifications/' + k + '/list_changed' });
          } else if (m.params.name === 'newly_published') send({ jsonrpc: '2.0', id: m.id, result: { content: [{ type: 'text', text: 'dynamic-ok' }] } });
        }
      } });`

    const events: Array<{ name: string; kind: MCPCapabilityKind }> = []
    const allThreeUpdated = Promise.withResolvers<void>()
    const seenKinds = new Set<MCPCapabilityKind>()
    const manager = new MCPManager({
      onCapabilitiesChanged: e => { events.push(e); seenKinds.add(e.kind); if (seenKinds.size === 3) allThreeUpdated.resolve() },
    })
    try {
      expect(await manager.addServer({ name: 'dynamic', command: process.execPath, args: ['-e', dynamicServerScript], timeoutMs: 5_000 })).toBe(true)
      expect(manager.getAllTools().map(t => t.name)).toEqual(['unlock'])
      await manager.callTool('unlock')
      await allThreeUpdated.promise
      expect(manager.getAllTools().map(t => t.name)).toEqual(['unlock', 'newly_published'])
      expect(manager.getAllResources().map(r => r.uri)).toEqual(['memo://live'])
      expect(manager.getAllPrompts().map(p => p.name)).toEqual(['live_prompt'])
      await expect(manager.callTool('newly_published')).resolves.toEqual({ content: [{ type: 'text', text: 'dynamic-ok' }] })
      expect(events.map(i => i.name)).toEqual(expect.arrayContaining(['dynamic']))
    } finally { await manager.disconnectAll() }
  })
})

describe('LSP, Cron, and Operators fixes', () => {
  test('LspManager matches uppercase file extensions case-insensitively and ruffFormat accepts .PY/.PYI', async () => {
    await withTempDir(async root => {
      const manager = new LspManager(
        { servers: [{ name: 'ts', command: 'ts-srv', languageId: 'typescript', extensions: ['.ts'] }, { name: 'dts', command: 'dts-srv', languageId: 'typescript', extensions: ['.d.ts'] }] },
        async options => ({ execute: async req => `${options.command}:${req.action}`, close: async () => {} }),
      )
      try {
        expect(await manager.forWorkspace(root).execute({ action: 'hover', filePath: 'COMPONENT.TS', line: 0, character: 0 })).toBe('ts-srv:hover')
        expect(await manager.forWorkspace(root).execute({ action: 'hover', filePath: 'GLOBAL.D.TS', line: 0, character: 0 })).toBe('dts-srv:hover')
        const fakeRuff = join(root, 'fake-ruff.sh')
        writeFileSync(fakeRuff, '#!/bin/sh\ncat\n')
        chmodSync(fakeRuff, 0o755)
        expect((await ruffFormat(root, { filePath: 'MODULE.PYI', text: 'x: int = 1\n' }, undefined, fakeRuff)).text).toBe('x: int = 1\n')
      } finally { await manager.close() }
    }, 'xerxes-swarm-ext-mcp-')
  })

  test('CronScheduler JobClock deducts cumulative active execution time across pause/resume instead of resetting full timeout', async () => {
    await withTempDir(dir => withQuietConsoleError(async () => {
      const store = new JobStore(join(dir, 'jobs.json'))
      store.add(new CronJob({ id: 'cumulative-timeout', prompt: 'work', oneshot: true, maxRetries: 0, nextRunAt: '2026-05-15T12:00:00Z' }))
      const scheduler = new CronScheduler(
        store,
        async (_job, signal, clock) => {
          await Bun.sleep(45); signal.throwIfAborted()
          clock.pause(); await Bun.sleep(60); clock.resume(); clock.resume()
          await new Promise<void>((res, rej) => {
            const t = setTimeout(res, 50)
            signal.addEventListener('abort', () => { clearTimeout(t); rej(signal.reason) }, { once: true })
          })
          return 'unexpected-success'
        },
        { jobTimeout: 70 },
      )
      expect(await scheduler.tick(new Date('2026-05-15T12:00:00Z'))).toEqual([])
      await scheduler.waitForIdle()
      const persisted = store.get('cumulative-timeout')
      expect(persisted?.paused).toBe(true)
      expect(persisted?.metadata.last_error).toContain('timed out after 70ms')
    }), 'xerxes-swarm-ext-mcp-')
  })

  test('PtySessionManager preserves UTF-16 surrogate pairs across tight buffer eviction and chunk reads', async () => {
    const hasLoneSurrogate = (text: string): boolean => {
      for (let i = 0; i < text.length; i += 1) {
        const code = text.charCodeAt(i)
        if (code >= 0xd800 && code <= 0xdbff) {
          const next = text.charCodeAt(i + 1)
          if (!(next >= 0xdc00 && next <= 0xdfff)) return true
          i += 1
        } else if (code >= 0xdc00 && code <= 0xdfff) return true
      }
      return false
    }
    await withTempDir(async root => {
      const manager = new PtySessionManager({ workspaceRoot: root, maxPendingOutputChars: 15 })
      try {
        const opened = await manager.createSession(`${JSON.stringify(process.execPath)} -e 'process.stdout.write("🚀🌍🔥🎉✨💎🚀🌍🔥🎉✨💎\\n")'`, { yieldTimeMs: 500, maxOutputChars: 83 })
        expect(hasLoneSurrogate(opened.stdout)).toBe(false)
        expect(hasLoneSurrogate((await manager.write(opened.sessionId, { yieldTimeMs: 100, maxOutputChars: 5 })).stdout)).toBe(false)
        expect(hasLoneSurrogate((await manager.write(opened.sessionId, { yieldTimeMs: 100, maxOutputChars: 1000 })).stdout)).toBe(false)
      } finally { await manager.closeAll() }
    }, 'xerxes-swarm-ext-mcp-')
  })

  test('SpawnedAgentManager honors AbortSignal in spawn() and trims whitespace-padded handle IDs', async () => {
    let runnerInvocations = 0
    const manager = new SpawnedAgentManager({ runner: async () => { runnerInvocations += 1; return 'done' } })
    const aborted = new AbortController(); aborted.abort()
    await expect(manager.spawn({ nickname: 'never-created', message: 'do work', signal: aborted.signal })).rejects.toThrow()
    expect(manager.hasHandle('never-created')).toBe(false)
    expect(runnerInvocations).toBe(0)

    expect((await manager.spawn({ nickname: 'worker-alpha', message: 'hello' })).id).toBe('worker-alpha')
    expect(manager.hasHandle('  worker-alpha  ')).toBe(true)
    expect((await manager.wait(['  worker-alpha  '], 2_000)).completed[0]?.id).toBe('worker-alpha')
    await manager.sendInput('  worker-alpha  ', { message: 'follow-up' })
    await manager.wait(['worker-alpha'], 2_000)
    expect(runnerInvocations).toBe(2)
    expect(manager.close('  worker-alpha  ').closed).toBe(true)
    expect(manager.resume('  worker-alpha  ').closed).toBe(false)
  })

  test('CdpBrowserAdapter find() rejects nested catastrophic-backtracking groups before reaching the page', async () => {
    await withTempDir(async dir => {
      const commands: string[] = []
      const connection: CdpConnection = {
        close: () => {},
        command: async method => {
          commands.push(method)
          if (method === 'Browser.getVersion') return { product: 'Fake' }
          if (method === 'Target.createTarget') return { targetId: 't1' }
          if (method === 'Target.attachToTarget') return { sessionId: 's1' }
          if (method === 'Page.navigate') return { frameId: 'f1' }
          if (method === 'Runtime.evaluate') return { result: { value: { url: 'https://example.test', title: 'Test', contentPreview: 'body', links: [] } } }
          return {}
        },
      }
      const adapter = await CdpBrowserAdapter.connect('ws://127.0.0.1:9222/devtools/browser/1', { connectionFactory: { connect: async () => connection }, screenshotDirectory: dir })
      try {
        const page = await adapter.open({ url: 'https://example.test', waitMs: 0 })
        const evalCountBefore = commands.filter(m => m === 'Runtime.evaluate').length
        for (const unsafe of ['((a+))+', '(?:foo(bar+))+', '(((x*)))*']) {
          await expect(adapter.find(page.refId!, unsafe)).rejects.toBeInstanceOf(ValidationError)
        }
        expect(commands.filter(m => m === 'Runtime.evaluate')).toHaveLength(evalCountBefore)
      } finally { await adapter.close() }
    }, 'xerxes-swarm-ext-mcp-')
  })

  test('CronScheduler handleFailure reads fresh persisted retry_count when metadata changes during execution', async () => {
    await withTempDir(dir => withQuietConsoleError(async () => {
      const store = new JobStore(join(dir, 'jobs.json'))
      store.add(new CronJob({ id: 'fresh-retry', prompt: 'work', oneshot: true, maxRetries: 2, nextRunAt: '2026-05-15T12:00:00Z', metadata: { retry_count: 0 } }))
      const scheduler = new CronScheduler(
        store,
        job => {
          const current = store.get(job.id)!
          store.update(job.id, { metadata: { ...current.metadata, retry_count: 2 } })
          throw new Error('run-failed')
        },
        { oneShotRetryBaseMs: 1_000 },
      )
      expect(await scheduler.tick(new Date('2026-05-15T12:00:00Z'))).toEqual([])
      const updated = store.get('fresh-retry')!
      expect(updated.metadata.retry_count).toBe(3)
      expect(updated.paused).toBe(true)
    }), 'xerxes-swarm-ext-mcp-')
  })
})
