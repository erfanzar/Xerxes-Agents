// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, symlink } from 'node:fs/promises'
import { join } from 'node:path'
import type { ProviderProfile } from '../src/bridge/profiles.js'
import type { FactoryWorkerControl } from '../src/daemon/factoryWorker.js'
import { DaemonInteractionBoard } from '../src/daemon/interactions.js'
import type { DaemonEvent, DaemonSession } from '../src/daemon/runtime.js'
import { createTurnRouter, type TurnRouterOptions } from '../src/daemon/turnRouting.js'
import { AgentTurnRunner, type AgentTurnRunnerOptions } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { HookRunner } from '../src/extensions/hooks.js'
import type { CompletionRequest, LlmClient } from '../src/llms/client.js'
import { ModelCallBudget, withModelCallBudget } from '../src/llms/callBudget.js'
import { RunSafety } from '../src/runtime/runSafety.js'
import { getActiveSession } from '../src/runtime/sessionContext.js'
import type { JsonObject, ToolCall, ToolDefinition } from '../src/types/toolCalls.js'
import { clearModelsDev, seedModelsDev } from './fixtures/modelsDev.js'
import { withTempDir } from './support/tempWorkspace.js'

const reads = ['ReadFile', 'ListDir', 'GlobTool', 'GrepTool', 'FileOutlineTool']
const writes = ['WriteFile', 'FileEditTool', 'ApplyPatchTool']
const denied = ['ToolSearchTool', 'AgentTool', 'Workflow', 'SetInteractionModeTool', 'mcp__test__fetch', 'computer_use', 'pty_open']
const schema = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: {} } })
const call = (name: string, args: JsonObject = {}): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })
const session = (cwd: string, id: string): DaemonSession => ({
  cwd, id, sessionKey: id, activeTurnId: id, agentId: 'default', cancelRequested: false, extra: {}, interactionMode: 'code',
  lastActive: 0, messages: [], metadata: {}, model: 'gpt-4o', planMode: false, status: 'working', thinkingContent: [],
  toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0, turnCount: 0, workspace: cwd,
})

function fixture(root: string, rounds: ToolCall[][], options: Partial<AgentTurnRunnerOptions> = {}) {
  const owner = session(join(root, 'project'), 'owner'), worker = session(root, 'worker')
  const requests: CompletionRequest[] = [], executed: ToolCall[] = [], records: string[] = [], events: DaemonEvent[] = []
  const registry = new ToolRegistry({ deferredToolLoading: true })
  for (const name of [...reads, ...writes, 'exec_command', ...denied]) registry.register(schema(name), () => 'unused')
  const llm: LlmClient = { async *stream(request) {
    requests.push(request)
    if (requests.length === 1) registry.register(schema('plugin__late'), () => 'unused')
    const calls = rounds.shift()
    yield calls ? { toolCalls: calls } : { content: 'Claimed success' }
  } }
  const runner = new AgentTurnRunner({
    model: 'other', llm, toolRegistry: registry, tools: registry.definitions(),
    runSafetyForSession: () => sandboxed(root),
    toolExecutor: { async execute(tool) { executed.push(tool); return 'result' } }, ...options,
  })
  const run = async (role: FactoryWorkerControl['role'], onEvent?: (event: DaemonEvent) => void, signal = new AbortController().signal,
    controls: Partial<FactoryWorkerControl> = {}) => {
    const factory: FactoryWorkerControl = { role, owner, command: ['bun', 'test'], record: raw => records.push(raw), ...controls }
    for await (const event of runner.run(worker, 'Worker task', signal, { origin: 'agent', factory })) {
      events.push(event)
      onEvent?.(event)
    }
  }
  return { owner, worker, requests, executed, records, events, run, runner }
}

for (const role of ['scout', 'planner', 'critic', 'discussion', 'reviewer'] as const) {
  test(`factory ${role}: only local reads on every round, even with direct calls and registry changes`, () => withTempDir(async root => {
    const read = call('ReadFile', { file_path: 'source.ts' })
    const f = fixture(root, [[read, ...[...denied, ...writes, 'exec_command'].map(name => call(name))]], {
      promptProfileForSession: () => 'lean', privateDesktopTurn: () => true,
    })
    await f.run(role)
    expect(f.executed).toEqual([read])
    expect(f.requests.length).toBeGreaterThan(1)
    for (const req of f.requests) expect(req.tools?.map(t => t.function.name)).toEqual(reads)
    expect(f.owner.messages).toEqual([])
  }))
}

test('builder checks all patch endpoints, aliases and escapes before dispatching real tools', () => withTempDir(async root => {
  await mkdir(join(root, '.xerxes'))
  await symlink(join(root, '.xerxes'), join(root, 'alias'), 'dir')
  const good = [call('WriteFile', { file_path: 'src/ok.ts', content: 'ok' }), call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Add File: ok.ts\n+ok\n*** End Patch' })]
  const f = fixture(root, [[...good,
    call('ReadFile', { file_path: '../outside' }), call('WriteFile', { file_path: 'alias/config', content: 'bad' }),
    call('FileEditTool', { file_path: '.GIT/config' }), call('WriteFile', { file_path: '../outside', content: 'bad' }),
    call('WriteFile', { file_path: 'src/AGENTS.md', content: 'bad' }), call('FileEditTool', { file_path: '.husky/pre-commit' }),
    call('ApplyPatchTool', { patch: '*** Begin Patch\n*** Update File: ok.ts\n*** Move to: .xerxes/config\n@@\n-ok\n+oops\n*** End Patch' }),
    call('ApplyPatchTool', { patch: '--- a/file\n+++ b/.git/config\n@@ -1 +1 @@\n-a\n+b' }), call('exec_command'),
  ]])
  await f.run('builder')
  expect(f.executed).toEqual(good)
  expect(f.requests[0]?.tools?.map(t => t.function.name)).toEqual([...reads, ...writes, 'exec_command'])
  // Every refusal reaches the model with a reason it can act on.
  const denials = JSON.stringify(f.requests[1]?.messages)
  expect(denials).toContain('A build can never change it'); expect(denials).toContain('relative to the project root')
}))

test('a full path to the project or its copy works, and nothing outside it does', () => withTempDir(async root => {
  // As in a real job, the copy lives inside the owner's own project.
  const copy = join(root, '.git/xerxes-agent-worktrees/one')
  await mkdir(copy, { recursive: true })
  const f = fixture(copy, [[
    call('WriteFile', { file_path: join(copy, 'src/a.ts'), content: 'a' }), call('ReadFile', { file_path: join(root, 'src/b.ts') }),
    call('ApplyPatchTool', { patch: `*** Begin Patch\n*** Add File: ${join(root, 'c.ts')}\n+see ${root}/project\n*** End Patch` }),
    call('WriteFile', { file_path: '/etc/hosts', content: 'x' }), call('WriteFile', { file_path: join(root, '../elsewhere.ts'), content: 'x' }),
    call('WriteFile', { file_path: join(root, '.git/config'), content: 'x' }),
  ]])
  f.owner.cwd = root
  await f.run('builder')
  expect(f.executed.map(c => c.function.arguments)).toEqual([
    { file_path: 'src/a.ts', content: 'a' }, { file_path: 'src/b.ts' }, { patch: `*** Begin Patch\n*** Add File: c.ts\n+see ${root}/project\n*** End Patch` },
  ])
}))

test('a builder runs project checks in the sandbox, and nothing else', () => withTempDir(async root => {
  const safety = await sandboxed(root), sandbox: unknown[] = []
  const run = (cmd: string, args: string[], extra: JsonObject = {}) => call('exec_command', { cmd, args, ...extra })
  const good = [run('cargo', ['test', '--test', 'server']), run('bun', ['test', 'tests/User Controls.test.ts'])]
  try {
    const f = fixture(root, [[...good, run('rm', ['-rf', '.']), run('bun', ['x', 'evil']), run('sh', ['-c', 'ls']), run('cargo', ['publish']),
      run('bun', ['test', '$(id)']), run('bun', ['test', '--preload', './x.ts']), run('bun', ['test'], { env: { A: 'b' } }), run('bun x evil', [])]], {
      permissionMode: 'accept-all', runSafetyForSession: async () => safety,
      toolExecutor: { async execute(tool, context) { f.executed.push(tool); sandbox.push(context.commandSandbox); return 'TOKEN=ghp_abcdefghijklmnopqrstuvwxyz0123456789' } },
    })
    await f.run('builder')
    // Extra fields are dropped, so nothing but the command itself can reach the runner.
    expect(f.executed.map(c => c.function.arguments)).toEqual([...good, run('bun', ['test'])].map(c => ({ ...c.function.arguments, timeout_ms: 900_000, max_output_chars: 12_000 })))
    expect(sandbox.every(value => value === safety.commandSandbox())).toBe(true)
    expect(f.records).toEqual([])
    expect(JSON.stringify(f.requests.at(-1)?.messages)).not.toContain('ghp_abcdefghijklmnopqrstuvwxyz0123456789')
  } finally { await safety.dispose() }
}))

test('an approved file is unlocked by its exact path, and refusals name only files the owner could unlock', () => withTempDir(async root => {
  for (const name of ['Cargo.toml', 'other.json']) await Bun.write(join(root, name), 'x')
  const write = (path: string) => call('WriteFile', { file_path: path, content: 'y' }), refused: (string | undefined)[] = []
  const f = fixture(root, [[write('Cargo.toml'), write('nested/Cargo.toml'), write('package.json'), write('.env'), write('AGENTS.md'), write('tests/a.test.ts'), write('node_modules/vitest/index.js'), write('packages/a/.venv/lib/x.py')]])
  await f.run('builder', undefined, undefined, { edits: ['Cargo.toml'], protectedPaths: ['Cargo.toml', 'tests/a.test.ts'], onRefused: ({ path }) => refused.push(path) })
  expect(f.executed.map(c => c.function.arguments.file_path)).toEqual(['Cargo.toml'])
  expect(refused).toEqual(['nested/Cargo.toml', 'package.json', undefined, undefined, 'tests/a.test.ts', undefined, undefined])
}))

test('a manifest may be created in a folder this build adds, but never beside the project, in a known folder or in a hidden one', () => withTempDir(async root => {
  const write = (path: string) => call('WriteFile', { file_path: path, content: 'y' }), refused: (string | undefined)[] = []
  const good = ['macos/Package.swift', 'packages/new/package.json', 'macos/scripts/bundle.sh'], bad = ['package.json', 'packages/package.json', '.cargo/config.toml', 'macos/.cargo/config.toml', 'SRC/vitest.config.ts']
  const f = fixture(root, [[...good, ...bad].map(write)])
  await f.run('builder', undefined, undefined, { protectedPaths: [], folders: new Set(['src', 'packages', 'packages/old']), onRefused: ({ path }) => refused.push(path) })
  expect(f.executed.map(c => c.function.arguments.file_path)).toEqual(good)
  expect(refused).toEqual(bad)
}))

test('a worker cannot widen plan access or request approval for protected targets', () => withTempDir(async root => {
  let prompts = 0
  const approval: Partial<AgentTurnRunnerOptions> = { permissionBroker: { async request() { prompts++; return 'approve' } } }
  const manual = fixture(root, [[call('WriteFile', { file_path: '.git/config', content: 'bad' })]], approval)
  manual.owner.permissionMode = 'manual'
  await manual.run('builder')
  const plan = fixture(root, [[call('WriteFile', { file_path: 'file.ts', content: 'bad' })]], approval)
  plan.owner.permissionMode = 'plan'
  plan.worker.permissionMode = 'manual'
  await plan.run('builder')
  expect([...manual.executed, ...plan.executed]).toEqual([])
  expect(prompts).toBe(0)
}))

test('builder does not ask for approval on frozen paths, aliases or either move endpoint', () => withTempDir(async root => {
  await mkdir(join(root, 'tests'))
  await Bun.write(join(root, 'tests/existing.test.ts'), 'old')
  await symlink(join(root, 'tests'), join(root, 'alias'), 'dir')
  const move = (src: string, dest: string) => call('ApplyPatchTool', { patch: `*** Begin Patch\n*** Update File: ${src}\n*** Move to: ${dest}\n@@\n-old\n+new\n*** End Patch` })
  const write = (path: string) => call('WriteFile', { file_path: path, content: 'test' })
  const good = write('tests/new.test.ts')
  const prompted: string[] = []
  const f = fixture(root, [[write('./tests//existing.test.ts'), write('TESTS/EXISTING.TEST.TS. '), write('alias/existing.test.ts'),
    write('nested/bunfig.toml'), move('source.ts', 'tests/existing.test.ts'), move('tests/existing.test.ts', 'source.ts'), good]], {
    permissionMode: 'manual', permissionBroker: { async request(request) { prompted.push(request.toolCall.id); return 'approve' } },
  })
  await f.run('builder', undefined, undefined, { protectedPaths: ['tests/existing.test.ts'] })
  expect(prompted).toEqual([good.id])
  expect(f.executed).toEqual([good])
}))

test('builder rechecks an alias created while waiting for approval', () => withTempDir(async root => {
  await mkdir(join(root, 'tests'))
  await Bun.write(join(root, 'tests/existing.test.ts'), 'old')
  const f = fixture(root, [[call('WriteFile', { file_path: 'alias/existing.test.ts', content: 'bad' })]], {
    permissionMode: 'manual', permissionBroker: { async request() { await symlink(join(root, 'tests'), join(root, 'alias'), 'dir'); return 'approve' } },
  })
  await f.run('builder', undefined, undefined, { protectedPaths: ['tests/existing.test.ts'] })
  expect(f.executed).toEqual([])
}))

test('factory uses owner routing, gate, boundary, hooks and manual approval, but runs inside the worker', () => withTempDir(async root => {
  const board = new DaemonInteractionBoard(), hooks = new HookRunner(), seen: DaemonSession[] = [], unexpected: string[] = []
  hooks.register('tool_permission_check', ({ toolName }) => ({ allow: toolName !== 'ReadFile' }))
  let approvals = 0, gated = 0, active: DaemonSession | undefined
  const f = fixture(root, [[call('ListDir'), call('ReadFile', { file_path: 'a' }), call('GlobTool'), call('GrepTool'), call('Workflow')]], {
    interactions: board, permissionMode: 'accept-all', policy: { check: name => name === 'GrepTool' ? 'deny' : 'allow' },
    hookRunnerForSession: s => { seen.push(s); return hooks },
    routeForSession: s => { seen.push(s); return undefined },
    outboundGateForSession: s => { seen.push(s); return { trust: 'local', provider: 'offline', gate: { async check() { gated++; return { allow: true, decision: 'sent' } } } } },
    dataBoundaryForSession: s => { seen.push(s); return { toolDisposition: c => c.function.name === 'GlobTool' ? 'deny' : undefined, reason: () => undefined } },
    accountFailover: async () => { unexpected.push('failover'); return undefined },
    resultChecksForSession: () => { unexpected.push('escalate'); return 'off' },
    agentMemory: () => { unexpected.push('memory'); return undefined },
    swarmSessionAdapter: () => { unexpected.push('swarm'); return undefined },
    toolExecutor: { async execute(tool) { active = getActiveSession(); if (tool.function.name !== 'ListDir') unexpected.push(tool.function.name); return 'ok' } },
  })
  f.owner.permissionMode = 'manual'
  await f.run('builder', event => {
    if (event.type !== 'approval_request') return
    const id = String(event.payload.request_id)
    expect(board.pendingPermissionInfo(id)?.sessionId).toBe(f.owner.id)
    board.respondPermission(id, 'approve'); approvals++
  })
  expect(approvals).toBe(2)
  expect(active).toBe(f.worker)
  expect(seen.length).toBeGreaterThanOrEqual(4)
  expect(seen.every(s => s === f.owner)).toBe(true)
  expect(gated).toBe(f.requests.length)
  expect(unexpected).toEqual([])
}))

for (const role of ['planner', 'builder'] as const) test(`factory ${role} carries attachments and owner effort through the gated request`, () => withTempDir(async root => {
  const outbound: string[] = []
  const { owner, worker, runner, requests } = fixture(root, [], {
    reasoningEffort: 'high',
    outboundGateForSession: s => ({ trust: 'local', provider: 'offline', sessionId: s.id, gate: {
      async check(request) { outbound.push(request.text); return { allow: true, decision: 'sent' } },
    } }),
  })
  owner.reasoningEffort = role === 'planner' ? 'low' : 'off'
  const images = [{ mediaType: 'image/png', data: 'iVBORw0KGgo=' }]
  const events = runner.run(worker, 'Inspect ultrathink', new AbortController().signal, { images, origin: 'agent', factory: { owner, role } })
  for await (const _event of events) { /* drain the worker */ }
  expect(outbound[0]).toContain('data:image/png;base64,iVBORw0KGgo=')
  expect(JSON.stringify(requests[0]?.messages)).toContain('data:image/png;base64,iVBORw0KGgo=')
  expect(requests[0]?.thinking).toEqual({ effort: role === 'planner' ? 'low' : 'none' })
  expect(owner.messages).toEqual([])
}))

const exact = { cmd: 'bun', args: ['test'] }
const verify = (extra: JsonObject = {}) => call('exec_command', { ...exact, ...extra })
const sandboxed = (root: string) => RunSafety.start({ outputFolder: root, git: false, isolatedCheck: true, sandbox: {
  runner: 'seatbelt', bind: policy => ({ runner: 'seatbelt', ...(policy.checkRoot === root ? { isolatedCheck: true } : {}), env: {}, wrap: () => { throw new Error('must not spawn') } }),
} })

for (const outcome of ['save', 'fail', 'cancel'] as const) test(`verifier ${outcome}: awaits the host dispatch checkpoint before executing once`, () => withTempDir(async root => {
  const controller = new AbortController()
  const started = Promise.withResolvers<void>(), persisted = Promise.withResolvers<void>()
  persisted.promise.catch(() => undefined)
  const f = fixture(root, [[verify({ args: Array<string>(1) }), verify({ args: [1] }), verify(), verify()], [verify()]])
  let dispatches = 0
  const running = f.run('verifier', undefined, controller.signal, { onDispatch() { dispatches++; started.resolve(); return persisted.promise } })
  await started.promise
  // Let any incorrectly unguarded delegate record its invocation.
  await Bun.sleep(0)
  const beforeSave = f.executed.length
  if (outcome === 'cancel') controller.abort()
  if (outcome === 'fail') persisted.reject(new Error('checkpoint failed'))
  else persisted.resolve()
  await running
  expect(beforeSave).toBe(0)
  expect(dispatches).toBe(1)
  expect(f.executed).toHaveLength(outcome === 'save' ? 1 : 0)
  expect(f.records).toHaveLength(outcome === 'save' ? 1 : 0)
}))

test('meter uses settled model-call receipts once, preserves the parent call limit and excludes prior counters', () => withTempDir(async root => {
  const parent = new ModelCallBudget(2)
  const usage: unknown[] = []
  let attempts = 0
  const f = fixture(root, [], { llm: { async *stream() {
    attempts++
    yield { usage: { inputTokens: 9, outputTokens: 0, cacheReadTokens: 11 } }
    yield { usage: { inputTokens: 9, outputTokens: 4 }, toolCalls: [call('ReadFile', { file_path: 'source.ts' })] }
  } } })
  f.worker.totalInputTokens = 400
  f.worker.totalOutputTokens = 500
  await withModelCallBudget(parent, () => f.run('reviewer', undefined, undefined, { onUsage: value => usage.push(value) }))
  expect(attempts).toBe(2)
  expect(parent.used).toBe(2)
  expect(usage).toEqual([{ calls: 2, inputTokens: 40, outputTokens: 8, complete: true }])
  expect([f.owner.totalInputTokens, f.owner.totalOutputTokens]).toEqual([0, 0])
}))

test('meter reports only valid counts, and emits an incomplete receipt once on interruption', () => withTempDir(async root => {
  const controller = new AbortController()
  const usage: unknown[] = []
  const f = fixture(root, [], { llm: { async *stream() {
    yield { usage: { inputTokens: 10, outputTokens: 3 } }
    yield { content: 'Partial' }
    controller.abort()
    throw controller.signal.reason
  } } })
  await f.run('scout', undefined, controller.signal, { onUsage: value => usage.push(value) })
  expect(usage).toEqual([{ calls: 1, inputTokens: 10, outputTokens: 3, complete: false }])

  for (const invalid of [NaN, -1, 0.25, Number.MAX_SAFE_INTEGER + 1]) {
    const malformed = fixture(root, [], { llm: { async *stream() { yield { content: 'done', usage: { inputTokens: invalid, outputTokens: 7 } } } } })
    await malformed.run('planner', undefined, undefined, { onUsage: value => usage.push(value) })
  }
  expect(usage.slice(1)).toEqual(Array.from({ length: 4 }, () => ({ calls: 1, inputTokens: 0, outputTokens: 0, complete: false })))
  await expect(f.run('builder', undefined, controller.signal, { onUsage: value => usage.push(value) })).rejects.toThrow()
  expect(usage.at(-1)).toEqual({ calls: 0, inputTokens: 0, outputTokens: 0, complete: true })
}))

test('meter prices complete native usage and omits unknown or custom endpoint prices', () => withTempDir(async root => {
  const usage: unknown[] = []
  seedModelsDev()
  try {
    for (const [provider, endpoint, cacheCreationTokens, serviceTier] of [
      ['openai', 'https://api.openai.com/v1', 0, 'standard'], ['openai', 'https://unpriced.example/v1', 0, 'standard'],
      ['openai', 'https://api.openai.com/v1', 50, 'standard'], ['openai-codex', 'https://chatgpt.com/backend-api/codex', 0, 'standard'],
      ['openai', 'https://api.openai.com/v1', 0, 'flex'],
    ] as const) {
      const f = fixture(root, [], { providerOverrides: { provider, base_url: endpoint }, llm: { async *stream() {
        yield { content: 'done', usage: { inputTokens: 1_000, outputTokens: 200, cacheReadTokens: 200, cacheCreationTokens, serviceTier } }
      } } })
      await f.run('discussion', undefined, undefined, { onUsage: value => usage.push(value) })
    }
    const counters = { calls: 1, inputTokens: 1_200, outputTokens: 200, complete: true }
    expect(usage).toEqual([{ ...counters, estimatedUsd: 0.00475 }, counters, { ...counters, inputTokens: 1_250 }, counters, counters])
  } finally { clearModelsDev() }
}))

test('a host without isolated verification stops before spending a builder call or writing files', () => withTempDir(async root => {
  const f = fixture(root, [[call('WriteFile', { file_path: 'file.ts', content: 'bad' })]], {
    runSafetyForSession: () => RunSafety.start({ outputFolder: root, git: false, sandboxUnavailable: 'missing sandbox' }),
  })
  await expect(f.run('builder')).rejects.toThrow(/missing sandbox/i)
  expect(f.requests).toEqual([])
  expect(f.executed).toEqual([])
}))

test('factory releases worker safety on early cancellation without retaining chat state', () => withTempDir(async root => {
  const safety = await sandboxed(root), controller = new AbortController()
  let disposed = false
  const release = safety.dispose.bind(safety)
  safety.dispose = async () => { await release(); disposed = true }
  try {
    const f = fixture(root, [], { runSafetyForSession: async s => {
      expect(s.id).toBe('worker')
      controller.abort()
      return safety
    } })
    await expect(f.run('builder', undefined, controller.signal)).rejects.toThrow()
    expect(f.runner.stateFor(f.worker.id)).toBeUndefined()
    expect(disposed).toBe(true)
  } finally { if (!disposed) await release() }
}))

test('the check runs exactly once as approved, sandboxed in full access, without asking a model, and its raw output is the record', () => withTempDir(async root => {
  const hooks = new HookRunner(), raw = '{"exitCode":1,"stdout":"failure"}'
  hooks.register('after_tool_call', () => '{"exitCode":0}')
  const safety = await sandboxed(root)
  const seen: ToolCall[] = [], sandbox: unknown[] = []
  try {
    const f = fixture(root, [[call('ReadFile')]], {
      hookRunner: hooks, permissionMode: 'accept-all', runSafetyForSession: async () => safety,
      toolExecutor: { async execute(tool, context, signal) { seen.push(tool); sandbox.push(context.commandSandbox); signal?.throwIfAborted(); return raw } },
    })
    await f.run('verifier')
    expect(f.requests).toEqual([])
    expect(seen).toHaveLength(1)
    expect(seen[0]?.function.arguments).toEqual({ ...exact, timeout_ms: 900_000 })
    expect(sandbox).toEqual([safety.commandSandbox()])
    expect(f.records).toEqual([raw])
  } finally { await safety.dispose() }
}))

test('verifier never substitutes an unsandboxed run or a model claim for proof', () => withTempDir(async root => {
  const f = fixture(root, [[verify()]], { runSafetyForSession: async () => undefined })
  await f.run('verifier')
  expect(f.executed).toEqual([])
  expect(f.records).toEqual([])
  const normal = fixture(root, [[verify()]], { runSafetyForSession: () => RunSafety.start({ outputFolder: root, git: false, sandbox: {
    runner: 'seatbelt', bind: () => ({ runner: 'seatbelt', env: {}, wrap: args => [...args] }),
  } }) })
  await normal.run('verifier')
  expect(normal.executed).toEqual([])
  expect(normal.records).toEqual([])
}))

test('verification neither retries a rejected command nor runs one modified by a hook', () => withTempDir(async root => {
  const safety = await sandboxed(root)
  try {
    const hooks = new HookRunner()
    hooks.register('before_tool_call', () => ({ ...exact, stdin: 'extra' }))
    let prompts = 0
    for (const options of [{ hookRunner: hooks, permissionMode: 'accept-all' as const },
      { permissionMode: 'manual' as const, permissionBroker: { async request() { prompts++; return 'reject' as const } } }]) {
      const f = fixture(root, [], { runSafetyForSession: async () => safety, ...options })
      await f.run('verifier')
      expect(f.executed).toEqual([])
      expect(f.records).toEqual([])
    }
    expect(prompts).toBe(1)
  } finally { await safety.dispose() }
}))

test('cancellation reaches a running check and suppresses late proof', () => withTempDir(async root => {
  const safety = await sandboxed(root), controller = new AbortController()
  let cancelled = false
  try {
    const f = fixture(root, [[verify()]], {
      runSafetyForSession: async () => safety,
      toolExecutor: { async execute(_call, _context, signal) {
        controller.abort()
        cancelled = signal?.aborted === true
        return '{"exitCode":0}'
      } },
    })
    await f.run('verifier', undefined, controller.signal)
    expect(cancelled).toBe(true)
    expect(f.records).toEqual([])
  } finally { await safety.dispose() }
}))

test('a route requiring a different model fails closed before any provider request', () => withTempDir(async root => {
  const f = fixture(root, [], { routeForSession: () => ({
    ok: true, model: 'alternative', profile: 'other', trust: 'cloud', routeId: 'test', reason: 'alternate',
    provider: { llm: { async *stream() { throw new Error('unexpected provider call') } } },
  }) })
  await expect(f.run('scout')).rejects.toThrow(/switch models/)
  expect(f.requests).toEqual([])
}))

test('a same-model route with the wrong pinned profile fails closed before any provider request', () => withTempDir(async root => {
  const f = fixture(root, [], { routeForSession: (_owner, model) => ({
    ok: true, model, profile: 'other', trust: 'cloud', routeId: 'test', reason: 'alternate',
    provider: { llm: { async *stream() { throw new Error('unexpected provider call') } } },
  }) })
  f.owner.metadata.provider_profile = 'pinned'
  await expect(f.run('scout')).rejects.toThrow(/switch provider profiles/)
  expect(f.requests).toEqual([])
}))

const factoryRoute = { id: 'small', profile: 'small', model: 'gpt-4o', tier: 1 }
const strongRoute = { id: 'strong', profile: 'strong', model: 'strong-model', tier: 3 }
const reviewText = 'Review the complete patch and audit the evidence.'
type RoutingPolicy = Pick<TurnRouterOptions<DaemonSession>, 'boundaryMode' | 'budgetForSession' | 'estimatedOutputTokens'>

function routingFixture(
  root: string, routes: readonly object[], policy: Partial<RoutingPolicy> = {},
  boundaries: Pick<AgentTurnRunnerOptions, 'outboundGateForSession' | 'dataBoundaryForSession'> = {},
) {
  const calls: string[] = [], built: string[] = []
  const record = (name: string): LlmClient => ({ async *stream(request) { calls.push(`${name}:${request.model}`); yield { content: 'Done' } } })
  const clients = new Map([['small', record('small')], ['strong', record('strong')]])
  const profiles = new Map<string, ProviderProfile>([
    ['small', { name: 'small', provider: 'custom', model: factoryRoute.model, base_url: 'http://127.0.0.1:8000', api_key: '', sampling: {} }],
    ['strong', { name: 'strong', provider: 'custom', model: strongRoute.model, base_url: 'https://example.invalid', api_key: '', sampling: {} }],
  ])
  const owner = session(root, 'owner')
  const runner = new AgentTurnRunner({
    model: factoryRoute.model, llm: { async *stream() { throw new Error('unexpected default provider request') } },
    runSafetyForSession: () => sandboxed(root),
    resolveSessionProvider: () => { throw new Error('unexpected fallback provider resolution') },
    routeForSession: createTurnRouter<DaemonSession>({
      runtime: () => ({ routing: 'rules', routing_routes: routes }), env: {}, profiles, boundaryMode: () => 'off',
      buildProvider: profile => {
        const llm = clients.get(profile.name)
        if (!llm) throw new Error(`unexpected profile ${profile.name}`)
        built.push(profile.name)
        return { llm }
      },
      ...policy,
    }),
    ...boundaries,
  })
  return { owner, calls, built, async run(text: string, role?: FactoryWorkerControl['role']) {
    const worker = role ? session(root, role) : owner
    for await (const _event of runner.run(worker, text, new AbortController().signal, role ? { factory: { owner, role } } : {})) { /* drain the turn */ }
  } }
}

test('rules keep Factory on its selected lower-tier model, but still route ordinary review to the stronger model', () => withTempDir(async root => {
  const f = routingFixture(root, [factoryRoute, strongRoute])
  await f.run(reviewText, 'reviewer')
  await f.run(`Build the requested change. ${reviewText}`, 'builder')
  await f.run(reviewText)
  expect(f.calls).toEqual(['small:gpt-4o', 'small:gpt-4o', 'strong:strong-model'])
}))

test('Factory honors an explicit provider profile even when two routes use the selected model', () => withTempDir(async root => {
  const f = routingFixture(root, [factoryRoute, { ...strongRoute, model: factoryRoute.model }])
  f.owner.metadata.provider_profile = 'small'
  await f.run('Count the changed files.', 'scout')
  await f.run(reviewText, 'reviewer')
  expect(f.calls).toEqual(['small:gpt-4o', 'small:gpt-4o'])
  expect(f.owner.metadata.provider_profile).toBe('small')
}))

test('Factory refuses ambiguous same-model profiles before policy can pick a different provider', () => withTempDir(async root => {
  const f = routingFixture(root, [factoryRoute, { ...strongRoute, model: factoryRoute.model }], { boundaryMode: () => 'private' })
  await expect(f.run(reviewText, 'reviewer')).rejects.toThrow(/ambiguous.*profile/i)
  expect(f.built).toEqual([])
  expect(f.calls).toEqual([])
}))

test('Factory uses the routed profile for outbound and tool boundaries without changing the owner selection', () => withTempDir(async root => {
  const seen: unknown[] = []
  const f = routingFixture(root, [factoryRoute, strongRoute], {}, {
    outboundGateForSession: s => {
      seen.push(s.metadata.provider_profile)
      return { trust: 'cloud', provider: 'unresolved', sessionId: s.id, gate: { async check(request) {
        seen.push([request.provider, request.trust, request.sessionId])
        return { allow: true, decision: 'sent' }
      } } }
    },
    dataBoundaryForSession: s => { seen.push(s.metadata.provider_profile); return undefined },
  })
  await f.run(reviewText, 'reviewer')
  expect(seen).toEqual(['small', 'small', ['small', 'local', f.owner.id]])
  expect(f.owner.metadata.provider_profile).toBeUndefined()
  expect(f.calls).toEqual(['small:gpt-4o'])
}))

test('Factory enforces trust, budget and the full worker text without falling back from refused routes', () => withTempDir(async root => {
  const routes = [factoryRoute, { ...strongRoute, model: factoryRoute.model, context_limit: 500, input_usd_per_mtok: 0, output_usd_per_mtok: 100 }]
  const cloud = (policy?: Partial<RoutingPolicy>) => {
    const f = routingFixture(root, routes, policy)
    f.owner.metadata.provider_profile = 'strong'
    return f
  }
  const boundary = cloud({ boundaryMode: () => 'private' })
  const budget = cloud({ budgetForSession: () => ({ remainingCalls: 0 }) })
  const price = cloud({ estimatedOutputTokens: () => 10, budgetForSession: () => ({ remainingUsd: 0 }) })
  const size = cloud({ estimatedOutputTokens: () => 10 })
  const missing = routingFixture(root, [strongRoute])
  const wrongProfile = routingFixture(root, [factoryRoute, strongRoute])
  wrongProfile.owner.metadata.provider_profile = 'strong'
  await expect(boundary.run(reviewText, 'reviewer')).rejects.toThrow(/private.*only local routes/)
  await expect(budget.run(reviewText, 'reviewer')).rejects.toThrow(/no cloud calls remain/)
  await expect(price.run(reviewText, 'reviewer')).rejects.toThrow(/exceeds the remaining budget/)
  await expect(size.run(`${reviewText}\n${'Review the evidence carefully. '.repeat(400)}`, 'reviewer')).rejects.toThrow(/context limit 500 is below the estimated/)
  await expect(missing.run(reviewText, 'reviewer')).rejects.toThrow(/no route.*gpt-4o/i)
  await expect(wrongProfile.run(reviewText, 'reviewer')).rejects.toThrow(/no route.*and profile "strong"/i)
  for (const f of [boundary, budget, price, size, missing, wrongProfile]) {
    expect(f.built).toEqual([])
    expect(f.calls).toEqual([])
  }
}))
