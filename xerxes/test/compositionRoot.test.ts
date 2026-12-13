// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile } from 'node:fs/promises'
import { join } from 'node:path'

const readSource = (relative: string) => readFile(join(import.meta.dir, '..', 'src', relative), 'utf8')

const RUNTIME_HOOKS = [
  { name: 'onSessionEvict', wired: true, why: "reclaims a session's delegated children and memory" },
  { name: 'runningSubagents', wired: true, why: 'Esc stops only the turn; the notice counts agents still running' },
  { name: 'onSessionModeChange', wired: true, why: 'a model-driven mode change must reach attached clients' },
  { name: 'subagentRetry', wired: true, why: 'retry of a dead subagent under its stable identity' },
] as const

function runtimeOptionsBlock(cli: string): string {
  const marker = 'new InMemoryDaemonRuntime(', start = cli.indexOf(marker)
  expect(start, 'cli.ts must construct InMemoryDaemonRuntime').toBeGreaterThan(-1)
  for (let i = start + marker.length - 1, depth = 0; i < cli.length; i += 1) {
    if (cli[i] === '(') depth += 1
    else if (cli[i] === ')' && --depth === 0) return cli.slice(start, i + 1)
  }
  throw new Error('unbalanced InMemoryDaemonRuntime( call in cli.ts')
}

test('every declared runtime hook is either wired at the composition root or justified', async () => {
  const [runtime, cli] = await Promise.all([readSource('daemon/runtime.ts'), readSource('cli.ts')])
  const declared = [...runtime.matchAll(/readonly (on[A-Z]\w+|subagentRetry|runningSubagents)\?:/g)].map(m => m[1])
  expect(new Set(declared)).toEqual(new Set(RUNTIME_HOOKS.map(h => h.name)))
  const options = runtimeOptionsBlock(cli)
  for (const hook of RUNTIME_HOOKS) {
    expect({ hook: hook.name, subscribed: new RegExp(`\\b${hook.name}\\b`).test(options) }, `${hook.name} (${hook.why})`).toEqual({ hook: hook.name, subscribed: hook.wired })
  }
})

test('the daemon announces model-driven mode changes through the server', async () => {
  const [cli, server] = await Promise.all([readSource('cli.ts'), readSource('daemon/server.ts')])
  expect(cli).toContain('onSessionModeChange:'); expect(cli).toContain('notifySessionModeChanged')
  expect(server).toContain('notifySessionModeChanged(sessionId: string)'); expect(server).toMatch(/notifySessionModeChanged[\s\S]{0,600}emitStatus/)
})

test('deferred tool loading is reachable from production, even though it is off by default', async () => {
  const [cli, runner] = await Promise.all([readSource('cli.ts'), readSource('daemon/turnRunner.ts')])
  expect(cli).toContain('deferredToolLoading:')
  expect(runner).toContain('deferredSurfaceForAgent(this.options.toolRegistry, state.messages')
  expect(runner).toContain('registry.definitionsForTranscript(messages)')
})

test('subsystems with a factory are constructed outside their own tests', async () => {
  const production = (await Promise.all([readSource('cli.ts'), readSource('runtime/workspaceCommand.ts')])).join('\n')
  for (const { factory, why } of [
    { factory: 'bridgeDurableTaskLifecycle', why: 'durable record of subagent attempts across a crash' },
    { factory: 'createNativeSubagentHost', why: 'the delegated-turn host every subagent runs on' },
    { factory: 'createLocalWorkspaceProvider', why: 'backs the workspace CLI surface' },
    { factory: 'registerGoalTools', why: 'without it a goal can be driven but never created by the model' },
  ] as const) {
    expect({ factory, invoked: new RegExp(`\\b${factory}\\s*\\(`).test(production) }, `${factory} (${why})`).toEqual({ factory, invoked: true })
  }
})

test('the goal subsystem is reachable end to end, not just importable', async () => {
  const [cli, server, runner, assembly] = await Promise.all([readSource('cli.ts'), readSource('daemon/server.ts'), readSource('daemon/turnRunner.ts'), readSource('context/assembly.ts')])
  expect(cli).toMatch(/registerGoalTools\(/); expect(runner).toMatch(/goalPolicy:/); expect(assembly).toContain("name: 'goal_policy'")
  expect(server).toMatch(/nextGoalRound\(/); expect(server).toMatch(/submitTrackedTurn\(sessionKey, round\.prompt, emit, owner/)
  expect(server).toMatch(/claimGoalWake\(live\.metadata, live\.id, wake\.id/); expect(server).toMatch(/"session\.goal"/)
})

test('the goal tool host reads exactly the turn facts the turn runner writes', async () => {
  const [cli, runner] = await Promise.all([readSource('cli.ts'), readSource('daemon/turnRunner.ts')])
  for (const key of ['goal_turn_human', 'goal_turn_round'] as const) {
    expect({ key, written: runner.includes(key), read: cli.includes(key) }).toEqual({ key, written: true, read: true })
  }
})
