// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'

import { DaemonEvaluationSessionPort, NativeEvaluationAgent, parseWarmupCliOptions } from '../playground/index.js'
import { InMemoryDaemonRuntime, type DaemonEvent, type DaemonSession, type TurnRunner } from '../src/daemon/runtime.js'
import { withTempDir } from './support/tempWorkspace.js'

const PLAYGROUND_CLI = resolve(import.meta.dir, '../playground/cli.ts')
const TRANSPORT_FIXTURE = resolve(import.meta.dir, 'playgroundTransportFixture.ts')
const PROJECT_ROOT = resolve(import.meta.dir, '../..')

async function runSpawn(cmd: readonly string[], env: Readonly<Record<string, string>> = {}) {
  const child = Bun.spawn([...cmd], { cwd: PROJECT_ROOT, env: { ...process.env, ...env }, stderr: 'pipe', stdout: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
  return { exitCode, stderr, stdout }
}

test('warm-up CLI argument parsing keeps the legacy short flags and requires explicit transport execution', () => {
  expect(parseWarmupCliOptions(['-v', '-k', 'memory', '--transport', './transport.ts', '--run-root', './runs']))
    .toMatchObject({ help: false, keyword: 'memory', transportModule: './transport.ts', verbose: true })
  expect(() => parseWarmupCliOptions(['--keyword'])).toThrow('--keyword requires a non-empty value')
  expect(() => parseWarmupCliOptions(['--unknown'])).toThrow('unknown argument')
})

test('root warm-up script exposes the native CLI without loading a provider', async () => {
  const { exitCode, stderr, stdout } = await runSpawn([process.execPath, 'run', 'playground:warmup', '--', '--help'])
  expect(exitCode, stderr).toBe(0)
  expect(stdout).toContain('Usage: bun playground/cli.ts')
  expect(stdout).toContain('--transport <module>')
})

test('daemon evaluation transport runs the native runtime with isolated fresh sessions and normalized events', () => withTempDir(async root => {
  const sessionKeys: string[] = []
  const runner: TurnRunner = {
    async *run(session: DaemonSession, text: string): AsyncGenerator<DaemonEvent> {
      sessionKeys.push(session.sessionKey)
      yield { type: 'tool_call', payload: { name: 'ReadFile' } }
      yield { type: 'text_part', payload: { text: `native: ${text}` } }
      yield { type: 'status_update', payload: { context_tokens: 27 } }
    },
  }
  const runtime = new InMemoryDaemonRuntime(runner, { currentProjectDirectory: root, model: 'native-fixture-model', sessionDirectory: join(root, 'sessions'), workspaceRoot: root })
  const agent = new NativeEvaluationAgent({
    start: { homeDirectory: join(root, 'home'), permissionMode: 'accept-all', workspaceDirectory: join(root, 'workspace') },
    transport: new DaemonEvaluationSessionPort(runtime, { sessionKeyPrefix: 'warmup-test' }),
  })
  try {
    await agent.start()
    const first = await agent.turn('first native evaluation prompt', { retries: 0 })
    await agent.freshSession()
    const second = await agent.turn('second native evaluation prompt', { retries: 0 })
    expect(agent.model).toBe('native-fixture-model')
    expect(first).toMatchObject({ contextTokens: 27, text: 'native: first native evaluation prompt', tools: ['ReadFile'] })
    expect(second.text).toBe('native: second native evaluation prompt')
    expect(sessionKeys).toHaveLength(2)
    expect(new Set(sessionKeys).size).toBe(2)
  } finally {
    await agent.close()
    expect(runtime.listSessions()).toHaveLength(0)
  }
}, 'xerxes-playground-daemon-'))

test('standalone warm-up CLI runs the complete fixture battery, copies only an explicit profile, and cleans its private run', () => withTempDir(async root => {
  const profileDirectory = join(root, 'profile'), runRoot = join(root, 'runs'), tracePath = join(root, 'trace.json'), untouchedHome = join(root, 'host-home-must-not-change')
  await mkdir(profileDirectory, { recursive: true })
  await writeFile(join(profileDirectory, 'profiles.json'), '{"active":"fixture"}\n', 'utf8')
  const res = await runSpawn(
    [process.execPath, PLAYGROUND_CLI, '--transport', TRANSPORT_FIXTURE, '--profile-dir', profileDirectory, '--run-root', runRoot, '--verbose'],
    { XERXES_HOME: untouchedHome, XERXES_PLAYGROUND_FIXTURE_TRACE: tracePath },
  )
  expect(res.exitCode, res.stderr).toBe(0)
  expect(res.stderr).toBe('')
  expect(res.stdout).toContain('Xerxes eval playground — model: warmup-fixture-model')
  expect(res.stdout).toContain('· [reasoning]')
  expect(res.stdout).toContain('SCORE: 8/8 passed')
  const trace = JSON.parse(await readFile(tracePath, 'utf8')) as { ambientHome: string; profile: string; prompts: string[]; resets: number; runDirectory: string; starts: number }
  expect(trace).toMatchObject({ ambientHome: untouchedHome, profile: '{"active":"fixture"}\n', starts: 1, resets: 9 })
  expect(trace.prompts).toHaveLength(10)
  expect(await Bun.file(trace.runDirectory).exists()).toBeFalse()
}, 'xerxes-playground-cli-'), 30_000)
