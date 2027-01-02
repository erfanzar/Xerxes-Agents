// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { join } from 'node:path'

import { ProfileStore } from '../src/bridge/profiles.js'
import { withInMemoryDaemon, type InMemoryDaemonContext } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const withBreakdownDaemon = (run: (ctx: InMemoryDaemonContext) => Promise<void>) =>
  withTempDir(profilesRoot => withInMemoryDaemon(run, {
    prefix: 'xerxes-ctx-breakdown-',
    runtimeOptions: { model: 'gpt-4', runtimeSettings: { base_url: 'https://api.openai.test', provider: 'openai' } },
    serverOptions: { autoTitle: false, profileStore: new ProfileStore(join(profilesRoot, 'profiles.json')) },
  }), 'xerxes-ctx-profiles-')

test('context_breakdown reports the estimated token split for the session', () => withBreakdownDaemon(async ({ client, runtime, dir }) => {
  await client.init('ctx', { project_dir: dir })
  const session = runtime.sessionStatus('ctx')
  if (!session) throw new Error('session must exist')
  session.messages.push(
    { role: 'user', content: 'seed the transcript with some words to count' },
    { role: 'assistant', content: 'an answer with a few tokens in it' },
  )
  const result = await client.call('context_breakdown', { session_key: 'ctx' })
  expect(result.ok).toBe(true)
  const system = Number(result.system_prompt_tokens), tools = Number(result.tools_tokens)
  const messages = Number(result.messages_tokens), total = Number(result.total_tokens)
  expect(messages).toBeGreaterThan(0)
  expect(total).toBeGreaterThanOrEqual(messages)
  expect(system).toBeGreaterThanOrEqual(0)
  expect(tools).toBeGreaterThanOrEqual(0)
  expect(total).toBeGreaterThanOrEqual(system + tools)
  expect(Number(result.context_limit)).toBeGreaterThanOrEqual(0)
  expect(result.model).toBe('gpt-4')
}))

test('context_breakdown measures a running turn from its live messages', () => withBreakdownDaemon(async ({ client, runtime, dir }) => {
  await client.init('ctx', { project_dir: dir })
  const session = runtime.sessionStatus('ctx')
  if (!session) throw new Error('session must exist')
  const asked = { role: 'user', content: 'seed the transcript with some words to count' }
  session.messages.push(asked)
  const idle = await client.call('context_breakdown', { session_key: 'ctx' })
  expect(idle).toMatchObject({ assembled: false, external: false, memory_tokens: 0, tool_result_tokens: 0, summary_count: 0 })
  expect(idle).not.toHaveProperty('run_tokens')

  session.requestScaffold = { systemPrompt: 'Follow the project rules.\n\nThe user prefers short answers.', systemSegments: [{ name: 'bootstrap', text: 'Follow the project rules.' }, { name: 'memory', text: 'The user prefers short answers.' }] }
  const live = [asked, { role: 'assistant', content: 'Reading the file now.' }, { role: 'tool', tool_call_id: 'c1', name: 'ReadFile', content: 'line of file text '.repeat(40) }]
  session.activeTurnId = 'turn-1'
  try {
    session.liveContext = { messages: live, startCount: 1, lastStart: asked }
    const running = await client.call('context_breakdown', { session_key: 'ctx' })
    const messages = Number(running.messages_tokens), run = Number(running.run_tokens), results = Number(running.tool_result_tokens)
    expect(running.assembled).toBe(true)
    expect(messages).toBeGreaterThan(Number(idle.messages_tokens))
    expect(run).toBeGreaterThan(results); expect(results).toBeGreaterThan(0); expect(messages).toBeGreaterThan(run)
    expect(Number(running.memory_tokens)).toBeGreaterThan(0)
    expect(Number(running.memory_tokens)).toBeLessThan(Number(running.system_prompt_tokens))

    // A mid-turn summary replaces the messages the turn started with, so its share is unknown, not guessed.
    session.liveContext = { messages: [{ role: 'user', content: 'summary' }, ...live.slice(1)], startCount: 1, lastStart: asked }
    expect(await client.call('context_breakdown', { session_key: 'ctx' })).not.toHaveProperty('run_tokens')
  } finally { session.activeTurnId = ''; delete session.liveContext }
}))

test('context_breakdown fails cleanly without a session', () => withBreakdownDaemon(async ({ client }) => {
  const result = await client.call('context_breakdown', { session_key: 'missing' })
  expect(result.ok).toBe(false)
  expect(String(result.error)).toContain('no active session')
}))
