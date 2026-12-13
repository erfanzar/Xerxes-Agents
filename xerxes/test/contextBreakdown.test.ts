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

test('context_breakdown fails cleanly without a session', () => withBreakdownDaemon(async ({ client }) => {
  const result = await client.call('context_breakdown', { session_key: 'missing' })
  expect(result.ok).toBe(false)
  expect(String(result.error)).toContain('no active session')
}))
