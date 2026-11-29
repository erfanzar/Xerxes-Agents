// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { thinkingDefaults } from '../src/daemon/runtimeConnection.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'

type Defaults = { readonly thinking?: boolean; readonly reasoningEffort?: string }

/**
 * A runner whose start-time copy says thinking is on, and whose session
 * profile says whatever `profile.now` holds when each turn starts — the way a
 * default saved from the thinking picker lands on the profile mid-run.
 */
async function withRunner(model: string, run: (turn: (effort?: string) => Promise<CompletionRequest['thinking']>, profile: { now: Defaults }) => Promise<void>): Promise<void> {
  const root = await mkdtemp(join(tmpdir(), 'xr-live-thinking-'))
  try {
    const profile: { now: Defaults } = { now: { thinking: true, reasoningEffort: 'on' } }
    const seen: CompletionRequest[] = []
    const llm: LlmClient = {
      async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> {
        seen.push(request)
        yield { content: 'done' }
      },
    } as LlmClient
    const runner = new AgentTurnRunner({
      model,
      llm,
      thinking: true,
      reasoningEffort: 'on',
      resolveSessionProvider: () => ({ llm, thinkingDefaults: profile.now }),
    })
    const runtime = new InMemoryDaemonRuntime(runner, { model, currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    let count = 0
    const turn = async (effort?: string) => {
      count += 1
      const chat = await runtime.openSession(`task-${count}`)
      if (effort !== undefined) await runtime.setSessionReasoning(chat.sessionKey, effort)
      await runtime.submitTurn(chat.sessionKey, 'hello', () => {})
      return seen.at(-1)?.thinking
    }
    await run(turn, profile)
  } finally {
    await rm(root, { recursive: true, force: true })
  }
}

test('a new Bonsai task follows the profile default as it is now, and Off reaches the model', async () => {
  await withRunner('ternary-bonsai-2.5-27b', async (turn, profile) => {
    // The start-time copy and the profile agree: thinking on.
    const on = await turn()
    expect(on).toBeDefined()
    expect(on?.effort).not.toBe('off')
    // The picker saved Off to the profile; the runner's start-time copy still says on.
    profile.now = { thinking: false, reasoningEffort: 'off' }
    // Said explicitly: Bonsai's template thinks unless told not to.
    expect(await turn()).toEqual({ effort: 'off' })
    // A task that picked On keeps it over the profile's Off.
    const pickedOn = await turn('on')
    expect(pickedOn).toBeDefined()
    expect(pickedOn?.effort).not.toBe('off')
    // And the reverse: a task that picked Off stays off when the default is On
    // (an explicit Off travels as 'none', which the client reads as off too).
    profile.now = { thinking: true, reasoningEffort: 'on' }
    expect(await turn('off')).toEqual({ effort: 'none' })
  })
})

test('a model without a thinking switch still gets nothing when thinking is off', async () => {
  await withRunner('gpt-4o', async (turn, profile) => {
    profile.now = { thinking: false }
    expect(await turn()).toBeUndefined()
  })
})

test('daemon settings win over the profile\'s sampling for the thinking defaults', () => {
  const profile = { sampling: { thinking: true, reasoning_effort: 'on' } }
  expect(thinkingDefaults({}, profile)).toEqual({ thinking: true, reasoningEffort: 'on' })
  expect(thinkingDefaults({ thinking: false, reasoning_effort: 'off' }, profile)).toEqual({ thinking: false, reasoningEffort: 'off' })
  expect(thinkingDefaults({}, undefined)).toEqual({})
})
