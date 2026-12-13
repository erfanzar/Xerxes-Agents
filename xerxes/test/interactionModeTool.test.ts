// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerInteractionModeTool, type InteractionModeToolHost } from '../src/runtime/interactionModeTool.js'
import type { JsonObject } from '../src/types/toolCalls.js'

const setup = (setMode?: InteractionModeToolHost['setMode']) => {
  const reg = new ToolRegistry(), requests: Array<Record<string, unknown>> = []
  registerInteractionModeTool(reg, {
    setMode: setMode ?? (req => { requests.push(req); return { mode: req.mode, planMode: req.mode === 'plan' } }),
  })
  return { reg, requests }
}

const run = (reg: ToolRegistry, name: string, args: JsonObject, ctx: { agentId?: string; metadata: Record<string, unknown>; sessionId?: string }, id = 'mode') =>
  reg.execute({ id, type: 'function', function: { name, arguments: args } }, ctx)

test('interaction mode tool delegates the canonical mode to its live-session host', async () => {
  const { reg, requests } = setup(), metadata: Record<string, unknown> = {}
  const res = JSON.parse(await run(reg, 'SetInteractionModeTool', { mode: 'plan', reason: 'design first' }, { agentId: 'default', metadata, sessionId: 'session-1' }, 'mode-1'))
  expect(requests).toEqual([{ context: { agentId: 'default', metadata, sessionId: 'session-1' }, mode: 'plan', reason: 'design first' }])
  expect(res).toEqual({
    mode: 'plan', plan_mode: true, reason: 'design first',
    message: 'Interaction mode is now plan. Reason: design first',
    guidance: expect.stringContaining('tool policy applies from the next turn'),
  })
  expect(metadata).toMatchObject({
    context_deltas: [expect.objectContaining({ layer: 'interaction-mode', value: 'plan' })],
    pending_interaction_mode: 'plan',
  })
  expect(reg.capabilities('SetInteractionModeTool')).toMatchObject({ defer: false, destructive: false, openWorld: false, readOnly: false })
})

test('interaction mode tool does not duplicate a context delta already recorded by its host', async () => {
  const { reg } = setup(req => ({ mode: req.mode, planMode: req.mode === 'plan', contextDeltaRecorded: true }))
  const metadata: Record<string, unknown> = { interaction_mode: 'code', context_deltas: [{ at: 1, layer: 'interaction-mode', value: 'plan' }] }
  await run(reg, 'SetInteractionModeTool', { mode: 'plan' }, { agentId: 'default', metadata, sessionId: 'session-1' }, 'mode-host-delta')
  expect(metadata.context_deltas).toEqual([{ at: 1, layer: 'interaction-mode', value: 'plan' }])
  expect(metadata.pending_interaction_mode).toBe('plan')
})

test('interaction mode tool rejects unknown modes before invoking the host', async () => {
  let called = false
  const { reg } = setup(() => { called = true; return { mode: 'code', planMode: false } })
  await expect(run(reg, 'SetInteractionModeTool', { mode: 'turbo' }, { metadata: {} }, 'mode-2')).rejects.toThrow('must be code, researcher, plan, or objective')
  expect(called).toBeFalse()
})

test('authorized main agent can schedule transitions from every guarded mode', async () => {
  for (const [cur, next] of [['plan', 'researcher'], ['researcher', 'objective'], ['objective', 'code']] as const) {
    const { reg, requests } = setup()
    const metadata: Record<string, unknown> = { interaction_mode: cur, session_kind: 'main' }
    const res = JSON.parse(await run(reg, 'SetInteractionModeTool', { mode: next, reason: 'next policy' }, { agentId: 'main-agent', metadata, sessionId: 'session-main' }, `mode-${cur}-to-${next}`))
    expect(requests).toEqual([{ context: { agentId: 'main-agent', metadata, sessionId: 'session-main' }, mode: next, reason: 'next policy' }])
    expect(res.mode).toBe(next)
    expect(res.guidance).toContain('tool policy applies from the next turn')
    expect(metadata.pending_interaction_mode).toBe(next)
  }
})

test('plan mode is entered and left through the same live session as the mode tool', async () => {
  const applied: Array<{ mode: string }> = []
  const { reg } = setup(req => { applied.push({ mode: req.mode }); return { mode: req.mode, planMode: req.mode === 'plan' } })
  const metadata: Record<string, unknown> = { interaction_mode: 'code', session_kind: 'main' }
  const ctx = { agentId: 'main-agent', metadata, sessionId: 'session-plan' }
  expect(JSON.parse(await run(reg, 'EnterPlanModeTool', {}, ctx, 'enter'))).toMatchObject({ mode: 'plan', plan_mode: true })
  expect(metadata).toMatchObject({ pending_interaction_mode: 'plan' })
  expect(JSON.parse(await run(reg, 'ExitPlanModeTool', {}, ctx, 'exit'))).toMatchObject({ mode: 'code', plan_mode: false })
  expect(metadata).toMatchObject({ pending_interaction_mode: 'code' })
  expect(applied).toEqual([{ mode: 'plan' }, { mode: 'code' }])
})

test('plan mode tools refuse subagents, exactly like the mode tool', async () => {
  let called = false
  const { reg } = setup(() => { called = true; return { mode: 'code', planMode: false } })
  await expect(run(reg, 'ExitPlanModeTool', {}, { metadata: { session_kind: 'subagent' } }, 'child-exit')).rejects.toThrow('only the main agent')
  expect(called).toBeFalse()
})

test('interaction mode tool rejects subagent scheduling even if exposed by a host', async () => {
  for (const metadata of [{ session_kind: 'subagent' }, { subagent_id: 'child-1' }] as Record<string, unknown>[]) {
    let called = false
    const { reg } = setup(() => { called = true; return { mode: 'plan', planMode: true } })
    await expect(run(reg, 'SetInteractionModeTool', { mode: 'plan' }, { agentId: 'child-1', metadata, sessionId: 'session-child' }, 'mode-subagent'))
      .rejects.toThrow('only the main agent may schedule interaction-mode transitions')
    expect(called).toBeFalse()
    expect(metadata).not.toHaveProperty('pending_interaction_mode')
  }
})
