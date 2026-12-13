// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { ProviderProfile } from '../src/bridge/profiles.js'
import { createHybridPlacement } from '../src/daemon/hybridPlanTool.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { SpawnedAgentManager, type SpawnedAgentDescriptor } from '../src/operators/subagents.js'
import { registerClaudeWorkflowTools } from '../src/tools/claudeTools/index.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const STEPS = [
  { id: 'one', agent: 'coder', description: 'Read the customer file and count rows', depends: [] },
  { id: 'two', agent: 'reviewer', description: 'Review the counts for mistakes', depends: ['one'] },
]
const LOCAL_PROFILES: ReadonlyMap<string, ProviderProfile> = new Map([
  ['bonsai-local', { name: 'bonsai-local', provider: 'custom', base_url: 'http://127.0.0.1:11581/v1', api_key: '', model: 'bonsai-9b', sampling: {} }],
])

const withPlan = (
  runtime: Record<string, unknown>,
  profiles: ReadonlyMap<string, ProviderProfile>,
  fn: (plan: (args: JsonObject) => Promise<{ result?: Record<string, unknown>; error?: string }>, spawned: SpawnedAgentDescriptor[]) => Promise<void>,
) =>
  withTempDir(async cwd => {
    const spawned: SpawnedAgentDescriptor[] = [], reg = new ToolRegistry()
    const manager = new SpawnedAgentManager({ runner: async r => { spawned.push(r.agent); return { content: `done:${r.agent.id}` } } })
    registerClaudeWorkflowTools(reg, {
      planGenerator: { generate: async () => STEPS }, subagentManager: manager,
      hybridPlacement: createHybridPlacement({ runtime: () => runtime, env: {}, cwd: () => cwd, profiles }),
    })
    const plan = async (args: JsonObject) => {
      try {
        const raw = await reg.execute({ id: crypto.randomUUID(), type: 'function', function: { name: 'PlanTool', arguments: args } }, { metadata: {} })
        try { return { result: JSON.parse(raw) as Record<string, unknown> } } catch { return { error: raw } }
      } catch (e) { return { error: e instanceof Error ? e.message : String(e) } }
    }
    await fn(plan, spawned)
  }, 'xerxes-hybrid-plantool-')

test('with hybrid plans off PlanTool output and agents are unchanged', () =>
  withPlan({}, LOCAL_PROFILES, async (plan, spawned) => {
    const { result } = await plan({ objective: 'Count rows', execute: true })
    expect(result?.executed).toBe(true)
    expect(result?.hybrid).toBeUndefined()
    expect((result?.steps as Array<Record<string, unknown>>).every(s => s.placement === undefined)).toBe(true)
    expect(spawned).toHaveLength(2)
    expect(spawned.every(a => a.providerProfile === undefined)).toBe(true)
  }))

test('with hybrid plans on, a tool step is placed local and pinned to the local model', () =>
  withPlan({ hybrid_plans: 'on', data_boundary: 'hybrid' }, LOCAL_PROFILES, async (plan, spawned) => {
    const { result, error } = await plan({ objective: 'Count rows', execute: true })
    expect(error).toBeUndefined()
    expect((result?.steps as Array<{ id: string; placement: string }>).find(s => s.id === 'one')?.placement).toBe('local')
    const first = spawned.find(a => a.id.startsWith('plan-one-'))
    expect(first?.providerProfile).toBe('bonsai-local')
    expect(first?.model).toBe('bonsai-9b')
    const second = spawned.find(a => a.id.startsWith('plan-two-'))
    expect(second).toBeDefined()
    expect(second?.providerProfile).toBeUndefined()
  }))

test('a dry run reports placements without starting agents', () =>
  withPlan({ hybrid_plans: 'on' }, LOCAL_PROFILES, async (plan, spawned) => {
    const { result } = await plan({ objective: 'Count rows', execute: false })
    expect(result?.executed).toBe(false)
    expect((result?.hybrid as { notes: string[] }).notes.length).toBeGreaterThan(0)
    expect(spawned).toEqual([])
  }))

test('under a boundary with no local model, execution is refused before any agent starts', () =>
  withPlan({ hybrid_plans: 'on', data_boundary: 'hybrid' }, new Map(), async (plan, spawned) => {
    const dry = await plan({ objective: 'Count rows', execute: false })
    expect(String((dry.result?.hybrid as { refusal?: string }).refusal)).toContain('local model')
    const run = await plan({ objective: 'Count rows', execute: true })
    expect(run.error ?? JSON.stringify(run.result)).toContain('hybrid plan refused')
    expect(spawned).toEqual([])
  }))

test('an invalid hybrid_plans value fails loudly instead of running unplaced', () =>
  withPlan({ hybrid_plans: 'sometimes' }, LOCAL_PROFILES, async (plan, spawned) => {
    const run = await plan({ objective: 'Count rows', execute: true })
    expect(run.error ?? JSON.stringify(run.result)).toContain('hybrid_plans')
    expect(spawned).toEqual([])
  }))
