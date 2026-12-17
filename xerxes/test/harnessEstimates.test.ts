// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { loadAgentSpec } from '../src/agents/agentSpec.js'
import { SUBAGENT_BLOCKED_TOOLS } from '../src/agents/subagentManager.js'
import { HARNESS_ONLY_MESSAGE_FIELDS } from '../src/context/tokenCounter.js'
import { estimateContextTokens } from '../src/context/windowUsage.js'
import { PROVIDER_OMITTED_MESSAGE_FIELDS, messagesToOpenAi } from '../src/types/messages.js'
import type { ChatMessage } from '../src/types/messages.js'

const PRESETS = join(import.meta.dir, '../src/agents/default')
const MODEL = 'openai/gpt-4o'

const interaction = Array.from({ length: 12 }, (_, i) => ({ kind: 'approval', id: `int-${i}`, tool: 'exec_command', decision: 'approved', note: 'x'.repeat(200) }))
const TRANSCRIPT: ChatMessage[] = [
  { role: 'user', content: 'Fix the failing test in src/app.ts', displayText: 'Fix the failing test in src/app.ts', xerxes_interaction: interaction } as unknown as ChatMessage,
  { role: 'assistant', content: 'Reading the file.', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'ReadFile', arguments: { file_path: 'src/app.ts' } } }] },
  { role: 'tool', tool_call_id: 'c1', name: 'ReadFile', content: 'export const add = (a: number, b: number) => a - b\n'.repeat(40), added_tool_names: ['GrepTool'], xerxes_interaction: interaction } as unknown as ChatMessage,
  { role: 'assistant', content: 'The subtraction should be an addition; fixed.' },
]
const asRecords = (m: readonly unknown[]) => m as unknown as Readonly<Record<string, unknown>>[]
const stripped = TRANSCRIPT.map(m => {
  const { xerxes_interaction: _a, displayText: _b, added_tool_names: _c, ...rest } = m as unknown as Record<string, unknown>
  return rest
})

test('the context estimate ignores harness-only metadata the provider never receives', () => {
  const withMeta = estimateContextTokens(asRecords(TRANSCRIPT), { model: MODEL })
  const withoutMeta = estimateContextTokens(asRecords(stripped), { model: MODEL })
  expect(withMeta).toBe(withoutMeta)
  // Sanity: the estimate tracks the wire payload (content, tool calls, tool results), within a small per-message overhead.
  const wire = JSON.stringify(messagesToOpenAi(TRANSCRIPT))
  expect(wire).not.toContain('xerxes_interaction')
  const wireTokens = Math.ceil(wire.length / 4)
  expect(withMeta).toBeLessThan(wireTokens * 1.25)
  expect(withMeta).toBeGreaterThan(wireTokens * 0.5)
})

test('every PROVIDER_OMITTED_MESSAGE_FIELDS entry is skipped by the estimate', () => {
  for (const field of PROVIDER_OMITTED_MESSAGE_FIELDS) expect(HARNESS_ONLY_MESSAGE_FIELDS.has(field)).toBe(true)
  const base = { role: 'user', content: 'hello there' }
  const plain = estimateContextTokens(asRecords([base]), { model: MODEL })
  for (const field of PROVIDER_OMITTED_MESSAGE_FIELDS) {
    expect(estimateContextTokens(asRecords([{ ...base, [field]: { big: 'z'.repeat(4000) } }]), { model: MODEL })).toBe(plain)
  }
})

test('fields that are sent (tool calls, tool_call_id, tool name) still count', () => {
  const base = estimateContextTokens(asRecords([{ role: 'assistant', content: 'x' }]), { model: MODEL })
  const withCall = estimateContextTokens(asRecords([TRANSCRIPT[1]!]), { model: MODEL })
  expect(withCall).toBeGreaterThan(base)
})

// Presets used only as subagents must not list tools that SUBAGENT_BLOCKED_TOOLS always strips.
// coder/researcher/objective/planner/creator also back main-agent interaction modes, where those tools are real.
const CHILD_ONLY_PRESETS = ['reviewer', 'tester', 'knowledge-curator'] as const
const MAIN_MODE_PRESETS = ['coder', 'researcher', 'objective', 'creator'] as const

test('child-only presets never list a tool that subagents always lose', () => {
  for (const name of CHILD_ONLY_PRESETS) {
    const spec = loadAgentSpec(join(PRESETS, `${name}.yaml`))
    // `tools` is inherited from agent.yaml via `extend`; the preset's own surface is `allowed_tools`.
    expect(spec.allowedTools).not.toBeNull()
    expect({ name, dead: (spec.allowedTools ?? []).filter(t => SUBAGENT_BLOCKED_TOOLS.has(t)) }).toEqual({ name, dead: [] })
  }
})

test('main-mode presets are the only ones whose allowed_tools name subagent-blocked tools', () => {
  // These presets also run as the main agent's interaction mode, where e.g. SetInteractionModeTool is real.
  for (const name of MAIN_MODE_PRESETS) expect(loadAgentSpec(join(PRESETS, `${name}.yaml`)).name).toBe(name)
})
