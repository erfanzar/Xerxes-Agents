// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { GOAL_TOOL_DEFINITIONS } from '../src/runtime/goalTools.js'

const GOAL_TOOL_NAMES = GOAL_TOOL_DEFINITIONS.map(definition => definition.function.name)

const EXPECTED: ReadonlyArray<{ readonly agent: string; readonly tools: readonly string[] }> = [
  { agent: 'default', tools: GOAL_TOOL_NAMES }, { agent: 'objective', tools: GOAL_TOOL_NAMES }, { agent: 'planner', tools: ['get_goal'] },
  { agent: 'researcher', tools: ['get_goal'] }
]

test('goal tools are exposed on the agent surfaces that need them', () => {
  expect(GOAL_TOOL_NAMES).toEqual(['get_goal', 'create_goal', 'update_goal'])
  for (const expectation of EXPECTED) {
    const definition = BUILTIN_AGENTS.get(expectation.agent); expect(definition, `built-in agent "${expectation.agent}" must exist`).toBeDefined()
    if (definition!.tools.length === 0) continue
    for (const name of expectation.tools) {
      expect({ agent: expectation.agent, tool: name, exposed: definition!.tools.includes(name) }, `${name} must be on the ${expectation.agent} surface`).toEqual({ agent: expectation.agent, tool: name, exposed: true })
    }
    for (const name of expectation.tools) { expect(definition!.excludeTools).not.toContain(name) }
    if (expectation.tools.length < GOAL_TOOL_NAMES.length) {
      for (const name of GOAL_TOOL_NAMES.filter(candidate => !expectation.tools.includes(candidate))) {
        expect(definition!.excludeTools, `${name} must be excluded from ${expectation.agent}`).toContain(name)
      }
    }
  }
})

test('a read-only mode is never handed the mutating goal tools', () => {
  for (const agent of ['planner', 'researcher']) {
    const definition = BUILTIN_AGENTS.get(agent)!
    expect(definition.excludeTools).toContain('create_goal'); expect(definition.excludeTools).toContain('update_goal')
    expect(definition.excludeTools).not.toContain('get_goal')
  }
})
