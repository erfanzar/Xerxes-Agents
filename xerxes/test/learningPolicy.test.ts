// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { assembleContextLayers } from '../src/context/assembly.js'
import { evaluateBudget, measureLayers } from '../src/context/promptBudget.js'
import { learningPolicyPrompt } from '../src/runtime/learningPolicy.js'
import { LESSON_TOOL_DEFINITIONS, LESSON_TOOL_GUIDANCE } from '../src/tools/lessonTools.js'

const ALL = new Set(['lesson_record', 'lesson_recall', 'lesson_list', 'session_search'])

test('the learning policy says when to recall, record and search, and separates lessons from memory', () => {
  const text = learningPolicyPrompt({ tools: ALL, reflection: 'all' })
  expect(text.startsWith('[Learning policy]')).toBe(true)
  for (const s of ['call lesson_recall', 'lesson_list', 'pending', 'human approval', 'evidence', 'call lesson_record', 'call session_search', 'Lessons versus memory', 'after a long turn (25 tool calls or 20 minutes)', 'Never record an unverified guess']) {
    expect(text).toContain(s)
  }
})

test('the policy covers exactly the visible tools and the reflection setting', () => {
  expect(learningPolicyPrompt({ tools: new Set(['ReadFile']), reflection: 'all' })).toBe('')
  const searchOnly = learningPolicyPrompt({ tools: new Set(['session_search']), reflection: 'off' })
  expect(searchOnly).toContain('session_search')
  for (const s of ['lesson_record', 'lesson_list', 'Reflection:']) expect(searchOnly).not.toContain(s)
  const goals = learningPolicyPrompt({ tools: ALL, reflection: 'goals' })
  expect(goals).toContain('Reflection: after a goal completes or is blocked, the host')
  expect(goals).not.toContain('long turn')
})

test('it is its own system layer right after the goal policy, and stays within the prompt budget', () => {
  const learningPolicy = learningPolicyPrompt({ tools: ALL, reflection: 'all' })
  const layers = assembleContextLayers({ bootstrap: 'b', agentPrompt: 'a', toolGuidance: 't', goalPolicy: 'g', learningPolicy, modeHint: '', subagentJoin: '' })
  expect(layers.map(l => l.name)).toEqual(['bootstrap', 'agent', 'tool_guidance', 'goal_policy', 'learning_policy'])
  expect(learningPolicy.length).toBeLessThan(3_000)
  expect(evaluateBudget(measureLayers(layers)).ok).toBe(true)
})

test('neither policy nor tool guidance sets lesson quotas or requires blanket scans', () => {
  const policy = learningPolicyPrompt({ tools: ALL, reflection: 'off' })
  for (const text of [policy, ...Object.values(LESSON_TOOL_GUIDANCE), ...LESSON_TOOL_DEFINITIONS.map(d => d.function.description)]) {
    expect(text).not.toMatch(/one or two per|zero after|scan every lesson|lesson_list once|scan it before non-trivial/i)
  }
  for (const name of ALL) {
    const only = learningPolicyPrompt({ tools: new Set([name]), reflection: 'off' })
    for (const other of ALL) expect(only.includes(other)).toBe(name === other)
  }
})
