// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import {
  INTERACTION_MODES, MODE_ALIASES, agentNameForMode, modeSwitchHint, normalizeInteractionMode, resolveInteractionMode,
} from '../src/runtime/interactionModes.js'

test('interaction modes normalize every supported alias and retain plan-mode precedence', () => {
  expect(INTERACTION_MODES).toEqual(['code', 'researcher', 'plan', 'objective'])
  expect(MODE_ALIASES['goal-runner']).toBe('objective')
  for (const [raw, norm] of [['coding', 'code'], ['research', 'researcher'], ['planner', 'plan'], [' goals ', 'objective'], ['anything', 'code']] as const) {
    expect(normalizeInteractionMode(raw)).toBe(norm)
  }
  expect(normalizeInteractionMode('objective', true)).toBe('plan')
  expect(resolveInteractionMode('objective')).toBe('objective')
  expect(resolveInteractionMode('anything')).toBeUndefined()
})

test('interaction modes resolve to matching built-in agents', () => {
  for (const [mode, agent] of [['code', 'coder'], ['research', 'researcher'], ['planner', 'planner'], ['goal', 'objective']] as const) {
    expect(agentNameForMode(mode)).toBe(agent)
  }
})

test('model-facing hints retain objective completion guidance and safe transitions', () => {
  const obj = modeSwitchHint('objective')
  for (const s of ['acceptance criteria', 'Do not final-answer', 'schedule code mode', 'next user turn']) expect(obj).toContain(s)
  expect(modeSwitchHint('plan')).toContain('Produce a plan only')
  expect(modeSwitchHint('plan')).toContain('schedule code, researcher, plan, or objective mode')
  expect(modeSwitchHint('research')).toContain('Gather evidence and answer with citations')
  expect(modeSwitchHint('research')).toContain('next user turn')
  expect(modeSwitchHint('unknown')).toContain('Use code mode for normal implementation')
  expect(modeSwitchHint('code', false)).toBe('')
  expect(modeSwitchHint('plan', false)).not.toContain('SetInteractionModeTool')
})
