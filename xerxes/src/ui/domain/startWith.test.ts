// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { EMPTY_PULSE } from '../lib/repoPulse.js'
import { chipKey, startWithChips } from './startWith.js'

const base = { agentsNeedingInput: 0, agentsWorking: 0, hasModel: true, pulse: EMPTY_PULSE }
const chips = (patch: Partial<typeof base> = {}) => startWithChips({ ...base, ...patch })

it('always offers one way in, even with nothing else true to say', () => expect(chips().map(c => c.id)).toEqual(['map']))
it('never shows a chip that has nothing true to say', () => {
  const ids = chips().map(c => c.id)
  for (const id of ['diff', 'agents', 'provider']) expect(ids).not.toContain(id)
})
it('carries each chip’s consequence, not just its name', () => {
  const out = chips({ agentsNeedingInput: 2, agentsWorking: 4, pulse: { ...EMPTY_PULSE, additions: 418, changedFiles: 4, deletions: 96, dirty: 4 } })
  expect(out.find(c => c.id === 'agents')?.consequence).toBe('4 working · 2 need you')
  expect(out.find(c => c.id === 'diff')?.consequence).toBe('+418 −96 · 4 files')
})
it('orders by what you have to do: setup, then the fleet, then the tree', () => {
  expect(chips({ agentsNeedingInput: 1, hasModel: false, pulse: { ...EMPTY_PULSE, additions: 1, changedFiles: 1, dirty: 1 } }).map(c => c.id)).toEqual(['provider', 'agents', 'diff', 'map'])
})
it('wears amber only when a human is actually required', () => {
  for (const [patch, tone] of [[{ hasModel: false }, 'needsInput'], [{ agentsWorking: 3 }, 'working'], [{ agentsNeedingInput: 1 }, 'needsInput']] as const) expect(chips(patch)[0]!.tone).toBe(tone)
})
it('offers a read-through of unpushed work only when the tree is otherwise clean', () => {
  expect(chips({ pulse: { ...EMPTY_PULSE, ahead: 3 } }).map(c => c.id)).toContain('unpushed')
  expect(chips({ pulse: { ...EMPTY_PULSE, ahead: 3, additions: 1, changedFiles: 1, dirty: 1 } }).map(c => c.id)).not.toContain('unpushed')
})
it('numbers the first nine chips and leaves the rest to the mouse', () => {
  for (const [i, key] of [[0, '1'], [8, '9'], [9, '']] as const) expect(chipKey(i)).toBe(key)
})
