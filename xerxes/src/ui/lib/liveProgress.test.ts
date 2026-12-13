// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import type { Msg } from '../types.js'
import { appendToolShelfMessage, canHoldToolShelf, isTodoDone, mergeToolShelfInto, unarchivedToolLines } from './liveProgress.js'

const trail = (extra: Partial<Msg>): Msg => ({ kind: 'trail', role: 'system', text: '', ...extra })

describe('isTodoDone', () => {
  it('only treats non-empty all-completed/cancelled lists as done', () => {
    expect([
      isTodoDone([]),
      isTodoDone([{ content: 'x', id: 'x', status: 'completed' }]),
      isTodoDone([{ content: 'x', id: 'x', status: 'in_progress' }]),
      isTodoDone([{ content: 'x', id: 'x', status: 'completed' }, { content: 'y', id: 'y', status: 'cancelled' }])
    ]).toEqual([false, true, false, true])
  })
})

describe('tool shelf helpers', () => {
  it('recognizes contextual thinking shelves as holders', () => {
    expect([canHoldToolShelf(trail({ thinking: 'plan' })), canHoldToolShelf(trail({ tools: ['one ✓'] })), canHoldToolShelf({ role: 'assistant', text: 'done' })]).toEqual([true, true, false])
  })
  it('merges source rows into an existing shelf', () => {
    expect(mergeToolShelfInto(trail({ thinking: 'plan', tools: ['one ✓'] }), trail({ tools: ['two ✓'] }))).toEqual(trail({ thinking: 'plan', tools: ['one ✓', 'two ✓'] }))
  })
  it('deduplicates archived tool rows by occurrence rather than by label', () => {
    const repeated = 'Read src/app.ts ✓'
    expect(unarchivedToolLines([trail({ tools: [repeated] })], [repeated, repeated])).toEqual([repeated])
  })
})

describe('appendToolShelfMessage', () => {
  it('merges adjacent tool shelves into one contextual shelf', () => {
    expect(appendToolShelfMessage([trail({ tools: ['one ✓'] })], trail({ tools: ['two ✓'] }))).toEqual([trail({ tools: ['one ✓', 'two ✓'] })])
  })
  it('adds tools to the nearest contextual thinking shelf', () => {
    expect(appendToolShelfMessage([trail({ thinking: 'plan', tools: ['one ✓'] })], trail({ tools: ['two ✓'] }))).toEqual([trail({ thinking: 'plan', tools: ['one ✓', 'two ✓'] })])
  })
  it('keeps a later thinking phase ahead of the tool result it produced', () => {
    const merged = appendToolShelfMessage([trail({ thinking: 'plan', tools: ['one ✓'] }), trail({ thinking: 'more plan' })], trail({ tools: ['two ✓'] }))
    expect(merged).toEqual([trail({ thinking: 'plan', tools: ['one ✓'] }), trail({ thinking: 'more plan', tools: ['two ✓'] })])
  })
  it('preserves chronological thinking/tool phases instead of collapsing every tool into the first one', () => {
    const events: Msg[] = [trail({ thinking: 'plan' }), trail({ tools: ['one ✓'] }), trail({ thinking: 'more plan' }), trail({ tools: ['two ✓'] }), trail({ tools: ['three ✓'] })]
    expect(events.reduce<Msg[]>((acc, msg) => appendToolShelfMessage(acc, msg), [])).toEqual([
      trail({ thinking: 'plan', tools: ['one ✓'] }),
      trail({ thinking: 'more plan', tools: ['two ✓', 'three ✓'] })
    ])
  })
  it('starts a new shelf across assistant text boundaries', () => {
    expect(appendToolShelfMessage([trail({ tools: ['one ✓'] }), { role: 'assistant', text: 'done' }], trail({ tools: ['two ✓'] }))).toHaveLength(3)
  })
})
