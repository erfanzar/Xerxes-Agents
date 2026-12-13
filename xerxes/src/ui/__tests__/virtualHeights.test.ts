// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import { estimatedMsgHeight, messageHeightKey, wrappedLines } from '../lib/virtualHeights.js'
import type { Msg, SubagentProgress } from '../types.js'

const subagentTrail = (over: Partial<SubagentProgress>): Msg => ({
  kind: 'trail', role: 'system', text: '',
  subagents: [{ depth: 0, goal: 'audit runtime', id: 'agent-1', index: 0, notes: [], parentId: null, status: 'running', taskCount: 1, thinking: [], toolCount: 0, tools: [], ...over }]
})

describe('wrappedLines', () => {
  it('counts wrapped rows by width', () => expect([wrappedLines('', 10), wrappedLines('abcde', 10), wrappedLines('abcdefghij', 5), wrappedLines('abcdefghijk', 5)]).toEqual([1, 1, 2, 3]))
  it('counts explicit newlines', () => expect(wrappedLines('a\nb\nc', 80)).toBe(3))
  it('caps very long input', () => expect(wrappedLines('x'.repeat(100000), 1, 50)).toBe(50))
})

describe('estimatedMsgHeight detail visibility', () => {
  it('never reserves transcript rows for panel-owned subagent details', () => {
    const msg = subagentTrail({ depth: 1, goal: 'review the renderer', id: 'reviewer-1', notes: ['checking output'] })
    const visible = estimatedMsgHeight(msg, 80, { compact: false, details: false, subagentsVisible: true })
    const hidden = estimatedMsgHeight(msg, 80, { compact: false, details: false, subagentsVisible: false })
    expect(visible).toBe(hidden); expect(visible).toBe(1); expect(hidden).toBe(1)
  })
  it('does not invalidate transcript height keys for panel-only agent updates', () => {
    const base = subagentTrail({})
    expect(messageHeightKey(base)).toBe(messageHeightKey({ ...base, subagents: [{ ...base.subagents![0]!, notes: ['new panel progress'], status: 'completed' }] }))
  })
})

describe('transcript spacing contract', () => {
  const opts = { compact: false, details: true }
  it('counts the leading gap and padded user band', () => {
    expect([
      estimatedMsgHeight({ role: 'user', text: 'hello' }, 80, opts),
      estimatedMsgHeight({ role: 'assistant', text: 'hello' }, 80, opts),
      estimatedMsgHeight({ role: 'assistant', text: 'hello' }, 80, { ...opts, leadGap: true })
    ]).toEqual([4, 4, 4])
  })
  it('keeps assistant diff speaker spacing independent of the group-boundary gap', () => {
    const diff: Msg = { kind: 'diff', role: 'assistant', text: 'x' }
    expect(estimatedMsgHeight(diff, 80, { ...opts, leadGap: true })).toBe(4)
    expect(estimatedMsgHeight(diff, 80, { ...opts, leadGap: false })).toBe(4)
  })
  it('reserves nothing for the separator that was never rendered', () => {
    const user: Msg = { role: 'user', text: 'hello' }
    expect(estimatedMsgHeight(user, 80, { ...opts, withSeparator: true } as never)).toBe(estimatedMsgHeight(user, 80, opts))
  })
})
