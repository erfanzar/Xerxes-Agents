// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { describe, expect, it } from 'vitest'
import type { Msg } from '../types.js'
import { appendTranscriptMessage, hasTranscriptContent, removeTranscriptMessage, visibleTranscriptDetails, visibleTranscriptMessages } from './messages.js'

const trail = (extra: Partial<Msg>): Msg => ({ kind: 'trail', role: 'system', text: '', ...extra })

describe('appendTranscriptMessage', () => {
  it('merges adjacent tool-only shelves into one transcript row', () => {
    expect(appendTranscriptMessage([trail({ tools: ['Terminal("one") ✓'] })], trail({ tools: ['Terminal("two") ✓'] })))
      .toEqual([trail({ tools: ['Terminal("one") ✓', 'Terminal("two") ✓'] })])
  })
  it('merges tool shelves into the nearest thinking shelf', () => {
    expect(appendTranscriptMessage([trail({ thinking: 'plan', tools: ['Terminal("one") ✓'] })], trail({ tools: ['Terminal("two") ✓'] })))
      .toEqual([trail({ thinking: 'plan', tools: ['Terminal("one") ✓', 'Terminal("two") ✓'] })])
  })
})

describe('removeTranscriptMessage', () => {
  it('removes only the rejected optimistic bubble by identity', () => {
    const older: Msg = { role: 'user', text: 'same prompt' }, optimistic: Msg = { role: 'user', text: 'same prompt' }
    expect(removeTranscriptMessage([older, optimistic], optimistic)).toEqual([older])
  })
})

describe('visibleTranscriptMessages', () => {
  const intro: Msg = { kind: 'intro', role: 'system', text: '' }, provider: Msg = { kind: 'slash', role: 'system', text: '/provider' }
  it('keeps the startup intro until a real transcript message exists', () => {
    const config: Msg = { kind: 'config', role: 'system', text: 'model → k3-256k' }, user: Msg = { role: 'user', text: 'hello' }
    expect(visibleTranscriptMessages([intro])).toEqual([intro])
    expect(hasTranscriptContent([intro, provider, config])).toBe(false)
    expect(visibleTranscriptMessages([intro, provider, config])).toEqual([intro])
    expect(hasTranscriptContent([intro, provider, config, user])).toBe(true)
    expect(visibleTranscriptMessages([intro, provider, config, user])).toEqual([provider, config, user])
  })
  it('reveals command echoes when a provider flow emits a result', () => {
    const result: Msg = { role: 'system', text: 'Switched to kimi-code.' }
    expect(visibleTranscriptMessages([intro, provider, provider])).toEqual([intro])
    expect(hasTranscriptContent([intro, provider, result])).toBe(true)
    expect(visibleTranscriptMessages([intro, provider, result])).toEqual([provider, result])
    expect(visibleTranscriptMessages([intro])).toEqual([intro])
  })
  it('drops non-rendering bookkeeping trails before long-session virtualization', () => {
    const user: Msg = { role: 'user', text: 'inspect the project' }, invisible = Array.from({ length: 1_000 }, () => trail({ toolTokens: 12 }))
    const thinking = trail({ thinking: 'checking files' }), tools = trail({ tools: ['Read File src/a.ts ✓'] })
    const agents = trail({ subagents: [{ depth: 0, goal: 'panel-owned work', id: 'agent-1', index: 0, notes: [], parentId: null, status: 'running', taskCount: 1, thinking: [], toolCount: 0, tools: [] }] })
    expect(visibleTranscriptMessages([user, ...invisible, agents, thinking, tools])).toEqual([user, thinking, tools])
    expect(hasTranscriptContent(invisible)).toBe(false)
  })
  it('filters hidden detail-only rows before they enter the virtual height model', () => {
    const user: Msg = { role: 'user', text: 'inspect' }, thinking = trail({ thinking: 'private plan' })
    const tools = trail({ tools: ['Read File src/a.ts ✓'] }), mixed = trail({ thinking: 'hidden thought', tools: ['Read File src/b.ts ✓'] })
    expect(visibleTranscriptDetails([user, thinking, tools, mixed], { subagents: false, thinking: false, tools: true })).toEqual([user, tools, mixed])
    expect(visibleTranscriptDetails([user, thinking, tools, mixed], { subagents: false, thinking: false, tools: false })).toEqual([user])
  })
})
