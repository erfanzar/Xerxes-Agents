// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { ReasoningFilter } from './reasoningFilter.js'

const collect = (chunks: string[], filter = new ReasoningFilter()) => {
  let thinking = '', visible = ''
  for (const c of chunks) { const o = filter.feed(c); thinking += o.thinking; visible += o.visible }
  const tail = filter.flush()
  return { filter, thinking: thinking + tail.thinking, visible: visible + tail.visible }
}

it.each([
  ['passes ordinary streamed text through on flush', ['hello world'], 'hello world', '', undefined],
  ['suppresses an opening tag split across chunks', ['a <reaso', 'ning>hidden</reasoning> c'], 'a  c', 'hidden', undefined],
  ['matches tags case-insensitively by default', ['<THINK>secret</THINK>shown'], 'shown', 'secret', undefined],
  ['treats an unclosed suppressed block as thinking on flush', ['before <scratchpad>private'], 'before ', 'private', undefined],
  ['can opt out of case-insensitive matching', ['<THINK>not suppressed</THINK>'], '<THINK>not suppressed</THINK>', '', { caseInsensitive: false }],
])('%s', (_n, chunks, visible, thinking, opts) => expect(collect(chunks, new ReasoningFilter(opts))).toMatchObject({ visible, thinking }))

it('suppresses reasoning blocks and records their content', () => {
  const res = collect(['before <reasoning>private plan</reasoning> after'])
  expect(res).toMatchObject({ visible: 'before  after', thinking: 'private plan' }); expect(res.filter.thinkingLog).toBe('private plan')
})
it('suppresses every supported scratchpad spelling', () => {
  for (const tag of ['think', 'thinking', 'reasoning', 'reasoning_scratchpad', 'scratchpad']) expect(collect([`before <${tag}>hidden</${tag}> after`])).toMatchObject({ visible: 'before  after', thinking: 'hidden' })
})
