// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { prepareCallSpeech } from '../../client/callSpeech.js'

describe('streamed call speech', () => {
  it('speaks the whole reply, with a short first chunk broken at a comma', () => {
    const reply = 'Three agents are running right now, and two of them are waiting on tests in the hub service. The third is training. Nothing needs you.'
    const chunks = prepareCallSpeech(reply, 4000, 240, 60)
    expect(chunks[0]!.length).toBeLessThanOrEqual(60); expect(chunks[0]!.endsWith(',')).toBe(true)
    expect(chunks.join(' ').replace(/\s+/g, ' ')).toBe(reply)
  })
  it('keeps full sentences after the first chunk', () => { expect(prepareCallSpeech('Short one. Second sentence here.', 4000, 240, 120)).toEqual(['Short one.', 'Second sentence here.']) })
})
