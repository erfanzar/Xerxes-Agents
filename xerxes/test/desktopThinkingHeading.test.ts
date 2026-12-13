// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { liveActivityPhrase, thinkingHeadingOf } from '../src/desktop/renderer/activityPhrase.js'
import type { Block } from '../src/desktop/renderer/types.js'

const reasoning = "Okay, I've got the core data from the paper read and checked.\n\n**Analyzing Technical Details**\n\nI've just finished grounding the technical report into our artifact.\n\n**Reviewing Algorithm Enhancements**\n\nI'm now diving deep into enhancements for GRPO, with **token-level** loss."

test('the newest bold heading in the reasoning is what the model is working on', () => {
  expect(thinkingHeadingOf('**Analyzing Technical Details**\n\nsome text')).toBe('Analyzing Technical Details')
  expect(thinkingHeadingOf(reasoning)).toBe('Reviewing Algorithm Enhancements')
  expect(thinkingHeadingOf('plain reasoning with no headings')).toBeUndefined()
})

test('the live phrase shows the heading while reasoning streams, else Thinking', () => {
  expect(liveActivityPhrase([{ kind: 'thinking', id: 1, text: '**Exploring RL Enhancements**\n\nI am now…', streaming: true }] as Block[])).toBe('Exploring RL Enhancements')
  expect(liveActivityPhrase([{ kind: 'thinking', id: 1, text: 'just thinking', streaming: true }] as Block[])).toBe('Thinking')
})
