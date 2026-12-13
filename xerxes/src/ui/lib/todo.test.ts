// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { todoGlyph, todoTone } from './todo.js'

it('uses fixed-width ASCII markers so the active row does not render wide or emoji-like', () => {
  for (const [s, g] of [['completed', '[x]'], ['in_progress', '[>]'], ['pending', '[ ]'], ['cancelled', '[-]']] as const) expect(todoGlyph(s)).toBe(g)
})
it('keeps todo status rows neutral instead of red/green', () => {
  for (const [s, t] of [['completed', 'dim'], ['cancelled', 'dim'], ['pending', 'body'], ['in_progress', 'active']] as const) expect(todoTone(s)).toBe(t)
})
