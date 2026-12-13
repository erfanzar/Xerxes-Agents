// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { isUsableClipboardText } from '../lib/clipboard.js'

it('accepts readable text while refusing empty and binary-like clipboard payloads', () => {
  for (const [text, ok] of [['copied text\nwith a second line', true], ['', false], [' \t\n', false], ['text\u0000payload', false], ['\u0001\u0002\u0003bad', false]] as const) expect(isUsableClipboardText(text)).toBe(ok)
})
