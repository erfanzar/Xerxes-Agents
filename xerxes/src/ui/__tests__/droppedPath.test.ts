// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { expect, it } from 'vitest'
import { looksLikeDroppedPath } from '../app/useComposerState.js'

it('does not suggest image attachment for slash-command arguments containing dots or paths', () => {
  for (const t of ['/model gpt-4.1 --provider pinned', '/file /tmp/index.ts', '/search error.path', '/mcp add --url https://example.invalid/mcp', '/custom-skill ./file.ts', ' /model gpt-4.1 ']) expect(looksLikeDroppedPath(t), t).toBe(false)
})
it('still recognizes dropped paths, including spaces, URI, root files and quoted paths', () => {
  for (const t of ['/tmp/image.png', '/Users/user/My Pictures/image.png', '/image.png', '"/My Pictures/image.png"', '~/Pictures/image.png', './image.png', 'file:///tmp/image.png', 'C:\\Pictures\\image.png']) expect(looksLikeDroppedPath(t), t).toBe(true)
  for (const t of ['/model gpt-4.1\n/mode plan', 'ordinary prose']) expect(looksLikeDroppedPath(t), t).toBe(false)
})
