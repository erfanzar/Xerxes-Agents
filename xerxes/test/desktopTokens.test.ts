// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { TOKEN_NAMES, themeStylesheet } from '../src/desktop/tokens.js'
import { NOCTURNE_DARK, NOCTURNE_LIGHT } from '../src/ui/theme.js'

test('every palette token reaches the desktop stylesheet', () => {
  const sheet = themeStylesheet()
  for (const [key, name] of Object.entries(TOKEN_NAMES)) {
    expect(sheet).toContain(`${name}: ${NOCTURNE_LIGHT[key as keyof typeof NOCTURNE_LIGHT]};`)
    expect(sheet).toContain(`${name}: ${NOCTURNE_DARK[key as keyof typeof NOCTURNE_DARK]};`)
  }
})

test('the desktop palette is the TUI palette, not a copy of it', () => {
  const sheet = themeStylesheet()
  for (const [k, v] of [['--x-working', NOCTURNE_DARK.working], ['--x-done', NOCTURNE_DARK.done], ['--x-failed', NOCTURNE_DARK.failed]] as const) expect(sheet).toContain(`${k}: ${v};`)
  expect(NOCTURNE_DARK.working).toBe('#6ea8fe')
})

test('all three theme states are covered', () => {
  const sheet = themeStylesheet()
  for (const s of [':root {', '@media (prefers-color-scheme: dark)', ':root:not([data-theme="light"])', ':root[data-theme="dark"]', ':root[data-theme="light"]']) expect(sheet).toContain(s)
})
