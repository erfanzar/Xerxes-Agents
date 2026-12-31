// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readdirSync } from 'node:fs'

const RENDERER = new URL('../src/desktop/renderer/', import.meta.url)

/**
 * A `:has()` on a large ancestor is checked again whenever anything inside it changes. While a reply streams that is every
 * frame, and the whole conversation is restyled each time (22 ms per update before these were removed, about 1 ms after).
 * Set a data attribute in React instead.
 */
test('no stylesheet rechecks a whole page region with :has() while a reply streams', async () => {
  const found: string[] = []
  for (const name of readdirSync(RENDERER).filter(file => file.endsWith('.css'))) {
    const css = (await Bun.file(new URL(name, RENDERER)).text()).replace(/\/\*[\s\S]*?\*\//g, '')
    for (const [selector] of css.matchAll(/[^{};]+(?=\{)/g)) {
      const text = selector.trim()
      // A descendant search (no leading `>`, `+` or `~`) from a region that holds the conversation.
      if (/\.(?:chat|chat__body|conversation-surface|stream|stream__col|app__body|settings-page-body|swarm-ov-stack)(?:\[[^\]]*\]|:not\([^()]*\))*:has\(\s*[^>+~\s]/.test(text)) found.push(`${name}: ${text}`)
      // `:has()` that decides the style of every child.
      if (/:has\([^{}]*\)[^{},]*[>\s]\*$/.test(text)) found.push(`${name}: ${text}`)
      // Sibling searches on the conversation marks.
      if (/\.(?:turn-nav__mark|swarm-ov-stack):has\(/.test(text)) found.push(`${name}: ${text}`)
    }
  }
  expect(found).toEqual([])
})
