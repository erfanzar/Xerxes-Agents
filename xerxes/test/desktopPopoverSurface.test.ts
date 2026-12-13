// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

const css = (await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()).replace(/\/\*[\s\S]*?\*\//g, '')
const rules = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(m => ({ selector: m[1]!.trim(), body: m[2]! }))

test('the agent switcher menu and the dictation error use the solid popover surface', () => {
  for (const sel of ['.atelier .agent-menu__pop', '.dictation-error']) {
    const rule = rules.find(e => e.selector === sel)
    expect(rule).toBeDefined(); expect(rule!.body).toContain('background:var(--x-popover,var(--x-dialog))')
  }
})

test('no floating (absolute or fixed) surface is painted with the translucent card colour', () => {
  expect(rules.filter(e => /position:(absolute|fixed)/.test(e.body) && /background:var\(--x-(card|chip|chrome)\)/.test(e.body)).map(e => e.selector)).toEqual([])
})

test('dictation error popover never clamps width to 100% of its 28px mic wrapper', () => {
  const body = rules.filter(e => e.selector === '.dictation-error').map(e => e.body).join(';')
  expect(body).not.toContain('var(--composer-width,100%)')
  expect(body).toContain('width:min(320px,calc(100vw - 32px))'); expect(body).toContain('right:0')
})
