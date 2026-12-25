// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createLookReader, lookStylesheet } from '../src/desktop/main/artemisLook.js'

const look = { theme: 'light', tokens: { '--x-popover': '#ffffff', '--x-title': '#18181b' } }

test('the panel takes the workspace colours and ignores unknown, empty or unsafe values', () => {
  const css = lookStylesheet({ theme: 'light', tokens: { ...look.tokens,
    '--x-secondary': 'color-mix(in srgb, #18181b 70%, #66666f)', '--x-divider': 'rgb(22 25 34 / 7%)', '--x-accent': '',
    '--x-meta': 'red;} body{display:none', '--x-focus': 'url(//example.test)', '--other': '#123456' } })
  expect(css).toBe(':root{color-scheme:light!important;--x-popover:#ffffff!important;--x-title:#18181b!important;' +
    '--x-secondary:color-mix(in srgb, #18181b 70%, #66666f)!important;--x-divider:rgb(22 25 34 / 7%)!important}')
})

test('an incomplete look is dropped rather than mixing two themes', () => {
  for (const raw of [undefined, null, {}, { tokens: {} }, { tokens: { '--x-popover': '#fff' } }]) expect(lookStylesheet(raw)).toBe('')
})

test('a closed or stuck workspace reuses the last look without delaying the panel', async () => {
  let next: Promise<unknown> | undefined
  const read = createLookReader(() => next, 5)
  expect(await read()).toBe('')
  next = Promise.resolve(look)
  const css = await read()
  expect(css).toContain('--x-popover:#ffffff')
  next = new Promise(() => {}); expect(await read()).toBe(css)
  next = undefined; expect(await read()).toBe(css)
})
