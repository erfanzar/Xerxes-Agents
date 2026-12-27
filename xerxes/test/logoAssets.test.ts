// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { cp, mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { decode } from 'fast-png'

import { generateLogo } from '../scripts/generateLogo.js'

const ASSETS = join(import.meta.dir, '..', '..', 'assets')
const NAMES = ['logo.png', 'logo-512.png', 'logo-tile-128.png', 'logo-128.png'] as const

async function picture(path: string): Promise<{ readonly size: number; readonly channels: number; alpha(x: number, y: number): number; clear(): number }> {
  const { width, height, channels, data } = decode(new Uint8Array(await Bun.file(path).arrayBuffer()))
  expect(width).toBe(height)
  const alpha = (x: number, y: number): number => (channels === 4 ? Number(data[(y * width + x) * 4 + 3]) : 255)
  return {
    size: width, channels, alpha,
    clear: () => { let n = 0; for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) if (alpha(x, y) === 0) n += 1; return n / width / height },
  }
}

test('every logo picture is the one made from logo-source.png', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-logo-'))
  try {
    await cp(join(ASSETS, 'logo-source.png'), join(dir, 'logo-source.png'))
    await generateLogo(dir)
    for (const name of NAMES) {
      const [made, kept] = await Promise.all([Bun.file(join(dir, name)).bytes(), Bun.file(join(ASSETS, name)).bytes()])
      expect({ name, same: Buffer.from(made).equals(Buffer.from(kept)) }).toEqual({ name, same: true })
    }
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('each logo picture suits the place it is shown', async () => {
  const [app, phone, code, mark] = await Promise.all(NAMES.map(name => picture(join(ASSETS, name))))
  if (!app || !phone || !code || !mark) throw new Error('a logo picture is missing')
  // The Mac icon keeps a clear edge around a solid tile.
  expect([app.size, app.alpha(0, 0), app.alpha(60, 512), app.alpha(512, 512), app.alpha(140, 512)]).toEqual([1024, 0, 0, 255, 255])
  // Phones paint clear parts black, so their icon has none.
  expect([phone.size, phone.channels]).toEqual([512, 3])
  // VS Code's tile reaches the edges, with round corners.
  expect([code.size, code.alpha(0, 0), code.alpha(1, 64)]).toEqual([128, 0, 255])
  // Inside the app there is no tile: the page shows between the feathers.
  expect([mark.size, mark.alpha(2, 125)]).toEqual([128, 0])
  expect(mark.clear()).toBeGreaterThan(0.35)
  expect(mark.clear()).toBeLessThan(0.7)
})

test('the logo is drawn without a frame or cut corners, and lighter on dark pages', async () => {
  const sheets = await Promise.all(['desktop/renderer/app.css', 'desktop/renderer/atelier.css', 'desktop/renderer/vibes.css', 'desktop/renderer/neo.css', 'vscode/ui/vscode.css']
    .map(file => Bun.file(join(import.meta.dir, '..', 'src', file)).text()))
  const css = sheets.join('\n')
  expect(css).toContain(":root:not([data-theme='light']) img[data-brand-provider='xerxes']{filter:brightness(1.6)}")
  const rules = [...css.matchAll(/([^{};]*(?:welcome__logo|xerxes-logo-mark|xempty__logo|xmsg__crest|swarm-graph__logo|modelchooser__logo)[^{};]*)\{([^{}]*)\}/g)]
  expect(rules.length).toBeGreaterThan(6)
  for (const [, selector, body] of rules) expect({ selector, framed: /border-radius:(?!0)|box-shadow:(?!none)/.test(body ?? '') }).toEqual({ selector, framed: false })
})
