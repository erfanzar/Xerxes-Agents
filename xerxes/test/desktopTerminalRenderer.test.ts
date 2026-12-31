// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { DRAWN_LINE_HEIGHT, drawOnGpu } from '../src/desktop/renderer/terminalRenderer.js'

function setup(load: () => void = () => {}) {
  const seen = { disposed: 0, lose: () => {} }
  const xterm = { options: { lineHeight: 1 }, loadAddon: () => { load() } }
  const release = drawOnGpu(xterm, () => ({ activate: () => {}, dispose: () => { seen.disposed += 1 }, onContextLoss: listener => { seen.lose = listener } }))
  return { seen, xterm, release }
}

describe('terminal GPU drawing', () => {
  test('opens the line spacing only while block shapes are drawn to fill their cells', () => {
    const { seen, xterm, release } = setup()
    expect(xterm.options.lineHeight).toBe(DRAWN_LINE_HEIGHT)
    release?.(); release?.()
    expect(xterm.options.lineHeight).toBe(1)
    expect(seen.disposed).toBe(1)
  })

  test('returns to the page renderer once when the GPU context is lost', () => {
    const { seen, xterm, release } = setup()
    seen.lose(); release?.()
    expect(xterm.options.lineHeight).toBe(1)
    expect(seen.disposed).toBe(1)
  })

  test('keeps the terminal working where WebGL2 is unavailable', () => {
    const { seen, xterm, release } = setup(() => { throw new Error('WebGL2 not supported') })
    expect(release).toBeNull()
    expect(xterm.options.lineHeight).toBe(1)
    expect(seen.disposed).toBe(1)
    expect(drawOnGpu(xterm, () => { throw new Error('no addon') })).toBeNull()
  })
})
