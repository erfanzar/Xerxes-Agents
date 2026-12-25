// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'
import { ScreenLook } from '../src/desktop/renderer/screenLook.js'
import type { LookBridge, LookModel } from '../src/desktop/screenLookShared.js'

test('no default recipient action or automatic selection, including when there is just one source', () => {
  const model: LookModel = { scope: 'window', destination: 'Model <1>', sources: [{ label: 'Test <script>', token: 'opaque' }] }
  const unexpected = (): never => { throw new Error('Unexpected picker action') }
  const bridge: LookBridge = { model: unexpected, preview: unexpected, confirm: unexpected, cancel: unexpected }
  const html = renderToStaticMarkup(<ScreenLook model={model} bridge={bridge} />)
  expect(html).toContain('Model &lt;1&gt;')
  expect(html).toContain('Test &lt;script&gt;')
  expect(html).toContain('Choose a window')
  expect(html).toContain('7 days')
  expect(html).toContain('Cancel')
  expect(html).not.toContain('Share window')
  expect(html).not.toContain('data:image')
})

test('the isolated document has no remote, inline, or workspace scripts', async () => {
  const html = await Bun.file(new URL('../src/desktop/renderer/screenLook.html', import.meta.url)).text()
  expect(html).toContain("default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; connect-src 'none'")
  expect(html).toContain('./theme.css')
  expect(html).toContain('./screenLook.js')
  expect(html).not.toMatch(/unsafe-inline|https?:|main\.js/)
})
